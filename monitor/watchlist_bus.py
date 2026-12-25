"""选股 → AI 动态决策盯盘雷达总线（第 3 层 · monitor/watchlist_bus.py）.

核心闭环：
1. 0 积分实时三层上下文采集：
   - 大盘与风格锚点（沪深300 / 科创50 / 创业板 / 中证1000 / 红利 / 消费）
   - 12 大主流板块 ETF 实时强弱（稀土/有色/黄金/证券/银行/电池/半导体/机器人/计算机/军工/电力/传媒）
   - 盯盘队列个股实时盘口（现价、涨跌、分时均价偏离、外盘、成交额、日内高低与当前锚点）
2. AI 动态决策与锚点更新（`run_ai_dynamic_watch_cycle`）：
   - 强制 AI 返回结构化 JSON：每只标的的动作判定（BUY / SELL_PROFIT / SELL_STOP / HOLD / WAIT）、
     动态调整后的最新 `计划买点 / 防守止损 / 目标止盈`、以及结合大盘与板块的一句话理由；
   - 自动将新锚点写回 SQLite `live_watch_queue`（并保留上一次动作与理由）；
   - 当 AI 判定到达买点或卖点时，立即触发页面告警横幅 + 可选 macOS 系统桌面通知！
"""

from __future__ import annotations

from datetime import datetime
import json
import platform
import re
import sqlite3
import subprocess
import time
from typing import Any

import duckdb
import pandas as pd

from ai.provider_runtime import call_ai, verify_numeric_fidelity
from config import BASE_DIR, settings
from data_provider.supplement_fetcher import (
    fetch_shortline_pools,
    fetch_tencent_intraday_profiles,
    fetch_tencent_realtime_snapshots,
    load_local_tech_anchors,
)
from data_provider.tdx_aidata_fetcher import TdxAiDataFetcher

# 5 分钟内同标的同类型告警防重复推送
_ALERT_COOLDOWN: dict[tuple[str, str], float] = {}
_ALERT_COOLDOWN_SEC = 300.0

# 本地数据湖行业映射缓存（东财行业分类，与涨停池 hybk 同源）
_INDUSTRY_CACHE: dict[str, dict[str, str]] = {}

MACRO_ANCHOR_ETFS: dict[str, str] = {
    "510300.SH": "沪深300",
    "588000.SH": "科创50",
    "159915.SZ": "创业板",
    "512100.SH": "中证1000",
    "510880.SH": "红利",
    "159928.SZ": "消费",
}

SECTOR_ANCHOR_ETFS: dict[str, str] = {
    "516780.SH": "稀土",
    "512400.SH": "有色金属",
    "518880.SH": "黄金",
    "512880.SH": "证券",
    "512800.SH": "银行",
    "159755.SZ": "电池",
    "512480.SH": "半导体",
    "562500.SH": "机器人",
    "512720.SH": "计算机",
    "512660.SH": "军工",
    "159611.SZ": "电力",
    "512980.SH": "传媒",
}

POSITION_STATUS_OPTIONS: list[str] = ["空仓观察", "已有老仓(可卖)", "今日新仓(T+1)"]

ACTION_BADGE: dict[str, str] = {
    "BUY": "🟢 AI判定：到达买点",
    "DIP_BUY": "🟢 AI判定：强支撑低吸/做T",
    "SELL_PROFIT": "🎯 AI判定：建议止盈卖",
    "SELL_STOP": "🔴 AI判定：建议止损卖",
    "HOLD": "🔵 AI判定：持有观察",
    "WAIT": "⚪ AI判定：继续观望",
}


def _conn() -> sqlite3.Connection:
    db_path = settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=15.0)
    con.row_factory = sqlite3.Row
    return con


def init_watch_bus_tables() -> None:
    with _conn() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS live_watch_queue (
                symbol TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source_strategy TEXT NOT NULL DEFAULT '手工添加',
                buy_price REAL NOT NULL DEFAULT 0.0,
                defense_price REAL NOT NULL DEFAULT 0.0,
                target_price REAL NOT NULL DEFAULT 0.0,
                risk_summary TEXT NOT NULL DEFAULT '',
                position_status TEXT NOT NULL DEFAULT '空仓观察',
                cost_price REAL NOT NULL DEFAULT 0.0,
                ai_action TEXT NOT NULL DEFAULT 'WAIT',
                ai_reason TEXT NOT NULL DEFAULT '',
                ai_updated_at TEXT NOT NULL DEFAULT '',
                added_at TEXT NOT NULL
            );
            """
        )
        cols = {r["name"] for r in con.execute("PRAGMA table_info(live_watch_queue)").fetchall()}
        migrations = [
            ("buy_price", "REAL NOT NULL DEFAULT 0.0"),
            ("position_status", "TEXT NOT NULL DEFAULT '空仓观察'"),
            ("cost_price", "REAL NOT NULL DEFAULT 0.0"),
            ("ai_action", "TEXT NOT NULL DEFAULT 'WAIT'"),
            ("ai_reason", "TEXT NOT NULL DEFAULT ''"),
            ("ai_updated_at", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col, ddl in migrations:
            if col not in cols:
                con.execute(f"ALTER TABLE live_watch_queue ADD COLUMN {col} {ddl}")


def _send_macos_notification(title: str, message: str) -> None:
    if platform.system() != "Darwin":
        return
    try:
        safe_t = title.replace('"', "'")
        safe_m = message.replace('"', "'")
        subprocess.Popen(
            ["osascript", "-e", f'display notification "{safe_m}" with title "{safe_t}" sound name "Glass"'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


def send_test_desktop_notification() -> bool:
    """发送一条测试桌面弹窗，便于确认 macOS 通知与提示音权限正常."""
    if platform.system() != "Darwin":
        return False
    _send_macos_notification(
        "my_quant 实时盯盘测试提醒",
        "🔔 桌面弹窗通道正常！到达 AI 动态买点、低吸点或防守卖出点时将自动推送。",
    )
    return True


def push_to_watch_radar(items: list[dict[str, Any]]) -> int:
    """将选股中心筛出的标的批量推送到盯盘雷达（含初始计划买点、防守止损点、目标止盈点与持仓状态）."""
    init_watch_bus_tables()
    if not items:
        return 0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cnt = 0
    with _conn() as con:
        for it in items:
            sym = str(it.get("symbol") or "").strip().upper()
            if not sym:
                continue
            if "." not in sym and len(sym) == 6:
                sym = f"{sym}.SH" if sym.startswith(("6", "5")) else f"{sym}.SZ"
            pos_status = str(it.get("position_status") or "空仓观察").strip()
            if pos_status not in POSITION_STATUS_OPTIONS:
                pos_status = "空仓观察"
            con.execute(
                """
                INSERT INTO live_watch_queue
                    (symbol, name, source_strategy, buy_price, defense_price, target_price, risk_summary, position_status, cost_price, added_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    name=excluded.name, source_strategy=excluded.source_strategy,
                    buy_price=excluded.buy_price, defense_price=excluded.defense_price,
                    target_price=excluded.target_price, risk_summary=excluded.risk_summary,
                    position_status=excluded.position_status, cost_price=excluded.cost_price,
                    added_at=excluded.added_at
                """,
                (
                    sym,
                    str(it.get("name") or sym),
                    str(it.get("source_strategy") or "策略选股"),
                    float(it.get("buy_price", 0) or 0),
                    float(it.get("defense_price", 0) or 0),
                    float(it.get("target_price", 0) or 0),
                    str(it.get("risk_summary") or ""),
                    pos_status,
                    float(it.get("cost_price", 0) or 0),
                    now_str,
                ),
            )
            cnt += 1
    return cnt


def update_watch_prices(
    symbol: str,
    buy_price: float,
    defense_price: float,
    target_price: float,
    position_status: str | None = None,
    cost_price: float | None = None,
) -> None:
    init_watch_bus_tables()
    with _conn() as con:
        if position_status is not None and cost_price is not None:
            pos = position_status if position_status in POSITION_STATUS_OPTIONS else "空仓观察"
            con.execute(
                """
                UPDATE live_watch_queue
                SET buy_price = ?, defense_price = ?, target_price = ?, position_status = ?, cost_price = ?
                WHERE symbol = ?
                """,
                (float(buy_price), float(defense_price), float(target_price), pos, float(cost_price), symbol.strip().upper()),
            )
        else:
            con.execute(
                "UPDATE live_watch_queue SET buy_price = ?, defense_price = ?, target_price = ? WHERE symbol = ?",
                (float(buy_price), float(defense_price), float(target_price), symbol.strip().upper()),
            )


def remove_from_watch_radar(symbol: str) -> None:
    init_watch_bus_tables()
    with _conn() as con:
        con.execute("DELETE FROM live_watch_queue WHERE symbol = ?", (symbol.strip().upper(),))


def clear_watch_radar() -> None:
    init_watch_bus_tables()
    with _conn() as con:
        con.execute("DELETE FROM live_watch_queue")


def load_stock_industries(symbols: list[str]) -> dict[str, dict[str, str]]:
    """从本地 CNEquity 数据湖批量查询个股的东财 L1/L2/L3 行业分类（带内存缓存）."""
    norm_syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    missing = [s for s in norm_syms if s not in _INDUSTRY_CACHE]
    lake = BASE_DIR / "data" / "cnequity-all"
    if missing and lake.exists():
        ind_glob = str(lake / "staging/industry_members/**/*.parquet")
        sym_sql = ",".join(repr(s) for s in sorted(set(missing)))
        try:
            con = duckdb.connect()
            df = con.execute(
                f"""
                SELECT symbol,
                       arg_max(l1_name, as_of_date) AS l1,
                       arg_max(l2_name, as_of_date) AS l2,
                       arg_max(l3_name, as_of_date) AS l3
                FROM read_parquet('{ind_glob}', hive_partitioning=true)
                WHERE symbol IN ({sym_sql})
                GROUP BY symbol
                """
            ).df()
            for r in df.to_dict(orient="records"):
                _INDUSTRY_CACHE[str(r["symbol"]).upper()] = {
                    "l1": str(r.get("l1") or ""),
                    "l2": str(r.get("l2") or ""),
                    "l3": str(r.get("l3") or ""),
                }
        except Exception:
            pass
        for s in missing:
            _INDUSTRY_CACHE.setdefault(s, {"l1": "", "l2": "", "l3": ""})
    return {s: _INDUSTRY_CACHE.get(s, {"l1": "", "l2": "", "l3": ""}) for s in norm_syms}


def _fmt_fbt(fbt: Any) -> str:
    s = str(int(fbt or 0)).zfill(6)
    return f"{s[:2]}:{s[2:4]}" if len(s) >= 4 and int(fbt or 0) > 0 else "-"


def build_sector_zt_anchors(pools: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """第 4 层核心：按东财行业聚合实时涨停池与炸板池，生成板块涨停锚定梯队与炸板熔断状态."""
    zt_items = pools.get("zt_items") or []
    zb_items = pools.get("zb_items") or []
    buckets: dict[str, dict[str, Any]] = {}

    for it in zt_items:
        hy = str(it.get("hybk") or "").strip()
        if not hy:
            continue
        b = buckets.setdefault(hy, {"sector": hy, "zt_cnt": 0, "zb_cnt": 0, "max_lbc": 0, "early_zt_cnt": 0, "leaders": [], "broken": []})
        b["zt_cnt"] += 1
        lbc = int(it.get("lbc") or 1)
        b["max_lbc"] = max(b["max_lbc"], lbc)
        fbt = int(it.get("fbt") or 0)
        if 0 < fbt <= 103000:
            b["early_zt_cnt"] += 1
        fund_yi = round(float(it.get("fund") or 0) / 1e8, 2)
        b["leaders"].append({
            "name": str(it.get("n") or ""),
            "lbc": lbc,
            "fbt": _fmt_fbt(fbt),
            "fund_yi": fund_yi,
            "zbc": int(it.get("zbc") or 0),
        })

    for it in zb_items:
        hy = str(it.get("hybk") or "").strip()
        if not hy:
            continue
        b = buckets.setdefault(hy, {"sector": hy, "zt_cnt": 0, "zb_cnt": 0, "max_lbc": 0, "early_zt_cnt": 0, "leaders": [], "broken": []})
        b["zb_cnt"] += 1
        b["broken"].append(f"{it.get('n', '')}({round(float(it.get('zdp') or 0), 1)}%)")

    for hy, b in buckets.items():
        tot = b["zt_cnt"] + b["zb_cnt"]
        zb_rate = round(b["zb_cnt"] / tot * 100.0, 1) if tot > 0 else 0.0
        b["zb_rate"] = zb_rate
        # 龙头按连板高→首封早→封单大排序，只留前 3 只
        b["leaders"] = sorted(b["leaders"], key=lambda x: (-x["lbc"], x["fbt"], -x["fund_yi"]))[:3]
        b["leader_text"] = "、".join(
            f"{x['name']}({x['lbc']}板,{x['fbt']})" for x in b["leaders"]
        ) if b["leaders"] else "-"
        b["broken_text"] = "、".join(b["broken"][:3]) if b["broken"] else "-"

        if b["zb_cnt"] >= 2 and zb_rate >= 45.0:
            b["stage"] = "🔴 炸板分歧熔断"
        elif b["zt_cnt"] >= 8:
            b["stage"] = "⚠️ 高潮防分化"
        elif b["zt_cnt"] >= 2 and zb_rate < 30.0:
            b["stage"] = "🔥 黄金发酵共振"
        elif b["zt_cnt"] >= 1 and zb_rate < 35.0:
            b["stage"] = "🟢 龙头封板领涨"
        elif b["zb_cnt"] >= 1 and b["zt_cnt"] == 0:
            b["stage"] = "🟡 仅炸板无封死"
        else:
            b["stage"] = "⚪ 分歧观察"

        b["score"] = b["zt_cnt"] * 12 + b["max_lbc"] * 4 + b["early_zt_cnt"] * 3 - b["zb_cnt"] * 6
    return buckets


def _match_stock_sector_anchor(ind_info: dict[str, str], anchors: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """将个股的东财行业（L2/L3/L1）精准匹配到涨停池 hybk（兼容东财 4 字截断如'汽车零部'）."""
    candidates = [ind_info.get("l2", ""), ind_info.get("l3", ""), ind_info.get("l1", "")]
    for cand in candidates:
        c = cand.strip()
        if not c:
            continue
        if c in anchors:
            return anchors[c]
        if len(c) >= 4 and c[:4] in anchors:
            return anchors[c[:4]]
        for hy, data in anchors.items():
            if len(hy) >= 2 and (c.startswith(hy) or hy.startswith(c)):
                return data
    return None


def fetch_market_and_sector_context() -> dict[str, Any]:
    """0 积分实时获取四层盘面上下文：大盘指数 + 12大板块ETF + 短线情绪 + 板块涨停梯队/炸板锚定."""
    all_etfs = {**MACRO_ANCHOR_ETFS, **SECTOR_ANCHOR_ETFS}
    snaps = fetch_tencent_realtime_snapshots(list(all_etfs.keys()))

    def _pack(mapping: dict[str, str]) -> list[dict[str, Any]]:
        out = []
        for sym, name in mapping.items():
            s = snaps.get(sym, {})
            now = float(s.get("Now", 0) or 0)
            pre = float(s.get("LastClose", 0) or 0)
            avg = float(s.get("Average", 0) or 0)
            if now <= 0 or pre <= 0:
                continue
            out.append({
                "name": name,
                "pct": round((now / pre - 1) * 100, 2),
                "vs_avg": round((now / avg - 1) * 100, 2) if avg > 0 else 0.0,
            })
        return sorted(out, key=lambda x: x["pct"], reverse=True)

    macro = _pack(MACRO_ANCHOR_ETFS)
    sectors = _pack(SECTOR_ANCHOR_ETFS)
    pools = fetch_shortline_pools()
    anchor_map = build_sector_zt_anchors(pools) if pools.get("ok") else {}
    top_zt_sectors = [
        {
            "sector": b["sector"],
            "zt_cnt": b["zt_cnt"],
            "zb_cnt": b["zb_cnt"],
            "zb_rate": b["zb_rate"],
            "max_lbc": b["max_lbc"],
            "early_zt_cnt": b["early_zt_cnt"],
            "stage": b["stage"],
            "leaders": b["leader_text"],
            "broken": b["broken_text"],
        }
        for b in sorted(anchor_map.values(), key=lambda x: (-x["score"], -x["zt_cnt"]))[:10]
    ]
    return {
        "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "macro_indices": macro,
        "top_sectors": sectors[:5],
        "weak_sectors": sectors[-4:],
        "shortline_mood": {
            "zt_cnt": pools.get("zt_cnt", 0),
            "zb_cnt": pools.get("zb_cnt", 0),
            "dt_cnt": pools.get("dt_cnt", 0),
            "seal_rate": pools.get("seal_rate", 0.0),
            "max_streak": pools.get("max_streak", 0),
        } if pools.get("ok") else {},
        "sector_zt_anchors": top_zt_sectors,
        "_anchor_map": anchor_map,
    }


def list_watch_radar_live(
    desktop_notify: bool = False,
    quote_source: str = "tencent",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """快频实时刷新盯盘队列，按 AI 最新动态锚点即时触发买卖点提醒."""
    init_watch_bus_tables()
    with _conn() as con:
        rows = con.execute("SELECT * FROM live_watch_queue ORDER BY added_at DESC").fetchall()
    if not rows:
        return pd.DataFrame(), []

    base = pd.DataFrame([dict(r) for r in rows])
    syms = base["symbol"].tolist()
    if quote_source == "tdx":
        fetcher = TdxAiDataFetcher()
        snaps = fetcher.get_realtime_snapshots(syms) if syms else {}
    else:
        snaps = fetch_tencent_realtime_snapshots(syms) if syms else {}

    # 第 4 层：批量查所属行业 + 15 秒缓存的涨停/炸板池 + 本地湖均线/压力支撑 + 免费分时形态
    ind_map = load_stock_industries(syms)
    tech_map = load_local_tech_anchors(syms)
    intraday_map = fetch_tencent_intraday_profiles(syms)
    pools = fetch_shortline_pools()
    anchor_map = build_sector_zt_anchors(pools) if pools.get("ok") else {}

    live_cols = []
    alerts: list[dict[str, Any]] = []
    now_ts = time.time()

    for row in base.to_dict(orient="records"):
        sym = row["symbol"]
        name = row["name"]
        s = snaps.get(sym, {})
        now = float(s.get("Now", 0) or 0)
        pre = float(s.get("LastClose", 0) or 0)
        hi = float(s.get("Max", 0) or 0)
        lo = float(s.get("Min", 0) or 0)
        avg = float(s.get("Average", 0) or 0)
        amt_yi = float(s.get("Amount", 0) or 0) / 1e4
        out_v = float(s.get("Outside", 0) or 0)
        in_v = float(s.get("Inside", 0) or 0)
        pct = round((now / pre - 1) * 100, 2) if (now > 0 and pre > 0) else 0.0
        vs_avg = round((now / avg - 1) * 100, 2) if (now > 0 and avg > 0) else 0.0
        out_r = round(out_v / (out_v + in_v) * 100, 1) if (out_v + in_v) > 0 else 50.0

        ind_info = ind_map.get(sym, {})
        ind_label = ind_info.get("l2") or ind_info.get("l1") or "-"
        sec_anchor = _match_stock_sector_anchor(ind_info, anchor_map)
        if sec_anchor:
            anchor_summary = (
                f"{sec_anchor['sector']}: 涨停{sec_anchor['zt_cnt']}/炸{sec_anchor['zb_cnt']}"
                f"(炸{sec_anchor['zb_rate']}%) {sec_anchor['stage']}"
            )
            if sec_anchor["leaders"]:
                anchor_summary += f" | 龙头:{sec_anchor['leader_text']}"
        else:
            anchor_summary = f"{ind_label}: 无封板锚定"

        # 均线 & 短期压力/支撑位锚点（相对当前现价自动筛选最近压力与支撑）
        tech = tech_map.get(sym, {})
        if tech and tech.get("ma5", 0) > 0:
            cands = [
                ("MA5", tech["ma5"]), ("MA10", tech["ma10"]), ("MA20", tech["ma20"]), ("MA60", tech["ma60"]),
                ("昨高", tech["prev_high"]), ("昨低", tech["prev_low"]),
                ("5日高", tech["high_5d"]), ("5日低", tech["low_5d"]),
                ("20日高", tech["high_20d"]), ("20日低", tech["low_20d"]),
            ]
            ref_p = now if now > 0 else pre
            res_list = sorted([(p, lbl) for lbl, p in cands if p > ref_p * 1.002], key=lambda x: x[0])
            sup_list = sorted([(p, lbl) for lbl, p in cands if 0 < p < ref_p * 0.998], key=lambda x: -x[0])
            # 去重相近价位（<0.4% 合并显示）
            def _dedup_lvls(lvls: list[tuple[float, str]]) -> str:
                kept = []
                for p, lbl in lvls:
                    if not kept or abs(p - kept[-1][0]) / kept[-1][0] >= 0.004:
                        kept.append((p, lbl))
                    if len(kept) >= 2:
                        break
                return "/".join(f"{p:.2f}({lbl})" for p, lbl in kept) if kept else "-"

            vol_ratio_5d = round(amt_yi / tech["avg_amt_5d_yi"], 2) if tech.get("avg_amt_5d_yi", 0) > 0 else 0.0
            tech_summary = (
                f"{tech['ma_align']} | 压:{_dedup_lvls(res_list)} | 支:{_dedup_lvls(sup_list)} "
                f"| MA5={tech['ma5']}/MA10={tech['ma10']}/MA20={tech['ma20']} | 20日:{tech['ret_20d_pct']:+.1f}% | 额比5日:{vol_ratio_5d}x"
            )
        else:
            tech_summary = "暂无本地日线指标"

        intra = intraday_map.get(sym, {})
        intraday_summary = intra.get("summary") or "暂无分时形态"

        bp = float(row.get("buy_price") or 0)
        dp = float(row.get("defense_price") or 0)
        tp = float(row.get("target_price") or 0)
        pos_status = str(row.get("position_status") or "空仓观察")
        cost_p = float(row.get("cost_price") or 0)
        pnl_pct = round((now / cost_p - 1) * 100, 2) if (pos_status != "空仓观察" and cost_p > 0 and now > 0) else None
        ai_act = str(row.get("ai_action") or "WAIT").upper()

        # 结合持仓状态 + AI 风控态的快频触发逻辑（SELL_STOP/SELL_PROFIT 期间禁止误报买点）
        alert_type = ""
        alert_text = ""
        buy_allowed = ai_act not in ("SELL_STOP", "SELL_PROFIT")
        if pos_status == "已有老仓(可卖)":
            if now > 0 and dp > 0 and now <= dp:
                alert_type = "SELL_STOP"
                alert_text = f"🔴 老仓触及动态防守卖出：现价 {now:.2f} ≤ 防守位 {dp:.2f}"
                price_signal = "🔴 触发防守卖出"
            elif now > 0 and tp > 0 and now >= tp:
                alert_type = "SELL_PROFIT"
                alert_text = f"🎯 老仓触及动态止盈卖出：现价 {now:.2f} ≥ 止盈位 {tp:.2f}"
                price_signal = "🎯 触发止盈卖出"
            elif sec_anchor and sec_anchor["zb_cnt"] >= 2 and sec_anchor["zb_rate"] >= 45.0:
                alert_type = "SECTOR_MELTDOWN"
                alert_text = f"🔴 所属板块({sec_anchor['sector']})炸板熔断：炸板率 {sec_anchor['zb_rate']}%，老仓注意护利减仓"
                price_signal = "🔴 板块炸板熔断"
            elif ai_act == "DIP_BUY" and now > 0 and bp > 0 and (dp <= 0 or now > dp) and now <= bp * 1.005:
                alert_type = "DIP_BUY_T"
                alert_text = f"🟢 到达强支撑做T低吸位：现价 {now:.2f} 贴近低吸点 {bp:.2f}"
                price_signal = "🟢 到达做T低吸点"
            elif vs_avg >= 0.3 and out_r >= 55:
                price_signal = "📈 老仓站稳均价"
            elif vs_avg <= -0.8:
                price_signal = "🟡 老仓弱于均价"
            else:
                price_signal = "⚪ 老仓正常观察"
        elif pos_status == "今日新仓(T+1)":
            if now > 0 and dp > 0 and now <= dp:
                price_signal = "🟡 T+1破位(记次日纪律)"
            elif now > 0 and tp > 0 and now >= tp:
                price_signal = "📈 T+1浮盈达标"
            elif vs_avg >= 0.3 and out_r >= 55:
                price_signal = "📈 T+1站稳均价"
            else:
                price_signal = "⚪ T+1锁仓观察"
        else:  # 空仓观察
            if sec_anchor and sec_anchor["zb_cnt"] >= 2 and sec_anchor["zb_rate"] >= 45.0:
                price_signal = "🔴 板块炸板勿接飞刀"
            elif buy_allowed and now > 0 and bp > 0 and (dp <= 0 or now > dp) and now <= bp * 1.005:
                alert_type = "DIP_BUY_ZONE" if ai_act == "DIP_BUY" else "BUY_ZONE"
                boost = f"（板块{sec_anchor['zt_cnt']}涨停共振）" if (sec_anchor and sec_anchor["zt_cnt"] >= 1 and sec_anchor["zb_rate"] < 35) else ""
                tag = "强支撑低吸点" if ai_act == "DIP_BUY" else "动态推荐买点"
                alert_text = f"🟢 到达{tag}：现价 {now:.2f} 贴近买点 {bp:.2f}{boost}"
                price_signal = "🟢 到达低吸买点" if ai_act == "DIP_BUY" else "🟢 到达买入点"
            elif not buy_allowed:
                price_signal = "⛔ 风控退潮禁买"
            elif vs_avg >= 0.3 and out_r >= 55:
                price_signal = "📈 站稳均价偏强"
            elif vs_avg <= -0.8:
                price_signal = "🟡 弱于分时均价"
            else:
                price_signal = "⚪ 空仓正常观察"

        if alert_type:
            alerts.append({
                "symbol": sym, "name": name, "type": alert_type,
                "price": round(now, 2), "pct": pct, "message": f"{name}({sym}) {alert_text}",
            })
            if desktop_notify:
                ckey = (sym, alert_type)
                if now_ts - _ALERT_COOLDOWN.get(ckey, 0.0) >= _ALERT_COOLDOWN_SEC:
                    _ALERT_COOLDOWN[ckey] = now_ts
                    _send_macos_notification(f"my_quant 动态盯盘提醒 · {name}", alert_text)

        live_cols.append({
            "代码": sym,
            "名称": name,
            "持仓状态": pos_status,
            "参考成本": round(cost_p, 2) if cost_p > 0 else 0.0,
            "浮盈(%)": f"{pnl_pct:+.2f}%" if pnl_pct is not None else "-",
            "所属板块": ind_label,
            "板块涨停锚定": anchor_summary,
            "现价": round(now, 2),
            "涨跌(%)": pct,
            "分时均价": round(avg, 2),
            "相对均价(%)": vs_avg,
            "日内分时形态": intraday_summary,
            "均线与压力支撑": tech_summary,
            "日内高/低": f"{hi:.2f}/{lo:.2f}" if hi > 0 else "-",
            "外盘(%)": out_r,
            "成交额(亿)": round(amt_yi, 2),
            "AI动态买点": bp,
            "AI动态防守": dp,
            "AI动态止盈": tp,
            "AI最新判定": ACTION_BADGE.get(ai_act, ai_act),
            "盘口触发": price_signal,
            "AI研判理由": str(row.get("ai_reason") or "待AI分析"),
            "AI更新时间": str(row.get("ai_updated_at") or "-"),
        })
    return pd.DataFrame(live_cols), alerts


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """从 AI 回复中鲁棒提取 JSON 对象."""
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", s)
    if m:
        s = m.group(1)
    else:
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            s = s[start:end + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def run_ai_dynamic_watch_cycle(
    quote_source: str = "tencent",
    desktop_notify: bool = True,
    auto_apply_anchors: bool = True,
) -> dict[str, Any]:
    """核心 AI 动态决策引擎：
    1. 采集大盘指数 + 12大板块强弱 + 短线情绪 + 盯盘个股实时盘口；
    2. 交给 AI 输出结构化 JSON（每只标的 BUY/SELL_PROFIT/SELL_STOP/HOLD/WAIT + 动态调整后的买点/防守/止盈）；
    3. 自动把新锚点写回 SQLite，并对触发 BUY / SELL 的标的发出系统弹窗提醒！
    """
    live_df, _ = list_watch_radar_live(desktop_notify=False, quote_source=quote_source)
    if live_df.empty:
        return {"ok": False, "error": "盯盘队列为空，请先推送或添加标的"}

    mkt_ctx = fetch_market_and_sector_context()
    mkt_ctx_clean = {k: v for k, v in mkt_ctx.items() if not k.startswith("_")}
    stocks_packet = live_df[
        [
            "代码", "名称", "持仓状态", "参考成本", "浮盈(%)", "所属板块", "板块涨停锚定",
            "现价", "涨跌(%)", "分时均价", "相对均价(%)", "日内分时形态", "均线与压力支撑",
            "日内高/低", "外盘(%)", "成交额(亿)",
            "AI动态买点", "AI动态防守", "AI动态止盈",
        ]
    ].to_dict(orient="records")

    packet = {
        "captured_at": mkt_ctx_clean["captured_at"],
        "market_context": mkt_ctx_clean,
        "watch_stocks": stocks_packet,
    }

    sys_prompt = (
        "你是严格的 A 股短线量化动态风控与盯盘 AI。你会收到五维实时立体盘面 JSON：\n"
        "1) 大盘指数锚点；2) 12大板块ETF强弱；3) 短线情绪与【各板块实时涨停梯队/炸板率/龙头封板状态】(sector_zt_anchors)；"
        "4) 个股【日内分时形态】；5) 个股【均线(MA5/10/20/60)与短期压力位/支撑位】以及【持仓状态(空仓观察/已有老仓(可卖)/今日新仓(T+1))】。\n\n"
        "你必须严格按【持仓状态 + 强支撑低吸 vs 破位禁买】纪律输出决策：\n"
        "1. **分持仓状态判定**：\n"
        "   - 若为【空仓观察】：严禁输出 SELL_STOP/SELL_PROFIT，只输出 BUY（强势共振买点）/ DIP_BUY（强支撑低吸点）/ WAIT（观望不接飞刀）；\n"
        "   - 若为【已有老仓(可卖)】：冲高回落破均价或板块炸板熔断时及时上移 defense_price 护利或输出 SELL_PROFIT/SELL_STOP；若已经充分调整且环境良好、回踩强支撑缩量企稳，可输出 DIP_BUY（做T低吸接回点）；\n"
        "   - 若为【今日新仓(T+1)】：今日无法卖出，输出 HOLD 或 WAIT 并更新明日防守/止盈纪律。\n"
        "2. **区分【低吸机会 DIP_BUY】与【破位退潮不接飞刀】**：\n"
        "   - 只有当个股【经过充分调整(20日非高位暴涨) + 大盘/板块环境良好无崩盘 + 回踩关键支撑位(MA10/MA20/MA60/昨低/5日低)且分时非放量急跌】时，才在下跌过程给出 DIP_BUY 与贴近强支撑的 buy_price（及窄止损 defense_price）；\n"
        "   - 若大盘跌停潮冰点或板块炸板率≥45%或高位放量破位，严禁给低吸，老仓给 SELL_STOP/SELL_PROFIT，空仓给 WAIT。\n"
        "3. **止盈/防守锚定**：target_price 必须贴合真实压力位（MA/昨高/5日高/20日高），defense_price 必须贴合真实支撑位。\n\n"
        "你必须**只输出一个合法 JSON 对象**（不要输出多余解释），格式严格如下：\n"
        "{\n"
        '  "market_summary": "一句话概括当前大盘、主线涨停板块梯队与炸板格局（引用真实数据）",\n'
        '  "decisions": [\n'
        "    {\n"
        '      "symbol": "002222.SZ",\n'
        '      "action": "BUY | DIP_BUY | SELL_PROFIT | SELL_STOP | HOLD | WAIT",\n'
        '      "buy_price": 53.20,\n'
        '      "defense_price": 52.36,\n'
        '      "target_price": 55.80,\n'
        '      "reason": "结合持仓状态、大盘板块涨停/炸板、分时形态与均线支撑压力的简短客观理由（不超过55字）"\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    try:
        raw_reply = call_ai(
            system_prompt=sys_prompt,
            user_prompt=f"请分析以下实时立体盘面并输出 JSON 决策：\n{json.dumps(packet, ensure_ascii=False, indent=2)}",
            timeout_sec=80,
        )
    except Exception as exc:
        return {"ok": False, "error": f"AI 调用失败：{exc}"}

    parsed = _extract_json_block(raw_reply)
    if not parsed or not isinstance(parsed.get("decisions"), list):
        return {"ok": False, "error": f"AI 返回未按 JSON 格式输出，原文片段：{raw_reply[:240]}"}

    now_str = datetime.now().strftime("%H:%M:%S")
    now_ts = time.time()
    ai_alerts: list[dict[str, Any]] = []
    anchor_changes: list[str] = []

    old_map = {r["代码"]: r for r in stocks_packet}
    with _conn() as con:
        for dec in parsed["decisions"]:
            sym = str(dec.get("symbol") or "").strip().upper()
            if sym not in old_map:
                continue
            old = old_map[sym]
            act = str(dec.get("action") or "WAIT").strip().upper()
            if act not in ACTION_BADGE:
                act = "WAIT"
            reason = str(dec.get("reason") or "").strip()[:120]

            new_buy = round(float(dec.get("buy_price") or old["AI动态买点"] or 0), 2)
            new_def = round(float(dec.get("defense_price") or old["AI动态防守"] or 0), 2)
            new_tp = round(float(dec.get("target_price") or old["AI动态止盈"] or 0), 2)

            if auto_apply_anchors:
                con.execute(
                    """
                    UPDATE live_watch_queue
                    SET buy_price = ?, defense_price = ?, target_price = ?,
                        ai_action = ?, ai_reason = ?, ai_updated_at = ?
                    WHERE symbol = ?
                    """,
                    (new_buy, new_def, new_tp, act, reason, now_str, sym),
                )
            else:
                con.execute(
                    "UPDATE live_watch_queue SET ai_action = ?, ai_reason = ?, ai_updated_at = ? WHERE symbol = ?",
                    (act, reason, now_str, sym),
                )

            if new_def != old["AI动态防守"] or new_tp != old["AI动态止盈"] or new_buy != old["AI动态买点"]:
                anchor_changes.append(
                    f"{old['名称']}({sym}): 买点 {old['AI动态买点']}→{new_buy} | 防守 {old['AI动态防守']}→{new_def} | 止盈 {old['AI动态止盈']}→{new_tp}"
                )

            pos_st = str(old.get("持仓状态") or "空仓观察")
            should_alert = (
                act in ("BUY", "DIP_BUY")
                or (act in ("SELL_PROFIT", "SELL_STOP") and pos_st == "已有老仓(可卖)")
            )
            if should_alert:
                msg = f"{old['名称']}({sym}) [{pos_st}] {ACTION_BADGE[act]} — {reason}"
                ai_alerts.append({"symbol": sym, "name": old["名称"], "type": act, "message": msg})
                if desktop_notify:
                    ckey = (sym, f"AI_{act}")
                    if now_ts - _ALERT_COOLDOWN.get(ckey, 0.0) >= _ALERT_COOLDOWN_SEC:
                        _ALERT_COOLDOWN[ckey] = now_ts
                        _send_macos_notification(f"AI 动态盯盘信号 · {old['名称']}", f"{ACTION_BADGE[act]}：{reason}")

    audit = verify_numeric_fidelity(raw_reply, packet)
    return {
        "ok": True,
        "captured_at": packet["captured_at"],
        "market_summary": str(parsed.get("market_summary") or ""),
        "decisions": parsed["decisions"],
        "anchor_changes": anchor_changes,
        "ai_alerts": ai_alerts,
        "audit": audit,
        "market_context": mkt_ctx_clean,
    }

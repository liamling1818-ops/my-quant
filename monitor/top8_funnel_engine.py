"""双频两层漏斗 · 盘中异动捕捉与分时段优胜劣汰 Top 8 高频盯盘引擎 (monitor/top8_funnel_engine.py).

核心设计理念（严格对齐 my_quant 实证量化体系与短线操盘纪律）：
1. 实盘持仓单独置顶监控（不占用 8 个高频靶心名额）；Top 8 纯粹聚焦「今日可买高胜率新机会」。
2. 外圈广域巡检（每 60s 扫 60~90 只扩容母池） × 内圈高频靶心（每 10~20s 盯死持仓 + Top 8，耗时 <0.35s）。
3. 锚定起飞协同机制：已封板/涨超 +6.8% 的强势股自动归入「⚓起飞锚定栏」释放席位，不追高；
   并反向激活母池中「同板块 + 策略底分高 + 高辨识度(60日涨停/筹码轻) + 尚未起飞」的标的（+15分直推 Top 8）。
4. 放量异动等缩量回踩状态机：盘中放量急拉/异动但未涨上去时，绝不追尖峰，先记入 `pulse_watch` 标为
   「⏳放量异动·等缩量回踩」；当其缩量回踩贴近分时均价 VWAP 且 1m 止跌企稳时，自动触发「🟢异动缩量回踩买点」。
5. 五大盘中时间区间自动优胜劣汰 + 滞回防抖(+8分在位保护，防第8/9名反复横跳) + 同板块硬上限(<=2席)。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from config import BASE_DIR
from data_provider.supplement_fetcher import (
    fetch_tencent_intraday_profiles,
    fetch_tencent_realtime_snapshots,
)
from monitor.sector_clock import (
    build_standard_theme_map,
    run_unified_mode1_screener,
)

STATE_PATH = BASE_DIR / "state" / "top8_funnel_state.json"
WATCH_QUEUE_PATH = BASE_DIR / "state" / "watch_radar_queue.json"
QLIB_LATEST_PATH = BASE_DIR / "data" / "qlib_ai_latest.json"

MAX_TOP8 = 8
MAX_PER_THEME_TOP8 = 2
INCUMBENT_BONUS = 8.0  # 滞回防抖在位保护分，防止第8/9名来回横跳

# 内存级母池结构缓存（当日有效，避免每 60s 重复全湖 DuckDB 计算）
_MOTHER_CACHE: dict[str, Any] = {"date": "", "ts": 0.0, "pool": None, "holdings": None, "m1_meta": None}
_MOTHER_TTL_SEC = 1800.0  # 30 分钟内复用静态母池与 60 日筹码底座


def _norm_sym(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if "." in s and len(s) == 9:
        return s
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) == 6:
        return f"{digits}.SH" if digits.startswith(("6", "9")) else f"{digits}.SZ"
    return ""


def get_trading_phase(now_dt: datetime | None = None) -> tuple[str, str]:
    """判定当前所属的 5 大盘中作战区间（或休市盘前预演态）."""
    dt = now_dt or datetime.now()
    if dt.weekday() >= 5:
        return "PREMARKET", "📋 休市/盘前预演（按最新日K底座预排开盘 Top 8）"
    hhmm = dt.hour * 100 + dt.minute
    if 915 <= hhmm < 940:
        return "P1_AUCTION", "🌅 区间① 09:25~09:40 竞价与一买窗（妖股V2.8.9/假破位优先）"
    if 940 <= hhmm < 1030:
        return "P2_RESONANCE", "⚡ 区间② 09:40~10:30 主线确认 & 妖股洗盘二买窗"
    if 1030 <= hhmm <= 1135:
        return "P3_PRUNE", "🔍 区间③ 10:30~11:30 早盘缩容淘汰赛（10:30清退未启动妖股）"
    if 1300 <= hhmm < 1425:
        return "P4_AFTERNOON", "🛡️ 区间④ 13:00~14:25 午盘护仓 & 异动回踩补涨窗"
    if 1425 <= hhmm <= 1502:
        return "P5_TAIL", "🌇 区间⑤ 14:25~14:57 尾盘准日K博弈次日窗（严控薄获利盘）"
    return "PREMARKET", "📋 盘后/盘前静态预演（次日开盘自动切入实时优胜劣汰）"


def _estimate_day_frac(now_dt: datetime) -> float:
    hhmm = now_dt.hour * 100 + now_dt.minute
    if hhmm < 930:
        return 0.08
    if hhmm <= 1130:
        mins = max(5, (now_dt.hour - 9) * 60 + (now_dt.minute - 30))
        return min(0.5, mins / 240.0)
    if hhmm < 1300:
        return 0.5
    if hhmm <= 1500:
        mins = 120 + max(1, (now_dt.hour - 13) * 60 + now_dt.minute)
        return min(1.0, mins / 240.0)
    return 1.0


def _load_state(today_str: str) -> dict[str, Any]:
    """读取当日状态机；跨交易日自动归零，保留清爽当日记忆."""
    default_state: dict[str, Any] = {
        "trade_date": today_str,
        "updated_at": "",
        "phase": "PREMARKET",
        "top8_symbols": [],
        "top8_meta": {},          # sym -> 精简快照供内圈极速 tick 直接复用
        "holdings_meta": {},      # sym -> 持仓配置
        "anchor_flyers": {},      # sym -> {name, theme, pct, amt_yi, first_seen}
        "pulse_watch": {},        # sym -> {name, peak_pct, peak_price, vr5, first_ts, status}
        "eliminated": {},         # sym -> {name, reason, ts, phase}
        "snap_ring": {},          # sym -> list[[ts, price, pct, amt_yi]] (最近4分钟轨迹)
        "event_log": [],          # 最近 30 条晋级/淘汰/异动/锚定日志
    }
    if STATE_PATH.exists():
        try:
            with open(STATE_PATH, "r", encoding="utf-8") as f:
                st = json.load(f)
            if isinstance(st, dict) and st.get("trade_date") == today_str:
                for k, v in default_state.items():
                    st.setdefault(k, v)
                return st
        except Exception:
            pass
    return default_state


def _save_state(state: dict[str, Any]) -> None:
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        # 裁剪 event_log 最多留 40 条，防止文件膨胀
        if len(state.get("event_log", [])) > 40:
            state["event_log"] = state["event_log"][-40:]
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _load_hist_chip_and_gene(symbols: list[str]) -> dict[str, dict[str, float]]:
    """一次性从本地 CNEquity 算出母池标的的 60日辨识度(zt60)、5日获利盘、60日筹码阻力与均线锚点."""
    if not symbols:
        return {}
    syms_sql = ",".join(f"'{s}'" for s in sorted(set(symbols)))
    bars_glob = (BASE_DIR / "data" / "cnequity-all" / "staging" / "daily_bars" / "**/*.parquet").as_posix()
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            WITH raw AS (
                SELECT symbol, CAST(trade_date AS DATE) AS dt,
                       CAST(open AS DOUBLE) AS o, CAST(high AS DOUBLE) AS h,
                       CAST(low AS DOUBLE) AS l, CAST(close AS DOUBLE) AS c,
                       CAST(amount AS DOUBLE) / 1e8 AS amt_yi
                FROM read_parquet('{bars_glob}', hive_partitioning=true)
                WHERE symbol IN ({syms_sql})
                  AND trade_date >= CURRENT_DATE - INTERVAL 115 DAY
                  AND close > 0 AND amount > 0
                QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
            ),
            r AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY dt DESC) AS rn
                FROM raw
            )
            SELECT symbol, dt, o, h, l, c, amt_yi, rn
            FROM r WHERE rn <= 65
            ORDER BY symbol, dt
            """
        ).df()
    except Exception:
        return {}

    out: dict[str, dict[str, float]] = {}
    for sym, g in df.groupby("symbol", sort=False):
        if len(g) < 10:
            continue
        c_arr = g["c"].values
        l_arr = g["l"].values
        h_arr = g["h"].values
        a_arr = g["amt_yi"].values
        last_c = float(c_arr[-1])
        ma5 = float(np.mean(c_arr[-5:]))
        ma10 = float(np.mean(c_arr[-min(10, len(c_arr)):]))
        ma20 = float(np.mean(c_arr[-min(20, len(c_arr)):]))
        ma60 = float(np.mean(c_arr[-min(60, len(c_arr)):]))
        avg5_amt = float(np.mean(a_arr[-5:]))
        avg20_amt = float(np.mean(a_arr[-min(20, len(a_arr)):]))
        # 5日涨幅 & 距5日低点（用于防次日兑现考核）
        c_5ago = float(c_arr[-6]) if len(c_arr) >= 6 else float(c_arr[0])
        ret5_hist = (last_c / max(c_5ago, 1e-6) - 1.0) * 100.0
        low5_hist = float(np.min(l_arr[-5:]))
        h20 = float(np.max(h_arr[-min(20, len(h_arr)):]))
        # 60日涨停次数（辨识度基因）
        rets = c_arr[1:] / np.maximum(c_arr[:-1], 1e-6) - 1.0
        zt60 = int(np.sum(rets[-60:] >= 0.095)) if len(rets) else 0
        # 60日筹码获利比例 & 上方 0~12% 阻力天数
        c60 = c_arr[-min(60, len(c_arr)):]
        a60 = a_arr[-min(60, len(a_arr)):]
        tot_a = float(np.sum(a60))
        profit60 = float(np.sum(a60[c60 <= last_c]) / tot_a * 100.0) if tot_a > 0 else 50.0
        trap_a = float(np.sum(a60[(c60 > last_c) & (c60 <= last_c * 1.12)]))
        resist_days = trap_a / max(avg5_amt, 0.1)
        out[str(sym)] = {
            "last_c": round(last_c, 2),
            "ma5": round(ma5, 2),
            "ma10": round(ma10, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "avg5_amt": round(avg5_amt, 2),
            "avg20_amt": round(avg20_amt, 2),
            "ret5_hist": round(ret5_hist, 2),
            "low5_hist": round(low5_hist, 2),
            "h20": round(h20, 2),
            "zt60": float(zt60),
            "profit60": round(profit60, 1),
            "resist_days": round(resist_days, 2),
        }
    return out


def build_mother_pool(
    quote_source: str = "tencent",
    exclude_large: bool = False,
    force_refresh: bool = False,
    m1_res_override: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """组装「实盘持仓(单独置顶)」与「全策略扩容母池(60~90只纯候选)」，带 30 分钟本地缓存."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    now_ts = time.time()
    if (
        (not force_refresh)
        and (m1_res_override is None)
        and _MOTHER_CACHE["date"] == today_str
        and _MOTHER_CACHE["pool"] is not None
        and (now_ts - _MOTHER_CACHE["ts"]) < _MOTHER_TTL_SEC
    ):
        return _MOTHER_CACHE["holdings"], _MOTHER_CACHE["pool"], _MOTHER_CACHE["m1_meta"]

    # 1. 拉取扩容后的全套模式一 + 大N + 大中军 + 妖股 V2.8.9
    m1 = m1_res_override or run_unified_mode1_screener(
        quote_source=quote_source,
        top_n=20,
        max_dragon=25,
        max_bign_radar=20,
        max_large_cap=10,
        exclude_large_from_main=exclude_large,
    )
    theme_df = build_standard_theme_map()
    theme_lookup = (
        dict(zip(theme_df["symbol"].astype(str), theme_df["theme"].astype(str)))
        if (isinstance(theme_df, pd.DataFrame) and not theme_df.empty and "symbol" in theme_df.columns)
        else {}
    )

    holdings: dict[str, dict[str, Any]] = {}
    pool: dict[str, dict[str, Any]] = {}

    def _upsert_cand(sym: str, name: str, theme: str, source_tag: str, base_score: float,
                     defense: float = 0.0, target: float = 0.0, extra: dict[str, Any] | None = None) -> None:
        sym = _norm_sym(sym)
        if not sym or sym in holdings:
            return
        th = theme or theme_lookup.get(sym, "其他")
        if sym not in pool:
            pool[sym] = {
                "symbol": sym,
                "name": name or sym,
                "theme": th,
                "sources": [source_tag],
                "base_score": float(base_score),
                "defense": float(defense or 0.0),
                "target": float(target or 0.0),
                "is_dragon": False,
                "is_shrink_lock": False,
                "is_deep_neg": False,
                "is_conviction": False,
                "is_bign": False,
                "is_qlib": False,
                "qlib_rank": 999,
                "dragon_prev_ret1": 0.0,
                "dragon_vr5": 0.0,
            }
        else:
            if source_tag not in pool[sym]["sources"]:
                pool[sym]["sources"].append(source_tag)
            # 多策略共振额外奖励 +4 分（取最高底分 + 共振加分）
            pool[sym]["base_score"] = min(100.0, max(pool[sym]["base_score"], float(base_score)) + 4.0)
            if defense and (pool[sym]["defense"] <= 0 or defense > pool[sym]["defense"]):
                pool[sym]["defense"] = float(defense)
            if target and pool[sym]["target"] <= 0:
                pool[sym]["target"] = float(target)
        if extra:
            for k, v in extra.items():
                if isinstance(v, bool):
                    pool[sym][k] = bool(pool[sym].get(k, False) or v)
                else:
                    pool[sym][k] = v

    # 2. 先读取个人盯盘与实盘持仓（实盘持仓独立隔离，绝不占 Top 8 名额！）
    if WATCH_QUEUE_PATH.exists():
        try:
            with open(WATCH_QUEUE_PATH, "r", encoding="utf-8") as f:
                qd = json.load(f)
            for it in qd.get("items", []):
                sym = _norm_sym(it.get("symbol") or "")
                if not sym:
                    continue
                pos_st = str(it.get("position_status") or "")
                nm = str(it.get("name") or sym)
                th = theme_lookup.get(sym, "其他")
                if "持仓" in pos_st:
                    holdings[sym] = {
                        "symbol": sym,
                        "name": nm,
                        "theme": th,
                        "cost": float(it.get("cost_price") or it.get("buy_price") or 0.0),
                        "defense": float(it.get("defense_price") or 0.0),
                        "target": float(it.get("target_price") or 0.0),
                        "note": str(it.get("risk_summary") or it.get("source_strategy") or ""),
                    }
                else:
                    src_txt = str(it.get("source_strategy") or "")
                    w_mode = str(it.get("watch_mode") or "")
                    is_conv = ("笃定" in src_txt) or ("笃定" in w_mode) or ("埋伏" in w_mode)
                    _upsert_cand(
                        sym, nm, th,
                        "⭐笃定埋伏" if is_conv else "👀个人盯盘",
                        80.0 if is_conv else 72.0,
                        defense=float(it.get("defense_price") or 0.0),
                        target=float(it.get("target_price") or 0.0),
                        extra={"is_conviction": is_conv},
                    )
        except Exception:
            pass

    # 3. 合并模式一主榜 Top 20
    df_m1 = m1.get("df")
    if isinstance(df_m1, pd.DataFrame) and not df_m1.empty:
        for r in df_m1.to_dict(orient="records"):
            _upsert_cand(
                r.get("symbol", ""), str(r.get("name", "")), str(r.get("主线板块", "")),
                f"模式一·{r.get('类型标签', '')}",
                float(r.get("综合分") or r.get("日K底分") or 70.0),
                defense=float(r.get("建议防守位") or 0.0),
                target=float(r.get("第一止盈位") or 0.0),
            )

    # 4. 合并自适应大N拐头雷达 Top 20
    df_bn = m1.get("bign_radar_df")
    if isinstance(df_bn, pd.DataFrame) and not df_bn.empty:
        for r in df_bn.to_dict(orient="records"):
            _upsert_cand(
                r.get("symbol", ""), str(r.get("name", "")), str(r.get("主线板块", "")),
                "📈大N雷达",
                float(r.get("大N评分") or r.get("日K大N分") or 72.0),
                defense=float(r.get("建议防守位") or 0.0),
                extra={"is_bign": True},
            )

    # 5. 合并大市值中军参考 Top 10
    df_lc = m1.get("large_cap_df")
    if isinstance(df_lc, pd.DataFrame) and not df_lc.empty:
        for r in df_lc.to_dict(orient="records"):
            _upsert_cand(
                r.get("symbol", ""), str(r.get("name", "")), str(r.get("主线板块", "")),
                "🏛️大中军",
                float(r.get("综合分") or r.get("日K底分") or 68.0),
                defense=float(r.get("建议防守位") or 0.0),
                target=float(r.get("第一止盈位") or 0.0),
            )

    # 6. 合并妖股弱转强 V2.8.9 观察池 (最多 25 只)
    df_dr = m1.get("dragon_df")
    if isinstance(df_dr, pd.DataFrame) and not df_dr.empty:
        for r in df_dr.to_dict(orient="records"):
            reason = str(r.get("选股理由") or "")
            state_txt = str(r.get("竞价核验状态") or "")
            is_sl = ("缩量锁仓" in reason) or ("缩量锁仓" in state_txt)
            is_dn = ("大阴守MA5" in reason) or ("大阴" in state_txt)
            tag = "🏆妖股缩量首阴" if is_sl else ("🔥妖股大阴反包" if is_dn else "🐉妖股弱转强")
            _upsert_cand(
                r.get("symbol", ""), str(r.get("name", "")), str(r.get("主线板块", "")),
                tag,
                84.0 if is_sl else 78.0,
                defense=float(r.get("建议防守位") or 0.0),
                target=float(r.get("第一止盈位") or 0.0),
                extra={"is_dragon": True, "is_shrink_lock": is_sl, "is_deep_neg": is_dn},
            )

    # 7. 合并 Qlib Golden26 AI Top 20
    if QLIB_LATEST_PATH.exists():
        try:
            with open(QLIB_LATEST_PATH, "r", encoding="utf-8") as f:
                ql = json.load(f)
            for item in (ql.get("top30") or [])[:20]:
                rk = int(item.get("rank") or 20)
                sym = _norm_sym(item.get("symbol") or "")
                if not sym:
                    continue
                sc = max(62.0, 82.0 - rk * 0.8)
                _upsert_cand(
                    sym, str(item.get("name") or sym), theme_lookup.get(sym, "其他"),
                    f"🤖Qlib#{rk}", sc,
                    extra={"is_qlib": True, "qlib_rank": rk},
                )
        except Exception:
            pass

    # 8. 批量补充 60 日筹码阻力 + 60 日辨识度基因 + 5 日获利盘厚度
    all_syms = list(holdings.keys()) + list(pool.keys())
    hist_map = _load_hist_chip_and_gene(all_syms)
    for sym, item in pool.items():
        hm = hist_map.get(sym, {})
        item.update(hm)
        if item["defense"] <= 0 and hm.get("ma20", 0) > 0:
            item["defense"] = round(max(hm["ma20"] * 0.985, hm["last_c"] * 0.95), 2)
        if item["target"] <= 0 and hm.get("last_c", 0) > 0:
            item["target"] = round(hm["last_c"] * 1.07, 2)
    for sym, h_item in holdings.items():
        hm = hist_map.get(sym, {})
        h_item.update(hm)

    m1_meta = {
        "as_of_date": m1.get("as_of_date", ""),
        "live_resonating_themes": list(m1.get("live_resonating_themes") or []),
        "live_weak_themes": list(m1.get("live_weak_themes") or []),
        "left_4d_themes": list(m1.get("left_4d_themes") or []),
    }
    _MOTHER_CACHE.update({"date": today_str, "ts": now_ts, "pool": pool, "holdings": holdings, "m1_meta": m1_meta})
    return holdings, pool, m1_meta


def _evaluate_holdings(
    holdings: dict[str, dict[str, Any]],
    snaps: dict[str, dict[str, Any]],
    profs: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, list[str]]:
    """单独置顶评估实盘持仓（不占 Top 8 名额），输出动作建议与预警."""
    rows: list[dict[str, Any]] = []
    alerts: list[str] = []
    for sym, h in holdings.items():
        sp = snaps.get(sym) or {}
        pr = profs.get(sym) or {}
        now_p = float(sp.get("Now") or h.get("last_c") or 0.0)
        pre_c = float(sp.get("LastClose") or h.get("last_c") or now_p)
        avg_p = float(sp.get("Average") or now_p)
        hi_p = float(sp.get("Max") or now_p)
        lo_p = float(sp.get("Min") or now_p)
        amt_y = float(sp.get("Amount") or 0.0) / 1e4
        pct = (now_p / pre_c - 1.0) * 100.0 if pre_c > 0 else 0.0
        vw = (now_p / avg_p - 1.0) * 100.0 if avg_p > 0 else 0.0
        cost = float(h.get("cost") or 0.0)
        pnl = (now_p / cost - 1.0) * 100.0 if cost > 0 else 0.0
        def_p = float(h.get("defense") or 0.0)
        tgt_p = float(h.get("target") or 0.0)
        is_knife = bool(pr.get("is_falling_knife", False))

        action = "🟢 稳健持有"
        if pct >= 9.6:
            action = "🔒 涨停格局"
        elif def_p > 0 and now_p < def_p:
            action = "🔴 触发破防止损"
            alerts.append(f"🔴 [持仓破防] {h['name']}({sym[:6]}) 现{now_p:.2f} < 防守{def_p:.2f}({pct:+.2f}%)")
        elif tgt_p > 0 and now_p >= tgt_p:
            action = "🎯 触及止盈区(减半)"
            alerts.append(f"🎯 [持仓止盈] {h['name']}({sym[:6]}) 现{now_p:.2f} >= 目标{tgt_p:.2f}(浮盈{pnl:+.1f}%)")
        elif vw >= 2.5 and pct < 9.5:
            action = "⚡ 反T高抛窗口(偏均≥2.5%)"
            alerts.append(f"⚡ [持仓反T] {h['name']}({sym[:6]}) 现{now_p:.2f} 偏离均线{vw:+.2f}% 可高抛30~50%")
        elif is_knife and vw < -1.0:
            action = "⚠️ 盘中急跌盯防"

        rows.append({
            "动作建议": action,
            "symbol": sym,
            "名称": h["name"],
            "主线板块": h.get("theme", "其他"),
            "现价": round(now_p, 2),
            "涨跌(%)": round(pct, 2),
            "分时均价": round(avg_p, 2),
            "偏均(%)": round(vw, 2),
            "成本价": round(cost, 2),
            "浮盈(%)": round(pnl, 2),
            "防守位": round(def_p, 2),
            "目标位": round(tgt_p, 2),
            "成交额(亿)": round(amt_y, 2),
            "日内高/低": f"{hi_p:.2f}/{lo_p:.2f}",
        })
    return pd.DataFrame(rows), alerts


def run_outer_funnel_step(
    quote_source: str = "tencent",
    exclude_large: bool = False,
    force_refresh_mother: bool = False,
    m1_res_override: dict[str, Any] | None = None,
    now_dt_override: datetime | None = None,
) -> dict[str, Any]:
    """外圈全母池巡检（每 60s 执行一次）：捕捉异动、识别起飞锚定、按当前时间区间优胜劣汰锁定恒定 Top 8."""
    t0 = time.time()
    now_dt = now_dt_override or datetime.now()
    today_str = now_dt.strftime("%Y-%m-%d")
    now_ts = now_dt.timestamp() if now_dt_override is not None else time.time()
    phase_code, phase_label = get_trading_phase(now_dt)
    is_live = phase_code != "PREMARKET"
    day_frac = _estimate_day_frac(now_dt) if is_live else 1.0

    holdings, pool, m1_meta = build_mother_pool(
        quote_source=quote_source,
        exclude_large=exclude_large,
        force_refresh=force_refresh_mother,
        m1_res_override=m1_res_override,
    )
    state = _load_state(today_str)
    prev_top8: list[str] = list(state.get("top8_symbols") or [])
    anchor_flyers: dict[str, dict[str, Any]] = dict(state.get("anchor_flyers") or {})
    pulse_watch: dict[str, dict[str, Any]] = dict(state.get("pulse_watch") or {})
    eliminated: dict[str, dict[str, Any]] = dict(state.get("eliminated") or {})
    snap_ring: dict[str, list[list[float]]] = dict(state.get("snap_ring") or {})
    event_log: list[str] = list(state.get("event_log") or [])
    new_events: list[str] = []

    def _log(msg: str) -> None:
        stamp = now_dt.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}"
        event_log.append(line)
        new_events.append(line)

    # 1. 一次 0 积分批量拉取「实盘持仓 + 全部扩容母池」实时快照
    all_syms = list(holdings.keys()) + list(pool.keys())
    snaps = fetch_tencent_realtime_snapshots(all_syms) if all_syms else {}

    # 2. 更新 3~4 分钟滚动快照环形缓冲 & 识别「⚓起飞锚定股」与「板块锚定热度」
    theme_anchor_cnt: dict[str, int] = {}
    theme_live_pcts: dict[str, list[float]] = {}
    live_res_themes = set(m1_meta.get("live_resonating_themes") or [])
    live_weak_themes = set(m1_meta.get("live_weak_themes") or [])

    for sym, item in pool.items():
        sp = snaps.get(sym) or {}
        now_p = float(sp.get("Now") or item.get("last_c") or 0.0)
        pre_c = float(sp.get("LastClose") or item.get("last_c") or now_p)
        amt_y = float(sp.get("Amount") or 0.0) / 1e4
        if now_p <= 0 or pre_c <= 0:
            continue
        pct = (now_p / pre_c - 1.0) * 100.0
        th = item["theme"]
        theme_live_pcts.setdefault(th, []).append(pct)

        # 维护最近 240 秒快照环
        ring = [x for x in snap_ring.get(sym, []) if (now_ts - float(x[0])) <= 240.0]
        ring.append([round(now_ts, 1), round(now_p, 3), round(pct, 2), round(amt_y, 3)])
        snap_ring[sym] = ring[-16:]

        # 起飞股自动转「⚓锚定信号灯」（封板或已涨 >= 6.8%），释放 Top 8 席位，绝不追飞！
        if is_live and pct >= 6.8:
            if sym not in anchor_flyers:
                _log(f"⚓ 起飞转锚定: {item['name']}({sym[:6]}) [{th}] {pct:+.2f}% → 激活同板块高分辨识度补涨")
            anchor_flyers[sym] = {
                "symbol": sym,
                "name": item["name"],
                "theme": th,
                "pct": round(pct, 2),
                "amt_yi": round(amt_y, 2),
                "is_zt": pct >= 9.6,
            }

    for af in anchor_flyers.values():
        t_af = str(af.get("theme") or "")
        if t_af:
            theme_anchor_cnt[t_af] = theme_anchor_cnt.get(t_af, 0) + 1
            live_res_themes.add(t_af)  # 有母池票真起飞的板块，实时晋升为强锚定主线！

    # 若同板块在母池里均值大涨 >= +2.0% 且有 >=2 只票，也自动补认强共振
    for th, plist in theme_live_pcts.items():
        if len(plist) >= 2 and float(np.median(plist)) >= 2.0:
            live_res_themes.add(th)

    # 3. 逐只计算：3分钟异动状态机 + 区间硬淘汰 + 4维战斗力评分
    scored_rows: list[dict[str, Any]] = []
    for sym, item in pool.items():
        sp = snaps.get(sym) or {}
        now_p = float(sp.get("Now") or item.get("last_c") or 0.0)
        pre_c = float(sp.get("LastClose") or item.get("last_c") or now_p)
        opn_p = float(sp.get("Open") or now_p)
        avg_p = float(sp.get("Average") or now_p)
        hi_p = float(sp.get("Max") or now_p)
        lo_p = float(sp.get("Min") or now_p)
        amt_y = float(sp.get("Amount") or 0.0) / 1e4
        if now_p <= 0 or pre_c <= 0:
            continue

        pct = (now_p / pre_c - 1.0) * 100.0
        open_pct = (opn_p / pre_c - 1.0) * 100.0 if (is_live and opn_p > 0) else 0.0
        vw = (now_p / avg_p - 1.0) * 100.0 if avg_p > 0 else 0.0
        dd_hi = (hi_p - now_p) / pre_c * 100.0 if hi_p > now_p else 0.0
        rebound_lo = (now_p - lo_p) / pre_c * 100.0 if now_p > lo_p else 0.0
        avg5_amt = max(float(item.get("avg5_amt") or 1.0), 0.2)
        est_vr5 = (amt_y / max(day_frac, 0.08)) / avg5_amt if amt_y > 0 else 1.0
        def_p = float(item.get("defense") or 0.0)
        th = item["theme"]
        is_conv = bool(item.get("is_conviction"))
        is_dragon = bool(item.get("is_dragon"))
        is_sl = bool(item.get("is_shrink_lock"))
        is_dn = bool(item.get("is_deep_neg"))
        zt60 = int(item.get("zt60") or 0)
        resist = float(item.get("resist_days") if item.get("resist_days") is not None else 1.5)
        profit60 = float(item.get("profit60") if item.get("profit60") is not None else 70.0)
        ret5_now = float(item.get("ret5_hist") or 0.0) + (pct if is_live else 0.0)

        # 计算 3 分钟脉冲斜率（来自 snap_ring）
        ring = snap_ring.get(sym, [])
        speed_3m = 0.0
        if len(ring) >= 2:
            # 找最早那帧(<=240s)对比当下
            speed_3m = pct - float(ring[0][2])

        # --- A. 判定是否已起飞转锚定（非持仓，绝不占用 Top 8 新买席位）---
        if is_live and sym in anchor_flyers:
            continue

        # --- B. 检查是否命中「红/黄两级淘汰」(HARD 黑名单 vs SOFT 冷静观察室) ---
        elim_reason = ""
        elim_level = ""
        if is_live and (not is_conv):
            if def_p > 0 and now_p < def_p * 0.992:
                elim_reason, elim_level = f"破防守位({now_p:.2f}<{def_p:.2f})", "HARD"
            elif pct <= -4.5:
                elim_reason, elim_level = f"深跌超限({pct:+.2f}%)", "HARD"
            elif phase_code == "P1_AUCTION":
                if is_sl and open_pct < 2.0:
                    elim_reason, elim_level = f"缩量首阴未强高开({open_pct:+.1f}%<+2%)", "HARD"
                elif is_dn and open_pct < 0.0:
                    elim_reason, elim_level = f"大阴守MA5低开防A杀({open_pct:+.1f}%)", "HARD"
                elif is_dragon and (open_pct < -3.5 or open_pct > 6.0):
                    elim_reason, elim_level = f"妖股开盘出界({open_pct:+.1f}%)", "HARD"
            elif phase_code == "P2_RESONANCE":
                if is_sl and open_pct < 2.0:
                    elim_reason, elim_level = f"缩量首阴未强高开({open_pct:+.1f}%)", "HARD"
                elif dd_hi > 2.2 and vw < -0.3:
                    elim_reason, elim_level = f"冲高回落破均(回撤{dd_hi:.1f}%)", "SOFT"
            elif phase_code == "P3_PRUNE":
                if is_dragon and pct < 2.5:
                    elim_reason, elim_level = "10:30已过妖股双买窗自动清退", "HARD"
                elif dd_hi > 2.2 and vw < -0.3:
                    elim_reason, elim_level = f"冲高回落破均(回撤{dd_hi:.1f}%)", "SOFT"
                elif est_vr5 < 0.65 and vw < -0.5:
                    elim_reason, elim_level = f"缩量阴跌均线下(量比{est_vr5:.2f}x)", "SOFT"
            elif phase_code == "P4_AFTERNOON":
                if is_dragon and pct < 3.0:
                    elim_reason, elim_level = "午后不追未转强妖股", "HARD"
                elif dd_hi > 2.4 and vw < -0.3:
                    elim_reason, elim_level = f"午后回落破均(回撤{dd_hi:.1f}%)", "SOFT"
            elif phase_code == "P5_TAIL":
                if is_dragon:
                    elim_reason, elim_level = "尾盘严禁追妖股", "HARD"
                elif ret5_now > 9.5:
                    elim_reason, elim_level = f"5日获利盘过厚({ret5_now:+.1f}%)防次日兑现", "HARD"
                elif dd_hi > 1.8:
                    elim_reason, elim_level = f"尾盘长上影({dd_hi:.1f}%)", "SOFT"

        # 3 通道条件复活：HARD 仅限深水V反；SOFT 满 5 分钟冷静期后支持「板块回流转强 / 放量反包新高 / 深水V反」
        if sym in eliminated and not elim_reason:
            e_info = eliminated[sym]
            e_lvl = str(e_info.get("level") or "HARD")
            cooled_ok = (now_ts - float(e_info.get("ts") or 0.0)) >= 300.0
            revive_msg = ""
            if is_live and rebound_lo >= 4.2 and pct > 0.3 and vw >= 0.1 and est_vr5 >= 1.2:
                revive_msg = f"🌊 深水V反复活: {item['name']}({sym[:6]}) 自低拉起+{rebound_lo:.1f}%站回均价"
            elif is_live and e_lvl == "SOFT" and cooled_ok:
                if (theme_anchor_cnt.get(th, 0) >= 1 or th in live_res_themes) and pct >= 0.5 and vw >= 0.2 and dd_hi <= 1.5:
                    revive_msg = f"🔥 板块回流复活: {item['name']}({sym[:6]}) [{th}] 翻红{pct:+.1f}%站稳均价"
                elif est_vr5 >= 1.3 and dd_hi <= 0.5 and pct >= 1.0 and vw >= 0.2:
                    revive_msg = f"⚡ 放量反包新高复活(等回踩): {item['name']}({sym[:6]}) 量比{est_vr5:.2f}x逼近日高"
                    pulse_watch[sym] = {
                        "name": item["name"],
                        "peak_pct": round(pct, 2),
                        "peak_price": round(hi_p, 2),
                        "vr5": round(est_vr5, 2),
                        "first_ts": now_ts,
                        "status": "WAIT_PULLBACK",
                    }
            if revive_msg:
                del eliminated[sym]
                _log(revive_msg)
            else:
                continue

        if elim_reason:
            prev_e = eliminated.get(sym)
            # 新淘汰 或 由 SOFT 恶化升级为 HARD 时记录/更新
            if (prev_e is None) or (prev_e.get("level") == "SOFT" and elim_level == "HARD"):
                eliminated[sym] = {
                    "name": item["name"],
                    "reason": elim_reason,
                    "level": elim_level or "HARD",
                    "ts": now_ts,
                    "phase": phase_code,
                }
                if sym in prev_top8 or elim_level == "HARD":
                    icon = "🔴" if elim_level == "HARD" else "🟡"
                    _log(f"{icon} {'硬淘汰' if elim_level == 'HARD' else '软淘汰(冷静5m)'}: {item['name']}({sym[:6]}) — {elim_reason}")
            continue

        # --- C. 放量异动 → 等缩量回踩两段式状态机（绝不追异动尖峰！）---
        # 判断当前是否出现「放量异动脉冲」（3分钟急拉 >=1.5% 或 日内冲高 >=3.5% 且放量 >=1.35x）
        is_pulsing_now = is_live and (
            (speed_3m >= 1.5 and est_vr5 >= 1.30)
            or (pct >= 3.5 and est_vr5 >= 1.45 and vw >= 1.4)
            or (rebound_lo >= 3.8 and est_vr5 >= 1.30 and pct < 6.5)
        )
        p_rec = pulse_watch.get(sym)
        if is_pulsing_now:
            if not p_rec:
                pulse_watch[sym] = {
                    "name": item["name"],
                    "peak_pct": round(max(pct, (hi_p / pre_c - 1.0) * 100.0), 2),
                    "peak_price": round(hi_p, 2),
                    "vr5": round(est_vr5, 2),
                    "first_ts": now_ts,
                    "status": "WAIT_PULLBACK",
                }
                _log(f"⚡ 放量异动入镜(不追高·等缩量回踩): {item['name']}({sym[:6]}) 3m{speed_3m:+.1f}%/量比{est_vr5:.2f}x")
            else:
                p_rec["peak_pct"] = round(max(float(p_rec["peak_pct"]), pct), 2)
                p_rec["peak_price"] = round(max(float(p_rec["peak_price"]), hi_p), 2)
                p_rec["vr5"] = round(max(float(p_rec["vr5"]), est_vr5), 2)
            p_rec = pulse_watch[sym]

        # 判定信号状态（精确区分「放量异动等回踩」 vs 「异动缩量回踩企稳买点」 vs 「锚定同板块未启动低吸」）
        signal_tag = "👀 候补跟踪"
        bonus_signal = 0.0
        has_anchor_boost = (theme_anchor_cnt.get(th, 0) >= 1) and (-1.5 <= pct <= 4.5) and (zt60 >= 1 or item["base_score"] >= 72.0)

        if not is_live:
            if is_sl:
                signal_tag = "🏆 缩量首阴预案(盯高开+2~6%)"
                bonus_signal = 12.0
            elif is_conv:
                signal_tag = "⭐ 笃定埋伏(免板块考)"
                bonus_signal = 10.0
            elif item.get("is_bign"):
                signal_tag = "📈 大N拐头(盯回踩均线)"
                bonus_signal = 8.0
            elif item.get("is_qlib"):
                signal_tag = f"🤖 双共振AI#{item.get('qlib_rank')}"
                bonus_signal = 7.0
            else:
                signal_tag = "📋 开盘观察"
        else:
            # 1) V2.8.9 缩量锁仓首阴强高开（区间1最高优先级）
            if phase_code == "P1_AUCTION" and is_sl and 2.0 <= open_pct <= 6.0 and vw >= -0.2:
                signal_tag = "🏆 V2.8.9缩量首阴强高开·一买"
                bonus_signal = 22.0
            # 2) 妖股洗盘二买（区间2）
            elif phase_code == "P2_RESONANCE" and is_dragon and (not is_sl or open_pct >= 2.0) and 0.5 <= pct <= 4.2 and 0.0 <= vw <= 1.2:
                signal_tag = "🚨 妖股洗盘翻上均价·二买"
                bonus_signal = 18.0
            # 3) 两段式放量异动状态机：曾放量异动 → 现在回踩贴近 VWAP (-0.2%~+0.9%) 且未破位 -> 触发缩量回踩低吸！
            elif p_rec and (-0.2 <= vw <= 0.95) and (pct <= 5.2) and (dd_hi <= 2.4):
                signal_tag = "🟢 异动缩量回踩企稳·低吸"
                bonus_signal = 16.0
                p_rec["status"] = "PULLBACK_READY"
            # 4) 正在放量脉冲且乖离偏高 -> 绝不追高，标「等缩量回踩」保留盯盘
            elif p_rec and vw > 1.2:
                signal_tag = f"⏳ 放量异动·等回踩均线({avg_p:.2f})"
                bonus_signal = 9.0
            # 5) 锚定起飞股激活的「同板块高分辨识度未启动标的」
            elif has_anchor_boost and (-0.2 <= vw <= 1.1) and pct <= 4.2:
                signal_tag = f"🔥 锚定同板块补涨·贴均低吸"
                bonus_signal = 15.0
            # 6) 尾盘薄获利右侧
            elif phase_code == "P5_TAIL" and (0.0 <= vw <= 1.3) and (1.2 <= pct <= 5.8) and ret5_now <= 7.5 and resist <= 1.2:
                signal_tag = "🌇 尾盘薄获利右侧·博弈次日"
                bonus_signal = 14.0
            elif -0.1 <= vw <= 0.8 and pct >= 0.0:
                signal_tag = "🟢 贴均承接观察"
                bonus_signal = 6.0
            elif vw > 1.8:
                signal_tag = "⏳ 乖离偏大·等回踩均线"
                bonus_signal = -4.0
            elif vw < -0.2:
                signal_tag = "⏸ 均线下待翻红"
                bonus_signal = -6.0

        # --- D. 4 维实时战斗力综合打分 (0~100+) ---
        # 1) 分时承接与量能 (35分): 贴均线 0~1.0% 最高，太高追高扣分
        if not is_live:
            s_intra = 22.0
        else:
            if -0.1 <= vw <= 0.9:
                s_intra = 26.0
            elif 0.9 < vw <= 1.6:
                s_intra = 18.0
            elif vw > 1.6:
                s_intra = max(4.0, 14.0 - (vw - 1.6) * 5.0)
            else:
                s_intra = max(2.0, 14.0 + vw * 6.0)
            # 温和放量 1.2~3.0x 加分
            if 1.15 <= est_vr5 <= 3.2:
                s_intra += 9.0
            elif est_vr5 > 3.2:
                s_intra += 5.0
            elif est_vr5 >= 0.8:
                s_intra += 4.0

        # 2) 板块实时共振 & 锚定起飞协同 (25分；⭐笃定埋伏免板块考)
        if is_conv:
            s_theme = 25.0
        elif theme_anchor_cnt.get(th, 0) >= 1:
            s_theme = 25.0  # 同板块已有锚定起飞票，最高协同分！
        elif th in live_res_themes:
            s_theme = 21.0
        elif th in live_weak_themes:
            s_theme = 5.0
        else:
            s_theme = 13.0

        # 3) 策略底牌 × 辨识度(zt60) × 筹码轻 × 薄获利盘 (25分)
        s_base = min(14.0, max(0.0, (float(item["base_score"]) - 55.0) * 0.45))
        s_gene = min(4.0, zt60 * 1.5)
        s_chip = 4.0 if resist <= 1.0 else (2.0 if resist <= 1.8 else 0.0)
        s_anti_dump = 3.0 if ret5_now <= 6.5 else (1.5 if ret5_now <= 9.0 else -3.0)
        s_strat = s_base + s_gene + s_chip + s_anti_dump

        # 4) 形态安全度 (15分)
        s_safe = max(0.0, 15.0 - dd_hi * 4.5)
        if phase_code == "P5_TAIL" and profit60 >= 85.0:
            s_safe += 3.0

        # 区间主角加权
        phase_w = 0.0
        if phase_code == "P1_AUCTION" and is_dragon:
            phase_w = 10.0
        elif phase_code == "P2_RESONANCE" and (is_dragon or has_anchor_boost):
            phase_w = 6.0
        elif phase_code == "P5_TAIL" and (resist <= 1.2 and ret5_now <= 7.5):
            phase_w = 8.0

        raw_score = round(s_intra + s_theme + s_strat + s_safe + bonus_signal + phase_w, 1)
        # 滞回防抖：在位 Top 8 加 +8 分保护分，避免第8/9名频繁互换
        eff_score = round(raw_score + (INCUMBENT_BONUS if sym in prev_top8 else 0.0), 1)

        # 锚定协同说明
        anchor_note = ""
        if theme_anchor_cnt.get(th, 0) >= 1:
            af_names = [v["name"] for v in anchor_flyers.values() if v.get("theme") == th][:2]
            anchor_note = f"⚓锚:{'/'.join(af_names)}"

        scored_rows.append({
            "_eff_score": eff_score,
            "战斗力分": raw_score,
            "在位保护": "🔒在位" if sym in prev_top8 else "🆕新晋",
            "信号状态": signal_tag,
            "symbol": sym,
            "名称": item["name"],
            "主线板块": th,
            "锚定协同": anchor_note or ("🔥强共振" if th in live_res_themes else ("❄️偏弱" if th in live_weak_themes else "⚪中性")),
            "策略来源": " + ".join(item["sources"][:2]),
            "现价": round(now_p, 2),
            "涨跌(%)": round(pct, 2),
            "分时均价": round(avg_p, 2),
            "偏均(%)": round(vw, 2),
            "实时量比": round(est_vr5, 2),
            "3m异动(%)": round(speed_3m, 2),
            "60日板/阻": f"{zt60}板/{resist:.1f}x",
            "5日累涨(%)": round(ret5_now, 1),
            "防守位": round(def_p, 2),
            "目标位": round(float(item.get("target") or now_p * 1.07), 2),
            "成交额(亿)": round(amt_y, 2),
        })

    # 4. 优胜劣汰精选 Top 8（单板块硬上限 <= 2 只，恒定 <= 8 只！）
    scored_rows.sort(key=lambda x: (x["_eff_score"], x["战斗力分"]), reverse=True)
    top8_rows: list[dict[str, Any]] = []
    backup_rows: list[dict[str, Any]] = []
    th_cnt: dict[str, int] = {}

    for r in scored_rows:
        th = r["主线板块"]
        if len(top8_rows) < MAX_TOP8 and th_cnt.get(th, 0) < MAX_PER_THEME_TOP8:
            top8_rows.append(r)
            th_cnt[th] = th_cnt.get(th, 0) + 1
        elif len(backup_rows) < 8:
            backup_rows.append(r)

    new_top8_syms = [r["symbol"] for r in top8_rows]
    # 记录 Top 8 换血日志
    if prev_top8:
        promoted = [r for r in top8_rows if r["symbol"] not in prev_top8]
        demoted = [s for s in prev_top8 if s not in new_top8_syms and s not in eliminated and s not in anchor_flyers]
        for r in promoted:
            _log(f"🟢 晋级Top8: {r['名称']}({r['symbol'][:6]}) [{r['主线板块']}] 分{r['战斗力分']} · {r['信号状态']}")
        for s in demoted:
            nm = pool.get(s, {}).get("name", s)
            _log(f"🔽 降级备选: {nm}({s[:6]}) 被更强标的顶出 Top 8")

    # 5. 对「实盘持仓 + Top 8」补采 1 分钟分时画像（仅 ~11 只，极快！）
    focus_syms = list(dict.fromkeys(list(holdings.keys()) + new_top8_syms))
    profs = fetch_tencent_intraday_profiles(focus_syms) if (is_live and focus_syms) else {}
    holdings_df, holding_alerts = _evaluate_holdings(holdings, snaps, profs)

    # 给 Top 8 叠加 1 分钟接飞刀硬保护（严禁接飞刀铁律！）
    top8_alerts: list[str] = []
    for r in top8_rows:
        pr = profs.get(r["symbol"]) or {}
        if pr.get("is_falling_knife"):
            if "低吸" in r["信号状态"] or "买" in r["信号状态"]:
                r["信号状态"] = "⛔ 接飞刀拦截·等走平"
        elif any(k in r["信号状态"] for k in ("一买", "二买", "低吸", "博弈次日")):
            top8_alerts.append(
                f"{r['信号状态']} | {r['名称']}({r['symbol'][:6]}) 现{r['现价']:.2f}({r['涨跌(%)']:+.2f}%/均{r['分时均价']:.2f}) 守{r['防守位']:.2f}"
            )

    top8_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in top8_rows])
    backup_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in backup_rows])
    anchor_df = pd.DataFrame(sorted(anchor_flyers.values(), key=lambda x: x.get("pct", 0), reverse=True))

    # 6. 持久化状态机（供内圈 10~20s 极速高频 tick 与跨刷新无缝复用）
    top8_meta = {
        r["symbol"]: {
            "symbol": r["symbol"],
            "name": r["名称"],
            "theme": r["主线板块"],
            "defense": r["防守位"],
            "target": r["目标位"],
            "signal_tag": r["信号状态"],
            "score": r["战斗力分"],
            "anchor_note": r["锚定协同"],
            "sources": r["策略来源"],
            "avg5_amt": pool.get(r["symbol"], {}).get("avg5_amt", 1.0),
        }
        for r in top8_rows
    }
    state.update({
        "trade_date": today_str,
        "updated_at": now_dt.strftime("%H:%M:%S"),
        "phase": phase_code,
        "top8_symbols": new_top8_syms,
        "top8_meta": top8_meta,
        "holdings_meta": holdings,
        "anchor_flyers": anchor_flyers,
        "pulse_watch": pulse_watch,
        "eliminated": eliminated,
        "snap_ring": snap_ring,
        "event_log": event_log,
    })
    _save_state(state)

    return {
        "ok": True,
        "mode": "outer_funnel",
        "elapsed_s": round(time.time() - t0, 2),
        "captured_at": now_dt.strftime("%H:%M:%S"),
        "as_of_date": m1_meta.get("as_of_date", ""),
        "phase_code": phase_code,
        "phase_label": phase_label,
        "is_live": is_live,
        "mother_count": len(pool),
        "eliminated_count": len(eliminated),
        "pulse_watch_count": len(pulse_watch),
        "anchor_count": len(anchor_flyers),
        "holdings_df": holdings_df,
        "top8_df": top8_df,
        "backup_df": backup_df,
        "anchor_df": anchor_df,
        "alerts": holding_alerts + top8_alerts,
        "new_events": new_events,
        "event_log": event_log[-15:],
        "resonating_themes": sorted(live_res_themes),
    }


def run_inner_top8_tick(now_dt_override: datetime | None = None) -> dict[str, Any]:
    """内圈极速高频哨兵（每 10~20s 执行一次，耗时 ~0.3s）：只盯「实盘持仓 + 当前 Top 8」触发即报警."""
    t0 = time.time()
    now_dt = now_dt_override or datetime.now()
    today_str = now_dt.strftime("%Y-%m-%d")
    phase_code, phase_label = get_trading_phase(now_dt)
    is_live = phase_code != "PREMARKET"
    state = _load_state(today_str)

    # 若今日还没跑过外圈，先自动跑一次外圈初始化 Top 8
    if not state.get("top8_symbols"):
        return run_outer_funnel_step(now_dt_override=now_dt)

    holdings = state.get("holdings_meta") or {}
    top8_meta = state.get("top8_meta") or {}
    pulse_watch = state.get("pulse_watch") or {}
    top8_syms = list(state.get("top8_symbols") or [])[:MAX_TOP8]
    focus_syms = list(dict.fromkeys(list(holdings.keys()) + top8_syms))

    snaps = fetch_tencent_realtime_snapshots(focus_syms) if focus_syms else {}
    profs = fetch_tencent_intraday_profiles(focus_syms) if (is_live and focus_syms) else {}
    holdings_df, holding_alerts = _evaluate_holdings(holdings, snaps, profs)

    day_frac = _estimate_day_frac(now_dt) if is_live else 1.0
    rows: list[dict[str, Any]] = []
    alerts: list[str] = list(holding_alerts)
    for sym in top8_syms:
        meta = top8_meta.get(sym) or {"symbol": sym, "name": sym, "theme": "其他", "defense": 0.0, "target": 0.0}
        sp = snaps.get(sym) or {}
        pr = profs.get(sym) or {}
        now_p = float(sp.get("Now") or 0.0)
        pre_c = float(sp.get("LastClose") or now_p)
        avg_p = float(sp.get("Average") or now_p)
        hi_p = float(sp.get("Max") or now_p)
        amt_y = float(sp.get("Amount") or 0.0) / 1e4
        pct = (now_p / pre_c - 1.0) * 100.0 if pre_c > 0 else 0.0
        vw = (now_p / avg_p - 1.0) * 100.0 if avg_p > 0 else 0.0
        dd_hi = (hi_p - now_p) / pre_c * 100.0 if hi_p > now_p else 0.0
        est_vr5 = (amt_y / max(day_frac, 0.08)) / max(float(meta.get("avg5_amt") or 1.0), 0.2)
        def_p = float(meta.get("defense") or 0.0)
        is_knife = bool(pr.get("is_falling_knife", False))

        st_label = meta.get("signal_tag", "👀 盯盘")
        if is_live:
            if pct >= 6.8:
                st_label = "⚓ 已起飞(下轮转锚定)"
            elif def_p > 0 and now_p < def_p:
                st_label = "🔴 破防(下轮淘汰)"
            elif is_knife:
                st_label = "⛔ 接飞刀拦截"
            elif (sym in pulse_watch) and (-0.2 <= vw <= 0.95) and (pct <= 5.2) and (dd_hi <= 2.4):
                st_label = "🟢 异动缩量回踩·低吸买点"
                alerts.append(f"🟢 [异动回踩买点] {meta['name']}({sym[:6]}) 现{now_p:.2f}({pct:+.2f}%/均{avg_p:.2f}) 守{def_p:.2f}")
            elif (-0.1 <= vw <= 0.8) and (0.3 <= pct <= 4.5) and ("锚:" in str(meta.get("anchor_note", ""))):
                st_label = "🔥 锚定同板块·贴均低吸"
                alerts.append(f"🔥 [锚定补涨买点] {meta['name']}({sym[:6]}) 现{now_p:.2f}({pct:+.2f}%/均{avg_p:.2f}) {meta.get('anchor_note')} 守{def_p:.2f}")

        rows.append({
            "信号状态": st_label,
            "symbol": sym,
            "名称": meta.get("name", sym),
            "主线板块": meta.get("theme", "其他"),
            "锚定协同": meta.get("anchor_note", ""),
            "现价": round(now_p, 2),
            "涨跌(%)": round(pct, 2),
            "分时均价": round(avg_p, 2),
            "偏均(%)": round(vw, 2),
            "量比": round(est_vr5, 2),
            "防守位": round(def_p, 2),
            "目标位": round(float(meta.get("target") or 0.0), 2),
            "成交额(亿)": round(amt_y, 2),
        })

    return {
        "ok": True,
        "mode": "inner_top8_tick",
        "elapsed_s": round(time.time() - t0, 2),
        "captured_at": now_dt.strftime("%H:%M:%S"),
        "phase_code": phase_code,
        "phase_label": phase_label,
        "is_live": is_live,
        "holdings_df": holdings_df,
        "top8_df": pd.DataFrame(rows),
        "alerts": alerts,
        "anchor_count": len(state.get("anchor_flyers") or {}),
        "eliminated_count": len(state.get("eliminated") or {}),
        "pulse_watch_count": len(pulse_watch),
    }

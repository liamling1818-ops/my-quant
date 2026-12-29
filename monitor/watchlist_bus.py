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

import base64
from datetime import datetime
import json
import os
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
# 盯盘队列跨设备 Git 同步镜像（纯文本 JSON，不含密钥/私有数据库，git pull 后自动恢复本机 SQLite）
WATCH_QUEUE_SYNC_FILE = BASE_DIR / "state" / "watch_radar_queue.json"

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
WATCH_MODE_OPTIONS: list[str] = ["盘中实时盯盘", "尾盘确认模式(14:45)"]

ACTION_BADGE: dict[str, str] = {
    "BUY": "🟢 AI判定：到达买点",
    "DIP_BUY": "🟢 AI判定：强支撑低吸",
    "REVERSE_T_SELL": "⚡ AI判定：高偏离反T高抛50%",
    "REVERSE_T_BUYBACK": "🟢 AI判定：反T回落接回",
    "SELL_PARTIAL": "🎯 AI判定：分批止盈50%(余仓跟踪)",
    "SELL_PROFIT": "🎯 AI判定：建议清仓止盈",
    "SELL_STOP": "🔴 AI判定：建议止损卖出",
    "HOLD_STRONG": "🔥 AI判定：该弱不弱·逆势观察",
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
            ("watch_mode", "TEXT NOT NULL DEFAULT '盘中实时盯盘'"),
            ("reverse_t_sell_price", "REAL NOT NULL DEFAULT 0.0"),
            ("reverse_t_date", "TEXT NOT NULL DEFAULT ''"),
            ("ai_action", "TEXT NOT NULL DEFAULT 'WAIT'"),
            ("ai_reason", "TEXT NOT NULL DEFAULT ''"),
            ("ai_updated_at", "TEXT NOT NULL DEFAULT ''"),
        ]
        for col, ddl in migrations:
            if col not in cols:
                con.execute(f"ALTER TABLE live_watch_queue ADD COLUMN {col} {ddl}")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS watch_sync_meta (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL DEFAULT ''
            );
            """
        )
        _maybe_import_watch_queue_snapshot(con)


def _export_watch_queue_snapshot(con: sqlite3.Connection) -> None:
    """将 SQLite live_watch_queue 镜像导出到 state/watch_radar_queue.json，支持跨设备 Git 同步."""
    try:
        rows = con.execute(
            """
            SELECT symbol, name, source_strategy, buy_price, defense_price, target_price,
                   risk_summary, position_status, cost_price, watch_mode,
                   reverse_t_sell_price, reverse_t_date, ai_action, ai_reason, ai_updated_at, added_at
            FROM live_watch_queue
            ORDER BY added_at DESC, symbol ASC
            """
        ).fetchall()
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        payload = {
            "updated_at": now_iso,
            "items": [dict(r) for r in rows],
        }
        WATCH_QUEUE_SYNC_FILE.parent.mkdir(parents=True, exist_ok=True)
        WATCH_QUEUE_SYNC_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        con.execute(
            "INSERT INTO watch_sync_meta(k, v) VALUES ('last_sync_updated_at', ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            (now_iso,),
        )
    except Exception:
        pass


def _maybe_import_watch_queue_snapshot(con: sqlite3.Connection) -> None:
    """换设备首次启动或 git pull 拉取到更新的 state/watch_radar_queue.json 时，自动同步恢复至本机 SQLite."""
    if not WATCH_QUEUE_SYNC_FILE.exists():
        return
    try:
        data = json.loads(WATCH_QUEUE_SYNC_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            return
        file_ts = str(data.get("updated_at") or "").strip()
        meta_row = con.execute("SELECT v FROM watch_sync_meta WHERE k = 'last_sync_updated_at'").fetchone()
        last_ts = str(meta_row["v"]) if meta_row else ""
        local_cnt = int(con.execute("SELECT COUNT(*) AS c FROM live_watch_queue").fetchone()["c"])
        should_sync = (local_cnt == 0 and len(data["items"]) > 0) or (bool(file_ts) and file_ts > last_ts)
        if not should_sync:
            return
        con.execute("DELETE FROM live_watch_queue")
        for it in data["items"]:
            sym = str(it.get("symbol") or "").strip().upper()
            if not sym:
                continue
            con.execute(
                """
                INSERT INTO live_watch_queue (
                    symbol, name, source_strategy, buy_price, defense_price, target_price,
                    risk_summary, position_status, cost_price, watch_mode,
                    reverse_t_sell_price, reverse_t_date, ai_action, ai_reason, ai_updated_at, added_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sym,
                    str(it.get("name") or sym),
                    str(it.get("source_strategy") or "策略选股"),
                    float(it.get("buy_price", 0) or 0),
                    float(it.get("defense_price", 0) or 0),
                    float(it.get("target_price", 0) or 0),
                    str(it.get("risk_summary") or ""),
                    str(it.get("position_status") or "空仓观察"),
                    float(it.get("cost_price", 0) or 0),
                    str(it.get("watch_mode") or "盘中实时盯盘"),
                    float(it.get("reverse_t_sell_price", 0) or 0),
                    str(it.get("reverse_t_date") or ""),
                    str(it.get("ai_action") or "WAIT"),
                    str(it.get("ai_reason") or ""),
                    str(it.get("ai_updated_at") or ""),
                    str(it.get("added_at") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                ),
            )
        con.execute(
            "INSERT INTO watch_sync_meta(k, v) VALUES ('last_sync_updated_at', ?) "
            "ON CONFLICT(k) DO UPDATE SET v=excluded.v",
            (file_ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f"),),
        )
    except Exception:
        pass


def _send_windows_notification(title: str, message: str) -> bool:
    """在 Windows 下通过内置 PowerShell System.Windows.Forms 发送系统托盘气泡通知（零第三方依赖、不闪黑框）."""
    try:
        t_b64 = base64.b64encode(title[:64].encode("utf-8")).decode("ascii")
        m_b64 = base64.b64encode(message[:240].encode("utf-8")).decode("ascii")
        ps_script = (
            "[System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms') | Out-Null;"
            "[System.Reflection.Assembly]::LoadWithPartialName('System.Drawing') | Out-Null;"
            f"$t = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{t_b64}'));"
            f"$m = [System.Text.Encoding]::UTF8.GetString([System.Convert]::FromBase64String('{m_b64}'));"
            "$n = New-Object System.Windows.Forms.NotifyIcon;"
            "$n.Icon = [System.Drawing.SystemIcons]::Information;"
            "$n.BalloonTipIcon = [System.Windows.Forms.ToolTipIcon]::Info;"
            "$n.BalloonTipTitle = $t;"
            "$n.BalloonTipText = $m;"
            "$n.Visible = $true;"
            "$n.ShowBalloonTip(6000);"
            "Start-Sleep -Milliseconds 6500;"
            "$n.Dispose();"
        )
        encoded_cmd = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", encoded_cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        return True
    except Exception:
        return False


def _send_desktop_notification(title: str, message: str) -> bool:
    """跨平台桌面弹窗通知（同时支持 Windows 托盘气泡通知与 macOS Notification Center）."""
    sys_name = platform.system()
    if sys_name == "Darwin":
        try:
            safe_t = title.replace('"', "'")
            safe_m = message.replace('"', "'")
            subprocess.Popen(
                ["osascript", "-e", f'display notification "{safe_m}" with title "{safe_t}" sound name "Glass"'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        except Exception:
            return False
    if sys_name == "Windows":
        return _send_windows_notification(title, message)
    return False


# 向后兼容别名
_send_macos_notification = _send_desktop_notification


def send_test_desktop_notification() -> bool:
    """发送一条测试桌面弹窗，便于确认 Windows / macOS 系统通知权限正常."""
    return _send_desktop_notification(
        "my_quant 实时盯盘测试提醒",
        "🔔 桌面弹窗通道正常！到达 AI 动态买点、低吸点或防守卖出点时将自动推送。",
    )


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
            watch_mode = str(it.get("watch_mode") or "盘中实时盯盘").strip()
            if watch_mode not in WATCH_MODE_OPTIONS:
                watch_mode = "盘中实时盯盘"
            con.execute(
                """
                INSERT INTO live_watch_queue
                    (symbol, name, source_strategy, buy_price, defense_price, target_price, risk_summary, position_status, cost_price, watch_mode, added_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    name=excluded.name, source_strategy=excluded.source_strategy,
                    buy_price=excluded.buy_price, defense_price=excluded.defense_price,
                    target_price=excluded.target_price, risk_summary=excluded.risk_summary,
                    position_status=excluded.position_status, cost_price=excluded.cost_price,
                    watch_mode=excluded.watch_mode, added_at=excluded.added_at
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
                    watch_mode,
                    now_str,
                ),
            )
            cnt += 1
        _export_watch_queue_snapshot(con)
    return cnt


def update_watch_prices(
    symbol: str,
    buy_price: float,
    defense_price: float,
    target_price: float,
    position_status: str | None = None,
    cost_price: float | None = None,
    watch_mode: str | None = None,
) -> None:
    init_watch_bus_tables()
    with _conn() as con:
        if position_status is not None and cost_price is not None:
            pos = position_status if position_status in POSITION_STATUS_OPTIONS else "空仓观察"
            wm = watch_mode if watch_mode in WATCH_MODE_OPTIONS else None
            if wm is not None:
                con.execute(
                    """
                    UPDATE live_watch_queue
                    SET buy_price = ?, defense_price = ?, target_price = ?, position_status = ?, cost_price = ?, watch_mode = ?
                    WHERE symbol = ?
                    """,
                    (float(buy_price), float(defense_price), float(target_price), pos, float(cost_price), wm, symbol.strip().upper()),
                )
            else:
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
        _export_watch_queue_snapshot(con)


def record_reverse_t_sell(symbol: str, sell_price: float) -> None:
    """记录老仓今日高偏离反T高抛价（传 0 表示清除），用于盘中自动追踪回落 ≥2.0% 接回提醒."""
    init_watch_bus_tables()
    today_str = datetime.now().strftime("%Y-%m-%d") if sell_price > 0 else ""
    with _conn() as con:
        con.execute(
            "UPDATE live_watch_queue SET reverse_t_sell_price = ?, reverse_t_date = ? WHERE symbol = ?",
            (round(float(sell_price), 2), today_str, symbol.strip().upper()),
        )
        _export_watch_queue_snapshot(con)


def remove_from_watch_radar(symbol: str) -> None:
    init_watch_bus_tables()
    with _conn() as con:
        con.execute("DELETE FROM live_watch_queue WHERE symbol = ?", (symbol.strip().upper(),))
        _export_watch_queue_snapshot(con)


def remove_many_from_watch_radar(symbols: list[str]) -> int:
    """批量或单个移出盯盘队列."""
    init_watch_bus_tables()
    norm = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    if not norm:
        return 0
    with _conn() as con:
        qmarks = ",".join("?" for _ in norm)
        cur = con.execute(f"DELETE FROM live_watch_queue WHERE symbol IN ({qmarks})", norm)
        _export_watch_queue_snapshot(con)
        return int(cur.rowcount or 0)


def toggle_watch_ambush_flag(symbols: list[str], enable: bool = True) -> int:
    """一键将盯盘队列中的指定标的设为/取消「⭐笃定埋伏(免板块考核)」."""
    init_watch_bus_tables()
    norm = [str(s).strip().upper() for s in (symbols or []) if str(s).strip()]
    if not norm:
        return 0
    cnt = 0
    with _conn() as con:
        for sym in norm:
            row = con.execute("SELECT source_strategy FROM live_watch_queue WHERE symbol = ?", (sym,)).fetchone()
            if not row:
                continue
            cur_s = str(row["source_strategy"] or "手工自选")
            clean_s = re.sub(r"⭐笃定埋伏\(免板块考核\)\s*\|\s*", "", cur_s).replace("⭐笃定埋伏(免板块考核)", "").strip() or "手工自选"
            new_s = f"⭐笃定埋伏(免板块考核) | {clean_s}" if enable else clean_s
            con.execute("UPDATE live_watch_queue SET source_strategy = ? WHERE symbol = ?", (new_s, sym))
            cnt += 1
        _export_watch_queue_snapshot(con)
    return cnt


_CATALOG_CACHE: list[dict[str, str]] | None = None


def load_a_share_search_catalog() -> list[dict[str, str]]:
    """从本地 CNEquity 数据湖一次性加载全 A 股代码/简称/行业目录（供搜索下拉框秒级检索）."""
    global _CATALOG_CACHE
    if _CATALOG_CACHE is not None:
        return _CATALOG_CACHE
    lake = BASE_DIR / "data" / "cnequity-all"
    if not lake.exists():
        return []
    inst_glob = (lake / "staging/instruments/**/*.parquet").as_posix()
    ind_glob = (lake / "staging/industry_members/**/*.parquet").as_posix()
    con = duckdb.connect()
    try:
        df = con.execute(
            f"""
            WITH inst AS (
                SELECT symbol, MAX(name) AS name
                FROM read_parquet('{inst_glob}', hive_partitioning=true)
                WHERE symbol IS NOT NULL AND name IS NOT NULL
                GROUP BY symbol
            ),
            ind AS (
                SELECT symbol,
                       arg_max(l1_name, as_of_date) AS l1,
                       arg_max(l2_name, as_of_date) AS l2
                FROM read_parquet('{ind_glob}', hive_partitioning=true)
                GROUP BY symbol
            )
            SELECT i.symbol, i.name,
                   COALESCE(NULLIF(d.l2, ''), COALESCE(d.l1, '未分类')) AS industry
            FROM inst i
            LEFT JOIN ind d ON i.symbol = d.symbol
            ORDER BY i.symbol
            """
        ).df()
        out = []
        for r in df.to_dict(orient="records"):
            sym = str(r["symbol"]).strip().upper()
            nm = str(r["name"]).strip()
            ind = str(r.get("industry") or "未分类").strip()
            if sym and nm:
                out.append({
                    "symbol": sym,
                    "name": nm,
                    "industry": ind,
                    "label": f"{sym} · {nm} ({ind})",
                })
        _CATALOG_CACHE = out
        return out
    except Exception:
        return []


def autofill_watch_stock_info(symbol: str, quote_source: str = "tencent") -> dict[str, Any]:
    """根据代码自动载入实时现价、均价、所属板块、均线技术锚点与智能预填买点/防守位/第一止盈位."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return {"ok": False, "error": "股票代码不能为空"}
    if "." not in sym and len(sym) == 6:
        sym = f"{sym}.SH" if sym.startswith(("6", "5")) else f"{sym}.SZ"

    # 1. 名称与行业
    cat_map = {x["symbol"]: x for x in load_a_share_search_catalog()}
    meta = cat_map.get(sym) or {}
    name = str(meta.get("name") or sym)
    ind_map = load_stock_industries([sym])
    ind_info = ind_map.get(sym) or {}
    industry = str(ind_info.get("l2") or ind_info.get("l1") or meta.get("industry") or "未分类")

    # 2. 本地技术锚点（MA5/MA10/MA20/MA60/最新日线收盘）
    tech_map = load_local_tech_anchors([sym])
    tech = tech_map.get(sym) or {}
    ma5 = float(tech.get("ma5") or 0.0)
    ma10 = float(tech.get("ma10") or 0.0)
    ma20 = float(tech.get("ma20") or 0.0)
    ma60 = float(tech.get("ma60") or 0.0)
    lake_close = float(tech.get("last_close") or 0.0)

    # 3. 实时盘口（0 积分腾讯优先，闭市回退本地最新日线）
    snaps: dict[str, Any] = {}
    try:
        if quote_source == "tdx":
            snaps = TdxAiDataFetcher().get_realtime_snapshots([sym])
        else:
            snaps = fetch_tencent_realtime_snapshots([sym])
    except Exception:
        snaps = {}
    sp = snaps.get(sym) or {}
    now_p = float(sp.get("Now") or 0.0) or lake_close
    pre_c = float(sp.get("LastClose") or 0.0) or lake_close
    avg_p = float(sp.get("Average") or 0.0) or now_p
    pct = round((now_p / pre_c - 1.0) * 100.0, 2) if (now_p > 0 and pre_c > 0) else 0.0
    cap_yi = round(float(sp.get("TotalCapYi") or 0.0), 1)

    # 4. 智能预填默认锚点（买点=分时均价/现价，防守=MA10或MA20或-4.8%护栏，第一止盈=+7%）
    buy_px = round(avg_p if avg_p > 0 else now_p, 2)
    ref_ma = ma10 if (ma10 > 0 and ma10 < now_p * 0.995) else (ma20 if (ma20 > 0 and ma20 < now_p * 0.995) else 0.0)
    def_px = round(max(now_p * 0.952, ref_ma * 0.985) if ref_ma > 0 else now_p * 0.952, 2) if now_p > 0 else 0.0
    tp_px = round(now_p * 1.07, 2) if now_p > 0 else 0.0

    return {
        "ok": True,
        "symbol": sym,
        "name": name,
        "industry": industry,
        "now_price": round(now_p, 2),
        "pre_close": round(pre_c, 2),
        "avg_price": round(avg_p, 2),
        "pct": pct,
        "total_cap_yi": cap_yi,
        "ma5": round(ma5, 2),
        "ma10": round(ma10, 2),
        "ma20": round(ma20, 2),
        "ma60": round(ma60, 2),
        "buy_price": buy_px,
        "defense_price": def_px,
        "target_price": tp_px,
    }


def clear_watch_radar() -> None:
    init_watch_bus_tables()
    with _conn() as con:
        con.execute("DELETE FROM live_watch_queue")
        _export_watch_queue_snapshot(con)


def load_stock_industries(symbols: list[str]) -> dict[str, dict[str, str]]:
    """从本地 CNEquity 数据湖批量查询个股的东财 L1/L2/L3 行业分类（带内存缓存）."""
    norm_syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    missing = [s for s in norm_syms if s not in _INDUSTRY_CACHE]
    lake = BASE_DIR / "data" / "cnequity-all"
    if missing and lake.exists():
        ind_glob = (lake / "staging/industry_members/**/*.parquet").as_posix()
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

    # 第 4 层：批量查所属行业 + 15 秒缓存的涨停/炸板池 + 本地湖均线/压力支撑 + 免费分时形态 + 大盘基准(中证1000/沪深300)
    ind_map = load_stock_industries(syms)
    tech_map = load_local_tech_anchors(syms)
    intraday_map = fetch_tencent_intraday_profiles(syms)
    pools = fetch_shortline_pools()
    anchor_map = build_sector_zt_anchors(pools) if pools.get("ok") else {}

    # 实时基准涨跌幅（用于计算个股「该弱不弱」相对大盘超额强度 RS%）
    bench_snaps = fetch_tencent_realtime_snapshots(["512100.SH", "510300.SH"])
    bench_pcts = []
    for bsym in ("512100.SH", "510300.SH"):
        bs = bench_snaps.get(bsym, {})
        b_now, b_pre = float(bs.get("Now", 0) or 0), float(bs.get("LastClose", 0) or 0)
        if b_now > 0 and b_pre > 0:
            bench_pcts.append((b_now / b_pre - 1) * 100.0)
    mkt_bench_pct = round(sum(bench_pcts) / len(bench_pcts), 2) if bench_pcts else 0.0
    now_hhmm = datetime.now().strftime("%H%M")
    is_eod_window = ("1440" <= now_hhmm <= "1505") or (now_hhmm >= "1505") or (now_hhmm < "0925")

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
        vol_ratio_5d = 0.0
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
        watch_mode = str(row.get("watch_mode") or "盘中实时盯盘")
        is_eod_mode = "尾盘" in watch_mode
        cost_p = float(row.get("cost_price") or 0)
        pnl_pct = round((now / cost_p - 1) * 100, 2) if (pos_status != "空仓观察" and cost_p > 0 and now > 0) else None
        ai_act = str(row.get("ai_action") or "WAIT").upper()

        # V2.2 核心：
        # 1) 「该弱不弱」相对大盘超额强度 RS% 与 缩量假破位宽容识别
        # 2) 第三部分：阶梯式移动防守线（主升前避免过早贴死MA5，防止海能达12-15式缩量洗盘误杀）
        # 3) V2.2 高偏离反T（仅反T、禁正T：偏离均价 >= +2.5% 提示高抛50%；回落 >= 2.0% 守防守提示接回）
        rs_vs_mkt = round(pct - mkt_bench_pct, 2)
        is_rel_strong = (mkt_bench_pct <= -0.8) and (pct >= 0.0 or rs_vs_mkt >= 1.5) and (vol_ratio_5d < 1.8)
        is_shrinking_dip = (0 < vol_ratio_5d < 0.80) and (dp > 0 and now >= dp * 0.985)
        hard_floor_hit = (cost_p > 0 and now > 0 and now <= cost_p * 0.935)

        ma5_val = float(tech.get("ma5") or 0.0) if tech else 0.0
        ma10_val = float(tech.get("ma10") or 0.0) if tech else 0.0
        suggested_defense = dp
        defense_tier_note = "-"
        if pos_status != "空仓观察" and cost_p > 0 and now > 0:
            cur_pnl = (now / cost_p - 1.0) * 100.0
            if cur_pnl >= 10.0:
                # 主升加速期：锁死绝不亏钱，紧跟 MA5 吃大肉
                tier_def = max(cost_p * 1.01, ma5_val) if ma5_val > 0 else cost_p * 1.01
                defense_tier_note = "主升加速(守MA5/保本+1%)"
            elif cur_pnl >= 5.0:
                # +5%~+10% 过渡期：允许成本附近缩量洗盘，不急于贴死 MA5
                tier_def = max(cost_p * 0.985, ma10_val * 0.995) if ma10_val > 0 else cost_p * 0.985
                defense_tier_note = "过渡防洗盘(守MA10/-1.5%)"
            else:
                # 初期持仓：守初始防守线（-4% / MA10）
                tier_def = max(cost_p * 0.96, ma10_val * 0.995) if ma10_val > 0 else cost_p * 0.96
                defense_tier_note = "初始防守(-4%/MA10)"
            # 单调不降（但不超过现价 99%）
            suggested_defense = round(min(max(dp, tier_def), now * 0.99), 2)

        today_str = datetime.now().strftime("%Y-%m-%d")
        rt_sell_px = float(row.get("reverse_t_sell_price") or 0.0) if str(row.get("reverse_t_date") or "") == today_str else 0.0
        is_20cm = sym.startswith(("300", "301", "688"))
        not_limit_up = pct < (19.0 if is_20cm else 9.5)
        # 第六层 V2.5：反T 高抛门槛按个股近期振幅自适应（稳健中军 ~2.3%，高弹性活跃股 ~3.2%），且板块🔥黄金发酵共振时暂缓高抛防卖飞涨停
        hi20_v = float(tech.get("high_20d") or 0.0) if tech else 0.0
        lo20_v = float(tech.get("low_20d") or 0.0) if tech else 0.0
        amp20_pct = ((hi20_v / lo20_v - 1.0) * 100.0) if (hi20_v > 0 and lo20_v > 0) else 15.0
        rt_vs_vwap_need = round(max(2.2, min(3.4, 2.0 + amp20_pct * 0.045)), 2)
        sector_booming = bool(sec_anchor and sec_anchor.get("zt_cnt", 0) >= 2 and sec_anchor.get("zb_rate", 100.0) < 30.0)
        rt_sell_trigger = (
            pos_status == "已有老仓(可卖)"
            and vs_avg >= rt_vs_vwap_need
            and not_limit_up
            and rt_sell_px <= 0
            and not sector_booming
        )
        rt_buyback_trigger = (
            pos_status == "已有老仓(可卖)"
            and rt_sell_px > 0
            and now > 0
            and now <= rt_sell_px * 0.980
            and (dp <= 0 or now > dp * 1.005)
        )

        # 结合持仓状态 + V2.2 分批止盈/高偏离反T/缩量假破位/该弱不弱/尾盘模式 的快频触发逻辑
        alert_type = ""
        alert_text = ""
        buy_allowed = ai_act not in ("SELL_STOP", "SELL_PROFIT")
        if pos_status == "已有老仓(可卖)":
            if hard_floor_hit:
                alert_type = "SELL_STOP"
                alert_text = f"🔴 触及极端硬止损底线(-6.5%)：现价 {now:.2f}，立即风控离场"
                price_signal = "🔴 触发极端硬止损"
            elif rt_buyback_trigger:
                drop_rt = (1.0 - now / rt_sell_px) * 100.0
                alert_type = "REVERSE_T_BUYBACK"
                alert_text = f"🟢 反T回落接回窗口：现价 {now:.2f} 较今日高抛价 {rt_sell_px:.2f} 已回落 {drop_rt:.2f}% 且守住防守位，可接回做T降本"
                price_signal = f"🟢 反T接回(-{drop_rt:.1f}%)"
            elif rt_sell_trigger:
                alert_type = "REVERSE_T_SELL"
                alert_text = f"⚡ 高偏离反T高抛(50%)：现价 {now:.2f} 偏离均价 {vs_avg:+.2f}%≥+2.5%，建议先卖 50%；若回落 ≥2.0% 守防守接回，不回落自动转第一批止盈"
                price_signal = f"⚡ 高偏离反T高抛({vs_avg:+.1f}%)"
            elif now > 0 and tp > 0 and now >= tp:
                alert_type = "SELL_PARTIAL"
                alert_text = f"🎯 触及第一止盈位：现价 {now:.2f} ≥ {tp:.2f}，建议先分批落袋 50%，余仓按阶梯防守({suggested_defense:.2f})跟踪主升浪"
                price_signal = "🎯 分批止盈50%(余仓跟踪)"
            elif now > 0 and dp > 0 and now <= dp:
                if is_eod_mode and not is_eod_window:
                    price_signal = "⏳ 破防守(待14:45尾盘确认)"
                elif is_shrinking_dip:
                    price_signal = f"🟡 缩量微破防守(量比{vol_ratio_5d}x·宽容观察1天)"
                else:
                    alert_type = "SELL_STOP"
                    alert_text = f"🔴 老仓确认破防守卖出：现价 {now:.2f} ≤ 防守位 {dp:.2f}（量比{vol_ratio_5d}x）"
                    price_signal = "🔴 触发防守卖出"
            elif sec_anchor and sec_anchor["zb_cnt"] >= 2 and sec_anchor["zb_rate"] >= 45.0:
                if is_rel_strong:
                    price_signal = f"🔥 该弱不弱·逆势抗跌(超额{rs_vs_mkt:+.1f}%)"
                else:
                    alert_type = "SECTOR_MELTDOWN"
                    alert_text = f"🔴 所属板块({sec_anchor['sector']})炸板熔断：炸板率 {sec_anchor['zb_rate']}%，老仓注意护利减仓"
                    price_signal = "🔴 板块炸板熔断"
            elif is_rel_strong:
                price_signal = f"🔥 该弱不弱·逆势强(超额{rs_vs_mkt:+.1f}%)"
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
            elif is_rel_strong:
                price_signal = f"🔥 T+1该弱不弱(超额{rs_vs_mkt:+.1f}%)"
            elif vs_avg >= 0.3 and out_r >= 55:
                price_signal = "📈 T+1站稳均价"
            else:
                price_signal = "⚪ T+1锁仓观察"
        else:  # 空仓观察
            # 计算 AI 研判是否处于 6 分钟新鲜窗口内（确保买点必须经过当前分时的 AI 二次确认）
            ai_updated_str = str(row.get("ai_updated_at") or "").strip()
            ai_is_fresh = False
            if len(ai_updated_str) == 8 and ":" in ai_updated_str:
                try:
                    t_ai = datetime.strptime(f"{today_str} {ai_updated_str}", "%Y-%m-%d %H:%M:%S")
                    ai_is_fresh = 0 <= (datetime.now() - t_ai).total_seconds() <= 360
                except Exception:
                    ai_is_fresh = False
            is_falling_knife = bool(intra.get("is_falling_knife", False))
            rebound_low = float(intra.get("rebound_from_low_pct", 0.0) or 0.0)
            recent_5m = float(intra.get("recent_5m_pct", 0.0) or 0.0)

            if sec_anchor and sec_anchor["zb_cnt"] >= 2 and sec_anchor["zb_rate"] >= 45.0 and not is_rel_strong:
                price_signal = "🔴 板块炸板勿接飞刀"
            elif is_eod_mode and not is_eod_window:
                price_signal = f"⏳ 尾盘决策标的(14:45前观察·超额{rs_vs_mkt:+.1f}%)"
            elif buy_allowed and now > 0 and bp > 0 and (dp <= 0 or now > dp) and now <= bp * 1.008:
                # 两阶段防接飞刀机制：价格进入买区后绝不直接报买入！必须排除单边下杀并经 AI 基于分时二次确认！
                if is_falling_knife:
                    price_signal = f"⚠️ 买区下杀中(近5m {recent_5m:+.2f}%)·勿接飞刀"
                elif ai_act in ("BUY", "DIP_BUY") and ai_is_fresh:
                    alert_type = "DIP_BUY_ZONE" if ai_act == "DIP_BUY" else "BUY_ZONE"
                    boost = f"（板块{sec_anchor['zt_cnt']}涨停共振）" if (sec_anchor and sec_anchor["zt_cnt"] >= 1 and sec_anchor["zb_rate"] < 35) else ""
                    tag = "尾盘确认买点" if is_eod_mode else ("强支撑低吸点" if ai_act == "DIP_BUY" else "动态推荐买点")
                    alert_text = f"🟢 [AI分时二次确认] {tag}：现价 {now:.2f}（距低点反弹+{rebound_low:.2f}% / 买点 {bp:.2f}）{boost}"
                    price_signal = f"🟢 AI二次确认·{tag}"
                else:
                    price_signal = "👀 进入买区·待AI分时二次确认"
                    alerts.append({
                        "symbol": sym, "name": name, "type": "BUY_ZONE_PENDING_AI",
                        "price": round(now, 2), "pct": pct,
                        "message": f"{name}({sym}) 现价 {now:.2f} 进入买区(≤{bp:.2f})，待 AI 基于分时二次确认防破位（不直接报买）",
                    })
            elif not buy_allowed:
                price_signal = "⛔ 风控退潮禁买"
            elif is_rel_strong:
                price_signal = f"🔥 该弱不弱·尾盘重点看(超额{rs_vs_mkt:+.1f}%)"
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
                    _send_desktop_notification(f"my_quant 动态盯盘提醒 · {name}", alert_text)

        src_strat = str(row.get("source_strategy") or "手工添加")
        is_ambush_lock = ("笃定埋伏" in src_strat) or ("免板块" in src_strat)
        live_cols.append({
            "代码": sym,
            "名称": name,
            "来源策略": src_strat,
            "埋伏特权": "⭐笃定埋伏·免板块考核" if is_ambush_lock else "📡常规(参考板块)",
            "持仓状态": pos_status,
            "决策模式": watch_mode,
            "参考成本": round(cost_p, 2) if cost_p > 0 else 0.0,
            "浮盈(%)": f"{pnl_pct:+.2f}%" if pnl_pct is not None else "-",
            "所属板块": ind_label,
            "板块涨停锚定": anchor_summary,
            "现价": round(now, 2),
            "涨跌(%)": pct,
            "相对大盘RS(%)": rs_vs_mkt,
            "分时均价": round(avg, 2),
            "相对均价(%)": vs_avg,
            "日内分时形态": intraday_summary,
            "近12分钟分时轨迹": str(intra.get("recent_bars_tail") or "-"),
            "均线与压力支撑": tech_summary,
            "日内高/低": f"{hi:.2f}/{lo:.2f}" if hi > 0 else "-",
            "外盘(%)": out_r,
            "成交额(亿)": round(amt_yi, 2),
            "AI动态买点": bp,
            "AI动态防守": dp,
            "建议阶梯防守": f"{suggested_defense:.2f} ({defense_tier_note})" if pos_status != "空仓观察" and suggested_defense > 0 else "-",
            "今日反T高抛价": round(rt_sell_px, 2) if rt_sell_px > 0 else 0.0,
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
    # 第七层 V2.5：同步注入第一层大盘四维基调、🟠冰点触底蓄势与双创风格风向标，保证盘中 AI 与第一层 100% 同频
    try:
        from monitor.sector_clock import compute_dynamic_sector_clock
        clk_v25 = compute_dynamic_sector_clock()
        if clk_v25.get("ok"):
            mkt_ctx["layer1_v25"] = {
                "mkt_score": clk_v25.get("mkt_score"),
                "gate_label": clk_v25.get("gate_label"),
                "bottom_ready": clk_v25.get("bottom_ready"),
                "bottom_reason": clk_v25.get("bottom_reason"),
                "style_compass": clk_v25.get("style_compass"),
                "allowed_slots": clk_v25.get("allowed_slots"),
            }
    except Exception:
        pass
    mkt_ctx_clean = {k: v for k, v in mkt_ctx.items() if not k.startswith("_")}
    stocks_packet = live_df[
        [
            "代码", "名称", "来源策略", "埋伏特权", "持仓状态", "决策模式", "参考成本", "浮盈(%)", "所属板块", "板块涨停锚定",
            "现价", "涨跌(%)", "相对大盘RS(%)", "分时均价", "相对均价(%)", "日内分时形态", "近12分钟分时轨迹", "均线与压力支撑",
            "日内高/低", "外盘(%)", "成交额(亿)",
            "AI动态买点", "AI动态防守", "AI动态止盈", "盘口触发",
        ]
    ].to_dict(orient="records")

    packet = {
        "captured_at": mkt_ctx_clean["captured_at"],
        "market_context": mkt_ctx_clean,
        "watch_stocks": stocks_packet,
    }

    sys_prompt = (
        "你是严格的 A 股短线量化动态风控与盯盘 AI（V2.2 完整版）。你会收到五维实时立体盘面 JSON：\n"
        "1) 大盘指数锚点；2) 12大板块ETF强弱；3) 短线情绪与【各板块实时涨停梯队/炸板率/龙头封板状态】(sector_zt_anchors)；"
        "4) 个股【日内分时形态】与【相对大盘RS(%)】；5) 个股【均线(MA5/10/20/60)与短期压力位/支撑位】以及【持仓状态 / 决策模式(盘中实时 vs 尾盘确认14:45)】。\n\n"
        "你必须严格按以下 V2.2 六条铁律输出决策：\n"
        "1. **阶梯式移动防守线（只升不降，但主升前别太早贴死 MA5）**：\n"
        "   - 浮盈 < +5%：守初始防守线（成本-4% / MA10）；\n"
        "   - 浮盈 +5% ~ +10%（未走主升加速）：余仓防守抬至微亏容忍线（成本-1.5% / MA10），避免缩量洗盘误杀；\n"
        "   - 浮盈 ≥ +10%（进入主升加速）：防守线立刻抬升至 max(成本+1%, MA5)，锁死不亏钱并沿 MA5 吃满主升；盘中浮亏击穿 -6.5% 无条件硬止损。\n"
        "2. **高偏离反T + 分批止盈（只做反T、严禁正T接飞刀）**：\n"
        "   - 老仓盘中急拉偏离分时均价 ≥ +2.5%（且未封死涨停）时，优先输出 `REVERSE_T_SELL`（先高抛 50% 锁利；若回落 ≥2.0% 且守住防守线再提示 `REVERSE_T_BUYBACK` 接回，不回落自动转第一批止盈）；\n"
        "   - 涨停封死绝不乱卖；高位爆天量炸板或破 MA5 才输出 `SELL_PROFIT` 清仓；严禁对老仓推荐盘中下跌抄底正T。\n"
        "3. **结合量能区分【缩量假破位洗盘】vs【放量真破位】**：\n"
        "   - 老仓轻微刺破防守位但量比偏缩（额比5日 < 0.8x）且未破硬止损底线(-6.5%)时，判定为疑似缩量洗盘，输出 `HOLD` 宽容观察 1 天并等 14:45 尾盘确认；\n"
        "   - 放量破位（额比5日 ≥ 1.1x）或次日仍收不回时，果断输出 `SELL_STOP`。\n"
        "4. **「该弱不弱视为强」相对强度豁免**：\n"
        "   - 大盘大跌或所属板块炸板分歧时，核对个股【相对大盘RS(%)】：逆势翻红或超额 ≥ +1.5% 且无放量出货，老仓输出 `HOLD_STRONG` 继续观察。\n"
        "5. **尊重【尾盘确认模式(14:45)】标的**：\n"
        "   - 标记为 `尾盘确认模式(14:45)` 的标的，盘中未触极端硬止损(-6.5%)或反T/止盈时，以 `HOLD / WAIT` 为主并提示留待 14:45 决定。\n"
        "6. **分持仓状态严格隔离**：\n"
        "   - 【空仓观察】严禁输出 SELL_*/REVERSE_T_*，只输出 BUY / DIP_BUY / WAIT；【今日新仓(T+1)】仅输出 HOLD / HOLD_STRONG / WAIT。\n"
        "7. **严禁接飞刀 · 买区必须基于分时二次确认（核心铁律）**：\n"
        "   - 当【空仓观察】标的跌入 `AI动态买点` 附近（如盘口触发显示 `进入买区·待AI分时二次确认` 或 `买区下杀中`）时，绝不能因为“价格到了”就给 BUY！\n"
        "   - 必须仔细审查其【近12分钟分时轨迹】、【日内分时形态(近5m/近15m涨跌与距低点反弹)】和【相对均价(%)】：\n"
        "     * 若分时仍在单边向下创新低、放量急跌、反弹无力或贴近防守位摇摇欲坠 → **必须输出 `WAIT`**，在 reason 中明确警示「分时下杀未止跌，谨防破位，暂不买入」，必要时下调 `buy_price`。\n"
        "     * **只有**分时轨迹出现明确【止跌走平 / 二次探底不破前低 / 缩量企稳拐头向上 / 站回均价】且距防守位有安全缓冲时，才允许输出 `BUY` 或 `DIP_BUY` 二次确认买点！\n"
        "8. **尊重【⭐笃定埋伏·免板块考核】特权标的**：\n"
        "   - 若某只标的 `埋伏特权` 为 `⭐笃定埋伏·免板块考核`（或 `来源策略` 含 `笃定埋伏`），代表用户高度笃定其自身独立逻辑，**禁止因所属板块当天偏弱或无涨停而否定其买点或劝退**！\n"
        "   - 只要个股自身价格落入买区且分时止跌承接（未单边急跌接飞刀），直接按个股自身买点触发 `BUY/DIP_BUY`，买进后严格按阶梯防守与止盈纪律持有！\n\n"
        "你必须**只输出一个合法 JSON 对象**（不要输出多余解释），格式严格如下：\n"
        "{\n"
        '  "market_summary": "一句话概括当前大盘、主线涨停板块梯队与炸板格局（引用真实数据）",\n'
        '  "decisions": [\n'
        "    {\n"
        '      "symbol": "002222.SZ",\n'
        '      "action": "BUY | DIP_BUY | REVERSE_T_SELL | REVERSE_T_BUYBACK | SELL_PARTIAL | SELL_PROFIT | SELL_STOP | HOLD_STRONG | HOLD | WAIT",\n'
        '      "buy_price": 53.20,\n'
        '      "defense_price": 52.36,\n'
        '      "target_price": 55.80,\n'
        '      "reason": "结合阶梯防守、反T偏离、量比真假破位与均线支撑压力的简短客观理由（不超过60字）"\n'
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
            # 代码级防接飞刀兜底：若分时明确处于「放量急跌破位 / 买区下杀中」，强制拦下 AI 误判的 BUY/DIP_BUY
            if act in ("BUY", "DIP_BUY") and (
                "放量急跌破位" in str(old.get("日内分时形态") or "")
                or "买区下杀中" in str(old.get("盘口触发") or "")
            ):
                act = "WAIT"
                reason = f"[系统防飞刀拦截] 分时仍在下杀未止跌，暂不买入（原判：{str(dec.get('reason') or '')[:60]}）"
            else:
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
                or (act in ("REVERSE_T_SELL", "REVERSE_T_BUYBACK", "SELL_PARTIAL", "SELL_PROFIT", "SELL_STOP") and pos_st == "已有老仓(可卖)")
            )
            if should_alert:
                msg = f"{old['名称']}({sym}) [{pos_st}] {ACTION_BADGE[act]} — {reason}"
                ai_alerts.append({"symbol": sym, "name": old["名称"], "type": act, "message": msg})
                if desktop_notify:
                    ckey = (sym, f"AI_{act}")
                    if now_ts - _ALERT_COOLDOWN.get(ckey, 0.0) >= _ALERT_COOLDOWN_SEC:
                        _ALERT_COOLDOWN[ckey] = now_ts
                        _send_desktop_notification(f"AI 动态盯盘信号 · {old['名称']}", f"{ACTION_BADGE[act]}：{reason}")
        _export_watch_queue_snapshot(con)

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

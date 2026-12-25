"""盘中 6 时点情绪路径快照 & 15:35 每日定稿归档模块（第 3 层 · monitor/emotion_archive.py）.

功能：
1. 盘中 6 个关键时点（09:25 / 09:35 / 10:00 / 11:30 / 14:00 / 15:00）自动或手动抓拍全市场情绪路径，
   区分“冲高回落”与“深水修复”；
2. 每日 15:35 自动定稿归档（含涨停/炸板/跌停、封板率、最高连板、1进2、昨涨停中位涨幅、0-100 情绪温度、热点行业），
   永久存入本地 SQLite `data/my_quant.db`，突破东财仅保留 1 个月历史池的限制；
3. 提供轻量后台定时线程（看板运行时自动按点抓拍，幂等防重）。
"""

from __future__ import annotations

from datetime import date, datetime
import json
import sqlite3
import threading
import time
from typing import Any

import pandas as pd

from config import settings
from data_provider.supplement_fetcher import fetch_shortline_pools

INTRADAY_SLOTS = ("09:25", "09:35", "10:00", "11:30", "14:00", "15:00")
_SCHEDULER_LOCK = threading.Lock()
_SCHEDULER_STARTED = False


def _conn() -> sqlite3.Connection:
    db_path = settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=15.0)
    con.row_factory = sqlite3.Row
    return con


def init_emotion_tables() -> None:
    with _conn() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS intraday_emotion_snapshots (
                trade_date TEXT NOT NULL,
                slot TEXT NOT NULL,
                zt_cnt INTEGER NOT NULL DEFAULT 0,
                zb_cnt INTEGER NOT NULL DEFAULT 0,
                dt_cnt INTEGER NOT NULL DEFAULT 0,
                seal_rate REAL NOT NULL DEFAULT 0.0,
                max_streak INTEGER NOT NULL DEFAULT 0,
                promo_1to2 REAL NOT NULL DEFAULT 0.0,
                yzt_median_pct REAL NOT NULL DEFAULT 0.0,
                mkt_temp REAL NOT NULL DEFAULT 50.0,
                captured_at TEXT NOT NULL,
                PRIMARY KEY (trade_date, slot)
            );

            CREATE TABLE IF NOT EXISTS daily_emotion_archive (
                trade_date TEXT PRIMARY KEY,
                zt_cnt INTEGER NOT NULL DEFAULT 0,
                zb_cnt INTEGER NOT NULL DEFAULT 0,
                dt_cnt INTEGER NOT NULL DEFAULT 0,
                seal_rate REAL NOT NULL DEFAULT 0.0,
                max_streak INTEGER NOT NULL DEFAULT 0,
                promo_1to2 REAL NOT NULL DEFAULT 0.0,
                yzt_cnt INTEGER NOT NULL DEFAULT 0,
                yzt_median_pct REAL NOT NULL DEFAULT 0.0,
                yzt_red_ratio REAL NOT NULL DEFAULT 0.0,
                mkt_temp REAL NOT NULL DEFAULT 50.0,
                emotion_regime TEXT NOT NULL DEFAULT '震荡',
                top_industries_json TEXT NOT NULL DEFAULT '[]',
                archived_at TEXT NOT NULL
            );
            """
        )


def compute_shortline_temp(zt_cnt: int, zb_cnt: int, dt_cnt: int, max_streak: int, seal_rate: float) -> tuple[float, str]:
    """根据当日涨停/炸板/跌停/连板高度计算 0~100 短线情绪温度与分档."""
    # 经验归一化（贴合 A 股常态：涨停 50 家≈55分，跌停 50 家大幅扣分，高封板与高连板加分）
    s_zt = min(100.0, zt_cnt / 80.0 * 100.0)
    s_dt = max(0.0, 100.0 - dt_cnt / 40.0 * 100.0)
    s_seal = min(100.0, max(0.0, seal_rate))
    s_streak = min(100.0, max_streak / 7.0 * 100.0)
    temp = round(s_zt * 0.35 + s_dt * 0.30 + s_seal * 0.20 + s_streak * 0.15, 1)
    if temp <= 30.0:
        regime = "冰点"
    elif temp >= 70.0:
        regime = "高潮"
    else:
        regime = "震荡"
    return temp, regime


def infer_current_slot(now: datetime | None = None) -> str:
    """根据当前北京时间返回最接近的盘中 6 时点标签."""
    dt = now or datetime.now()
    hhmm = dt.hour * 100 + dt.minute
    if hhmm < 930:
        return "09:25"
    if hhmm < 950:
        return "09:35"
    if hhmm < 1100:
        return "10:00"
    if hhmm < 1330:
        return "11:30"
    if hhmm < 1445:
        return "14:00"
    return "15:00"


def capture_intraday_slot(slot: str | None = None, trade_date: str | date | None = None) -> dict[str, Any]:
    """抓拍并落盘指定盘中时点的情绪快照."""
    init_emotion_tables()
    pools = fetch_shortline_pools(trade_date)
    if not pools.get("ok"):
        return {"ok": False, "error": "; ".join(pools.get("errors") or ["情绪池抓取失败"])}

    tdate = pools["trade_date"]
    use_slot = slot or infer_current_slot()
    temp, regime = compute_shortline_temp(
        pools["zt_cnt"], pools["zb_cnt"], pools["dt_cnt"], pools["max_streak"], pools["seal_rate"]
    )
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _conn() as con:
        con.execute(
            """
            INSERT INTO intraday_emotion_snapshots
                (trade_date, slot, zt_cnt, zb_cnt, dt_cnt, seal_rate, max_streak, promo_1to2, yzt_median_pct, mkt_temp, captured_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date, slot) DO UPDATE SET
                zt_cnt=excluded.zt_cnt, zb_cnt=excluded.zb_cnt, dt_cnt=excluded.dt_cnt,
                seal_rate=excluded.seal_rate, max_streak=excluded.max_streak,
                promo_1to2=excluded.promo_1to2, yzt_median_pct=excluded.yzt_median_pct,
                mkt_temp=excluded.mkt_temp, captured_at=excluded.captured_at
            """,
            (
                tdate, use_slot, pools["zt_cnt"], pools["zb_cnt"], pools["dt_cnt"],
                pools["seal_rate"], pools["max_streak"], pools["promo_1to2"],
                pools["yzt_median_pct"], temp, now_str,
            ),
        )
    return {
        "ok": True,
        "trade_date": tdate,
        "slot": use_slot,
        "mkt_temp": temp,
        "regime": regime,
        "zt_cnt": pools["zt_cnt"],
        "zb_cnt": pools["zb_cnt"],
        "dt_cnt": pools["dt_cnt"],
        "seal_rate": pools["seal_rate"],
        "max_streak": pools["max_streak"],
        "captured_at": now_str,
    }


def archive_daily_emotion(trade_date: str | date | None = None) -> dict[str, Any]:
    """每日收盘（15:35）定稿归档当日情绪读数与热点行业分布."""
    init_emotion_tables()
    pools = fetch_shortline_pools(trade_date)
    if not pools.get("ok"):
        return {"ok": False, "error": "; ".join(pools.get("errors") or ["收盘归档拉取失败"])}

    tdate = pools["trade_date"]
    temp, regime = compute_shortline_temp(
        pools["zt_cnt"], pools["zb_cnt"], pools["dt_cnt"], pools["max_streak"], pools["seal_rate"]
    )
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ind_json = json.dumps(pools["top_industries"], ensure_ascii=False)

    with _conn() as con:
        con.execute(
            """
            INSERT INTO daily_emotion_archive
                (trade_date, zt_cnt, zb_cnt, dt_cnt, seal_rate, max_streak, promo_1to2,
                 yzt_cnt, yzt_median_pct, yzt_red_ratio, mkt_temp, emotion_regime, top_industries_json, archived_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trade_date) DO UPDATE SET
                zt_cnt=excluded.zt_cnt, zb_cnt=excluded.zb_cnt, dt_cnt=excluded.dt_cnt,
                seal_rate=excluded.seal_rate, max_streak=excluded.max_streak,
                promo_1to2=excluded.promo_1to2, yzt_cnt=excluded.yzt_cnt,
                yzt_median_pct=excluded.yzt_median_pct, yzt_red_ratio=excluded.yzt_red_ratio,
                mkt_temp=excluded.mkt_temp, emotion_regime=excluded.emotion_regime,
                top_industries_json=excluded.top_industries_json, archived_at=excluded.archived_at
            """,
            (
                tdate, pools["zt_cnt"], pools["zb_cnt"], pools["dt_cnt"],
                pools["seal_rate"], pools["max_streak"], pools["promo_1to2"],
                pools["yzt_cnt"], pools["yzt_median_pct"], pools["yzt_red_ratio"],
                temp, regime, ind_json, now_str,
            ),
        )
    return {
        "ok": True,
        "trade_date": tdate,
        "mkt_temp": temp,
        "emotion_regime": regime,
        "zt_cnt": pools["zt_cnt"],
        "zb_cnt": pools["zb_cnt"],
        "dt_cnt": pools["dt_cnt"],
        "seal_rate": pools["seal_rate"],
        "max_streak": pools["max_streak"],
        "top_industries": pools["top_industries"],
        "archived_at": now_str,
    }


def get_intraday_path(trade_date: str | None = None) -> pd.DataFrame:
    """读取指定交易日的 6 时点情绪路径表（未存时点保留空行以便前端清晰展示）."""
    init_emotion_tables()
    tdate = trade_date or datetime.now().strftime("%Y-%m-%d")
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM intraday_emotion_snapshots WHERE trade_date = ? ORDER BY slot ASC",
            (tdate,),
        ).fetchall()
    by_slot = {r["slot"]: dict(r) for r in rows}
    ordered = []
    for sl in INTRADAY_SLOTS:
        if sl in by_slot:
            ordered.append(by_slot[sl])
        else:
            ordered.append(
                {
                    "trade_date": tdate, "slot": sl, "zt_cnt": None, "zb_cnt": None,
                    "dt_cnt": None, "seal_rate": None, "max_streak": None,
                    "promo_1to2": None, "yzt_median_pct": None, "mkt_temp": None,
                    "captured_at": "未存",
                }
            )
    return pd.DataFrame(ordered)


def get_emotion_history(limit: int = 60) -> pd.DataFrame:
    """读取近 N 个交易日的每日情绪归档历史."""
    init_emotion_tables()
    with _conn() as con:
        df = pd.read_sql_query(
            f"SELECT * FROM daily_emotion_archive ORDER BY trade_date DESC LIMIT {int(limit)}",
            con,
        )
    if not df.empty:
        df = df.sort_values("trade_date").reset_index(drop=True)
    return df


def get_emotion_on_date(trade_date: str) -> dict[str, Any] | None:
    """供交易日志与明日验证查询某一天的已归档情绪读数."""
    init_emotion_tables()
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM daily_emotion_archive WHERE trade_date = ?",
            (trade_date,),
        ).fetchone()
    return dict(row) if row else None


def start_background_emotion_scheduler() -> bool:
    """在看板进程内启动轻量守护线程：交易日 6 时点自动抓拍 + 15:35 自动定稿归档（幂等防重）."""
    global _SCHEDULER_STARTED
    with _SCHEDULER_LOCK:
        if _SCHEDULER_STARTED:
            return False
        _SCHEDULER_STARTED = True

    def _loop() -> None:
        captured_today: set[tuple[str, str]] = set()
        while True:
            try:
                now = datetime.now()
                # 仅工作日运行（周一=0 ~ 周五=4）
                if now.weekday() < 5:
                    tdate = now.strftime("%Y-%m-%d")
                    hhmm_str = now.strftime("%H:%M")
                    if hhmm_str in INTRADAY_SLOTS and (tdate, hhmm_str) not in captured_today:
                        res = capture_intraday_slot(slot=hhmm_str, trade_date=tdate)
                        if res.get("ok"):
                            captured_today.add((tdate, hhmm_str))
                    if hhmm_str == "15:35" and (tdate, "archive") not in captured_today:
                        res = archive_daily_emotion(trade_date=tdate)
                        if res.get("ok"):
                            captured_today.add((tdate, "archive"))
                    # 跨日清理内存集合
                    if len(captured_today) > 30:
                        captured_today = {k for k in captured_today if k[0] == tdate}
            except Exception:
                pass
            time.sleep(25)

    t = threading.Thread(target=_loop, name="my_quant_emotion_scheduler", daemon=True)
    t.start()
    return True

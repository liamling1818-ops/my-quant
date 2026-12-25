"""明日验证 + 次日 09:15 锁定自动对账模块（第 3 层 · monitor/verify_engine.py）.

核心纪律（借鉴 Vibe AStock 并结合 my_quant 本地情绪库）：
1. 盘后写下对下一个交易日的客观验证条件（如：涨停家数 >= 35、封板率上升、情绪温度 >= 35）；
2. 次日 09:15（集合竞价开始）起自动锁定：已有条件不可修改或删除；09:15 后新增的条件自动标为「事后」，不计入战绩；
3. 收盘后读取 `daily_emotion_archive` 自动结算对账，累计统计近 60 个交易日预判胜率。
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import sqlite3
from typing import Any

import pandas as pd

from config import settings
from monitor.emotion_archive import get_emotion_on_date, init_emotion_tables

METRIC_LABELS: dict[str, str] = {
    "zt_cnt": "涨停家数",
    "dt_cnt": "跌停家数",
    "seal_rate": "封板率(%)",
    "max_streak": "最高连板",
    "mkt_temp": "情绪温度(0-100)",
    "promo_1to2": "1进2晋级率(%)",
    "custom": "自定义主观观察",
}

OP_LABELS: dict[str, str] = {
    ">=": "大于等于",
    "<=": "小于等于",
    "up": "较前一日上升",
    "down": "较前一日下降",
    "note": "人工复核",
}


def _conn() -> sqlite3.Connection:
    db_path = settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=15.0)
    con.row_factory = sqlite3.Row
    return con


def init_verify_tables() -> None:
    init_emotion_tables()
    with _conn() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS tomorrow_verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_date TEXT NOT NULL,
                target_date TEXT NOT NULL,
                metric TEXT NOT NULL,
                op TEXT NOT NULL,
                target_value REAL,
                description TEXT NOT NULL,
                is_after_open INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending',
                actual_value REAL,
                prev_value REAL,
                settled_at TEXT,
                created_at TEXT NOT NULL
            );
            """
        )


def next_trading_day(ref: date | None = None) -> str:
    """粗略推算下一个工作日（周五 -> 下周一，周六/日 -> 周一）."""
    d = ref or date.today()
    step = 1
    while True:
        cand = d + timedelta(days=step)
        if cand.weekday() < 5:
            return cand.strftime("%Y-%m-%d")
        step += 1


def is_locked_for_target(target_date: str, now: datetime | None = None) -> bool:
    """检查目标交易日是否已过 09:15 锁定线."""
    dt = now or datetime.now()
    t_dt = datetime.strptime(target_date, "%Y-%m-%d")
    lock_time = t_dt.replace(hour=9, minute=15, second=0, microsecond=0)
    return dt >= lock_time


def add_verification(
    target_date: str,
    metric: str,
    op: str,
    description: str,
    target_value: float | None = None,
) -> dict[str, Any]:
    """新增一条明日验证条件；若已过目标日 09:15 自动标记为事后（不计入战绩）."""
    init_verify_tables()
    now = datetime.now()
    after_open = 1 if is_locked_for_target(target_date, now) else 0
    with _conn() as con:
        cur = con.execute(
            """
            INSERT INTO tomorrow_verifications
                (created_date, target_date, metric, op, target_value, description, is_after_open, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                now.strftime("%Y-%m-%d"),
                target_date,
                metric,
                op,
                target_value,
                description.strip(),
                after_open,
                now.strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        new_id = cur.lastrowid
    return {
        "ok": True,
        "id": new_id,
        "is_after_open": bool(after_open),
        "note": "已过 09:15 锁定线，已标记为「事后」不计入战绩" if after_open else "已锁定前登记，将计入正式验证战绩",
    }


def delete_verification(item_id: int) -> dict[str, Any]:
    """删除验证条件：09:15 锁定后不允许删除盘前登记的正式条件."""
    init_verify_tables()
    with _conn() as con:
        row = con.execute("SELECT target_date, is_after_open FROM tomorrow_verifications WHERE id = ?", (item_id,)).fetchone()
        if not row:
            return {"ok": False, "error": "记录不存在"}
        if row["is_after_open"] == 0 and is_locked_for_target(row["target_date"]):
            return {"ok": False, "error": f"{row['target_date']} 已过 09:15 锁定线，盘前正式条件不可删除！"}
        con.execute("DELETE FROM tomorrow_verifications WHERE id = ?", (item_id,))
    return {"ok": True}


def settle_verifications(target_date: str) -> dict[str, Any]:
    """收盘后读取 daily_emotion_archive 自动对账指定日期的所有验证条件."""
    init_verify_tables()
    actual_row = get_emotion_on_date(target_date)
    if not actual_row:
        return {"ok": False, "error": f"{target_date} 尚未归档收盘情绪数据，请先执行收盘归档"}

    # 查找前一个已归档交易日（用于 up / down 对比）
    with _conn() as con:
        prev_row = con.execute(
            "SELECT * FROM daily_emotion_archive WHERE trade_date < ? ORDER BY trade_date DESC LIMIT 1",
            (target_date,),
        ).fetchone()
        prev_dict = dict(prev_row) if prev_row else None

        items = con.execute(
            "SELECT * FROM tomorrow_verifications WHERE target_date = ?",
            (target_date,),
        ).fetchall()

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        settled_cnt = 0
        for it in items:
            metric = it["metric"]
            op = it["op"]
            if metric == "custom" or op == "note":
                continue
            val = actual_row.get(metric)
            if val is None:
                continue
            val = float(val)
            prev_val = float(prev_dict[metric]) if (prev_dict and prev_dict.get(metric) is not None) else None
            hit = False
            if op == ">=" and it["target_value"] is not None:
                hit = val >= float(it["target_value"])
            elif op == "<=" and it["target_value"] is not None:
                hit = val <= float(it["target_value"])
            elif op == "up" and prev_val is not None:
                hit = val > prev_val
            elif op == "down" and prev_val is not None:
                hit = val < prev_val
            else:
                continue

            status = "hit" if hit else "miss"
            con.execute(
                """
                UPDATE tomorrow_verifications
                SET status = ?, actual_value = ?, prev_value = ?, settled_at = ?
                WHERE id = ?
                """,
                (status, val, prev_val, now_str, it["id"]),
            )
            settled_cnt += 1

    return {"ok": True, "target_date": target_date, "settled_count": settled_cnt}


def list_verifications(target_date: str | None = None, limit: int = 80) -> pd.DataFrame:
    init_verify_tables()
    with _conn() as con:
        if target_date:
            df = pd.read_sql_query(
                "SELECT * FROM tomorrow_verifications WHERE target_date = ? ORDER BY id DESC",
                con,
                params=(target_date,),
            )
        else:
            df = pd.read_sql_query(
                f"SELECT * FROM tomorrow_verifications ORDER BY target_date DESC, id DESC LIMIT {int(limit)}",
                con,
            )
    return df


def get_verification_scorecard(days: int = 60) -> dict[str, Any]:
    """统计近 N 天正式（非事后）已结算验证条件的累计命中率."""
    init_verify_tables()
    cutoff = (date.today() - timedelta(days=days)).strftime("%Y-%m-%d")
    with _conn() as con:
        rows = con.execute(
            """
            SELECT status, metric FROM tomorrow_verifications
            WHERE target_date >= ? AND is_after_open = 0 AND status IN ('hit', 'miss')
            """,
            (cutoff,),
        ).fetchall()
    total = len(rows)
    hits = sum(1 for r in rows if r["status"] == "hit")
    rate = round(hits / total * 100.0, 1) if total > 0 else 0.0
    return {"days": days, "total": total, "hits": hits, "misses": total - hits, "hit_rate": rate}

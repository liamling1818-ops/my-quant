"""情绪关联交易日志 & 胜率纪律复盘引擎（第 3 层 · monitor/trade_journal_v2.py）.

设计铁律：
1. 严格本机存储（SQLite `data/my_quant.db`），**绝不发送给任何 AI 大脑**；
2. 每笔平仓交易自动扣减 A 股真实费率（万 2.5 佣金含最低 5 元、卖出千 0.5 印花税、十万分之 1 过户费）；
3. 自动关联 `daily_emotion_archive` 补齐「入场日情绪温度 & 情绪档位（冰点/震荡/高潮）」；
4. 按「情绪档位」「打法」「板位」「是否按计划」分组输出真实胜率与盈亏比，并检查纪律违规。
"""

from __future__ import annotations

from datetime import datetime
import sqlite3
from typing import Any

import pandas as pd

from config import settings
from monitor.emotion_archive import get_emotion_on_date, init_emotion_tables

PLAYBOOK_TAGS = ("绿盘低吸", "趋势回踩", "暗线吸筹", "半路进攻", "打板接力", "避险对冲", "其他")
BOARD_TAGS = ("未涨停", "首板", "连板", "炸板", "跌停反核")


def _conn() -> sqlite3.Connection:
    db_path = settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=15.0)
    con.row_factory = sqlite3.Row
    return con


def init_journal_tables() -> None:
    init_emotion_tables()
    with _conn() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS trade_journal_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                name TEXT NOT NULL,
                entry_date TEXT NOT NULL,
                exit_date TEXT NOT NULL,
                shares INTEGER NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                fee_total REAL NOT NULL DEFAULT 0.0,
                net_pnl REAL NOT NULL DEFAULT 0.0,
                net_pnl_pct REAL NOT NULL DEFAULT 0.0,
                playbook TEXT NOT NULL DEFAULT '绿盘低吸',
                board_pos TEXT NOT NULL DEFAULT '未涨停',
                followed_plan INTEGER NOT NULL DEFAULT 1,
                entry_temp REAL,
                entry_regime TEXT NOT NULL DEFAULT '未归档',
                note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )


def calc_ashare_fees(buy_amt: float, sell_amt: float, is_etf: bool = False) -> float:
    """按 A 股真实费率计算双边交易成本（万2.5佣金最低5元 + 卖出千0.5印花税 + 过户费）."""
    comm_buy = max(5.0, buy_amt * 0.00025)
    comm_sell = max(5.0, sell_amt * 0.00025)
    stamp = 0.0 if is_etf else sell_amt * 0.0005
    transfer = (buy_amt + sell_amt) * 0.00001
    return round(comm_buy + comm_sell + stamp + transfer, 2)


def record_closed_trade(
    symbol: str,
    name: str,
    entry_date: str,
    exit_date: str,
    shares: int,
    entry_price: float,
    exit_price: float,
    playbook: str = "绿盘低吸",
    board_pos: str = "未涨停",
    followed_plan: bool = True,
    note: str = "",
) -> dict[str, Any]:
    """录入一笔已平仓交易，自动算真实税费净盈亏 + 自动关联入场日情绪温度与档位."""
    init_journal_tables()
    sym = str(symbol).strip().upper()
    code6 = sym.split(".")[0]
    is_etf = code6.startswith(("51", "58", "15", "56"))

    buy_amt = shares * entry_price
    sell_amt = shares * exit_price
    fee_total = calc_ashare_fees(buy_amt, sell_amt, is_etf=is_etf)
    net_pnl = round(sell_amt - buy_amt - fee_total, 2)
    net_pnl_pct = round(net_pnl / buy_amt * 100.0, 2) if buy_amt > 0 else 0.0

    # 自动匹配入场日情绪档案
    emo = get_emotion_on_date(entry_date)
    entry_temp = float(emo["mkt_temp"]) if emo and emo.get("mkt_temp") is not None else None
    entry_regime = str(emo["emotion_regime"]) if emo and emo.get("emotion_regime") else "未归档"

    with _conn() as con:
        cur = con.execute(
            """
            INSERT INTO trade_journal_v2
                (symbol, name, entry_date, exit_date, shares, entry_price, exit_price,
                 fee_total, net_pnl, net_pnl_pct, playbook, board_pos, followed_plan,
                 entry_temp, entry_regime, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sym, name.strip(), entry_date, exit_date, int(shares),
                float(entry_price), float(exit_price), fee_total, net_pnl, net_pnl_pct,
                playbook, board_pos, 1 if followed_plan else 0,
                entry_temp, entry_regime, note.strip(),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        tid = cur.lastrowid

    return {
        "ok": True,
        "id": tid,
        "fee_total": fee_total,
        "net_pnl": net_pnl,
        "net_pnl_pct": net_pnl_pct,
        "entry_temp": entry_temp,
        "entry_regime": entry_regime,
    }


def delete_journal_trade(trade_id: int) -> None:
    init_journal_tables()
    with _conn() as con:
        con.execute("DELETE FROM trade_journal_v2 WHERE id = ?", (int(trade_id),))


def list_journal_trades(limit: int = 200) -> pd.DataFrame:
    init_journal_tables()
    with _conn() as con:
        return pd.read_sql_query(
            f"SELECT * FROM trade_journal_v2 ORDER BY exit_date DESC, id DESC LIMIT {int(limit)}",
            con,
        )


def _group_stats(df: pd.DataFrame, col: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[col, "笔数", "胜率(%)", "笔均净收益(%)", "累计净盈亏(元)"])
    rows = []
    for key, g in df.groupby(col, sort=False):
        n = len(g)
        wr = round((g["net_pnl"] > 0).mean() * 100.0, 1)
        avg_pct = round(g["net_pnl_pct"].mean(), 2)
        tot_pnl = round(g["net_pnl"].sum(), 2)
        rows.append({col: key, "笔数": n, "胜率(%)": wr, "笔均净收益(%)": avg_pct, "累计净盈亏(元)": tot_pnl})
    return pd.DataFrame(rows).sort_values("笔数", ascending=False).reset_index(drop=True)


def get_journal_analytics(max_single_loss_pct: float = -5.0) -> dict[str, Any]:
    """多维交易日志胜率拆解与纪律体检（纯本地统计，绝不外发 AI）."""
    df = list_journal_trades(limit=500)
    if df.empty:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "total_net_pnl": 0.0,
            "avg_pnl_pct": 0.0,
            "by_regime": pd.DataFrame(),
            "by_playbook": pd.DataFrame(),
            "by_board": pd.DataFrame(),
            "by_plan": pd.DataFrame(),
            "violations": [],
        }

    df["plan_label"] = df["followed_plan"].map({1: "按计划执行", 0: "计划外冲动"})
    violations = []
    for row in df.to_dict(orient="records"):
        if row["net_pnl_pct"] < max_single_loss_pct:
            violations.append(
                f"{row['exit_date']} {row['name']}({row['symbol']}) 单笔净亏 {row['net_pnl_pct']:+.2f}% 超过红线 {max_single_loss_pct}%"
            )
        if row["followed_plan"] == 0 and row["net_pnl"] < 0:
            violations.append(
                f"{row['exit_date']} {row['name']} 计划外冲动交易亏损 {row['net_pnl']:+.0f} 元"
            )

    return {
        "total_trades": len(df),
        "win_rate": round((df["net_pnl"] > 0).mean() * 100.0, 1),
        "total_net_pnl": round(float(df["net_pnl"].sum()), 2),
        "avg_pnl_pct": round(float(df["net_pnl_pct"].mean()), 2),
        "by_regime": _group_stats(df, "entry_regime"),
        "by_playbook": _group_stats(df, "playbook"),
        "by_board": _group_stats(df, "board_pos"),
        "by_plan": _group_stats(df, "plan_label"),
        "violations": violations[:20],
    }

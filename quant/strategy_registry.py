"""策略注册中心、10 年极速回测与实盘选股引擎（第 3 层 · quant/strategy_registry.py）.

打通「量化研究 → 策略发布 → 实盘选股 + 自动排雷」闭环：
1. `run_10yr_fast_backtest(params)`：基于本地 CNEquity 10 年前复权数据湖 + DuckDB，数秒跑完全 A 股零未来函数 T+1 回测；
2. `publish_strategy(...)`：把研究区验证通过的策略参数一键发布到 SQLite `published_strategies`；
3. `run_published_strategy_screener(strategy_id)`：选股页直接读取已发布策略 + tdxAIDATA 实时盘口 + 5 项排雷盾输出候选池。
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from config import BASE_DIR, settings
from data_provider.tdx_aidata_fetcher import TdxAiDataFetcher
from quant.risk_shield import attach_risk_shield

DEFAULT_STRATEGIES: list[dict[str, Any]] = [
    {
        "strategy_id": "icepoint_oversold_v2",
        "name": "冰点高胜率超跌低吸 v2",
        "family": "oversold",
        "description": "10年数据湖验证：大盘偏冷/冰点时，筛选 RSI6 超跌 + 贴近布林下轨 + 缩量企稳 + 中等波动(24%~55%) 非ST活跃股。",
        "params": {
            "min_amt_yi": 2.0,
            "vol_min": 24.0,
            "vol_max": 55.0,
            "rsi6_max": 20.0,
            "vs_boll_max": 2.0,
            "pct_min": -4.8,
            "pct_max": 1.5,
            "temp_max": 35.0,
        },
        "backtest_summary": "10年全A冰点验证：T+1日内收红54.1%，T+2冲高≥1.5%率53.5%，2025/2026年胜率58%~62%",
    },
    {
        "strategy_id": "trend_pullback_v1",
        "name": "多头趋势缩量回踩 v1",
        "family": "trend_pullback",
        "description": "中期多头排列(MA20>MA60)，回踩 MA20 附近缩量洗盘且盘中站稳分时均价的非ST标的。",
        "params": {
            "min_amt_yi": 2.0,
            "vol_min": 24.0,
            "vol_max": 62.0,
            "pct_min": -2.5,
            "pct_max": 4.2,
            "vs_vwap_min": 0.0,
            "pos60_max": 82.0,
        },
        "backtest_summary": "顺势低吸模型：适合大盘修复/震荡市，规避高位追涨",
    },
    {
        "strategy_id": "stealth_accum_v1",
        "name": "低位暗线温和吸筹 v1",
        "family": "stealth",
        "description": "60日区间中低位 + 涨幅克制(-0.5%~+3.2%) + 站稳分时均价 + 外盘占比≥53% 的暗中吸筹指纹。",
        "params": {
            "min_amt_yi": 2.0,
            "vol_min": 22.0,
            "vol_max": 58.0,
            "pct_min": -0.5,
            "pct_max": 3.2,
            "out_ratio_min": 53.0,
            "vs_vwap_min": 0.2,
            "pos60_max": 58.0,
        },
        "backtest_summary": "盘口吸筹指纹：识别主力压盘吃货方向，适合尾盘潜伏博弈次日轮动",
    },
    {
        "strategy_id": "monster_rebound_v1",
        "name": "轨道B·妖股断板首阴弱转强 v1",
        "family": "monster_rebound",
        "description": "双轨分流专项轨(年化波动>80%·主板10cm)：近5日≥2涨停 + T-2涨停 + T-1断板首阴洗盘(-8%~-0.5%非跌停)且守MA5 + 今日09:25竞价弱转强高开(+1%~+5%)；严格半仓、T+1超短兑现、不补仓。",
        "params": {
            "min_amt_yi": 3.0,
            "vol_min": 80.0,
            "vol_max": 300.0,
            "prev_ret_min": -8.0,
            "prev_ret_max": -0.5,
            "open_pct_min": 1.0,
            "open_pct_max": 5.0,
            "pct_min": 0.5,
            "pct_max": 7.5,
            "max_price": 80.0,
        },
        "backtest_summary": "2024-2026三年全A验证(177笔)：年年正收益(24年+1.60%/25年+0.61%/26年+1.23%)，T+1笔均+1.10%，近5月24笔胜率62.5%、最大回撤仅-¥865",
    },
    {
        "strategy_id": "wave3_pullback_v1",
        "name": "双放量·二次缩量回踩(三浪蓄势) v1",
        "family": "wave3_pullback",
        "description": "近22日经历两次放量进攻试盘(涨幅≥4.5%且量能≥20日均1.4x)且底部抬高，当前缩量回踩(量比≤0.80，原生支持当天缩量小绿盘 -3.5%~+2.5%)守住MA10与多头框架；适合尾盘/次日低吸博弈第三次主升浪，配合分批止盈与高偏离反T落袋。",
        "params": {
            "min_amt_yi": 2.0,
            "vol_min": 25.0,
            "vol_max": 75.0,
            "pct_min": -3.5,
            "pct_max": 2.5,
            "vol_ratio_max": 0.80,
            "vs_vwap_min": -1.5,
        },
        "backtest_summary": "2024-2026三年全A验证：全面优于二次放量当日追高，强趋势区5日平均最大冲高+6.32%、43.9%冲高≥5%，支持缩量绿盘低吸并配合分批止盈/反T锁利",
    },
]


def _conn() -> sqlite3.Connection:
    db_path = settings.db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=15.0)
    con.row_factory = sqlite3.Row
    return con


def init_strategy_tables() -> None:
    with _conn() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS published_strategies (
                strategy_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                family TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                params_json TEXT NOT NULL,
                backtest_summary TEXT NOT NULL DEFAULT '',
                enabled INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );
            """
        )
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for st in DEFAULT_STRATEGIES:
            con.execute(
                """
                INSERT OR IGNORE INTO published_strategies
                    (strategy_id, name, family, description, params_json, backtest_summary, enabled, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    st["strategy_id"], st["name"], st["family"], st["description"],
                    json.dumps(st["params"], ensure_ascii=False), st["backtest_summary"], now_str,
                ),
            )
        # 若 wave3_pullback_v1 仍为旧版默认参数(-3.2 / -0.5)，平滑升级为支持缩量绿盘的(-3.5 / -1.5)
        w3_row = con.execute(
            "SELECT params_json FROM published_strategies WHERE strategy_id = 'wave3_pullback_v1'"
        ).fetchone()
        if w3_row:
            try:
                old_p = json.loads(w3_row["params_json"])
                if old_p.get("pct_min") == -3.2 and old_p.get("vs_vwap_min") == -0.5:
                    old_p["pct_min"] = -3.5
                    old_p["vs_vwap_min"] = -1.5
                    con.execute(
                        "UPDATE published_strategies SET params_json = ?, updated_at = ? WHERE strategy_id = 'wave3_pullback_v1'",
                        (json.dumps(old_p, ensure_ascii=False), now_str),
                    )
            except Exception:
                pass


def list_published_strategies(only_enabled: bool = False) -> list[dict[str, Any]]:
    init_strategy_tables()
    with _conn() as con:
        sql = "SELECT * FROM published_strategies"
        if only_enabled:
            sql += " WHERE enabled = 1"
        sql += " ORDER BY updated_at DESC"
        rows = con.execute(sql).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["params"] = json.loads(d.pop("params_json"))
        out.append(d)
    return out


def publish_strategy(
    strategy_id: str,
    name: str,
    family: str,
    params: dict[str, Any],
    description: str = "",
    backtest_summary: str = "",
) -> dict[str, Any]:
    """将量化研究区验证通过的策略一键发布/更新到实盘选股中心."""
    init_strategy_tables()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with _conn() as con:
        con.execute(
            """
            INSERT INTO published_strategies
                (strategy_id, name, family, description, params_json, backtest_summary, enabled, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 1, ?)
            ON CONFLICT(strategy_id) DO UPDATE SET
                name=excluded.name, family=excluded.family, description=excluded.description,
                params_json=excluded.params_json, backtest_summary=excluded.backtest_summary,
                enabled=1, updated_at=excluded.updated_at
            """,
            (
                strategy_id.strip(), name.strip(), family.strip(), description.strip(),
                json.dumps(params, ensure_ascii=False), backtest_summary.strip(), now_str,
            ),
        )
    return {"ok": True, "strategy_id": strategy_id, "updated_at": now_str}


def run_10yr_fast_backtest(
    start_year: int = 2020,
    temp_max: float = 25.0,
    rsi6_max: float = 15.0,
    vol_min: float = 24.0,
    vol_max: float = 52.0,
    min_amt_yi: float = 2.0,
    top_k: int = 4,
    cost_pct: float = 0.25,
) -> dict[str, Any]:
    """基于本地 CNEquity 数据湖 + DuckDB 极速跑全 A 股零未来函数 T+1 回测."""
    lake = BASE_DIR / "data" / "cnequity-all"
    if not lake.exists():
        return {"ok": False, "error": f"本地数据湖不存在: {lake}"}

    con = duckdb.connect()
    con.execute("SET threads TO 8;")
    inst_glob = (lake / "staging/instruments/**/*.parquet").as_posix()
    bars_glob = (lake / "staging/daily_bars/**/*.parquet").as_posix()
    adj_glob = (lake / "meta/adj_factors_cache/*.parquet").as_posix()

    start_date = f"{int(start_year)}-01-01"
    sql = f"""
    WITH valid_inst AS (
        SELECT symbol, MAX(name) AS name
        FROM read_parquet('{inst_glob}', hive_partitioning=true)
        GROUP BY symbol
        HAVING NOT ends_with(symbol, '.BJ')
           AND NOT starts_with(symbol, '300')
           AND NOT starts_with(symbol, '301')
           AND NOT starts_with(symbol, '688')
           AND NOT regexp_matches(COALESCE(MAX(name), ''), '(?i)(ST|退)')
    ),
    adj AS (
        SELECT
            regexp_extract(filename, '([0-9]{{6}})_([A-Z]{{2}})_hfq\\.parquet$', 1) || '.' ||
            regexp_extract(filename, '([0-9]{{6}})_([A-Z]{{2}})_hfq\\.parquet$', 2) AS symbol,
            CAST(trade_date AS DATE) AS adj_date,
            CAST(factor AS DOUBLE) AS factor
        FROM read_parquet('{adj_glob}', filename=true)
        WHERE regexp_matches(filename, '[0-9]{{6}}_[A-Z]{{2}}_hfq\\.parquet$')
    ),
    raw AS (
        SELECT
            b.symbol, CAST(b.trade_date AS DATE) AS trade_date,
            CAST(b.open AS DOUBLE) AS raw_open, CAST(b.high AS DOUBLE) AS raw_high,
            CAST(b.low AS DOUBLE) AS raw_low, CAST(b.close AS DOUBLE) AS raw_close,
            CAST(b.amount AS DOUBLE) AS amount
        FROM read_parquet('{bars_glob}', hive_partitioning=true) b
        INNER JOIN valid_inst v ON b.symbol = v.symbol
        WHERE b.trade_date >= DATE '{start_date}' AND b.close > 0 AND b.open > 0 AND b.high >= b.low
    ),
    base AS (
        SELECT
            r.symbol, r.trade_date, r.raw_close, r.amount,
            r.raw_open * COALESCE(a.factor, 1.0) AS open,
            r.raw_high * COALESCE(a.factor, 1.0) AS high,
            r.raw_close * COALESCE(a.factor, 1.0) AS close
        FROM raw r
        ASOF LEFT JOIN adj a ON r.symbol = a.symbol AND r.trade_date >= a.adj_date
    ),
    lagged AS (
        SELECT
            symbol, trade_date, raw_close, close, amount,
            close - LAG(close, 1) OVER w AS diff1,
            (close / NULLIF(LAG(close, 1) OVER w, 0) - 1.0) AS ret1,
            AVG(close) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20,
            STDDEV_SAMP(close) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS std20_px,
            AVG(amount) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS avg_amt5,
            COUNT(*) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) AS cnt60,
            LEAD(open, 1) OVER w AS t1_open,
            LEAD(close, 1) OVER w AS t1_close,
            LEAD(high, 2) OVER w AS t2_high,
            LEAD(close, 2) OVER w AS t2_close,
            LEAD(close, 3) OVER w AS t3_close
        FROM base
        WINDOW w AS (PARTITION BY symbol ORDER BY trade_date)
    ),
    feat AS (
        SELECT
            symbol, trade_date, raw_close, avg_amt5, ret1, amount,
            STDDEV_SAMP(ret1) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) * SQRT(252.0) * 100.0 AS ann_vol20,
            CASE WHEN AVG(CASE WHEN diff1 < 0 THEN -diff1 ELSE 0.0 END) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) > 0
                 THEN 100.0 - 100.0 / (1.0 + AVG(CASE WHEN diff1 > 0 THEN diff1 ELSE 0.0 END) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 5 PRECEDING AND CURRENT ROW) /
                                             AVG(CASE WHEN diff1 < 0 THEN -diff1 ELSE 0.0 END) OVER (PARTITION BY symbol ORDER BY trade_date ROWS BETWEEN 5 PRECEDING AND CURRENT ROW))
                 ELSE 100.0 END AS rsi6,
            (close / NULLIF(ma20 - 2.0 * std20_px, 0) - 1.0) * 100.0 AS vs_boll_dn,
            (t1_open / NULLIF(close, 0) - 1.0) * 100.0 AS t1_open_pct,
            (t1_close / NULLIF(t1_open, 0) - 1.0) * 100.0 AS t1_intra_ret,
            (t2_high / NULLIF(t1_open, 0) - 1.0) * 100.0 AS t2_hi_ret,
            (t2_close / NULLIF(t1_open, 0) - 1.0) * 100.0 AS t2_ret,
            (t3_close / NULLIF(t1_open, 0) - 1.0) * 100.0 AS t3_ret
        FROM lagged
        WHERE cnt60 >= 60 AND t2_close IS NOT NULL
    )
    SELECT * FROM feat
    """
    con.execute(f"CREATE TEMP TABLE bt_feat AS {sql}")

    mkt = con.execute("""
        SELECT
            trade_date,
            AVG(CASE WHEN ret1 > 0 THEN 1.0 ELSE 0.0 END) AS up_ratio,
            SUM(CASE WHEN ret1 >= 0.095 THEN 1 ELSE 0 END) AS zt_cnt,
            SUM(CASE WHEN ret1 <= -0.095 THEN 1 ELSE 0 END) AS dt_cnt,
            SUM(amount) / 1e8 AS total_amt_yi
        FROM bt_feat GROUP BY trade_date ORDER BY trade_date
    """).df()

    def _rp(s: pd.Series) -> pd.Series:
        return s.rolling(40, min_periods=20).apply(lambda x: (x[:-1] < x[-1]).mean() * 100.0, raw=True)

    mkt["mkt_temp"] = (
        _rp(mkt["up_ratio"]) * 0.35 + _rp(mkt["zt_cnt"]) * 0.30 +
        (100.0 - _rp(mkt["dt_cnt"])) * 0.25 + _rp(mkt["total_amt_yi"]) * 0.10
    )
    mkt = mkt.dropna(subset=["mkt_temp"]).copy()
    con.register("bt_mkt", mkt[["trade_date", "mkt_temp"]])

    tr = con.execute(f"""
        WITH ranked AS (
            SELECT
                f.trade_date, f.symbol, f.rsi6, f.ann_vol20, f.t1_intra_ret, f.t2_hi_ret, f.t2_ret, f.t3_ret, m.mkt_temp,
                ROW_NUMBER() OVER (PARTITION BY f.trade_date ORDER BY f.rsi6 ASC, f.vs_boll_dn ASC) AS rn
            FROM bt_feat f
            INNER JOIN bt_mkt m ON f.trade_date = m.trade_date
            WHERE m.mkt_temp <= {float(temp_max)}
              AND f.raw_close >= 3.0
              AND f.avg_amt5 >= {float(min_amt_yi) * 1e8}
              AND f.ann_vol20 BETWEEN {float(vol_min)} AND {float(vol_max)}
              AND f.rsi6 < {float(rsi6_max)}
              AND f.vs_boll_dn <= 0.0
              AND f.t1_open_pct BETWEEN -3.0 AND 1.0
        )
        SELECT * FROM ranked WHERE rn <= {int(top_k)} ORDER BY trade_date, rn
    """).df()

    if tr.empty:
        return {"ok": True, "total_trades": 0, "yearly_df": pd.DataFrame(), "summary": "该参数组合下触发 0 笔交易"}

    tr["t2_net"] = tr["t2_ret"] - cost_pct
    tr["t3_net"] = tr["t3_ret"] - cost_pct
    tr["year"] = pd.to_datetime(tr["trade_date"]).dt.year
    yearly = tr.groupby("year").agg(
        触发天数=("trade_date", "nunique"),
        总笔数=("t2_net", "count"),
        T1收红率=("t1_intra_ret", lambda x: round((x > 0).mean() * 100, 1)),
        T2冲高1_5率=("t2_hi_ret", lambda x: round((x >= 1.5).mean() * 100, 1)),
        T2净胜率=("t2_net", lambda x: round((x > 0).mean() * 100, 1)),
        T2笔均净收益=("t2_net", lambda x: round(x.mean(), 2)),
        T3笔均净收益=("t3_net", lambda x: round(x.mean(), 2)),
    ).reset_index()

    t1_wr = round((tr["t1_intra_ret"] > 0).mean() * 100, 1)
    t2_hi = round((tr["t2_hi_ret"] >= 1.5).mean() * 100, 1)
    t2_wr = round((tr["t2_net"] > 0).mean() * 100, 1)
    t2_avg = round(float(tr["t2_net"].mean()), 2)
    t3_avg = round(float(tr["t3_net"].mean()), 2)
    summary = (
        f"{start_year}~2026回测({tr['trade_date'].nunique()}天/{len(tr)}笔): "
        f"T+1收红{t1_wr}%, T+2冲高≥1.5%率{t2_hi}%, T+2净胜率{t2_wr}%, T+2笔均{t2_avg:+.2f}%, T+3笔均{t3_avg:+.2f}%"
    )
    return {
        "ok": True,
        "total_days": int(tr["trade_date"].nunique()),
        "total_trades": int(len(tr)),
        "t1_red_wr": t1_wr,
        "t2_hi15_wr": t2_hi,
        "t2_net_wr": t2_wr,
        "t2_net_avg": t2_avg,
        "t3_net_avg": t3_avg,
        "yearly_df": yearly,
        "summary": summary,
    }


def run_published_strategy_screener(
    strategy_id: str,
    top_n: int = 12,
    apply_risk_shield: bool = True,
    hide_danger: bool = True,
    check_earnings_online: bool = False,
) -> dict[str, Any]:
    """选股中心核心引擎：读取已发布策略 → 本地湖初筛 → tdxAIDATA 实时盘口 → 5 项自动排雷盾."""
    all_st = {s["strategy_id"]: s for s in list_published_strategies()}
    st = all_st.get(strategy_id)
    if not st:
        return {"ok": False, "error": f"未找到策略: {strategy_id}", "df": pd.DataFrame()}

    params = st["params"]
    family = st["family"]
    lake = BASE_DIR / "data" / "cnequity-all"
    if not lake.exists():
        return {"ok": False, "error": "本地数据湖未就绪", "df": pd.DataFrame()}

    con = duckdb.connect()
    inst_glob = (lake / "staging/instruments/**/*.parquet").as_posix()
    bars_glob = (lake / "staging/daily_bars/**/*.parquet").as_posix()

    inst_df = con.execute(
        f"SELECT symbol, MAX(name) AS name FROM read_parquet('{inst_glob}', hive_partitioning=true) GROUP BY symbol"
    ).df()
    inst_df = inst_df[
        (~inst_df["symbol"].str.endswith(".BJ")) &
        (~inst_df["symbol"].str.startswith(("300", "301", "688"))) &
        (~inst_df["name"].fillna("").str.contains("ST|退", case=False, regex=True))
    ].copy()
    valid_syms = set(inst_df["symbol"])
    name_map = dict(zip(inst_df["symbol"], inst_df["name"]))

    bars = con.execute(
        f"SELECT symbol, trade_date, open, high, low, close, amount FROM read_parquet('{bars_glob}', hive_partitioning=true) "
        f"WHERE trade_date >= CURRENT_DATE - INTERVAL 100 DAY AND trade_date < CURRENT_DATE ORDER BY symbol, trade_date"
    ).df()
    bars = bars[bars["symbol"].isin(valid_syms)].drop_duplicates(subset=["symbol", "trade_date"], keep="last").copy()

    min_amt_yi = float(params.get("min_amt_yi", 2.0))
    vol_min = float(params.get("vol_min", 22.0))
    vol_max = float(params.get("vol_max", 62.0))
    max_price = float(params.get("max_price", 120.0))

    records = []
    for sym, g in bars.groupby("symbol", sort=False):
        if len(g) < 35:
            continue
        if family == "monster_rebound" and sym.startswith(("300", "301", "688")):
            continue
        o = g["open"].values.astype(float)
        c = g["close"].values.astype(float)
        h = g["high"].values.astype(float)
        l = g["low"].values.astype(float)
        a = g["amount"].values.astype(float)
        if c[-1] < 4.0 or c[-1] > max_price:
            continue
        avg_amt5_yi = float(np.mean(a[-5:]) / 1e8)
        if avg_amt5_yi < min_amt_yi:
            continue
        ann_vol20 = float(np.std(np.diff(c[-21:]) / c[-21:-1], ddof=1) * np.sqrt(252) * 100.0)
        if ann_vol20 < vol_min or ann_vol20 > vol_max:
            continue
        ma5 = float(np.mean(c[-5:]))
        ma10 = float(np.mean(c[-10:]))
        ma20 = float(np.mean(c[-20:]))
        ma60 = float(np.mean(c[-60:])) if len(c) >= 60 else float(np.mean(c))
        std20 = float(np.std(c[-20:], ddof=1))
        boll_dn = ma20 - 2.0 * std20
        hi60, lo60 = (float(np.max(h[-60:])), float(np.min(l[-60:]))) if len(h) >= 60 else (float(np.max(h)), float(np.min(l)))
        pos60 = (c[-1] - lo60) / (hi60 - lo60) * 100.0 if hi60 > lo60 else 50.0
        ret20_pct = (c[-1] / c[-21] - 1.0) * 100.0 if len(c) >= 21 and c[-21] > 0 else 0.0
        diffs = np.diff(c[-20:])
        avg_g = float(pd.Series(np.where(diffs > 0, diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        avg_l = float(pd.Series(np.where(diffs < 0, -diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        rsi6_base = 100.0 - 100.0 / (1.0 + avg_g / avg_l) if avg_l > 0 else 100.0

        # 妖股轨道B所需 T-1 断板首阴特征（严格仅用历史收盘）
        prev_ret = (c[-1] / c[-2] - 1.0) * 100.0 if len(c) >= 2 and c[-2] > 0 else 0.0
        zt_flags = [
            (c[k - 1] > 0 and c[k] >= round(c[k - 1] * 1.10, 2) - 0.005)
            for k in range(len(c) - 5, len(c))
        ]
        zt_5d = sum(zt_flags)
        prev_is_zt = bool(zt_flags[-1])
        prev2_is_zt = bool(zt_flags[-2])

        # 双进攻·二次缩量回踩(三浪蓄势)特征（严格仅用历史收盘；缩量涨停板同样计入有效进攻波）
        avg_amt20 = float(np.mean(a[-21:-1])) if len(a) >= 21 else float(np.mean(a))
        zt_mult_s = 1.20 if sym.startswith(("300", "301", "688")) else 1.10
        atk_w1 = 0
        atk_w2 = 0
        if len(c) >= 24 and avg_amt20 > 0:
            for k in range(len(c) - 22, len(c) - 7):
                if c[k - 1] > 0:
                    is_zt_k = c[k] >= round(c[k - 1] * zt_mult_s, 2) - 0.005
                    is_vol_atk = (c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20 * 1.4
                    if is_zt_k or is_vol_atk:
                        atk_w1 += 1
            for k in range(len(c) - 6, len(c) - 1):
                if c[k - 1] > 0:
                    is_zt_k = c[k] >= round(c[k - 1] * zt_mult_s, 2) - 0.005
                    is_vol_atk = (c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20 * 1.4
                    if is_zt_k or is_vol_atk:
                        atk_w2 += 1
        low_w1 = float(np.min(l[-18:-6])) if len(l) >= 18 else float(np.min(l))
        low_w2 = float(np.min(l[-3:]))
        higher_low = bool(low_w2 >= low_w1 * 1.01)
        prev_vol_r5 = float(a[-1] / np.mean(a[-6:-1])) if len(a) >= 6 and np.mean(a[-6:-1]) > 0 else 1.0

        records.append({
            "symbol": sym, "name": name_map.get(sym, ""), "last_close": c[-1],
            "avg_amt5_yi": avg_amt5_yi, "ann_vol20": ann_vol20,
            "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60, "boll_dn": boll_dn,
            "pos60": pos60, "ret20_pct": ret20_pct, "rsi6_base": rsi6_base, "avg_g": avg_g, "avg_l": avg_l,
            "prev_ret": prev_ret, "zt_5d": zt_5d, "prev_is_zt": prev_is_zt, "prev2_is_zt": prev2_is_zt,
            "atk_w1": atk_w1, "atk_w2": atk_w2, "higher_low": higher_low, "prev_vol_r5": prev_vol_r5,
        })

    base = pd.DataFrame(records)
    if base.empty:
        return {"ok": True, "strategy": st, "df": pd.DataFrame()}

    # 按策略族初筛最多 160 只送入实时盘口打分（省积分、3秒出结果）
    if family == "oversold":
        pre = base[(base["rsi6_base"] < 32) | (base["last_close"] <= base["boll_dn"] * 1.04)].sort_values("rsi6_base").head(140)
    elif family == "trend_pullback":
        pre = base[(base["ma20"] > base["ma60"]) & (base["last_close"] >= base["ma20"] * 0.97) & (base["pos60"] <= float(params.get("pos60_max", 82.0)))].sort_values("avg_amt5_yi", ascending=False).head(140)
    elif family == "wave3_pullback":
        pre = base[
            (base["atk_w1"] >= 1)
            & (base["atk_w2"] >= 1)
            & (base["higher_low"])
            & (base["last_close"] >= base["ma10"] * 0.985)
            & (base["ma20"] >= base["ma60"] * 0.98)
            & (base["ret20_pct"] <= 28.0)
        ].sort_values(["pos60", "avg_amt5_yi"], ascending=[False, False]).head(120)
    elif family == "monster_rebound":
        pr_min = float(params.get("prev_ret_min", -8.0))
        pr_max = float(params.get("prev_ret_max", -0.5))
        pre = base[
            (base["zt_5d"] >= 2)
            & (~base["prev_is_zt"])
            & (base["prev2_is_zt"])
            & (base["prev_ret"] >= pr_min)
            & (base["prev_ret"] <= pr_max)
            & (base["last_close"] >= base["ma5"] * 0.995)
        ].sort_values("avg_amt5_yi", ascending=False).head(80)
    else:
        pre = base[base["pos60"] <= float(params.get("pos60_max", 58.0))].sort_values("avg_amt5_yi", ascending=False).head(160)

    fetcher = TdxAiDataFetcher()
    syms = pre["symbol"].tolist()
    live_rows = []
    for i in range(0, len(syms), 80):
        snaps = fetcher.get_realtime_snapshots(syms[i:i + 80])
        for sym in syms[i:i + 80]:
            s = snaps.get(sym, {})
            opn = float(s.get("Open", 0) or 0)
            now = float(s.get("Now", 0) or 0)
            pre_c = float(s.get("LastClose", 0) or 0)
            hi = float(s.get("Max", 0) or 0)
            lo = float(s.get("Min", 0) or 0)
            avg = float(s.get("Average", 0) or 0)
            amt_yi = float(s.get("Amount", 0) or 0) / 1e4
            out_v = float(s.get("Outside", 0) or 0)
            in_v = float(s.get("Inside", 0) or 0)
            if now <= 0 or pre_c <= 0:
                continue
            open_pct = round((opn / pre_c - 1) * 100, 2) if opn > 0 else round((now / pre_c - 1) * 100, 2)
            live_rows.append({
                "symbol": sym, "现价": round(now, 2), "开盘(%)": open_pct, "涨跌(%)": round((now / pre_c - 1) * 100, 2),
                "分时均价": round(avg, 2), "相对均价(%)": round((now / avg - 1) * 100, 2) if avg > 0 else 0.0,
                "成交额(亿)": round(amt_yi, 2), "外盘(%)": round(out_v / (out_v + in_v) * 100, 1) if (out_v + in_v) > 0 else 50.0,
                "建议防守位": round(lo * 0.995, 2) if lo > 0 else round(now * 0.96, 2),
                "建议止盈位": round(now * 1.08, 2) if family == "monster_rebound" else round(now * 1.05, 2),
            })

    m = pre.merge(pd.DataFrame(live_rows), on="symbol", how="inner")
    if m.empty:
        return {"ok": True, "strategy": st, "df": pd.DataFrame()}

    # 实时更新 RSI6
    d_now = m["现价"] - m["last_close"]
    ng = m["avg_g"] * (5 / 6) + np.maximum(d_now, 0.0) * (1 / 6)
    nl = m["avg_l"] * (5 / 6) + np.maximum(-d_now, 0.0) * (1 / 6)
    m["RSI6"] = np.where(nl > 0, np.round(100 - 100 / (1 + ng / nl), 1), 100.0)
    m["相对布林下轨(%)"] = np.round((m["现价"] / m["boll_dn"] - 1) * 100, 2)
    m["60日位置(%)"] = np.round(m["pos60"], 1)
    m["波动率(%)"] = np.round(m["ann_vol20"], 1)

    pct_min = float(params.get("pct_min", -5.0))
    pct_max = float(params.get("pct_max", 4.5))
    filt = m[(m["涨跌(%)"] >= pct_min) & (m["涨跌(%)"] <= pct_max)].copy()

    if family == "oversold":
        filt = filt[
            (filt["RSI6"] <= float(params.get("rsi6_max", 20.0))) &
            (filt["相对布林下轨(%)"] <= float(params.get("vs_boll_max", 2.0)))
        ].sort_values(["RSI6", "相对均价(%)"], ascending=[True, False])
    elif family == "trend_pullback":
        filt = filt[
            (filt["相对均价(%)"] >= float(params.get("vs_vwap_min", 0.0))) &
            (filt["现价"] >= filt["ma20"] * 0.98)
        ].sort_values(["外盘(%)", "相对均价(%)"], ascending=[False, False])
    elif family == "wave3_pullback":
        filt["实时量比5日"] = np.where(filt["avg_amt5_yi"] > 0, np.round(filt["成交额(亿)"] / filt["avg_amt5_yi"], 2), 1.0)
        filt = filt[
            (filt["现价"] >= filt["ma10"] * 0.985) &
            (filt["实时量比5日"] <= float(params.get("vol_ratio_max", 0.80))) &
            (filt["相对均价(%)"] >= float(params.get("vs_vwap_min", -1.5)))
        ].sort_values(["pos60", "外盘(%)"], ascending=[False, False])
    elif family == "monster_rebound":
        op_min = float(params.get("open_pct_min", 1.0))
        op_max = float(params.get("open_pct_max", 5.0))
        filt = filt[
            (filt["开盘(%)"] >= op_min) &
            (filt["开盘(%)"] <= op_max)
        ].sort_values(["avg_amt5_yi", "外盘(%)"], ascending=[False, False])
    else:
        filt = filt[
            (filt["相对均价(%)"] >= float(params.get("vs_vwap_min", 0.2))) &
            (filt["外盘(%)"] >= float(params.get("out_ratio_min", 53.0)))
        ].sort_values(["外盘(%)", "相对均价(%)"], ascending=[False, False])

    # 为每只入选标的自动生成客观「选股理由」（全量可追溯真实数据）
    def _build_reason(r: pd.Series) -> str:
        if family == "oversold":
            return (
                f"冰点超跌：RSI6={r['RSI6']:.1f}≤20，距布林下轨{r['相对布林下轨(%)']:+.1f}%，"
                f"5日均额{r['avg_amt5_yi']:.1f}亿，波动{r['波动率(%)']:.0f}%，博弈超跌反抽"
            )
        if family == "trend_pullback":
            return (
                f"多头回踩：MA20({r['ma20']:.2f})>MA60({r['ma60']:.2f})，回踩均线后站稳分时均价({r['相对均价(%)']:+.2f}%)，"
                f"外盘{r['外盘(%)']:.1f}%，60日位{r['60日位置(%)']:.0f}%"
            )
        if family == "wave3_pullback":
            vr = float(r.get("实时量比5日", r.get("prev_vol_r5", 0.7)))
            return (
                f"双放量三浪蓄势：22日内两波放量进攻({int(r['atk_w1'])}+{int(r['atk_w2'])}次)且底抬高，"
                f"当前缩量回踩(量比{vr:.2f}x)守MA10({r['ma10']:.2f})，60日位{r['60日位置(%)']:.0f}%，博弈三浪主升"
            )
        if family == "monster_rebound":
            return (
                f"轨道B妖股弱转强：5日{int(r['zt_5d'])}板+T-2涨停+T-1断板首阴({r['prev_ret']:+.1f}%)守MA5({r['ma5']:.2f})，"
                f"今日竞价高开{r['开盘(%)']:+.1f}%，5日均额{r['avg_amt5_yi']:.1f}亿（限半仓T+1超短）"
            )
        return (
            f"低位暗线吸筹：60日位{r['60日位置(%)']:.0f}%，涨幅克制({r['涨跌(%)']:+.1f}%)，"
            f"外盘{r['外盘(%)']:.1f}%且站稳均价({r['相对均价(%)']:+.2f}%)，5日均额{r['avg_amt5_yi']:.1f}亿"
        )

    filt = filt.copy()
    if not filt.empty:
        filt["选股理由"] = filt.apply(_build_reason, axis=1)
    else:
        filt["选股理由"] = pd.Series(dtype=str)

    cols = [
        "symbol", "name", "现价", "涨跌(%)", "分时均价", "相对均价(%)",
        "成交额(亿)", "外盘(%)", "RSI6", "60日位置(%)", "波动率(%)", "建议防守位", "建议止盈位", "选股理由",
    ]
    out_df = filt.head(int(top_n))[cols].reset_index(drop=True)
    if apply_risk_shield and not out_df.empty:
        out_df = attach_risk_shield(
            out_df, symbol_col="symbol", hide_danger=hide_danger, check_earnings_online=check_earnings_online
        )
    return {"ok": True, "strategy": st, "df": out_df}

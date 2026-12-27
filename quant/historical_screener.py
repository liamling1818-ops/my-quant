"""历史任意时间点「时光机回测选股」引擎（第 3 层 · quant/historical_screener.py）.

设计铁律（严格零未来函数 Point-in-Time）：
1. 选股决策阶段（截断至指定历史交易日 T）：
   - 板块归类强制走 `build_standard_theme_map(as_of_date=T)`，仅读 `as_of_date <= T` 的行业成分，
     严禁读取今天的 `tdx_meta_cache.json` / `guru_theme_tags.json` / 人工纠偏；
   - 大盘 V2.5 评分与 16 大主线板块时钟严格调用 `compute_dynamic_sector_clock(as_of_date=T)`；
   - 个股历史技术指标（均线、波动、涨停、双进攻、RSI6 等）严格仅使用 `trade_date < T` 的历史 K 线；
   - T 日当天盘口严格仅使用本地数据湖 `trade_date = T` 的 `open/high/low/close/volume/amount`；
   - 限售解禁排雷仅查询 `unlock_date BETWEEN T AND T + 30 DAY`；
   - 绝不调用任何实时网络接口。
2. 后验成绩单阶段（独立开卷评估，绝不参与选股）：
   - 仅在入选名单完全冻结后，再读取 `trade_date > T` 后 1~5 个交易日的复权行情（叠加 `adj_factors_cache`
     防分红除权失真），计算 T+1/T+2/T+3/T+5 扣费净收益、最高冲高、最大回撤、是否摸到止盈/防守位，
     并与同期沪深300基准对比超额收益。
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from config import BASE_DIR
from monitor.sector_clock import (
    _lake_globs,
    build_standard_theme_map,
    compute_dynamic_sector_clock,
)
from quant.strategy_registry import list_published_strategies

_TRADE_DATES_CACHE: list[str] | None = None


def _lake_root() -> Any:
    return BASE_DIR / "data" / "cnequity-all"


def get_available_trade_dates(force_refresh: bool = False) -> list[str]:
    """返回本地数据湖中所有有效历史交易日（升序 YYYY-MM-DD）."""
    global _TRADE_DATES_CACHE
    if _TRADE_DATES_CACHE is not None and not force_refresh:
        return list(_TRADE_DATES_CACHE)

    lake = _lake_root()
    if not lake.exists():
        return []

    globs = _lake_globs()
    con = duckdb.connect()
    try:
        # 从全量 10 年个股日线湖提取交易日（涵盖 2016~2026 全区间，不受 index_bars 短窗口限制）
        df = con.execute(
            f"""
            SELECT DISTINCT CAST(trade_date AS VARCHAR) AS dt
            FROM read_parquet('{globs["bars"]}', hive_partitioning=true)
            WHERE symbol IN ('600519.SH', '000001.SZ', '601318.SH', '000002.SZ')
              AND close > 0
            ORDER BY dt
            """
        ).df()
        dates = [str(d)[:10] for d in df["dt"].tolist()]
    except Exception:
        dates = []

    _TRADE_DATES_CACHE = dates
    return list(dates)


def resolve_trade_date(target_date: str) -> str | None:
    """将任意日期对齐到 <= target_date 的最近有效交易日."""
    dates = get_available_trade_dates()
    if not dates:
        return None
    t = str(target_date).strip()[:10]
    idx = bisect_right(dates, t) - 1
    if idx < 0:
        return dates[0]
    return dates[idx]


def _load_co_zt_partners_pit(
    con: duckdb.DuckDBPyConnection,
    globs: dict[str, str],
    leader_syms: list[str],
    as_of_date: str,
) -> dict[str, tuple[str, int]]:
    """严格 Point-in-Time：仅查 `< as_of_date` 近半年(180天)与当日涨停龙头共同涨停次数最多的搭档股."""
    if not leader_syms:
        return {}
    syms_sql = ",".join(f"'{s}'" for s in leader_syms[:30])
    try:
        df = con.execute(f"""
            WITH b AS (
                SELECT symbol, CAST(trade_date AS DATE) AS dt, CAST(close AS DOUBLE) AS close,
                       CAST(amount AS DOUBLE) AS amount
                FROM read_parquet('{globs["bars"]}', hive_partitioning=true)
                WHERE trade_date >= DATE '{as_of_date}' - INTERVAL 180 DAY
                  AND trade_date < DATE '{as_of_date}'
                  AND close > 0
                QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
            ),
            zt AS (
                SELECT symbol, dt
                FROM (
                    SELECT symbol, dt, close,
                           LAG(close, 1) OVER (PARTITION BY symbol ORDER BY dt) AS pre_c,
                           CASE WHEN starts_with(symbol, '300') OR starts_with(symbol, '301') OR starts_with(symbol, '688') THEN 1.20 ELSE 1.10 END AS mult
                    FROM b
                )
                WHERE pre_c > 0 AND close >= ROUND(pre_c * mult, 2) - 0.005
            ),
            lead_zt AS (
                SELECT symbol AS leader, dt FROM zt WHERE symbol IN ({syms_sql})
            )
            SELECT z.symbol AS partner, l.leader, COUNT(*) AS co_cnt
            FROM zt z
            INNER JOIN lead_zt l ON z.dt = l.dt AND z.symbol <> l.leader
            GROUP BY z.symbol, l.leader
            HAVING COUNT(*) >= 2
            QUALIFY row_number() OVER (PARTITION BY z.symbol ORDER BY COUNT(*) DESC) = 1
        """).df()
        return {r["partner"]: (r["leader"], int(r["co_cnt"])) for r in df.to_dict(orient="records")}
    except Exception:
        return {}


def _load_unlock_syms_pit(con: duckdb.DuckDBPyConnection, globs: dict[str, str], as_of_date: str) -> set[str]:
    """严格 Point-in-Time：查询截至 T 日已知的未来 30 天大额解禁(>=1%)名单."""
    unlock_syms: set[str] = set()
    try:
        udf = con.execute(f"""
            SELECT symbol, unlock_ratio
            FROM read_parquet('{globs["unlock"]}', hive_partitioning=true)
            WHERE unlock_date >= DATE '{as_of_date}'
              AND unlock_date <= DATE '{as_of_date}' + INTERVAL 30 DAY
        """).df()
        for r in udf.to_dict(orient="records"):
            rat = float(r.get("unlock_ratio") or 0)
            rat_pct = rat * 100.0 if 0 < rat < 0.5 else rat
            if rat_pct >= 1.0:
                unlock_syms.add(str(r["symbol"]))
    except Exception:
        pass
    return unlock_syms


def _scan_v26_three_tier_pit(
    as_of_date: str,
    max_per_scene: int = 6,
    max_stretch_z: float = 1.8,
) -> dict[str, Any]:
    """零未来函数版 V2.6 纯主板 10cm 三层分池主线选股（仅读取 <= as_of_date 数据）."""
    clock = compute_dynamic_sector_clock(as_of_date=as_of_date)
    if not clock.get("ok"):
        return {"ok": False, "error": clock.get("error") or "无法计算该历史日期的板块时钟"}

    clock_df: pd.DataFrame = clock["clock_df"]
    active_themes = set(clock_df[clock_df["_is_active"]]["主线板块"].tolist())
    elastic_themes = set(clock_df[clock_df["_is_elastic_active"]]["主线板块"].tolist())
    left_4d_themes = set(clock_df[(clock_df["_is_active"]) & (clock_df["_dim_score"] == 4)]["主线板块"].tolist())
    theme_info_map = {r["主线板块"]: r for r in clock_df.to_dict(orient="records")}

    # 严格 Point-in-Time 板块归类 + 纯主板 10cm 红线
    full_theme_df = build_standard_theme_map(as_of_date=as_of_date)
    full_theme_df = full_theme_df[
        (~full_theme_df["symbol"].str.startswith(("300", "301", "688")))
        & (~full_theme_df["symbol"].str.endswith(".BJ"))
    ].copy()
    if full_theme_df.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    globs = _lake_globs()
    con = duckdb.connect()
    con.execute("SET threads TO 8;")
    con.register("full_tm", full_theme_df)

    # 1. 从本地湖提取 T 日当天的全主板涨停/炸板强板（同步统计「16大主线」与「L2细分子行业」，杜绝大篮子伪共振）
    day_t_zt = con.execute(f"""
        WITH two_d AS (
            SELECT d.symbol, tm.theme, tm.l2, CAST(d.trade_date AS DATE) AS dt,
                   CAST(d.open AS DOUBLE) AS open, CAST(d.high AS DOUBLE) AS high,
                   CAST(d.low AS DOUBLE) AS low, CAST(d.close AS DOUBLE) AS close,
                   CAST(d.volume AS DOUBLE) AS volume, CAST(d.amount AS DOUBLE) AS amount
            FROM read_parquet('{globs["bars"]}', hive_partitioning=true) d
            INNER JOIN full_tm tm ON d.symbol = tm.symbol
            WHERE d.trade_date >= DATE '{as_of_date}' - INTERVAL 15 DAY
              AND d.trade_date <= DATE '{as_of_date}'
              AND d.close > 0
            QUALIFY row_number() OVER (PARTITION BY d.symbol, d.trade_date ORDER BY d.amount DESC) = 1
        ),
        with_pre AS (
            SELECT *, LAG(close, 1) OVER (PARTITION BY symbol ORDER BY dt) AS pre_c
            FROM two_d
        )
        SELECT symbol, theme, l2, open, high, low, close, pre_c, volume, amount
        FROM with_pre
        WHERE dt = DATE '{as_of_date}' AND pre_c IS NOT NULL AND pre_c > 0
    """).df()

    if day_t_zt.empty:
        return {"ok": False, "error": f"本地数据湖中缺少 {as_of_date} 当日个股日线数据"}

    day_t_snaps: dict[str, dict[str, float]] = {}
    live_zt_by_theme: dict[str, list[str]] = {}
    live_zb_by_theme: dict[str, int] = {}
    live_zt_by_l2: dict[str, list[str]] = {}
    live_leader_syms: list[str] = []

    for r in day_t_zt.to_dict(orient="records"):
        sym = str(r["symbol"])
        th = str(r["theme"])
        l2_n = str(r.get("l2") or "").strip()
        opn, hi, lo, cls, pre_c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]), float(r["pre_c"])
        vol, amt = float(r["volume"] or 0), float(r["amount"] or 0)
        vwap = (amt / vol) if (vol > 0 and amt > 0) else ((opn + hi + lo + cls) / 4.0)
        day_t_snaps[sym] = {
            "open": opn, "high": hi, "low": lo, "close": cls, "pre_close": pre_c,
            "vwap": vwap, "amount": amt,
        }
        zt_px = round(pre_c * 1.10, 2) - 0.005
        if cls >= zt_px:
            live_zt_by_theme.setdefault(th, []).append(sym)
            live_leader_syms.append(sym)
            if l2_n:
                live_zt_by_l2.setdefault(l2_n, []).append(sym)
        elif hi >= zt_px and cls < zt_px:
            live_zb_by_theme[th] = live_zb_by_theme.get(th, 0) + 1

    hot_s2_themes: dict[str, dict[str, Any]] = {}
    for th, zt_l in live_zt_by_theme.items():
        zb_c = live_zb_by_theme.get(th, 0)
        if len(zt_l) >= 2:
            zbr = round(zb_c / (len(zt_l) + zb_c) * 100.0, 1)
            if zbr < 35.0:
                hot_s2_themes[th] = {"zt_cnt": len(zt_l), "zb_rate": zbr, "leaders": zt_l}

    target_themes = active_themes | elastic_themes | set(hot_s2_themes.keys())
    theme_df = full_theme_df[full_theme_df["theme"].isin(target_themes)].copy()
    if theme_df.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    sym_to_name = dict(zip(theme_df["symbol"], theme_df["name"]))
    all_sym_to_theme = dict(zip(full_theme_df["symbol"], full_theme_df["theme"]))
    con.register("active_tm", theme_df)
    unlock_syms = _load_unlock_syms_pit(con, globs, as_of_date)

    # 2. 严格读取 trade_date < as_of_date 的近 100 天历史 K 线（附带细分子行业 l2，杜绝任何未来数据）
    bars = con.execute(f"""
        SELECT d.symbol, tm.name, tm.theme, tm.l2, CAST(d.trade_date AS VARCHAR) AS dt,
               CAST(d.open AS DOUBLE) AS open, CAST(d.high AS DOUBLE) AS high,
               CAST(d.low AS DOUBLE) AS low, CAST(d.close AS DOUBLE) AS close,
               CAST(d.amount AS DOUBLE) AS amount
        FROM read_parquet('{globs["bars"]}', hive_partitioning=true) d
        INNER JOIN active_tm tm ON d.symbol = tm.symbol
        WHERE d.trade_date >= DATE '{as_of_date}' - INTERVAL 110 DAY
          AND d.trade_date < DATE '{as_of_date}'
          AND d.close > 0
        QUALIFY row_number() OVER (PARTITION BY d.symbol, d.trade_date ORDER BY d.amount DESC) = 1
        ORDER BY d.symbol, d.trade_date
    """).df()

    if bars.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    co_partner_map = _load_co_zt_partners_pit(con, globs, live_leader_syms, as_of_date) if live_leader_syms else {}

    # 严格零未来函数统计 L2 细分子行业近 10 个历史交易日涨停关注度（供左侧 3A 热点排序加分）
    l2_zt_10d_hist: dict[str, int] = {}
    recent_10_dts = sorted(bars["dt"].unique())[-10:]
    if recent_10_dts:
        cutoff_10d = recent_10_dts[0]
        for sym_k, gk in bars.groupby("symbol", sort=False):
            if sym_k.startswith(("300", "301", "688")) or sym_k.endswith(".BJ"):
                continue
            l2k = str(gk["l2"].iloc[-1] or "").strip() if "l2" in gk.columns else ""
            if not l2k or len(gk) < 2:
                continue
            ck = gk["close"].values
            dtk = gk["dt"].values
            for idx_k in range(max(1, len(ck) - 10), len(ck)):
                if dtk[idx_k] >= cutoff_10d and ck[idx_k - 1] > 0 and ck[idx_k] >= round(ck[idx_k - 1] * 1.10, 2) - 0.005:
                    l2_zt_10d_hist[l2k] = l2_zt_10d_hist.get(l2k, 0) + 1

    mkt_dt_prev = int(clock["market_summary"]["mkt_dt"])
    mkt_total_amt_yi = float(clock["market_summary"].get("total_amt_yi") or 15000.0)
    mkt_liq_scale = float(np.clip(mkt_total_amt_yi / 15000.0, 0.55, 1.50))
    zombie_floor_yi = max(0.50, round(0.80 * mkt_liq_scale, 2))
    dyn_right_liq_yi = max(0.90, round(1.50 * mkt_liq_scale, 2))
    dyn_left_hist_yi = max(0.60, round(1.00 * mkt_liq_scale, 2))
    dyn_core_yi = max(5.0, round(8.0 * mkt_liq_scale, 2))
    mkt_score_cur = float(clock.get("mkt_score", 50.0) or 50.0)
    heat_mult = 1.20 if mkt_score_cur >= 60.0 else (0.85 if mkt_score_cur < 35.0 else 1.00)

    candidates: list[dict[str, Any]] = []
    for sym, g in bars.groupby("symbol", sort=False):
        if sym in unlock_syms or len(g) < 30 or sym not in day_t_snaps:
            continue
        if sym.startswith(("300", "301", "688")) or sym.endswith(".BJ"):
            continue
        o = g["open"].values
        c = g["close"].values
        h = g["high"].values
        l = g["low"].values
        a = g["amount"].values
        if c[-1] <= 0 or c[-1] > 100.0:
            continue

        avg_amt5_yi = float(np.mean(a[-5:]) / 1e8)
        avg_amt20_yi = float(np.mean(a[-20:]) / 1e8) if len(a) >= 20 else avg_amt5_yi
        med_amt20_yi = float(np.median(a[-20:]) / 1e8) if len(a) >= 20 else avg_amt5_yi
        peak_amt20_yi = float(np.max(a[-20:]) / 1e8) if len(a) >= 20 else float(np.max(a) / 1e8)
        recent_ign_peak_yi = float(np.max(a[-3:]) / 1e8) if len(a) >= 3 else avg_amt5_yi
        if max(avg_amt5_yi, avg_amt20_yi) < zombie_floor_yi and recent_ign_peak_yi < 0.80:
            continue

        ret1_arr = np.diff(c[-21:]) / c[-21:-1]
        vol1d = float(np.std(ret1_arr, ddof=1)) if len(ret1_arr) >= 5 else 0.025
        ann_vol20 = float(vol1d * np.sqrt(252) * 100.0)
        ma5 = float(np.mean(c[-5:]))
        ma10 = float(np.mean(c[-10:]))
        ma20 = float(np.mean(c[-20:]))
        ma20_prev5 = float(np.mean(c[-25:-5])) if len(c) >= 25 else ma20
        ma20_slope5 = round((ma20 / ma20_prev5 - 1.0) * 100.0, 2) if ma20_prev5 > 0 else 0.0
        ma60 = float(np.mean(c[-60:])) if len(c) >= 60 else float(np.mean(c))
        high5_close = float(np.max(c[-5:]))
        std20 = float(np.std(c[-20:], ddof=1)) if len(c) >= 20 else 0.0
        tr_vals = np.maximum(
            h[-20:] - l[-20:],
            np.maximum(np.abs(h[-20:] - c[-21:-1]), np.abs(l[-20:] - c[-21:-1])),
        ) if len(c) >= 21 else (h - l)
        atr20 = float(np.mean(tr_vals)) if len(tr_vals) > 0 else 0.0

        ret20 = (c[-1] / c[-21] - 1.0) * 100.0 if len(c) >= 21 else 0.0
        ret60 = (c[-1] / c[-61] - 1.0) * 100.0 if len(c) >= 61 else ret20
        ret5 = (c[-1] / c[-6] - 1.0) * 100.0 if len(c) >= 6 else 0.0

        # 个股波动率自适应拉伸度 Stretch_Z = 0.45*ATR_Bias20 + 0.30*Boll_Z20 + 0.25*Ret5_Z
        atr_bias20 = ((c[-1] - ma20) / atr20) if atr20 > 1e-6 else 0.0
        boll_z20 = ((c[-1] - ma20) / std20) if std20 > 1e-6 else 0.0
        ret5_z = ((ret5 / 100.0) / (vol1d * np.sqrt(5.0))) if vol1d > 1e-6 else 0.0
        stretch_z = round(float(0.45 * atr_bias20 + 0.30 * boll_z20 + 0.25 * ret5_z), 2)
        hi60, lo60 = (float(np.max(h[-60:])), float(np.min(l[-60:]))) if len(h) >= 60 else (float(np.max(h)), float(np.min(l)))
        hi20 = float(np.max(h[-20:])) if len(h) >= 20 else float(np.max(h))
        dd_from_hi60 = (c[-1] / hi60 - 1.0) * 100.0 if hi60 > 0 else 0.0
        dd_from_hi20 = (c[-1] / hi20 - 1.0) * 100.0 if hi20 > 0 else 0.0
        pos60 = (c[-1] - lo60) / (hi60 - lo60) * 100.0 if hi60 > lo60 else 50.0

        diffs = np.diff(c[-20:])
        avg_g = float(pd.Series(np.where(diffs > 0, diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        avg_l = float(pd.Series(np.where(diffs < 0, -diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        rsi6 = 100.0 - 100.0 / (1.0 + avg_g / avg_l) if avg_l > 0 else 100.0

        zt_mult = 1.10
        prev_ret = (c[-1] / c[-2] - 1.0) * 100.0 if len(c) >= 2 else 0.0
        zt_flags = [(c[k - 1] > 0 and c[k] >= round(c[k - 1] * 1.10, 2) - 0.005) for k in range(len(c) - 5, len(c))]
        zt_5d = sum(zt_flags)
        zt_20_start = max(1, len(c) - 20)
        zt_20d = sum(1 for k in range(zt_20_start, len(c)) if c[k - 1] > 0 and c[k] >= round(c[k - 1] * zt_mult, 2) - 0.005)
        zt_60_start = max(1, len(c) - 60)
        zt_60_flags = [bool(c[k - 1] > 0 and c[k] >= round(c[k - 1] * zt_mult, 2) - 0.005) for k in range(zt_60_start, len(c))]
        zt_60d = sum(zt_60_flags)
        had_2b_60 = any(zt_60_flags[i] and zt_60_flags[i - 1] for i in range(1, len(zt_60_flags)))
        avg_amt20_raw = float(np.mean(a[-21:-1])) if len(a) >= 21 else float(np.mean(a))
        vol_atk_15d = 0
        vol_atk_40d = 0
        if avg_amt20_raw > 0:
            for k in range(max(1, len(c) - 40), len(c)):
                if c[k - 1] > 0 and (c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20_raw * 1.8:
                    vol_atk_40d += 1
                    if k >= len(c) - 15:
                        vol_atk_15d += 1
        amt_surge_5d = bool(avg_amt20_yi > 0 and med_amt20_yi >= 0.35 and avg_amt5_yi >= avg_amt20_yi * 1.45 and ret5 > 0)
        is_active_gene = bool(zt_20d >= 1 or vol_atk_15d >= 1 or amt_surge_5d)

        # 黄金买点因子：近 1~3 日刚出放量起爆阳线，等待极度缩量回踩不破起爆底（如 11-19 尾盘）
        ign_open = 0.0
        ign_amt_yi = 0.0
        ign_days = 0
        if len(c) >= 5 and avg_amt20_raw > 0:
            for k in range(len(c) - 1, max(0, len(c) - 4), -1):
                if c[k - 1] <= 0:
                    continue
                is_zt_k = c[k] >= round(c[k - 1] * zt_mult, 2) - 0.005
                is_big_ign = (c[k] / c[k - 1] - 1.0) * 100.0 >= 5.0 and c[k] > o[k] and a[k] >= max(avg_amt20_raw * 1.8, 0.8e8)
                if is_zt_k or is_big_ign:
                    ign_open = float(o[k])
                    ign_amt_yi = float(a[k] / 1e8)
                    ign_days = len(c) - k
                    break
        gene_parts: list[str] = []
        if zt_20d >= 1:
            gene_parts.append(f"20日{zt_20d}板")
        if vol_atk_15d >= 1:
            gene_parts.append(f"放量阳{vol_atk_15d}次")
        if amt_surge_5d:
            gene_parts.append(f"5日放量{avg_amt5_yi / avg_amt20_yi:.1f}x")
        active_gene_tag = ("🔥 " + "·".join(gene_parts)) if gene_parts else "📐 稳健形态"
        active_gene_score = round(min(zt_20d, 3) * 14.0 + min(vol_atk_15d, 3) * 9.0 + (8.0 if amt_surge_5d else 0.0), 1)
        vr5_hist = float(a[-1] / np.mean(a[-6:-1])) if len(a) >= 6 and np.mean(a[-6:-1]) > 0 else 1.0

        is_s1a_pre = bool(
            ann_vol20 > 80.0
            and avg_amt5_yi >= max(2.0, round(3.0 * mkt_liq_scale, 2))
            and c[-1] <= 80.0
            and zt_5d >= 2
            and (not zt_flags[-1])
            and zt_flags[-2]
            and (-8.0 <= prev_ret <= -0.5)
            and c[-1] >= ma5 * 0.995
            and mkt_dt_prev < 25
        )

        soft_risk_pen = 0.0
        soft_risk_pen_left = 0.0
        soft_risk_tags: list[str] = []
        z_warn_line = round(1.2 * (1.05 if heat_mult > 1.0 else (0.90 if heat_mult < 1.0 else 1.0)), 2)
        if stretch_z > z_warn_line:
            hp = min(22.0, (stretch_z - z_warn_line) * 18.0 + 3.0)
            soft_risk_pen += hp
            soft_risk_pen_left += hp * 0.5
            soft_risk_tags.append(f"⚠️偏热(Z={stretch_z:.2f})")

        is_true_fade = bool(
            ((zt_60d >= 4 and dd_from_hi60 <= -15.0) or (ret60 >= 45.0 and dd_from_hi20 <= -15.0))
            and (c[-1] < ma20 * 0.99 or vr5_hist >= 1.15 or dd_from_hi60 <= -20.0)
        )
        if is_true_fade:
            fade_pen = min(20.0, abs(min(dd_from_hi60, dd_from_hi20)) * 0.7 + zt_60d * 1.5)
            soft_risk_pen += fade_pen
            soft_risk_pen_left += fade_pen * 0.6
            soft_risk_tags.append(f"⚠️疑似高位退潮(距高{dd_from_hi60:.0f}%)")
        if (ma5 < ma10 < ma20) and (c[-1] < ma5):
            soft_risk_pen += 10.0 if rsi6 > 25.0 else 4.0
            soft_risk_tags.append("⚠️空头弱势")

        # 防坑 1：近 7 日放量长阴 / 长上影派发 / 高开低走巨量真阴实体未收复前高 → 重扣软风险分
        dump_bar_high = 0.0
        if len(c) >= 8 and avg_amt20_raw > 0:
            for k in range(max(1, len(c) - 7), len(c)):
                if c[k - 1] <= 0:
                    continue
                ret_k = (c[k] / c[k - 1] - 1.0) * 100.0
                body_ret_k = (c[k] / o[k] - 1.0) * 100.0 if o[k] > 0 else 0.0
                rng_k = h[k] - l[k]
                up_wick_k = ((h[k] - max(o[k], c[k])) / rng_k) if rng_k > 0 else 0.0
                is_big_dump = (ret_k <= -6.0 and a[k] >= avg_amt20_raw * 1.4) or (ret_k <= -7.5)
                is_body_dump = (body_ret_k <= -5.0) and (a[k] >= avg_amt20_raw * 1.8)
                is_wick_dump = (c[k] < o[k]) and (up_wick_k >= 0.45) and (a[k] >= avg_amt20_raw * 1.8)
                if is_big_dump or is_body_dump or is_wick_dump:
                    dump_bar_high = max(dump_bar_high, float(h[k]))
        has_dump_overhead = bool(dump_bar_high > 0 and c[-1] < dump_bar_high * 0.995)
        if has_dump_overhead:
            soft_risk_pen += 18.0
            soft_risk_pen_left += 10.0
            soft_risk_tags.append(f"⚠️长阴压制(待过{dump_bar_high:.2f})")

        soft_risk_pen = round(min(40.0, soft_risk_pen), 1)
        soft_risk_pen_left = round(min(25.0, soft_risk_pen_left), 1)
        soft_risk_tag_str = " ".join(soft_risk_tags) if soft_risk_tags else "✅形态健康"

        eff_max_z = float(max_stretch_z)
        is_track_a_open = bool(stretch_z <= max(2.4, eff_max_z + 0.7))

        avg_amt20 = avg_amt20_raw
        atk_w1, atk_w2 = 0, 0
        if len(c) >= 24 and avg_amt20 > 0:
            for k in range(len(c) - 22, len(c) - 7):
                if c[k - 1] > 0:
                    is_zt_k = c[k] >= round(c[k - 1] * zt_mult, 2) - 0.005
                    is_vol_atk = (c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20 * 1.4
                    if is_zt_k or is_vol_atk:
                        atk_w1 += 1
            for k in range(len(c) - 6, len(c) - 1):
                if c[k - 1] > 0:
                    is_zt_k = c[k] >= round(c[k - 1] * zt_mult, 2) - 0.005
                    is_vol_atk = (c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20 * 1.4
                    if is_zt_k or is_vol_atk:
                        atk_w2 += 1
        low_w1 = float(np.min(l[-18:-6])) if len(l) >= 18 else float(np.min(l))
        low_w2 = float(np.min(l[-3:]))
        higher_low = bool(low_w2 >= low_w1 * 1.01)

        th = str(g["theme"].iloc[-1])
        l2_sub = str(g["l2"].iloc[-1] or "").strip() if "l2" in g.columns else ""
        has_right_liq = max(avg_amt5_yi, avg_amt20_yi) >= dyn_right_liq_yi
        has_left_base = (avg_amt20_yi >= dyn_left_hist_yi) or (peak_amt20_yi >= dyn_left_hist_yi * 2.0)

        is_s3b_pre = bool(
            is_track_a_open and has_right_liq and atk_w1 >= 1 and atk_w2 >= 1 and higher_low
            and c[-1] >= ma10 * 0.975 and ma20 >= ma60 * 0.96
        )
        is_s3a_pre = bool(is_track_a_open and th in left_4d_themes and has_left_base)
        tp20_arr = ((h[-20:] + l[-20:] + c[-20:]) / 3.0).tolist() if len(c) >= 20 else ((h + l + c) / 3.0).tolist()
        amt20_arr = a[-20:].tolist() if len(a) >= 20 else a.tolist()
        is_bear_align = bool(ma5 < ma10 < ma20)

        is_prev_high_zt = bool(zt_flags[-1] and (zt_flags[-2] or stretch_z > 1.2))
        l2_zt_cnt = len(live_zt_by_l2.get(l2_sub, [])) if l2_sub else 0
        has_same_theme_partner = bool(
            sym in co_partner_map and all_sym_to_theme.get(co_partner_map[sym][0]) == th
        )
        has_strict_resonance = bool(l2_zt_cnt >= 1 or has_same_theme_partner)
        is_s2_pre = bool(
            is_track_a_open and th in hot_s2_themes and has_strict_resonance and has_right_liq
            and ma20_slope5 >= -0.6 and c[-1] >= ma20 * 0.97
            and (not is_prev_high_zt) and stretch_z <= eff_max_z
        )
        is_s1b_pre = bool(
            is_track_a_open and has_right_liq and ma10 >= ma20 * 0.985 and c[-1] >= ma10 * 0.98 and vr5_hist <= 0.95
        )
        is_active_pullback_pre = bool(is_track_a_open and is_active_gene and has_right_liq and c[-1] >= ma20 * 0.975)
        is_ign_pullback_pre = bool(
            is_track_a_open and ign_open > 0 and ign_amt_yi >= 0.80 and (not has_dump_overhead) and c[-1] >= ign_open * 0.985
        )

        if is_s1a_pre or is_s3b_pre or is_s3a_pre or is_s2_pre or is_s1b_pre or is_active_pullback_pre or is_ign_pullback_pre:
            candidates.append({
                "symbol": sym, "name": str(g["name"].iloc[-1]), "theme": th, "l2": l2_sub,
                "l2_zt_cnt": int(l2_zt_cnt),
                "l2_zt_10d": int(l2_zt_10d_hist.get(l2_sub, 0) + l2_zt_cnt) if l2_sub else 0,
                "last_close": float(c[-1]), "last_low": float(l[-1]),
                "avg_amt5_yi": round(avg_amt5_yi, 2), "avg_amt20_yi": round(avg_amt20_yi, 2),
                "ann_vol20": round(ann_vol20, 1),
                "ma5": round(ma5, 2), "ma10": round(ma10, 2), "ma20": round(ma20, 2),
                "ma60": round(ma60, 2), "ma20_slope5": ma20_slope5, "high5_close": round(high5_close, 2),
                "is_bear_align": is_bear_align, "tp20_arr": tp20_arr, "amt20_arr": amt20_arr,
                "ret20": round(ret20, 1), "stretch_z": stretch_z, "dd_from_hi20": round(dd_from_hi20, 1), "pos60": round(pos60, 1),
                "prev_ret": round(prev_ret, 2), "zt_5d": int(zt_5d), "zt_20d": int(zt_20d), "zt_60d": int(zt_60d),
                "had_2b_60": bool(had_2b_60), "vol_atk_40d": int(vol_atk_40d), "is_true_fade": bool(is_true_fade),
                "is_active_gene": is_active_gene, "active_gene_tag": active_gene_tag,
                "active_gene_score": active_gene_score, "atk_w1": int(atk_w1), "atk_w2": int(atk_w2),
                "vr5_hist": round(vr5_hist, 2), "soft_risk_pen": soft_risk_pen,
                "soft_risk_pen_left": soft_risk_pen_left, "soft_risk_tag": soft_risk_tag_str,
                "dump_bar_high": round(dump_bar_high, 2), "has_dump_overhead": has_dump_overhead,
                "ign_open": round(ign_open, 2), "ign_amt_yi": round(ign_amt_yi, 2), "ign_days": int(ign_days),
                "is_s1a_pre": is_s1a_pre, "is_s1b_pre": is_s1b_pre, "is_s2_pre": is_s2_pre,
                "is_s3a_pre": is_s3a_pre, "is_s3b_pre": is_s3b_pre,
                "is_active_pullback_pre": is_active_pullback_pre,
                "is_ign_pullback_pre": is_ign_pullback_pre,
            })

    if not candidates:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    picks_by_scene: dict[str, list[dict[str, Any]]] = {
        "🌅场景1A·轨道B妖股弱转强": [],
        "🌅场景1B·早盘缩量绿盘低吸": [],
        "⚡场景2·早盘板块共振(控高)": [],
        "💎场景3A·尾盘左侧4维(0.5x试错)": [],
        "🌇场景3B·双放量三浪(主力推荐)": [],
    }

    mkt_up_t = float((clock.get("market_summary") or {}).get("up_ratio", 50.0) or 50.0)
    mkt_med_t = float((clock.get("market_summary") or {}).get("med_ret", 0.0) or 0.0)
    is_strong_mkt_day = bool(mkt_up_t >= 75.0 or mkt_med_t >= 1.5)

    for r in candidates:
        sym = r["symbol"]
        s = day_t_snaps[sym]
        now_p = s["close"]
        pre_c = s["pre_close"]
        opn_p = s["open"]
        hi_p = s["high"]
        lo_p = s["low"]
        avg_p = s["vwap"]
        amt_yi_now = s["amount"] / 1e8
        if now_p <= 0 or pre_c <= 0:
            continue

        pct = round((now_p / pre_c - 1.0) * 100.0, 2)
        open_pct = round((opn_p / pre_c - 1.0) * 100.0, 2) if opn_p > 0 else pct
        vs_vwap = round((now_p / avg_p - 1.0) * 100.0, 2) if avg_p > 0 else 0.0
        vr5 = round(amt_yi_now / r["avg_amt5_yi"], 2) if r["avg_amt5_yi"] > 0 else r["vr5_hist"]
        th = r["theme"]
        ti = theme_info_map.get(th, {})

        def _make_row(
            scene: str, pos_hint: str, def_px: float, tp1_px: float,
            reason: str, core_score: float, elastic_score: float, tier_label: str = "",
        ) -> dict[str, Any]:
            zt60 = int(r.get("zt_60d", 0))
            is_ag = bool(r.get("is_active_gene", False))
            if not tier_label:
                if "场景2" in scene:
                    tier_label = "⚡早盘热板·活跃优先"
                elif is_ag:
                    tier_label = "🔥活跃基因池(涨停/放量)"
                else:
                    tier_label = "📐策略形态池(趋势/低吸)"
            return {
                "选股分层": tier_label,
                "活跃基因": str(r.get("active_gene_tag", "📐 稳健形态")),
                "买入场景": scene,
                "主线板块": th,
                "symbol": sym,
                "name": r["name"],
                "T日收盘": round(now_p, 2),
                "T日涨跌(%)": pct,
                "T日量比": vr5,
                "拉伸Z": float(r.get("stretch_z", 0.0)),
                "分时均价": round(avg_p, 2),
                "建议防守位": round(def_px, 2),
                "第一止盈位": round(tp1_px, 2),
                "形态风险": r.get("soft_risk_tag", "✅形态健康"),
                "选股理由": reason,
                "_core_score": core_score,
                "_elastic_score": elastic_score,
                "_avg20": float(r["avg_amt20_yi"]),
                "_zt60": zt60,
                "_is_active_gene": is_ag,
                "_active_gene_score": float(r.get("active_gene_score", 0.0)),
            }

        k_support = ((now_p - lo_p) / (hi_p - lo_p)) if (hi_p > lo_p and lo_p > 0) else 0.5
        k_support_sc = round(k_support * 20.0, 1)
        soft_pen = float(r.get("soft_risk_pen", 0.0))
        zt60_val = int(r.get("zt_60d", 0))
        fresh_zt_bonus = {0: 0.0, 1: 8.0, 2: 12.0, 3: 9.0, 4: 4.0}.get(zt60_val, 0.0)
        dd20_abs = abs(float(r.get("dd_from_hi20", 0.0)))
        ret20_clip = max(-10.0, min(15.0, float(r.get("ret20", 0.0))))

        if r["is_s1a_pre"] and (1.0 <= open_pct <= 5.0) and (pct <= 7.5):
            def_p = max(now_p * 0.955, r["ma5"] * 0.99)
            picks_by_scene["🌅场景1A·轨道B妖股弱转强"].append(_make_row(
                "🌅场景1A·轨道B妖股弱转强", "半仓(0.5x)", def_p, now_p * 1.08,
                f"主板10cm妖股：5日{r['zt_5d']}板+T-1首阴({r['prev_ret']:+.1f}%)，T日高开{open_pct:+.1f}%弱转强",
                core_score=r["avg_amt5_yi"] * 10 + open_pct,
                elastic_score=fresh_zt_bonus + open_pct * 3 + r["zt_5d"] * 10,
            ))

        vr20_est = round(amt_yi_now / r["avg_amt20_yi"], 2) if r["avg_amt20_yi"] > 0 else vr5
        tp20_list = r.get("tp20_arr") or []
        amt20_list = r.get("amt20_arr") or []
        tot_a20 = float(sum(amt20_list)) if amt20_list else 0.0
        overhead_ratio = (
            float(sum(am for tp, am in zip(tp20_list, amt20_list) if tp > now_p) / tot_a20)
            if tot_a20 > 0 else 0.5
        )
        sz_val = float(r.get("stretch_z", 0.0))
        is_right_pure = bool(
            float(r.get("ma20_slope5", 0.0)) >= 0.0
            and r["ma20"] >= r["ma60"] * 0.995
            and (not r.get("is_bear_align", False))
            and sz_val >= 0.0
            and overhead_ratio <= 0.30
        )
        is_active_rebound = bool(
            (r.get("is_active_gene", False) or (sym in co_partner_map and all_sym_to_theme.get(co_partner_map[sym][0]) == th))
            and (not r.get("has_dump_overhead", False))
            and overhead_ratio <= 0.50
        )
        s2_trend_ok = bool(
            now_p >= r["ma20"] * 0.995
            and (now_p >= r["ma60"] * 0.99 or r["ma20"] >= r["ma60"] * 0.97)
            and (is_right_pure or is_active_rebound)
        )
        s2_vol_candle_ok = bool(
            vr5 >= 1.25
            and vr20_est >= 1.15
            and now_p >= opn_p * 0.998
            and k_support >= 0.50
        )
        s2_breakout_ok = bool(
            now_p >= r["high5_close"] * 0.995
            or now_p >= max(r["ma5"], r["ma10"], r["ma20"]) * 0.998
        )
        if (
            r["is_s2_pre"]
            and (0.8 <= pct <= 3.8)
            and (vs_vwap >= -0.3)
            and (now_p >= r["ma5"] * 0.995)
            and s2_trend_ok
            and s2_vol_candle_ok
            and s2_breakout_ok
        ):
            s2_meta = hot_s2_themes[th]
            partner_note = ""
            partner_bonus = 0.0
            if sym in co_partner_map and all_sym_to_theme.get(co_partner_map[sym][0]) == th:
                ld_sym, co_cnt = co_partner_map[sym]
                ld_name = sym_to_name.get(ld_sym, ld_sym)
                partner_note = f"，与同主线龙头{ld_name}近半年同板{co_cnt}次"
                partner_bonus = 25.0 + co_cnt * 5.0
            l2_tag = f"细分[{r.get('l2','')}]封板{r.get('l2_zt_cnt',0)}家" if r.get("l2_zt_cnt", 0) >= 1 else "历史同板强关联"
            pattern_tag = "📈右侧真多头" if is_right_pure else "🔥活跃回踩启动"
            gene_boost = (20.0 + min(float(r.get("active_gene_score", 0.0)), 32.0)) if r.get("is_active_gene") else 0.0
            z_sweet_bonus = max(0.0, 18.0 - abs(sz_val - 0.65) * 12.0)
            chip_bonus = (1.0 - overhead_ratio) * 24.0
            trend_pure_bonus = 12.0 if is_right_pure else 0.0
            def_p = max(now_p * 0.96, r["ma10"] * 0.995)
            picks_by_scene["⚡场景2·早盘板块共振(控高)"].append(_make_row(
                "⚡场景2·早盘板块共振(控高)", "标准仓(1.0x)", def_p, now_p * 1.06,
                f"强板[{th}]({l2_tag})·[{pattern_tag}|套牢{overhead_ratio*100:.0f}%]：真放量阳线(Z={sz_val:.2f}/{pct:+.1f}%/量比{vr5:.2f}x/承接{k_support*100:.0f}%){partner_note}",
                core_score=gene_boost + partner_bonus + trend_pure_bonus + chip_bonus + z_sweet_bonus + k_support_sc * 0.6 + min(r["avg_amt20_yi"], 25.0) * 0.8 + vr5 * 6.0 - soft_pen * 1.5,
                elastic_score=gene_boost + partner_bonus + trend_pure_bonus + chip_bonus + z_sweet_bonus + k_support_sc * 0.6 + fresh_zt_bonus + vr5 * 8.0 - soft_pen * 1.5,
                tier_label="⚡早盘热板·活跃优先",
            ))

        if r["is_s3a_pre"] and (-3.8 <= pct <= 2.0) and (vr5 <= 0.85):
            def_p = min(now_p * 0.97, lo_p * 0.995) if lo_p > 0 else now_p * 0.96
            shrink_vs20 = round(r["avg_amt5_yi"] / r["avg_amt20_yi"], 2) if r["avg_amt20_yi"] > 0 else 1.0
            oversold_bonus = min(dd20_abs, 30.0) * 0.85
            left_pen = float(r.get("soft_risk_pen_left", 0.0))
            is_fade_3a = bool(r.get("is_true_fade", False))
            had_2b_60 = bool(r.get("had_2b_60", False))
            atk40_val = int(r.get("vol_atk_40d", 0))
            l2_zt_10d = int(r.get("l2_zt_10d", 0))
            if is_fade_3a:
                hot_mem_bonus = 0.0
            elif zt60_val >= 1:
                hot_mem_bonus = min(zt60_val, 4) * 3.0 + (5.0 if had_2b_60 else 0.0)
            elif atk40_val >= 1:
                hot_mem_bonus = 4.0
            else:
                hot_mem_bonus = 0.0
            l2_attn_bonus = 10.0 if l2_zt_10d >= 10 else (5.0 if l2_zt_10d >= 3 else 0.0)
            synergy_bonus = 5.0 if ((not is_fade_3a) and zt60_val >= 1 and l2_zt_10d >= 3) else 0.0
            hot_attn_total = hot_mem_bonus + l2_attn_bonus + synergy_bonus
            hot_tags: list[str] = []
            if (not is_fade_3a) and zt60_val >= 1:
                hot_tags.append(f"60日{zt60_val}板" + ("·曾连板" if had_2b_60 else ""))
            elif (not is_fade_3a) and atk40_val >= 1:
                hot_tags.append(f"40日放量阳{atk40_val}次")
            if l2_zt_10d >= 3:
                hot_tags.append(f"细分[{r.get('l2','')}]10日{l2_zt_10d}板")
            hot_note = f"·🔥{'+'.join(hot_tags)}" if hot_tags else ""
            picks_by_scene["💎场景3A·尾盘左侧4维(0.5x试错)"].append(_make_row(
                "💎场景3A·尾盘左侧4维(0.5x试错)", "试错档(0.5x)", def_p, now_p * 1.06,
                f"主线[{th}]4维左侧共振{hot_note}：距高深调-{dd20_abs:.1f}%，地量止跌(量比{vr5:.2f}x/承接{k_support*100:.0f}%)",
                core_score=oversold_bonus + hot_attn_total + (1.0 - vr5) * 28.0 + max(0.0, 1.0 - shrink_vs20) * 18.0 + k_support_sc + min(r["avg_amt20_yi"], 20.0) * 0.8 - left_pen,
                elastic_score=oversold_bonus + hot_attn_total + (1.0 - vr5) * 30.0 + max(0.0, 1.0 - shrink_vs20) * 22.0 + k_support_sc - left_pen,
            ))

        # 防坑 2：全市场普涨日，只要显著跑输大盘中位数>=2.5%（无论收绿还是假红滞涨）属资金弃盘，严禁混入缩量低吸池
        is_counter_weak = bool(is_strong_mkt_day and (pct - mkt_med_t) <= -2.5)

        if (
            r["is_s3b_pre"]
            and (not is_counter_weak)
            and (-4.2 <= pct <= 3.2)
            and (vr5 <= 0.92)
            and (now_p >= r["ma10"] * 0.978)
            and (vs_vwap >= -2.0)
        ):
            def_p = max(now_p * 0.96, r["ma10"] * 0.99)
            green_tag = "缩量绿盘洗盘" if pct < 0 else "缩量小阳蓄势"
            picks_by_scene["🌇场景3B·双放量三浪(主力推荐)"].append(_make_row(
                "🌇场景3B·双放量三浪(主力推荐)", "主力标准仓(1.0x)", def_p, now_p * 1.06,
                f"主线[{th}]两波进攻({r['atk_w1']}+{r['atk_w2']}次)底抬高，{green_tag}({pct:+.1f}%/量比{vr5:.2f}x)守MA10",
                core_score=(1.0 - vr5) * 30.0 + k_support_sc + min(r["avg_amt20_yi"], 20.0) - dd20_abs * 1.2 + ret20_clip * 0.6 - soft_pen,
                elastic_score=fresh_zt_bonus + (1.0 - vr5) * 30.0 + k_support_sc - dd20_abs * 1.4 - soft_pen,
            ))

        # 黄金买点：起爆阳线后 1~3 日极度缩量回踩不破起爆底（如 11-19 尾盘）
        ign_open = float(r.get("ign_open", 0.0) or 0.0)
        ign_amt_yi = float(r.get("ign_amt_yi", 0.0) or 0.0)
        ign_shrink = round(amt_yi_now / ign_amt_yi, 2) if (ign_amt_yi > 0 and amt_yi_now > 0) else 1.0
        if (
            r.get("is_ign_pullback_pre")
            and (not is_counter_weak)
            and (-5.0 <= pct <= 2.0)
            and (ign_shrink <= 0.62)
            and (now_p >= ign_open * 0.985)
        ):
            def_p = round(ign_open * 0.985, 2)
            ign_sc = 24.0 + float(r.get("active_gene_score", 0.0)) + (1.0 - ign_shrink) * 32.0 + k_support_sc - soft_pen
            picks_by_scene["🌇场景3B·双放量三浪(主力推荐)"].append(_make_row(
                "🎯活跃池·起爆极度缩量回踩", "主力低吸档(1.0x)", def_p, now_p * 1.075,
                f"起爆缩量回踩[{th}]：{r.get('ign_days', 1)}日前放量起爆(底{ign_open:.2f})，量缩至起爆日{ign_shrink*100:.0f}%({pct:+.1f}%)精准守底",
                core_score=ign_sc + min(r["avg_amt20_yi"], 20.0) * 0.6,
                elastic_score=ign_sc + fresh_zt_bonus,
                tier_label="🔥活跃基因池(涨停/放量)",
            ))

        if (
            r["is_s1b_pre"]
            and (not is_counter_weak)
            and (-3.0 <= pct <= -0.1)
            and (vr5 <= 0.90)
            and (now_p >= r["ma10"] * 0.985)
            and (vs_vwap >= -1.2)
        ):
            def_p = max(now_p * 0.96, r["ma10"] * 0.99)
            picks_by_scene["🌅场景1B·早盘缩量绿盘低吸"].append(_make_row(
                "🌅场景1B·早盘缩量绿盘低吸", "分批低吸", def_p, now_p * 1.06,
                f"主线[{th}]多头趋势缩量回踩({pct:+.1f}%/量比{vr5:.2f}x)守住MA10({r['ma10']})",
                core_score=(1.0 - vr5) * 30.0 + k_support_sc + min(r["avg_amt20_yi"], 20.0) - dd20_abs * 1.2 + ret20_clip * 0.6 - soft_pen,
                elastic_score=fresh_zt_bonus + (1.0 - vr5) * 30.0 + k_support_sc - dd20_abs * 1.4 - soft_pen,
            ))

        if (
            r.get("is_active_pullback_pre")
            and not r["is_s3b_pre"]
            and (not r.get("has_dump_overhead", False))
            and (not is_counter_weak)
            and (-4.0 <= pct <= 3.0)
            and (vr5 <= 0.95)
            and (now_p >= r["ma20"] * 0.98)
            and (vs_vwap >= -2.0)
        ):
            def_p = max(now_p * 0.955, r["ma20"] * 0.99)
            ag_sc = float(r.get("active_gene_score", 0.0)) + (1.0 - vr5) * 28.0 + k_support_sc - soft_pen
            picks_by_scene["🌇场景3B·双放量三浪(主力推荐)"].append(_make_row(
                "🔥活跃池·涨停/放量回踩", "活跃股性档(0.8x)", def_p, now_p * 1.065,
                f"活跃基因[{r['active_gene_tag']}]·主线[{th}]缩量回踩({pct:+.1f}%/量比{vr5:.2f}x)守MA20",
                core_score=ag_sc + min(r["avg_amt20_yi"], 20.0) * 0.8,
                elastic_score=ag_sc + fresh_zt_bonus,
                tier_label="🔥活跃基因池(涨停/放量)",
            ))

    all_raw: list[dict[str, Any]] = []
    for items in picks_by_scene.values():
        all_raw.extend(items)

    final_rows: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    scene_counts: dict[str, int] = {}

    def _clean(it: dict[str, Any]) -> dict[str, Any]:
        rc = {k: v for k, v in it.items() if not k.startswith("_")}
        rc["风格定位"] = "🏛️大中军" if it["_avg20"] >= dyn_core_yi else (f"🚀高弹性·{it['_zt60']}板" if it["_zt60"] > 0 else "🚀高弹性")
        return rc

    for label, key_fn in (
        ("⚡早盘热板·活跃优先", lambda x: (1 if x["_is_active_gene"] else 0, max(x["_core_score"], x["_elastic_score"]))),
        ("🔥活跃基因池(涨停/放量)", lambda x: max(x["_core_score"], x["_elastic_score"])),
        ("📐策略形态池(趋势/低吸)", lambda x: max(x["_core_score"], x["_elastic_score"])),
    ):
        pool = sorted(
            [it for it in all_raw if it["选股分层"] == label and it["symbol"] not in seen_syms],
            key=key_fn,
            reverse=True,
        )
        cnt = 0
        for it in pool:
            if it["symbol"] in seen_syms:
                continue
            seen_syms.add(it["symbol"])
            final_rows.append(_clean(it))
            cnt += 1
            if cnt >= max_per_scene:
                break
        scene_counts[label] = cnt

    return {
        "ok": True,
        "clock": clock,
        "df": pd.DataFrame(final_rows),
        "scene_counts": scene_counts,
        "hot_s2_themes": list(hot_s2_themes.keys()),
    }


def _scan_published_strategy_pit(
    as_of_date: str,
    strategy_id: str,
    top_n: int = 12,
) -> dict[str, Any]:
    """零未来函数版「已发布单策略」历史时点选股（纯主板 10cm，严格仅用 <= as_of_date 数据）."""
    all_st = {s["strategy_id"]: s for s in list_published_strategies()}
    st = all_st.get(strategy_id)
    if not st:
        return {"ok": False, "error": f"未找到策略: {strategy_id}"}

    clock = compute_dynamic_sector_clock(as_of_date=as_of_date)
    params = st["params"]
    family = st["family"]
    globs = _lake_globs()
    con = duckdb.connect()
    con.execute("SET threads TO 8;")

    inst_df = con.execute(
        f"SELECT symbol, MAX(name) AS name FROM read_parquet('{globs['inst']}', hive_partitioning=true) GROUP BY symbol"
    ).df()
    inst_df = inst_df[
        (~inst_df["symbol"].str.endswith(".BJ"))
        & (~inst_df["symbol"].str.startswith(("300", "301", "688")))
        & (~inst_df["name"].fillna("").str.contains("ST|退", case=False, regex=True))
    ].copy()
    valid_syms = set(inst_df["symbol"])
    name_map = dict(zip(inst_df["symbol"], inst_df["name"]))
    unlock_syms = _load_unlock_syms_pit(con, globs, as_of_date)

    bars_all = con.execute(f"""
        SELECT symbol, CAST(trade_date AS VARCHAR) AS dt,
               CAST(open AS DOUBLE) AS open, CAST(high AS DOUBLE) AS high,
               CAST(low AS DOUBLE) AS low, CAST(close AS DOUBLE) AS close,
               CAST(volume AS DOUBLE) AS volume, CAST(amount AS DOUBLE) AS amount
        FROM read_parquet('{globs["bars"]}', hive_partitioning=true)
        WHERE trade_date >= DATE '{as_of_date}' - INTERVAL 110 DAY
          AND trade_date <= DATE '{as_of_date}'
          AND close > 0
        QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
        ORDER BY symbol, trade_date
    """).df()
    bars_all = bars_all[bars_all["symbol"].isin(valid_syms - unlock_syms)].copy()
    if bars_all.empty:
        return {"ok": False, "error": f"本地数据湖在 {as_of_date} 附近无有效数据"}

    min_amt_yi = float(params.get("min_amt_yi", 2.0))
    vol_min = float(params.get("vol_min", 22.0))
    vol_max = float(params.get("vol_max", 62.0))
    max_price = float(params.get("max_price", 120.0))

    rows: list[dict[str, Any]] = []
    for sym, g in bars_all.groupby("symbol", sort=False):
        if str(g["dt"].iloc[-1]) != as_of_date or len(g) < 36:
            continue
        hist = g.iloc[:-1]
        today = g.iloc[-1]

        o = hist["open"].values
        c = hist["close"].values
        h = hist["high"].values
        l = hist["low"].values
        a = hist["amount"].values
        if c[-1] <= 0 or c[-1] > max_price:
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

        now_p = float(today["close"])
        opn_p = float(today["open"])
        hi_p = float(today["high"])
        lo_p = float(today["low"])
        vol_t = float(today["volume"] or 0)
        amt_t = float(today["amount"] or 0)
        vwap = (amt_t / vol_t) if (vol_t > 0 and amt_t > 0) else ((opn_p + hi_p + lo_p + now_p) / 4.0)
        pct = round((now_p / c[-1] - 1.0) * 100.0, 2)
        open_pct = round((opn_p / c[-1] - 1.0) * 100.0, 2)
        vs_vwap = round((now_p / vwap - 1.0) * 100.0, 2) if vwap > 0 else 0.0
        vr5 = round((amt_t / 1e8) / avg_amt5_yi, 2) if avg_amt5_yi > 0 else 1.0

        d_now = now_p - c[-1]
        ng = avg_g * (5 / 6) + max(d_now, 0.0) * (1 / 6)
        nl = avg_l * (5 / 6) + max(-d_now, 0.0) * (1 / 6)
        rsi6 = round(100.0 - 100.0 / (1.0 + ng / nl), 1) if nl > 0 else 100.0
        vs_boll = round((now_p / boll_dn - 1.0) * 100.0, 2) if boll_dn > 0 else 0.0

        pct_min = float(params.get("pct_min", -5.0))
        pct_max = float(params.get("pct_max", 4.5))
        if not (pct_min <= pct <= pct_max):
            continue

        matched = False
        score = 0.0
        reason = ""
        if family == "oversold":
            if rsi6 <= float(params.get("rsi6_max", 20.0)) and vs_boll <= float(params.get("vs_boll_max", 2.0)):
                matched = True
                score = -rsi6 * 2.0 - vs_boll
                reason = f"冰点超跌：RSI6={rsi6:.1f}，距布林下轨{vs_boll:+.1f}%，5日均额{avg_amt5_yi:.1f}亿"
        elif family == "trend_pullback":
            if (
                ma20 > ma60
                and now_p >= ma20 * 0.98
                and pos60 <= float(params.get("pos60_max", 82.0))
                and vs_vwap >= float(params.get("vs_vwap_min", 0.0))
            ):
                matched = True
                score = vs_vwap * 5.0 + min(avg_amt5_yi, 20.0) - abs(now_p / ma20 - 1.0) * 100.0
                reason = f"多头回踩：MA20({ma20:.2f})>MA60({ma60:.2f})，站稳均价({vs_vwap:+.2f}%)，60日位{pos60:.0f}%"
        elif family == "wave3_pullback":
            avg_amt20 = float(np.mean(a[-21:-1])) if len(a) >= 21 else float(np.mean(a))
            atk_w1, atk_w2 = 0, 0
            if len(c) >= 24 and avg_amt20 > 0:
                for k in range(len(c) - 22, len(c) - 7):
                    if c[k - 1] > 0 and (
                        c[k] >= round(c[k - 1] * 1.10, 2) - 0.005
                        or ((c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20 * 1.4)
                    ):
                        atk_w1 += 1
                for k in range(len(c) - 6, len(c) - 1):
                    if c[k - 1] > 0 and (
                        c[k] >= round(c[k - 1] * 1.10, 2) - 0.005
                        or ((c[k] / c[k - 1] - 1.0) * 100.0 >= 4.5 and c[k] > o[k] and a[k] >= avg_amt20 * 1.4)
                    ):
                        atk_w2 += 1
            low_w1 = float(np.min(l[-18:-6])) if len(l) >= 18 else float(np.min(l))
            low_w2 = float(np.min(l[-3:]))
            if (
                atk_w1 >= 1 and atk_w2 >= 1 and low_w2 >= low_w1 * 1.01
                and now_p >= ma10 * 0.985 and ma20 >= ma60 * 0.98 and ret20_pct <= 28.0
                and vr5 <= float(params.get("vol_ratio_max", 0.80))
                and vs_vwap >= float(params.get("vs_vwap_min", -1.5))
            ):
                matched = True
                score = pos60 * 0.5 + (1.0 - vr5) * 30.0
                reason = f"双放量三浪：两波进攻({atk_w1}+{atk_w2}次)且底抬高，缩量回踩(量比{vr5:.2f}x)守MA10"
        elif family == "monster_rebound":
            prev_ret = (c[-1] / c[-2] - 1.0) * 100.0 if len(c) >= 2 else 0.0
            zt_flags = [(c[k - 1] > 0 and c[k] >= round(c[k - 1] * 1.10, 2) - 0.005) for k in range(len(c) - 5, len(c))]
            if (
                sum(zt_flags) >= 2 and (not zt_flags[-1]) and zt_flags[-2]
                and float(params.get("prev_ret_min", -8.0)) <= prev_ret <= float(params.get("prev_ret_max", -0.5))
                and c[-1] >= ma5 * 0.995
                and float(params.get("open_pct_min", 1.0)) <= open_pct <= float(params.get("open_pct_max", 5.0))
            ):
                matched = True
                score = avg_amt5_yi * 10.0 + open_pct
                reason = f"轨道B妖股弱转强：5日{sum(zt_flags)}板+T-1首阴({prev_ret:+.1f}%)，T日高开{open_pct:+.1f}%"
        else:
            # stealth 温和吸筹（无逐笔外盘时用收阳+站稳均价+实体承接替代，零未来函数）
            body_ratio = (now_p - lo_p) / (hi_p - lo_p) if hi_p > lo_p else 0.5
            if pos60 <= float(params.get("pos60_max", 58.0)) and vs_vwap >= float(params.get("vs_vwap_min", 0.2)) and body_ratio >= 0.55:
                matched = True
                score = vs_vwap * 8.0 + body_ratio * 20.0 + min(avg_amt5_yi, 20.0)
                reason = f"低位暗线吸筹：60日位{pos60:.0f}%，涨幅克制({pct:+.1f}%)，站稳均价({vs_vwap:+.2f}%)"

        if matched:
            def_px = round(lo_p * 0.995, 2) if lo_p > 0 else round(now_p * 0.96, 2)
            tp1_px = round(now_p * (1.08 if family == "monster_rebound" else 1.05), 2)
            rows.append({
                "选股分层": st["name"],
                "买入场景": st["name"],
                "symbol": sym,
                "name": name_map.get(sym, sym),
                "T日收盘": round(now_p, 2),
                "T日涨跌(%)": pct,
                "T日量比": vr5,
                "分时均价": round(vwap, 2),
                "建议防守位": def_px,
                "第一止盈位": tp1_px,
                "RSI6": rsi6,
                "60日位置(%)": round(pos60, 1),
                "选股理由": reason,
                "_score": score,
            })

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.sort_values("_score", ascending=False).head(int(top_n)).drop(columns=["_score"]).reset_index(drop=True)

    return {
        "ok": True,
        "clock": clock if clock.get("ok") else {},
        "strategy": st,
        "df": out_df,
        "scene_counts": {st["name"]: len(out_df)},
    }


def _evaluate_forward_performance(
    df: pd.DataFrame,
    as_of_date: str,
    buy_mode: str = "t_close",
    cost_pct: float = 0.25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """后验开卷验证层（严格独立于选股之后，使用后复权因子消除分红除权失真）."""
    if df.empty:
        return df, {"total": 0, "tradable": 0, "has_future": False}

    globs = _lake_globs()
    adj_glob = (_lake_root() / "meta" / "adj_factors_cache" / "*.parquet").as_posix()
    syms = df["symbol"].astype(str).unique().tolist()
    syms_sql = ",".join(f"'{s}'" for s in syms)

    con = duckdb.connect()
    # 拉取选中股票在 T 日及之后最多 8 个交易日行情 + 复权因子
    fwd_df = con.execute(f"""
        WITH adj AS (
            SELECT
                regexp_extract(filename, '([0-9]{{6}})_([A-Z]{{2}})_hfq\\.parquet$', 1) || '.' ||
                regexp_extract(filename, '([0-9]{{6}})_([A-Z]{{2}})_hfq\\.parquet$', 2) AS symbol,
                CAST(trade_date AS DATE) AS adj_date,
                CAST(factor AS DOUBLE) AS factor
            FROM read_parquet('{adj_glob}', filename=true)
            WHERE regexp_matches(filename, '[0-9]{{6}}_[A-Z]{{2}}_hfq\\.parquet$')
        ),
        raw AS (
            SELECT symbol, CAST(trade_date AS DATE) AS dt,
                   CAST(open AS DOUBLE) AS raw_open, CAST(high AS DOUBLE) AS raw_high,
                   CAST(low AS DOUBLE) AS raw_low, CAST(close AS DOUBLE) AS raw_close,
                   CAST(amount AS DOUBLE) AS amount
            FROM read_parquet('{globs["bars"]}', hive_partitioning=true)
            WHERE symbol IN ({syms_sql})
              AND trade_date >= DATE '{as_of_date}'
              AND trade_date <= DATE '{as_of_date}' + INTERVAL 25 DAY
              AND close > 0
            QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
        ),
        joined AS (
            SELECT r.symbol, CAST(r.dt AS VARCHAR) AS dt,
                   r.raw_open, r.raw_high, r.raw_low, r.raw_close,
                   COALESCE(a.factor, 1.0) AS hfq,
                   row_number() OVER (PARTITION BY r.symbol ORDER BY r.dt) - 1 AS offset_d
            FROM raw r
            ASOF LEFT JOIN adj a ON r.symbol = a.symbol AND r.dt >= a.adj_date
        )
        SELECT * FROM joined WHERE offset_d <= 5 ORDER BY symbol, offset_d
    """).df()

    # 同期沪深300基准（T 日及后 5 日）
    idx_fwd = con.execute(f"""
        SELECT CAST(trade_date AS VARCHAR) AS dt, CAST(close AS DOUBLE) AS close,
               row_number() OVER (ORDER BY trade_date) - 1 AS offset_d
        FROM read_parquet('{globs["idx"]}', hive_partitioning=true)
        WHERE symbol = '000300.SH'
          AND trade_date >= DATE '{as_of_date}'
          AND trade_date <= DATE '{as_of_date}' + INTERVAL 25 DAY
        QUALIFY row_number() OVER (PARTITION BY trade_date ORDER BY close DESC) = 1
        ORDER BY trade_date
        LIMIT 6
    """).df()

    bm_ret: dict[int, float | None] = {1: None, 2: None, 3: None, 5: None}
    # 严格校验基准首日必须等于选股日 T，避免早期 index_bars 缺失导致日期错位对比
    if not idx_fwd.empty and len(idx_fwd) >= 2 and str(idx_fwd.iloc[0]["dt"])[:10] == as_of_date:
        c0 = float(idx_fwd.iloc[0]["close"])
        for k in (1, 2, 3, 5):
            if len(idx_fwd) > k and c0 > 0:
                bm_ret[k] = round((float(idx_fwd.iloc[k]["close"]) / c0 - 1.0) * 100.0, 2)

    by_sym: dict[str, dict[int, dict[str, Any]]] = {}
    for r in fwd_df.to_dict(orient="records"):
        by_sym.setdefault(str(r["symbol"]), {})[int(r["offset_d"])] = r

    eval_cols: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        sym = str(row["symbol"])
        seq = by_sym.get(sym, {})
        d0 = seq.get(0)
        d1 = seq.get(1)
        d2 = seq.get(2)
        d3 = seq.get(3)
        d5 = seq.get(5)

        if not d0 or not d1:
            eval_cols.append({
                "成交状态": "⏳ 无后续交易日",
                "T+1开盘(%)": np.nan,
                "T+1最高(%)": np.nan,
                "T+1收盘(%)": np.nan,
                "T+2最高(%)": np.nan,
                "T+2净收益(%)": np.nan,
                "T+3净收益(%)": np.nan,
                "T+5最高(%)": np.nan,
                "T+5净收益(%)": np.nan,
                "5日最大回撤(%)": np.nan,
                "止盈/止损命中": "—",
                "_tradable": False,
            })
            continue

        # 统一乘以 hfq 转后复权口径算真实涨跌幅
        c0_adj = float(d0["raw_close"]) * float(d0["hfq"])
        o1_adj = float(d1["raw_open"]) * float(d1["hfq"])
        h1_adj = float(d1["raw_high"]) * float(d1["hfq"])
        c1_adj = float(d1["raw_close"]) * float(d1["hfq"])

        # 检测是否一字涨停无法买入
        is_t0_oneword = (
            abs(float(d0["raw_open"]) - float(d0["raw_low"])) < 1e-6
            and abs(float(d0["raw_high"]) - float(d0["raw_close"])) < 1e-6
            and float(row.get("T日涨跌(%)", 0) or 0) >= 9.5
        )
        t1_open_vs_c0 = (o1_adj / c0_adj - 1.0) * 100.0 if c0_adj > 0 else 0.0
        is_t1_oneword = (
            t1_open_vs_c0 >= 9.5
            and abs(float(d1["raw_open"]) - float(d1["raw_low"])) < 1e-6
        )

        if buy_mode == "t1_open":
            entry_adj = o1_adj
            tradable = not is_t1_oneword
            status_txt = "⚠️T+1一字买不进" if is_t1_oneword else "✅T+1开盘成交"
        else:
            entry_adj = c0_adj
            tradable = not is_t0_oneword
            status_txt = "⚠️T日一字买不进" if is_t0_oneword else "✅T日尾盘成交"

        def _ret(px_adj: float | None, deduct_cost: bool = False) -> float:
            if px_adj is None or entry_adj <= 0:
                return np.nan
            v = (px_adj / entry_adj - 1.0) * 100.0
            return round(v - (cost_pct if deduct_cost else 0.0), 2)

        t1_open_r = round(t1_open_vs_c0, 2)
        t1_hi_r = _ret(h1_adj)
        t1_cls_r = _ret(c1_adj, deduct_cost=True)

        t2_hi_r = _ret(float(d2["raw_high"]) * float(d2["hfq"])) if d2 else np.nan
        t2_cls_r = _ret(float(d2["raw_close"]) * float(d2["hfq"]), deduct_cost=True) if d2 else np.nan
        t3_cls_r = _ret(float(d3["raw_close"]) * float(d3["hfq"]), deduct_cost=True) if d3 else np.nan

        # T+1 ~ T+5 内最高冲高、最大回撤、是否摸到第一止盈位或跌破防守位
        future_days = [seq[k] for k in sorted(seq.keys()) if k >= 1]
        hi_all = max(float(x["raw_high"]) * float(x["hfq"]) for x in future_days) if future_days else None
        lo_all = min(float(x["raw_low"]) * float(x["hfq"]) for x in future_days) if future_days else None
        t5_hi_r = _ret(hi_all)
        t5_cls_r = _ret(float(d5["raw_close"]) * float(d5["hfq"]), deduct_cost=True) if d5 else np.nan
        max_dd_r = _ret(lo_all)

        # 按 T 日复权比例折算防守位/止盈位检验触发先后
        def_px = float(row.get("建议防守位", 0) or 0) * float(d0["hfq"])
        tp_px = float(row.get("第一止盈位", 0) or 0) * float(d0["hfq"])
        hit_tag = "➖ 区间震荡"
        for x in future_days:
            xh = float(x["raw_high"]) * float(x["hfq"])
            xl = float(x["raw_low"]) * float(x["hfq"])
            d_idx = int(x["offset_d"])
            hit_tp = tp_px > 0 and xh >= tp_px
            hit_def = def_px > 0 and xl <= def_px
            if hit_tp and hit_def:
                hit_tag = f"⚡ T+{d_idx}双向扫过"
                break
            if hit_tp:
                hit_tag = f"🎯 T+{d_idx}摸到止盈"
                break
            if hit_def:
                hit_tag = f"🛡️ T+{d_idx}触发防守"
                break

        eval_cols.append({
            "成交状态": status_txt,
            "T+1开盘(%)": t1_open_r,
            "T+1最高(%)": t1_hi_r,
            "T+1收盘(%)": t1_cls_r,
            "T+2最高(%)": t2_hi_r,
            "T+2净收益(%)": t2_cls_r,
            "T+3净收益(%)": t3_cls_r,
            "T+5最高(%)": t5_hi_r,
            "T+5净收益(%)": t5_cls_r,
            "5日最大回撤(%)": max_dd_r,
            "止盈/止损命中": hit_tag,
            "_tradable": tradable,
        })

    edf = pd.concat([df.reset_index(drop=True), pd.DataFrame(eval_cols)], axis=1)
    tr = edf[edf["_tradable"] == True].copy()  # noqa: E712

    def _stat_wr(col: str, thresh: float = 0.0) -> float | None:
        s = tr[col].dropna() if col in tr.columns else pd.Series(dtype=float)
        return round(float((s > thresh).mean() * 100.0), 1) if len(s) > 0 else None

    def _stat_avg(col: str) -> float | None:
        s = tr[col].dropna() if col in tr.columns else pd.Series(dtype=float)
        return round(float(s.mean()), 2) if len(s) > 0 else None

    t2_avg = _stat_avg("T+2净收益(%)")
    t5_avg = _stat_avg("T+5净收益(%)")
    summary = {
        "total": int(len(edf)),
        "tradable": int(len(tr)),
        "has_future": bool(len(tr) > 0),
        "t1_wr": _stat_wr("T+1收盘(%)", 0.0),
        "t1_avg": _stat_avg("T+1收盘(%)"),
        "t2_hi15_wr": _stat_wr("T+2最高(%)", 1.5),
        "t2_wr": _stat_wr("T+2净收益(%)", 0.0),
        "t2_avg": t2_avg,
        "t3_avg": _stat_avg("T+3净收益(%)"),
        "t5_wr": _stat_wr("T+5净收益(%)", 0.0),
        "t5_avg": t5_avg,
        "t5_hi_avg": _stat_avg("T+5最高(%)"),
        "max_dd_avg": _stat_avg("5日最大回撤(%)"),
        "bm_t1": bm_ret[1],
        "bm_t2": bm_ret[2],
        "bm_t5": bm_ret[5],
        "alpha_t2": round(t2_avg - bm_ret[2], 2) if (t2_avg is not None and bm_ret[2] is not None) else None,
        "alpha_t5": round(t5_avg - bm_ret[5], 2) if (t5_avg is not None and bm_ret[5] is not None) else None,
    }
    return edf.drop(columns=["_tradable"]), summary


def run_historical_time_machine(
    as_of_date: str,
    mode: str = "v26_three_tier",
    strategy_id: str | None = None,
    max_per_scene: int = 6,
    top_n: int = 12,
    buy_mode: str = "t_close",
    cost_pct: float = 0.25,
    max_stretch_z: float = 1.8,
) -> dict[str, Any]:
    """一键运行历史任意时间点无未来函数选股 + 后续 T+1~T+5 实盘效果开卷验证."""
    resolved_dt = resolve_trade_date(as_of_date)
    if not resolved_dt:
        return {"ok": False, "error": "本地 CNEquity 数据湖未就绪，无法进行历史回测选股"}

    if mode == "published_strategy" and strategy_id:
        res = _scan_published_strategy_pit(resolved_dt, strategy_id=strategy_id, top_n=top_n)
    else:
        res = _scan_v26_three_tier_pit(resolved_dt, max_per_scene=max_per_scene, max_stretch_z=max_stretch_z)

    if not res.get("ok"):
        return res

    raw_df: pd.DataFrame = res.get("df", pd.DataFrame())
    eval_df, perf_summary = _evaluate_forward_performance(
        raw_df,
        as_of_date=resolved_dt,
        buy_mode=buy_mode,
        cost_pct=cost_pct,
    )

    return {
        "ok": True,
        "requested_date": str(as_of_date)[:10],
        "resolved_date": resolved_dt,
        "mode": mode,
        "strategy_id": strategy_id,
        "buy_mode": buy_mode,
        "cost_pct": cost_pct,
        "clock": res.get("clock") or {},
        "scene_counts": res.get("scene_counts") or {},
        "hot_s2_themes": res.get("hot_s2_themes") or [],
        "df": eval_df,
        "perf": perf_summary,
    }


def load_time_machine_kline(
    symbol: str,
    as_of_date: str,
    pre_days: int = 60,
    post_days: int = 20,
) -> dict[str, Any]:
    """读取选股日前 pre_days 根 + 选股日后 post_days 根日 K 线（以 T 日为锚点相对复权，无缝复盘前后走势）."""
    lake = _lake_root()
    if not lake.exists():
        return {"ok": False, "error": "本地数据湖未就绪"}

    sym = str(symbol).strip().upper()
    globs = _lake_globs()
    adj_glob = (lake / "meta" / "adj_factors_cache" / "*.parquet").as_posix()
    con = duckdb.connect()
    try:
        df = con.execute(f"""
            WITH adj AS (
                SELECT
                    regexp_extract(filename, '([0-9]{{6}})_([A-Z]{{2}})_hfq\\.parquet$', 1) || '.' ||
                    regexp_extract(filename, '([0-9]{{6}})_([A-Z]{{2}})_hfq\\.parquet$', 2) AS symbol,
                    CAST(trade_date AS DATE) AS adj_date,
                    CAST(factor AS DOUBLE) AS factor
                FROM read_parquet('{adj_glob}', filename=true)
                WHERE regexp_matches(filename, '[0-9]{{6}}_[A-Z]{{2}}_hfq\\.parquet$')
            ),
            raw AS (
                SELECT symbol, CAST(trade_date AS DATE) AS dt,
                       CAST(open AS DOUBLE) AS open, CAST(high AS DOUBLE) AS high,
                       CAST(low AS DOUBLE) AS low, CAST(close AS DOUBLE) AS close,
                       CAST(amount AS DOUBLE) / 1e8 AS amt_yi
                FROM read_parquet('{globs["bars"]}', hive_partitioning=true)
                WHERE symbol = '{sym}'
                  AND trade_date >= DATE '{as_of_date}' - INTERVAL {int(pre_days * 2 + 120)} DAY
                  AND trade_date <= DATE '{as_of_date}' + INTERVAL {int(post_days * 2 + 25)} DAY
                  AND close > 0
                QUALIFY row_number() OVER (PARTITION BY trade_date ORDER BY amount DESC) = 1
            )
            SELECT CAST(r.dt AS VARCHAR) AS dt,
                   r.open, r.high, r.low, r.close, r.amt_yi,
                   COALESCE(a.factor, 1.0) AS hfq
            FROM raw r
            ASOF LEFT JOIN adj a ON r.symbol = a.symbol AND r.dt >= a.adj_date
            ORDER BY r.dt
        """).df()
    except Exception as exc:
        return {"ok": False, "error": f"读取历史K线失败: {exc}"}

    if df.empty:
        return {"ok": False, "error": f"暂无 {sym} 在 {as_of_date} 附近的日K数据"}

    # 以选股日 T 的复权因子做基准归一化，既保持 T 日真实名义价（与买点/防守/止盈对齐），又消除区间内除权跳空
    sig_mask = df["dt"] <= as_of_date
    if not sig_mask.any():
        return {"ok": False, "error": f"{sym} 在 {as_of_date} 当时尚未上市或无数据"}

    sig_pos = int(df[sig_mask].index[-1])
    base_hfq = float(df.loc[sig_pos, "hfq"] or 1.0)
    scale = df["hfq"] / base_hfq
    for col in ("open", "high", "low", "close"):
        df[col] = df[col] * scale

    df["chg"] = df["close"].pct_change()
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()

    start_i = max(0, sig_pos - int(pre_days))
    end_i = min(len(df), sig_pos + int(post_days) + 1)
    sub = df.iloc[start_i:end_i].reset_index(drop=True)
    sig_dt = str(df.loc[sig_pos, "dt"])
    return {"ok": True, "df": sub, "signal_date": sig_dt}

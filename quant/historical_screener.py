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

    super_hot_themes: set[str] = {
        th for th in active_themes
        if (
            th in elastic_themes
            or float(theme_info_map.get(th, {}).get("_zt_density_10d", 0.0) or 0.0) >= 12.0
            or int(theme_info_map.get(th, {}).get("_zt_10d", 0) or 0) >= 35
        )
    }

    hot_s2_themes: dict[str, dict[str, Any]] = {}
    for th, zt_l in live_zt_by_theme.items():
        zb_c = live_zb_by_theme.get(th, 0)
        zbr = round(zb_c / (len(zt_l) + zb_c) * 100.0, 1) if (len(zt_l) + zb_c) > 0 else 0.0
        is_super = th in super_hot_themes
        if (is_super and len(zt_l) >= 1 and zbr < 40.0) or ((not is_super) and len(zt_l) >= 3 and zbr < 25.0):
            hot_s2_themes[th] = {"zt_cnt": len(zt_l), "zb_rate": zbr, "leaders": zt_l, "is_super_hot": is_super}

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
        h20_arr = h[-20:].tolist() if len(c) >= 20 else h.tolist()
        l20_arr = l[-20:].tolist() if len(c) >= 20 else l.tolist()
        c20_arr = c[-20:].tolist() if len(c) >= 20 else c.tolist()
        amt20_arr = a[-20:].tolist() if len(a) >= 20 else a.tolist()
        is_bear_align = bool(ma5 < ma10 < ma20)

        is_prev_high_zt = bool(zt_flags[-1] and (zt_flags[-2] or stretch_z > 1.2))
        l2_zt_cnt = len(live_zt_by_l2.get(l2_sub, [])) if l2_sub else 0
        has_same_theme_partner = bool(
            sym in co_partner_map and all_sym_to_theme.get(co_partner_map[sym][0]) == th
        )
        is_s2_pre = bool(
            is_track_a_open
            and has_right_liq
            and (not is_prev_high_zt)
            and stretch_z <= eff_max_z
            and c[-1] >= min(ma5, ma20) * 0.95
        )
        is_s1b_pre = bool(
            is_track_a_open and has_right_liq and ma10 >= ma20 * 0.985 and c[-1] >= ma10 * 0.98 and vr5_hist <= 0.95
        )
        is_active_pullback_pre = bool(is_track_a_open and is_active_gene and has_right_liq and c[-1] >= ma20 * 0.975)
        is_ign_pullback_pre = bool(
            is_track_a_open and ign_open > 0 and ign_amt_yi >= 0.80 and (not has_dump_overhead) and c[-1] >= ign_open * 0.985
        )

        # V2.7.1 惯性钓鱼长上影 / 高位放量出货庄股基因检测
        vp_corr20 = 0.0
        if len(c) >= 20 and np.std(c[-20:]) > 1e-8 and np.std(a[-20:]) > 1e-8:
            vp_corr20 = float(-np.corrcoef(c[-20:], a[-20:])[0, 1])
            if np.isnan(vp_corr20):
                vp_corr20 = 0.0
        wick15_cnt = 0
        for k in range(max(0, len(c) - 15), len(c)):
            rng_w = h[k] - l[k]
            if rng_w > 0 and ((h[k] - max(o[k], c[k])) / rng_w) >= 0.55:
                wick15_cnt += 1
        is_fishing_trap = bool(wick15_cnt >= 3 or (vp_corr20 <= -0.45 and pos60 >= 70.0))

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
                "is_bear_align": is_bear_align, "h20_arr": h20_arr, "l20_arr": l20_arr, "c20_arr": c20_arr, "amt20_arr": amt20_arr,
                "ret20": round(ret20, 1), "stretch_z": stretch_z, "dd_from_hi20": round(dd_from_hi20, 1), "pos60": round(pos60, 1),
                "vp_corr20": round(vp_corr20, 2), "wick15_cnt": int(wick15_cnt), "is_fishing_trap": is_fishing_trap,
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

    # 动态两步法 · 第一步：探测 T 日资金正在进攻的 Top 1~2 方向（封板主攻 OR 低开暴力拉回/快速上攻）
    theme_live_stats: dict[str, dict[str, float]] = {}
    _th_pcts: dict[str, list[float]] = {}
    _th_vwap_ok: dict[str, list[int]] = {}
    _th_rebounds: dict[str, list[float]] = {}
    _th_amt_yi: dict[str, float] = {}
    for r0 in candidates:
        sp0 = day_t_snaps.get(r0["symbol"], {})
        np0, pc0, op0, lo0, av0 = sp0.get("close", 0.0), sp0.get("pre_close", 0.0), sp0.get("open", 0.0), sp0.get("low", 0.0), sp0.get("vwap", 0.0)
        am0 = sp0.get("amount", 0.0) / 1e8
        if np0 > 0 and pc0 > 0:
            th0 = r0["theme"]
            _th_pcts.setdefault(th0, []).append((np0 / pc0 - 1.0) * 100.0)
            if av0 > 0:
                _th_vwap_ok.setdefault(th0, []).append(1 if np0 >= av0 * 0.998 else 0)
            base_lo0 = min(op0, lo0) if (op0 > 0 and lo0 > 0) else (lo0 or op0)
            if base_lo0 > 0:
                _th_rebounds.setdefault(th0, []).append(max(0.0, (np0 - base_lo0) / pc0 * 100.0))
            _th_amt_yi[th0] = _th_amt_yi.get(th0, 0.0) + am0

    for th0, plst in _th_pcts.items():
        v_lst = _th_vwap_ok.get(th0) or []
        rb_lst = _th_rebounds.get(th0) or []
        theme_live_stats[th0] = {
            "avg_pct": round(float(np.mean(plst)), 2),
            "vwap_ratio": round(float(np.mean(v_lst)), 2) if v_lst else 0.5,
            "rebound_avg": round(float(np.mean(rb_lst)), 2) if rb_lst else 0.0,
            "amt_live_yi": round(_th_amt_yi.get(th0, 0.0), 1),
            "n_samples": len(plst),
        }

    ranked_attack_themes: list[dict[str, Any]] = []
    for th0 in sorted(target_themes):
        st0 = theme_live_stats.get(th0)
        if not st0 or st0["n_samples"] < 3:
            continue
        ti0 = theme_info_map.get(th0, {})
        zt_c0 = len(live_zt_by_theme.get(th0, []))
        zb_c0 = live_zb_by_theme.get(th0, 0)
        zbr0 = round(zb_c0 / (zt_c0 + zb_c0) * 100.0, 1) if (zt_c0 + zb_c0) > 0 else 0.0
        is_super = th0 in super_hot_themes
        dens10 = float(ti0.get("_zt_density_10d", 0.0) or 0.0)
        avg_p0, vwap_r0, reb0, amt_est0 = st0["avg_pct"], st0["vwap_ratio"], st0["rebound_avg"], st0["amt_live_yi"]

        seal_force = min(zt_c0, 5) * 8.0 * max(0.2, 1.0 - zbr0 / 100.0)
        surge_force = min(reb0, 4.5) * 5.0 + max(vwap_r0 - 0.45, 0.0) * 36.0 + max(avg_p0, -0.5) * 4.5
        heat_force = min(dens10, 30.0) * 0.55 + (6.0 if is_super else 0.0) + min(amt_est0 / 80.0, 6.0)
        atk_score = round(seal_force + surge_force + heat_force, 1)

        is_burst = bool(
            zt_c0 >= (2 if is_super else 3)
            and zbr0 < (35.0 if is_super else 25.0)
            and vwap_r0 >= 0.52
            and avg_p0 >= (0.3 if is_super else 0.6)
        )
        is_rebound_attack = bool(
            vwap_r0 >= 0.58
            and (
                (is_super and reb0 >= 1.8 and (zt_c0 >= 1 or avg_p0 >= 0.3))
                or ((not is_super) and reb0 >= 2.5 and avg_p0 >= 0.8)
            )
        )
        if (is_burst or is_rebound_attack) and atk_score >= 28.0:
            mode_lbl = (
                "🔥封板主攻" if (is_burst and zt_c0 >= 2)
                else ("⚡低开暴力反攻" if reb0 >= 2.2 else "🔄主线资金回流")
            )
            ranked_attack_themes.append({"theme": th0, "mode": mode_lbl, "score": atk_score})

    ranked_attack_themes.sort(key=lambda x: x["score"], reverse=True)
    active_attack_dirs = ranked_attack_themes[:2]
    s2_theme_verdict: dict[str, tuple[bool, str, float]] = {
        d["theme"]: (True, d["mode"], min(22.0, round((d["score"] - 25.0) * 0.6, 1)))
        for d in active_attack_dirs
    }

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
        h20_list = r.get("h20_arr") or []
        l20_list = r.get("l20_arr") or []
        c20_list = r.get("c20_arr") or []
        amt20_list = r.get("amt20_arr") or []
        tot_a20 = float(sum(amt20_list)) if amt20_list else 0.0
        if tot_a20 > 0 and h20_list:
            ov_sum = 0.0
            for hk, lk, ck, am in zip(h20_list, l20_list, c20_list, amt20_list):
                rng_k = hk - lk
                frac_k = min(1.0, max(0.0, (hk - now_p) / rng_k)) if rng_k > 1e-6 else (1.0 if ck > now_p else 0.0)
                ov_sum += am * frac_k
            overhead_ratio = float(ov_sum / tot_a20)
        else:
            overhead_ratio = 0.5
        # 动态两步法 · 第二步：在资金进攻方向内仅守 2 条底线 + 统一性价比排序（与实盘 100% 同步）
        sz_val = float(r.get("stretch_z", 0.0))
        dump_hi_px = float(r.get("dump_bar_high", 0.0) or 0.0)
        live_dump_overhead = bool(dump_hi_px > 0 and now_p < dump_hi_px * 0.995)
        fade_from_hi = round((hi_p - now_p) / pre_c * 100.0, 2) if (hi_p > now_p and pre_c > 0) else 0.0
        base_lo_i = min(opn_p, lo_p) if (opn_p > 0 and lo_p > 0) else (lo_p or opn_p)
        rebound_from_low = round((now_p - base_lo_i) / pre_c * 100.0, 2) if (base_lo_i > 0 and pre_c > 0) else 0.0

        s2_th_ok, s2_th_mode, s2_atk_bonus = s2_theme_verdict.get(th, (False, "", 0.0))

        is_hot_active = bool(
            r.get("is_active_gene", False)
            or int(r.get("zt_60d", 0)) >= 1
            or (sym in co_partner_map and all_sym_to_theme.get(co_partner_map[sym][0]) == th)
        )
        is_nice_shape = bool(
            now_p >= r["ma5"] * 0.998
            and now_p >= r["ma20"] * 0.998
            and float(r.get("ma20_slope5", 0.0)) >= 0.0
            and r["ma20"] >= r["ma60"] * 0.995
            and (not r.get("is_bear_align", False))
            and overhead_ratio <= 0.30
            and (not r.get("is_fishing_trap", False))
        )
        base1_fund_holding = bool(
            (0.0 <= pct <= 6.0)
            and (pct >= 0.3 or rebound_from_low >= 3.0)
            and (vs_vwap >= 0.0)
            and (fade_from_hi <= 1.8)
            and (now_p >= opn_p * 0.998)
            and (vr5 >= 1.05 or rebound_from_low >= 2.5)
        )
        base2_clean_support = bool(
            (now_p >= min(r["ma5"], r["ma20"]) * 0.995)
            and (overhead_ratio <= 0.55)
            and (not live_dump_overhead)
            and (is_hot_active or is_nice_shape)
        )

        if r["is_s2_pre"] and s2_th_ok and base1_fund_holding and base2_clean_support:
            partner_note = ""
            partner_bonus = 0.0
            if sym in co_partner_map and all_sym_to_theme.get(co_partner_map[sym][0]) == th:
                ld_sym, co_cnt = co_partner_map[sym]
                ld_name = sym_to_name.get(ld_sym, ld_sym)
                partner_note = f"·同板{ld_name}{co_cnt}次"
                partner_bonus = 18.0 + co_cnt * 4.0
            l2_boost = 10.0 if r.get("l2_zt_cnt", 0) >= 1 else 0.0
            gene_boost = (14.0 + min(float(r.get("active_gene_score", 0.0)), 24.0)) if r.get("is_active_gene") else (8.0 if int(r.get("zt_60d", 0)) >= 1 else 0.0)
            qual_tag = "🔥活跃+📈形态" if (is_hot_active and is_nice_shape) else ("🔥活跃股性" if is_hot_active else "📈形态漂亮")
            attack_sc = min(vr5, 4.0) * 5.0 + min(max(rebound_from_low, 0.0), 5.0) * 3.5 + min(max(vs_vwap, 0.0), 3.0) * 3.0
            value_sc = (1.0 - overhead_ratio) * 22.0 + max(0.0, 16.0 - abs(sz_val - 0.65) * 10.0) + (8.0 if (is_hot_active and is_nice_shape) else 0.0)
            fish_pen = 18.0 if r.get("is_fishing_trap", False) else 0.0
            fish_tag = "⚠️惯性长上影 " if fish_pen > 0 else ""
            def_p = max(avg_p * 0.985, min(r["ma5"], r["ma20"]) * 0.99, now_p * 0.96)
            th_st_cur = theme_live_stats.get(th, {})
            atk_style = f"低开拉回+{rebound_from_low:.1f}%" if open_pct < -0.5 else f"进攻量比{vr5:.2f}x"
            picks_by_scene["⚡场景2·早盘板块共振(控高)"].append(_make_row(
                "⚡场景2·动态资金进攻(看高做低)", "观察/轻仓跟风", def_p, now_p * 1.06,
                f"{fish_tag}{s2_th_mode}[{th}](均涨{th_st_cur.get('avg_pct',0):+.1f}%)·[{qual_tag}]：{atk_style}，站均价{vs_vwap:+.1f}%/回落{fade_from_hi:.1f}%，套牢{overhead_ratio*100:.0f}%/Z={sz_val:.2f}{partner_note}",
                core_score=s2_atk_bonus + l2_boost + gene_boost + partner_bonus + attack_sc + value_sc + min(r["avg_amt20_yi"], 25.0) * 0.5 - soft_pen * 1.2 - fish_pen,
                elastic_score=s2_atk_bonus + l2_boost + gene_boost + partner_bonus + attack_sc + value_sc + fresh_zt_bonus - soft_pen * 1.2 - fish_pen,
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


def _scan_mode1_v2_pit(
    as_of_date: str,
    top_n: int = 8,
    max_per_tag: int = 3,
    max_per_theme: int = 2,
    max_dragon: int = 6,
    max_bign_radar: int = 10,
    max_stretch_z: float = 1.5,
) -> dict[str, Any]:
    """严格无未来函数（PIT）：历史任意日期运行「新版模式一 V2.8.5（含双层冰点 + 顶级📈大N拐头〔>=75分〕+ 独立📈大N雷达池 Top 10 + 🐉妖股弱转强）」."""
    from monitor.sector_clock import (
        _build_theme_heat_pct_map,
        _calc_bear_overhead_ratio_20,
        _calc_overhead_ratio_20,
        _compute_adaptive_bign_features,
    )

    clock = compute_dynamic_sector_clock(as_of_date=as_of_date)
    if not clock.get("ok"):
        return clock

    full_theme_df = build_standard_theme_map()
    full_theme_df = full_theme_df[
        (~full_theme_df["symbol"].str.startswith(("300", "301", "688", "689")))
        & (~full_theme_df["symbol"].str.endswith(".BJ"))
    ].copy()
    full_theme_df = full_theme_df[
        ~full_theme_df["name"].astype(str).str.upper().str.contains("ST|退", regex=True, na=False)
    ].copy()
    if full_theme_df.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "dragon_df": pd.DataFrame(), "scene_counts": {}}

    globs = _lake_globs()
    con = duckdb.connect()
    con.execute("SET threads TO 8;")
    con.register("m1_pit_tm", full_theme_df[["symbol", "name", "theme", "l2"]])

    # 30日大额解禁硬排雷（严格基于 as_of_date）
    unlock_syms: set[str] = set()
    try:
        udf = con.execute(f"""
            SELECT symbol, unlock_ratio
            FROM read_parquet('{globs["unlock"]}', hive_partitioning=true)
            WHERE unlock_date >= DATE '{as_of_date}' AND unlock_date <= DATE '{as_of_date}' + INTERVAL 30 DAY
        """).df()
        for r in udf.to_dict(orient="records"):
            rat = float(r.get("unlock_ratio") or 0)
            rat_pct = rat * 100.0 if 0 < rat < 0.5 else rat
            if rat_pct >= 1.0:
                unlock_syms.add(str(r["symbol"]))
    except Exception:
        pass

    bars = con.execute(f"""
        SELECT d.symbol, tm.name, tm.theme, COALESCE(tm.l2, '') AS l2,
               CAST(d.trade_date AS VARCHAR) AS dt,
               CAST(d.open AS DOUBLE) AS open, CAST(d.high AS DOUBLE) AS high,
               CAST(d.low AS DOUBLE) AS low, CAST(d.close AS DOUBLE) AS close,
               CAST(d.amount AS DOUBLE) AS amount
        FROM read_parquet('{globs["bars"]}', hive_partitioning=true) d
        INNER JOIN m1_pit_tm tm ON d.symbol = tm.symbol
        WHERE d.trade_date >= DATE '{as_of_date}' - INTERVAL 115 DAY
          AND d.trade_date <= DATE '{as_of_date}'
          AND d.close > 0 AND d.amount > 0
        QUALIFY row_number() OVER (PARTITION BY d.symbol, d.trade_date ORDER BY d.amount DESC) = 1
        ORDER BY d.symbol, d.trade_date
    """).df()
    if bars.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "dragon_df": pd.DataFrame(), "scene_counts": {}}

    last_day_df = bars[bars["dt"] == as_of_date]
    mkt_up_ratio = float((last_day_df["close"] > last_day_df["open"]).mean() * 100.0) if not last_day_df.empty else 50.0

    feats: list[dict[str, Any]] = []
    for sym, g in bars.groupby("symbol", sort=False):
        if sym in unlock_syms or len(g) < 25 or str(g["dt"].iloc[-1]) != as_of_date:
            continue
        c = g["close"].values
        o = g["open"].values
        h = g["high"].values
        l = g["low"].values
        amt_yi = g["amount"].values / 1e8
        n = len(c)
        c_now, o_now, h_now, l_now = float(c[-1]), float(o[-1]), float(h[-1]), float(l[-1])
        pre_c = float(c[-2])
        if c_now < 3.0 or pre_c <= 0:
            continue

        amt20 = float(np.mean(amt_yi[-20:]))
        amt5 = float(np.mean(amt_yi[-5:]))
        if amt20 < 1.2 or amt5 < 1.0:
            continue

        ret1 = (c_now / pre_c - 1.0) * 100.0
        zt_px = round(pre_c * 1.10, 2) - 0.005
        dt_px = round(pre_c * 0.90, 2) + 0.005
        if c_now >= zt_px or c_now <= dt_px:
            continue

        ma5 = float(np.mean(c[-5:]))
        ma10 = float(np.mean(c[-10:]))
        ma20 = float(np.mean(c[-20:]))
        ma60 = float(np.mean(c[-60:])) if n >= 60 else ma20
        ma20_lag3 = float(np.mean(c[-23:-3])) if n >= 23 else ma20
        ma20_slope = (ma20 / ma20_lag3 - 1.0) * 100.0 if ma20_lag3 > 0 else 0.0
        amt5_prev = float(np.mean(amt_yi[-6:-1])) if n >= 6 else amt5
        vr5 = float(amt_yi[-1] / max(amt5_prev, 1e-6))

        pre_arr = np.roll(c, 1)
        pre_arr[0] = c[0]
        tr = np.maximum(h - l, np.maximum(np.abs(h - pre_arr), np.abs(l - pre_arr)))
        tr_pct = tr / np.maximum(pre_arr, 1e-6)
        atr5_pct = float(np.mean(tr_pct[-5:]))
        atr20_pct = float(np.mean(tr_pct[-20:]))
        atr14 = float(np.mean(tr[-14:]))
        std20 = float(np.std(c[-20:], ddof=1))
        ret5 = (c_now / float(c[-6]) - 1.0) * 100.0 if n >= 6 else 0.0
        ret20 = (c_now / float(c[-21]) - 1.0) * 100.0 if n >= 21 else 0.0
        atr_pct14 = atr14 / max(c_now, 1e-6) * 100.0
        z_atr = (c_now - ma20) / max(atr14 * 1.5, 1e-6)
        z_bb = (c_now - ma20) / max(std20, 1e-6)
        z_m5 = ret5 / max(atr_pct14 * np.sqrt(5.0), 0.5)
        stretch_z = float(0.45 * z_atr + 0.30 * z_bb + 0.25 * z_m5)

        h60 = float(np.max(h[-60:])) if n >= 20 else float(np.max(h))
        l60 = float(np.min(l[-60:])) if n >= 20 else float(np.min(l))
        pos60 = (c_now - l60) / max(h60 - l60, 1e-6) * 100.0
        h120 = float(np.max(h[-120:])) if n >= 20 else h60
        l120 = float(np.min(l[-120:])) if n >= 20 else l60
        pos120 = (c_now - l120) / max(h120 - l120, 1e-6) * 100.0
        lo5 = float(np.min(l[-5:]))
        lo20 = float(np.min(l[-20:]))
        h20 = float(np.max(h[-20:]))
        dd20 = (c_now / max(h20, 1e-6) - 1.0) * 100.0
        left_ice_score = float(
            0.45 * (-z_bb)
            + 0.35 * (-(ret5 / 100.0) / max(atr20_pct * np.sqrt(5.0), 0.005))
            + 0.20 * (-(ret1 / 100.0) / max(atr20_pct, 0.005))
        )
        is_vol_bot_raw = bool(
            pos120 <= 25.0
            and ret20 <= -10.0
            and (atr5_pct / max(atr20_pct, 0.005)) <= 0.65
            and (amt5 / max(amt20, 1e-6)) <= 0.60
            and lo5 >= lo20 * 1.005
        )

        rets_all = (c / np.maximum(pre_arr, 1e-6) - 1.0) * 100.0
        zt_flags = (c >= np.round(pre_arr * 1.10, 2) - 0.005).astype(int)
        zt_flags[0] = 0
        zt60 = int(np.sum(zt_flags[-60:]))
        zt10 = int(np.sum(zt_flags[-10:]))
        zt5 = int(np.sum(zt_flags[-5:]))
        prev3_zt = int(np.sum(zt_flags[-4:-1])) if n >= 4 else 0
        had_2b_15 = bool(np.any((zt_flags[-15:] == 1) & (np.roll(zt_flags[-15:], 1) == 1))) if n >= 16 else False
        is_true_fade = bool(had_2b_15 and dd20 <= -14.0 and ret5 <= -8.0)

        amt20_base = max(amt20, 1e-6)
        atk_flags = ((rets_all >= 4.0) & (amt_yi >= amt20_base * 1.8) & (c >= o)).astype(int)
        atk40 = int(np.sum(atk_flags[-40:]))
        atk15 = int(np.sum(atk_flags[-15:]))

        rng = np.maximum(h - l, 1e-6)
        amp_all = rng / np.maximum(pre_arr, 1e-6) * 100.0
        up_wick = (h - np.maximum(o, c)) / rng
        lo_wick = (np.minimum(o, c) - l) / rng
        wick15_cnt = int(np.sum((up_wick[-15:] >= 0.55) & (amp_all[-15:] >= 3.0)))

        has_dump = False
        for k in range(max(1, n - 7), n):
            op_k = (o[k] / max(c[k - 1], 1e-6) - 1.0) * 100.0
            r_k = rets_all[k]
            vr_k = amt_yi[k] / amt20_base
            if (r_k <= -4.5 and c[k] < o[k] and vr_k >= 1.5) or (op_k >= 3.0 and c[k] < o[k] * 0.96 and vr_k >= 1.8):
                if c_now < h[k] * 0.995:
                    has_dump = True
                    break

        overhead20 = _calc_overhead_ratio_20(h[-21:-1], l[-21:-1], c[-21:-1], amt_yi[-21:-1], c_now) * 100.0
        bear_ov20 = _calc_bear_overhead_ratio_20(o[-21:-1], h[-21:-1], l[-21:-1], c[-21:-1], amt_yi[-21:-1], c_now) * 100.0
        amt_max10 = float(np.max(amt_yi[-10:])) if n >= 10 else float(np.max(amt_yi))
        dryup_ratio = float(amt_yi[-1] / max(amt_max10, 1e-6))
        is_wyckoff_washout = bool(bear_ov20 <= 35.0 and dryup_ratio <= 0.45)

        f_vol_shrink = -(amt5 / amt20_base)
        c20_s = c[-20:]
        a20_s = amt_yi[-20:]
        f_vp_corr = -float(np.corrcoef(c20_s, a20_s)[0, 1]) if (np.std(c20_s) > 1e-9 and np.std(a20_s) > 1e-9) else 0.0
        r20_s = rets_all[-20:]
        ret_amt_corr = float(np.corrcoef(r20_s, a20_s)[0, 1]) if (np.std(r20_s) > 1e-9 and np.std(a20_s) > 1e-9) else 0.0
        is_fishing_trap = bool(wick15_cnt >= 3 or (ret_amt_corr <= -0.45 and pos60 >= 70.0))

        f_signed_amt = -float(np.sum(np.sign(r20_s) * a20_s)) / (amt20_base * 20.0)
        body_pct = abs(c_now - o_now) / max(pre_c, 1e-6)
        f_vsa = float(np.log(max(amt_yi[-1] / amt20_base, 0.05) / (body_pct + 0.006)) * (0.5 - pos60 / 100.0))

        amp5 = float(np.mean(amp_all[-5:]))
        amp20 = float(np.mean(amp_all[-20:]))
        vol_compress = amp5 / max(amp20, 0.5)
        k_support = (1.0 if (lo_wick[-1] >= 0.35 and c_now >= ma20 * 0.98) else 0.0) + (
            1.0 if (-2.5 <= ret1 <= 2.0 and vr5 <= 0.85) else 0.0
        )
        is_falling_bar = bool(c_now < o_now and ret1 <= -1.2 and l_now < float(l[-2]))
        bign_info = _compute_adaptive_bign_features(
            o=o, h=h, l=l, c=c, amt_yi=amt_yi, rets_all=rets_all, tr=tr, zt_flags=zt_flags,
            bear_ov20=bear_ov20, pos60=pos60, is_true_fade=is_true_fade,
            has_dump=has_dump, is_fishing_trap=is_fishing_trap,
        )

        feats.append({
            "symbol": sym, "name": str(g["name"].iloc[-1]), "theme": str(g["theme"].iloc[-1]),
            "last_close": c_now, "last_open": o_now, "last_low": l_now, "is_falling_bar": is_falling_bar,
            "ret1": round(ret1, 2), "ret5": round(ret5, 2),
            "ma5": round(ma5, 2), "ma10": round(ma10, 2), "ma20": round(ma20, 2), "ma60": round(ma60, 2),
            "ma20_slope": round(ma20_slope, 2), "amt5": round(amt5, 2), "amt20": round(amt20, 2),
            "vr5": round(vr5, 2), "stretch_z": round(stretch_z, 2), "pos60": round(pos60, 1), "dd20": round(dd20, 1),
            "overhead20": round(overhead20, 1), "bear_ov20": round(bear_ov20, 1),
            "dryup_ratio": round(dryup_ratio, 2), "is_wyckoff_washout": is_wyckoff_washout,
            "zt60": zt60, "zt10": zt10, "zt5": zt5, "prev3_zt": prev3_zt, "atk40": atk40, "atk15": atk15,
            "is_true_fade": is_true_fade, "has_dump": has_dump, "is_fishing_trap": is_fishing_trap,
            "vol_compress": round(vol_compress, 2), "k_support": k_support,
            "left_ice_score": round(left_ice_score, 2), "is_vol_bot_raw": is_vol_bot_raw,
            "f_vol_shrink": f_vol_shrink, "f_vp_corr": f_vp_corr, "f_signed_amt": f_signed_amt, "f_vsa": f_vsa,
            **bign_info,
        })

    if not feats:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "bign_radar_df": pd.DataFrame(), "dragon_df": pd.DataFrame(), "scene_counts": {}}

    fdf = pd.DataFrame(feats)
    fdf["rk_shrink"] = fdf["f_vol_shrink"].rank(pct=True) * 100.0
    fdf["rk_vpcorr"] = fdf["f_vp_corr"].rank(pct=True) * 100.0
    fdf["rk_signed"] = fdf["f_signed_amt"].rank(pct=True) * 100.0
    fdf["rk_vsa"] = fdf["f_vsa"].rank(pct=True) * 100.0
    fdf["vp_golden"] = 0.55 * fdf["rk_shrink"] + 0.45 * fdf["rk_vpcorr"]

    fdf["dim_vp"] = ((0.50 * fdf["vp_golden"] + 0.28 * fdf["rk_signed"] + 0.22 * fdf["rk_vsa"]) * 0.60).round(1)
    s_vr = np.clip((1.15 - fdf["vr5"]) / 0.70, 0.0, 1.0) * 10.0
    s_ma = ((fdf["ma20"] >= fdf["ma60"]).astype(float) * 4.5 + (fdf["ma20_slope"] >= 0).astype(float) * 3.5)
    s_k = np.clip(fdf["k_support"] / 2.0, 0.0, 1.0) * 7.0
    fdf["dim_shape"] = (s_vr + s_ma + s_k).round(1)
    s_ov = np.clip((45.0 - fdf["bear_ov20"]) / 45.0, 0.0, 1.0) * 6.0
    s_pos = np.clip((80.0 - fdf["pos60"]) / 60.0, 0.0, 1.0) * 4.0
    s_mem = np.where((fdf["pos60"] <= 65.0) & ((fdf["zt60"] >= 1) | (fdf["atk40"] >= 2)), 2.0, 0.0)
    s_wash = np.where(fdf["is_wyckoff_washout"], 3.0, 0.0)
    fdf["dim_chip"] = (s_ov + s_pos + s_mem + s_wash).round(1)
    pen = (
        np.where(fdf["zt10"] >= 2, 10.0, 0.0)
        + np.where((mkt_up_ratio >= 70.0) & (fdf["ret1"] < 0), 6.0, 0.0)
        + np.where(fdf["bear_ov20"] > 45.0, 5.0, 0.0)
    )
    fdf["static_score"] = (fdf["dim_vp"] + fdf["dim_shape"] + fdf["dim_chip"] - pen).round(1)

    clk_df_pit: pd.DataFrame = clock.get("clock_df", pd.DataFrame())
    left_4d_themes: set[str] = (
        set(clk_df_pit[(clk_df_pit["_is_active"]) & (clk_df_pit["_dim_score"] == 4)]["主线板块"].tolist())
        if (clk_df_pit is not None and not clk_df_pit.empty and "_dim_score" in clk_df_pit.columns)
        else set()
    )

    not_bear = ~((fdf["last_close"] < fdf["ma20"]) & (fdf["ma20"] < fdf["ma60"]) & (fdf["ma20_slope"] < -0.3))
    m_active = (
        ((fdf["zt60"] >= 1) | (fdf["atk15"] >= 1))
        & (fdf["zt5"] == 0)
        & (~fdf["is_true_fade"]) & (~fdf["has_dump"]) & (~fdf["is_fishing_trap"])
        & (fdf["ret1"].between(-3.5, 3.5))
        & (fdf["vr5"] <= 1.05)
        & (fdf["last_close"] >= fdf["ma20"] * 0.985)
        & (fdf["stretch_z"].between(-0.8, max_stretch_z))
        & (fdf["pos60"] <= 82.0)
    )
    m_trend = (
        (~m_active) & not_bear
        & (fdf["ma20"] >= fdf["ma60"]) & (fdf["ma20_slope"] >= 0.0)
        & (fdf["last_close"] >= fdf["ma20"] * 0.99)
        & (fdf["ret1"].between(-3.0, 3.5))
        & (fdf["vr5"] <= 1.05)
        & (fdf["bear_ov20"] <= 30.0)
        & (fdf["stretch_z"].between(-0.4, max_stretch_z))
        & (~fdf["has_dump"]) & (~fdf["is_fishing_trap"])
    )
    # V2.8.3 双层个股冰点：❄️超级共振冰点(+5分高优) + 💎板块4维冰点(+3热点/+4双冰点) + 🧊低位缩量底(熊市防追高兜底)
    ice20_cnt = int((fdf["left_ice_score"] >= 2.0).sum())
    vbot_cnt = int(fdf["is_vol_bot_raw"].sum())
    is_sharp_ice_res = (fdf["left_ice_score"] >= 2.3) & (ice20_cnt >= 10)
    is_vbot_ice_res = fdf["is_vol_bot_raw"] & (vbot_cnt >= 15)
    m_res_ice = (
        (~m_active) & (~m_trend)
        & (is_sharp_ice_res | is_vbot_ice_res)
        & (~fdf["is_true_fade"]) & (~fdf["has_dump"]) & (~fdf["is_fishing_trap"])
        & (fdf["amt20"] >= 1.5)
    )
    m_sector_ice = (
        (~m_active) & (~m_trend)
        & fdf["theme"].isin(left_4d_themes)
        & (fdf["pos60"] <= 55.0)
        & (fdf["dd20"] <= -8.0)
        & (fdf["vr5"] <= 0.90)
        & (fdf["ret1"].between(-3.0, 2.5))
        & (~fdf["is_true_fade"]) & (~fdf["has_dump"]) & (~fdf["is_fishing_trap"])
        & (fdf["amt20"] >= 1.2)
    )
    is_sharp_low = (fdf["ret5"] <= -7.5) & (fdf["ret1"].between(-2.5, 2.5)) & (fdf["vr5"] <= 0.85) & (fdf["pos60"] <= 40.0)
    is_comp_low = (fdf["pos60"] <= 30.0) & (fdf["vol_compress"] <= 0.70) & (fdf["vr5"] <= 0.80) & (fdf["ret1"].between(-2.0, 2.0))
    m_low_comp = (
        (~m_active) & (~m_trend) & (~m_res_ice) & (~m_sector_ice)
        & (is_sharp_low | is_comp_low)
        & (~fdf["is_true_fade"]) & (~fdf["has_dump"]) & (~fdf["is_fishing_trap"]) & (~fdf["is_falling_bar"])
        & (fdf["amt20"] >= 1.5)
    )
    fdf["is_dual_ice"] = m_sector_ice & m_res_ice
    sec_hot_mem = m_sector_ice & ((fdf["zt60"] >= 1) | (fdf["atk40"] >= 1))
    theme_heat_map = _build_theme_heat_pct_map(clock)
    fdf["theme_heat_pct"] = fdf["theme"].map(lambda x: theme_heat_map.get(str(x), 50.0))
    fdf["bign_score"] = (fdf["bign_s_base"] + 0.25 * fdf["theme_heat_pct"]).round(1)
    m_bign_top = (
        (~m_active) & (~m_trend) & (~m_sector_ice) & (~m_res_ice) & (~m_low_comp)
        & fdf["is_bign_turn"]
        & (fdf["bign_score"] >= 75.0)
    )
    fdf["static_score"] = (
        fdf["static_score"]
        + np.where(m_res_ice, 5.0, 0.0)
        + np.where(sec_hot_mem, 3.0, 0.0)
        + np.where(fdf["is_dual_ice"], 4.0, 0.0)
        + np.where(m_bign_top, 8.0 + (fdf["bign_score"] - 75.0) * 0.30, 0.0)
    ).round(1)
    m_dragon = (
        (fdf["prev3_zt"] >= 1)
        & (fdf["last_close"] < fdf["last_open"])
        & (fdf["vr5"] >= 1.25)
        & (fdf["ret1"].between(-6.5, 2.0))
        & (fdf["last_close"] >= fdf["ma20"] * 0.98)
        & (fdf["pos60"] <= 88.0)
        & (~fdf["is_true_fade"])
    )

    main_cand = fdf[m_active | m_trend | m_sector_ice | m_res_ice | m_low_comp | m_bign_top].copy()
    main_cand["类型标签"] = np.select(
        [
            m_bign_top[main_cand.index],
            m_active[main_cand.index],
            m_trend[main_cand.index],
            m_sector_ice[main_cand.index],
            m_res_ice[main_cand.index],
            m_low_comp[main_cand.index],
        ],
        ["📈大N拐头", "🔥活跃回踩", "📐多头蓄势", "💎板块冰点", "❄️超级共振冰点", "🧊低位缩量底"],
        default="",
    )
    main_cand = main_cand.sort_values("static_score", ascending=False).reset_index(drop=True)

    keep_rows: list[dict[str, Any]] = []
    cnt_by_tag: dict[str, int] = {}
    cnt_by_theme: dict[str, int] = {}
    for r in main_cand.to_dict(orient="records"):
        tg = str(r["类型标签"])
        th_r = str(r["theme"])
        if cnt_by_tag.get(tg, 0) >= max_per_tag or cnt_by_theme.get(th_r, 0) >= max_per_theme:
            continue
        cnt_by_tag[tg] = cnt_by_tag.get(tg, 0) + 1
        cnt_by_theme[th_r] = cnt_by_theme.get(th_r, 0) + 1
        px = float(r["last_close"])
        is_ice_like = tg in ("❄️超级共振冰点", "🧊低位缩量底", "💎板块冰点")
        ma_def = float(r["ma10"]) if not is_ice_like else float(r["ma20"])
        def_px = round(max(px * 0.952, ma_def * 0.985 if (ma_def > 0 and ma_def < px * 0.99) else px * 0.952), 2)
        tp1_px = round(px * 1.07, 2)
        dual_tag = "💎板块+❄️共振双冰点 · " if r.get("is_dual_ice") else (
            "❄️全市场批量共振冰点(+5) · " if tg == "❄️超级共振冰点" else (
                "💎主线4维板块冰点 · " if tg == "💎板块冰点" else ""
            )
        )
        wash_tag = "🌀威科夫洗盘 · " if r["is_wyckoff_washout"] else ""
        gene_txt = (
            f"60日{int(r['zt60'])}板/攻{int(r['atk40'])}次" if (r["zt60"] > 0 or r["atk40"] > 0)
            else f"阴套{r['bear_ov20']:.0f}%/波幅{r['vol_compress']:.2f}"
        )
        if tg == "📈大N拐头":
            gene_txt = f"📈大N({r.get('bign_score', 0):.0f}分·吞{r.get('bign_engulf', 0):.1f}x) · {gene_txt}"
        elif r.get("is_dual_ice"):
            gene_txt = f"💎双冰点 · {gene_txt}"
        elif r["is_wyckoff_washout"]:
            gene_txt = f"🌀洗盘 · {gene_txt}"
        bign_prefix = (
            f"📈自适应大N拐头({r.get('bign_score', 0):.1f}分：前{int(r.get('bign_days_surge', 0))}日起爆→缩峰{r.get('bign_dry', 0)*100:.0f}%/抬底+{r.get('bign_hl_atr', 0):.2f}ATR/吞{r.get('bign_engulf', 0):.1f}x/热板{r.get('theme_heat_pct', 50):.0f}%) · "
            if tg == "📈大N拐头"
            else ""
        )
        keep_rows.append({
            "选股分层": tg,
            "优序分": float(r["static_score"]),
            "symbol": r["symbol"],
            "name": r["name"],
            "主线板块": th_r,
            "买入场景": f"模式一V2·{tg}",
            "活跃底牌": gene_txt,
            "T日收盘": round(px, 2),
            "T日涨跌(%)": float(r["ret1"]),
            "拉伸Z": float(r["stretch_z"]),
            "建议防守位": def_px,
            "第一止盈位": tp1_px,
            "形态风险": "📈大N首阳确认" if tg == "📈大N拐头" else ("💎双冰点共振" if r.get("is_dual_ice") else ("✅威科夫洗盘" if r["is_wyckoff_washout"] else "✅形态健康")),
            "选股理由": (
                f"{bign_prefix}{dual_tag}{wash_tag}底分{r['static_score']:.0f}(量价{r['dim_vp']:.0f}+形态{r['dim_shape']:.0f}+筹码{r['dim_chip']:.0f}) · "
                f"阴量真套牢{r['bear_ov20']:.0f}%/缩峰{r['dryup_ratio']*100:.0f}%/Z={r['stretch_z']:+.2f}/位{r['pos60']:.0f}%"
            ),
        })
        if len(keep_rows) >= top_n:
            break

    out_df = pd.DataFrame(keep_rows)
    # 独立 📈 自适应大 N 拐头雷达池（覆盖 BigN_Score >= 60，Top max_bign_radar，每板块最多 3 只）
    bign_pool = fdf[fdf["is_bign_turn"] & (fdf["bign_score"] >= 60.0)].sort_values("bign_score", ascending=False)
    bign_rows: list[dict[str, Any]] = []
    bign_th_cnt: dict[str, int] = {}
    for br in bign_pool.to_dict(orient="records"):
        bth = str(br["theme"])
        if bign_th_cnt.get(bth, 0) >= 3:
            continue
        bign_th_cnt[bth] = bign_th_cnt.get(bth, 0) + 1
        bpx = float(br["last_close"])
        b_def = round(max(float(br["last_open"]) * 0.985, bpx * 0.945), 2)
        bign_rows.append({
            "选股分层": "🏆主榜顶级(≥75)" if float(br["bign_score"]) >= 75.0 else "📡雷达观察(60~74)",
            "大N评分": float(br["bign_score"]),
            "symbol": br["symbol"],
            "name": br["name"],
            "主线板块": bth,
            "板块热度": f"{float(br['theme_heat_pct']):.0f}%",
            "首阳拐头": f"{float(br['ret1']):+.2f}%(吞{float(br['bign_engulf']):.1f}x)",
            "抬底/缩峰": f"+{float(br['bign_hl_atr']):.2f}ATR / 缩{float(br['bign_dry'])*100:.0f}%",
            "T日收盘": round(bpx, 2),
            "建议防守位": b_def,
            "第一止盈位": round(bpx * 1.08, 2),
            "选股理由": (
                f"前{int(br['bign_days_surge'])}日起爆→缩峰{float(br['bign_dry'])*100:.0f}%/抬底+{float(br['bign_hl_atr']):.2f}ATR"
                f"→拐头阳{float(br['ret1']):+.1f}%(ATR={float(br['bign_ret_atr']):.2f}x/Z={float(br['bign_ret_z']):.2f}x/吞{float(br['bign_engulf']):.1f}x)"
                f"·热板{float(br['theme_heat_pct']):.0f}%"
            ),
        })
        if len(bign_rows) >= max_bign_radar:
            break
    bign_radar_df = pd.DataFrame(bign_rows)

    dragon_sel = fdf[m_dragon].sort_values(["prev3_zt", "amt20", "static_score"], ascending=[False, False, False]).head(max_dragon)
    dragon_rows = []
    for r in dragon_sel.to_dict(orient="records"):
        px = float(r["last_close"])
        dragon_rows.append({
            "选股分层": "🐉妖股弱转强",
            "symbol": r["symbol"],
            "name": r["name"],
            "主线板块": r["theme"],
            "买入场景": "🐉早盘竞价弱转强(限T+1)",
            "近3日板/60日板": f"{int(r['prev3_zt'])}板/{int(r['zt60'])}板",
            "T日分歧阴线": f"{r['ret1']:+.1f}%(量比{r['vr5']:.2f}x)",
            "T日收盘": round(px, 2),
            "T日涨跌(%)": float(r["ret1"]),
            "建议防守位": round(max(px * 0.95, float(r["ma20"]) * 0.985), 2),
            "第一止盈位": round(px * 1.06, 2),
            "选股理由": f"前3日{int(r['prev3_zt'])}板+当日放量真阴线({r['ret1']:+.1f}%/量比{r['vr5']:.2f}x)守MA20({r['ma20']})，仅看次日09:25小低开/高开弱转强",
        })
    dragon_df = pd.DataFrame(dragon_rows)

    return {
        "ok": True,
        "clock": clock,
        "df": out_df,
        "bign_radar_df": bign_radar_df,
        "dragon_df": dragon_df,
        "scene_counts": cnt_by_tag,
        "hot_s2_themes": [],
    }


def run_historical_time_machine(
    as_of_date: str,
    mode: str = "mode1_v2",
    strategy_id: str | None = None,
    max_per_scene: int = 6,
    top_n: int = 8,
    buy_mode: str = "t_close",
    cost_pct: float = 0.25,
    max_stretch_z: float = 1.5,
) -> dict[str, Any]:
    """一键运行历史任意时间点无未来函数选股 + 后续 T+1~T+5 实盘效果开卷验证."""
    resolved_dt = resolve_trade_date(as_of_date)
    if not resolved_dt:
        return {"ok": False, "error": "本地 CNEquity 数据湖未就绪，无法进行历史回测选股"}

    if mode == "mode1_v2":
        res = _scan_mode1_v2_pit(
            resolved_dt,
            top_n=max(6, int(top_n)),
            max_per_tag=3,
            max_per_theme=2,
            max_dragon=6,
            max_stretch_z=max_stretch_z,
        )
    elif mode == "published_strategy" and strategy_id:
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

    dragon_eval_df = pd.DataFrame()
    dragon_perf: dict[str, Any] = {}
    raw_dragon: pd.DataFrame = res.get("dragon_df", pd.DataFrame())
    if raw_dragon is not None and not raw_dragon.empty:
        # 妖股弱转强严格按实证买点：次日(T+1)早盘开盘价买入验证
        dragon_eval_df, dragon_perf = _evaluate_forward_performance(
            raw_dragon,
            as_of_date=resolved_dt,
            buy_mode="t1_open",
            cost_pct=cost_pct,
        )

    bign_eval_df = pd.DataFrame()
    bign_perf: dict[str, Any] = {}
    raw_bign: pd.DataFrame = res.get("bign_radar_df", pd.DataFrame())
    if raw_bign is not None and not raw_bign.empty:
        # 大 N 拐头为右侧首阳确认信号，按次日(T+1)开盘承接介入验证后续 T+1~T+5 收益
        bign_eval_df, bign_perf = _evaluate_forward_performance(
            raw_bign,
            as_of_date=resolved_dt,
            buy_mode="t1_open",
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
        "bign_radar_df": bign_eval_df,
        "bign_perf": bign_perf,
        "dragon_df": dragon_eval_df,
        "dragon_perf": dragon_perf,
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

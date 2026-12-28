"""统一因子体检、衰减周期分析、相关性去重与生命周期管理引擎（与 UI 完全解耦）.

核心能力：
1. 读取/更新 `quant/factor_catalog.json` 因子注册表（支持状态流转：draft/tested/active/watch/deprecated）；
2. 在纯主板 10cm（排除 300/301/688/689/.BJ）上，严格按截面日频计算所有核心 Alpha 因子的：
   - 样本内 (2023–2024) vs 样本外 (2025–2026) 每日截面 Rank IC、ICIR、IC 胜率；
   - T+1 / T+3 / T+5 / T+10 收益衰减曲线（自动识别最佳持有周期）；
   - Top 10% vs Bottom 10% 分层多空超额；
   - 因子两两相关性矩阵（自动标出 |corr| >= 0.70 的高度共线冗余对，给出合并/精简建议）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from config import BASE_DIR

CATALOG_PATH = BASE_DIR / "quant" / "factor_catalog.json"

# 标准化 Alpha 因子元信息（方向统一为：值越大越看多/越适合买入）
ALPHA_FACTOR_META: list[dict[str, str]] = [
    {"id": "ATR_Bias20", "name": "ATR20乖离(反转)", "group": "均值回归/拉伸", "horizon": "T+5"},
    {"id": "Boll_Z20", "name": "布林Z20(反转)", "group": "均值回归/拉伸", "horizon": "T+5"},
    {"id": "Ret5_Z", "name": "5日波幅动量(反转)", "group": "均值回归/拉伸", "horizon": "T+5"},
    {"id": "Stretch_Z", "name": "综合拉伸度(反转)", "group": "均值回归/拉伸", "horizon": "T+5"},
    {"id": "Left_Ice_Score", "name": "急杀错杀冰点分", "group": "左侧冰点", "horizon": "T+5"},
    {"id": "Left_Vol_Bottom", "name": "跌久波动窒息分", "group": "左侧冰点", "horizon": "T+10"},
    {"id": "Chip_Overhead_20", "name": "20日低套牢度", "group": "筹码结构", "horizon": "T+3"},
    {"id": "K_Support", "name": "日内K线承接度", "group": "量价形态", "horizon": "T+1"},
    {"id": "Vol_Shrink_5_20", "name": "5/20日缩量度", "group": "量价形态", "horizon": "T+5"},
    {"id": "Trend_Slope_MA20", "name": "MA20多头斜率", "group": "右侧趋势", "horizon": "T+3"},
    {"id": "Active_Gene_60", "name": "60日涨停基因(倒U)", "group": "活跃人气", "horizon": "T+3"},
]


def load_factor_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"version": "v2.6", "factors": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_factor_catalog(data: dict[str, Any], path: Path = CATALOG_PATH) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def update_factor_status(factor_id: str, new_status: str, note: str = "") -> bool:
    """更新注册表中单个因子的生命周期状态（draft/tested/active/watch/deprecated）."""
    cat = load_factor_catalog()
    updated = False
    for f in cat.get("factors", []):
        if f.get("factor_id") == factor_id:
            f["status"] = new_status
            if note:
                f["governance_note"] = note
            updated = True
            break
    if updated:
        save_factor_catalog(cat)
    return updated


def run_factor_xray_audit(
    start_date: str = "2023-01-01",
    split_oos_date: str = "2025-01-01",
    min_amt20_yi: float = 1.5,
) -> dict[str, Any]:
    """一键对全部 11 个核心 Alpha 因子做样本内(IS)/样本外(OOS)截面 Rank IC、ICIR、衰减曲线与相关性去重体检."""
    t0 = time.time()
    lake = BASE_DIR / "data" / "cnequity-all" / "staging" / "daily_bars"
    if not lake.exists():
        return {"ok": False, "error": "本地数据湖未就绪"}

    bars_glob = (lake / "**/*.parquet").as_posix()
    con = duckdb.connect()
    con.execute("SET threads TO 8;")

    # 严格纯主板 10cm（排除 300/301/688/689/.BJ），全量特征严格 <= t
    df = con.execute(
        f"""
        WITH raw AS (
            SELECT symbol, CAST(trade_date AS DATE) AS dt,
                   CAST(open AS DOUBLE) AS o, CAST(high AS DOUBLE) AS h,
                   CAST(low AS DOUBLE) AS l, CAST(close AS DOUBLE) AS c,
                   CAST(amount AS DOUBLE) / 1e8 AS amt
            FROM read_parquet('{bars_glob}', hive_partitioning=true)
            WHERE trade_date >= DATE '{start_date}' - INTERVAL 220 DAY
              AND close > 0
              AND NOT starts_with(symbol, '300')
              AND NOT starts_with(symbol, '301')
              AND NOT starts_with(symbol, '688')
              AND NOT starts_with(symbol, '689')
              AND NOT ends_with(symbol, '.BJ')
            QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
        ),
        s1 AS (
            SELECT *,
                   LAG(c, 1) OVER (PARTITION BY symbol ORDER BY dt) AS pre_c,
                   LAG(c, 5) OVER (PARTITION BY symbol ORDER BY dt) AS c5,
                   LAG(c, 20) OVER (PARTITION BY symbol ORDER BY dt) AS c20
            FROM raw
        ),
        s2 AS (
            SELECT *,
                   CASE WHEN pre_c > 0 AND c >= ROUND(pre_c * 1.10, 2) - 0.005 THEN 1 ELSE 0 END AS is_zt,
                   CASE WHEN pre_c > 0 THEN LN(c / pre_c) ELSE 0.0 END AS log_r,
                   CASE WHEN pre_c > 0 THEN GREATEST(h - l, ABS(h - pre_c), ABS(l - pre_c)) / pre_c ELSE 0.0 END AS tr,
                   CASE WHEN pre_c > 0 THEN (c / pre_c - 1.0) ELSE 0.0 END AS ret1,
                   (h + l + c) / 3.0 AS tp
            FROM s1
        ),
        feat AS (
            SELECT symbol, dt, o, h, l, c, amt, pre_c, c5, c20, log_r, tr, tp,
                   AVG(c) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20,
                   STDDEV_SAMP(c) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS sd20,
                   STDDEV_SAMP(ret1) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS vol20,
                   AVG(tr) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS atr5,
                   AVG(tr) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS atr20,
                   AVG(amt) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS amt5,
                   AVG(amt) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS amt20,
                   MAX(h) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) AS hi60,
                   MIN(l) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) AS lo60,
                   MAX(h) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 119 PRECEDING AND CURRENT ROW) AS hi120,
                   MIN(l) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 119 PRECEDING AND CURRENT ROW) AS lo120,
                   MIN(l) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS lo5,
                   MIN(l) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS lo20,
                   SUM(is_zt) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS zt20,
                   SUM(is_zt) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) AS zt60,
                   SUM(amt * tp) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW)
                       / NULLIF(SUM(amt) OVER (PARTITION BY symbol ORDER BY dt ROWS BETWEEN 19 PRECEDING AND CURRENT ROW), 0) AS vwap20,
                   LEAD(c, 1) OVER (PARTITION BY symbol ORDER BY dt) AS c_t1,
                   LEAD(c, 3) OVER (PARTITION BY symbol ORDER BY dt) AS c_t3,
                   LEAD(c, 5) OVER (PARTITION BY symbol ORDER BY dt) AS c_t5,
                   LEAD(c, 10) OVER (PARTITION BY symbol ORDER BY dt) AS c_t10
            FROM s2
        ),
        feat2 AS (
            SELECT *,
                   LAG(ma20, 5) OVER (PARTITION BY symbol ORDER BY dt) AS ma20_5d_ago
            FROM feat
        )
        SELECT * FROM feat2
        WHERE dt >= DATE '{start_date}' AND c_t10 IS NOT NULL
          AND pre_c > 0 AND sd20 > 0 AND atr20 > 0 AND vol20 > 0
          AND amt20 >= {float(min_amt20_yi)} AND c >= 4.0 AND c <= 80.0
          AND hi120 > lo120 AND hi60 > lo60
        """
    ).df()

    if df.empty:
        return {"ok": False, "error": "筛选后有效样本为空"}

    # 统一方向：值越大越看多（均值回归类因子取负号，方便横向对比与相关性聚类）
    atr_px = df["atr20"] * df["c"]
    raw_atr_bias = (df["c"] - df["ma20"]) / np.where(atr_px > 1e-6, atr_px, np.nan)
    raw_boll_z = (df["c"] - df["ma20"]) / df["sd20"]
    ret5 = np.where(df["c5"] > 0, df["c"] / df["c5"] - 1.0, 0.0)
    raw_ret5_z = ret5 / (df["vol20"] * np.sqrt(5.0))
    raw_stretch = 0.45 * raw_atr_bias + 0.30 * raw_boll_z + 0.25 * raw_ret5_z

    df["ATR_Bias20"] = -raw_atr_bias.clip(-4, 4)
    df["Boll_Z20"] = -raw_boll_z.clip(-4, 4)
    df["Ret5_Z"] = -raw_ret5_z.clip(-4, 4)
    df["Stretch_Z"] = -raw_stretch.clip(-4, 4)

    # 急杀错杀冰点分
    f_ou = (-ret5 / (df["atr20"] * np.sqrt(5.0))).clip(-3, 4)
    f_sh1 = (-df["log_r"] / df["atr20"]).clip(-3, 4)
    bubble = df["hi60"] / df["lo60"] - 1.0
    no_bubble = (df["zt20"] <= 1) & (bubble <= 0.65)
    df["Left_Ice_Score"] = 0.45 * df["Boll_Z20"].clip(-3, 4) + 0.35 * f_ou + 0.20 * f_sh1 - np.where(no_bubble, 0.0, 2.0)

    # 跌久波动窒息分（连续化版本：低半年位 + 波动压缩 + 地量压缩 + 不创新低）
    pos120 = (df["c"] - df["lo120"]) / (df["hi120"] - df["lo120"])
    vol_comp = (df["atr5"] / df["atr20"]).clip(0.2, 2.0)
    amt_comp = (df["amt5"] / df["amt20"]).clip(0.1, 3.0)
    no_new_low = (df["lo5"] >= df["lo20"] * 1.005).astype(float)
    df["Left_Vol_Bottom"] = (1.0 - pos120) * 1.5 + (1.0 - vol_comp) * 1.2 + (1.0 - amt_comp) * 1.0 + no_new_low * 0.4

    # 20日低套牢度（用 c / vwap20 近似，越高说明大部分20日筹码在下方盈利区）
    df["Chip_Overhead_20"] = ((df["c"] / df["vwap20"]) - 1.0).clip(-0.3, 0.3)
    df["K_Support"] = np.where(df["h"] > df["l"], (df["c"] - df["l"]) / (df["h"] - df["l"]), 0.5)
    df["Vol_Shrink_5_20"] = -(df["amt5"] / df["amt20"]).clip(0.1, 3.0)
    df["Trend_Slope_MA20"] = np.where(df["ma20_5d_ago"] > 0, (df["ma20"] / df["ma20_5d_ago"] - 1.0) * 100.0, 0.0).clip(-15, 15)
    zt_map = {0: 0.0, 1: 8.0, 2: 12.0, 3: 9.0, 4: 4.0}
    df["Active_Gene_60"] = df["zt60"].astype(int).map(lambda x: zt_map.get(x, 0.0))

    # 未来多周期收益
    for h_k, col in [(1, "c_t1"), (3, "c_t3"), (5, "c_t5"), (10, "c_t10")]:
        df[f"r{h_k}"] = (df[col] / df["c"] - 1.0) * 100.0

    split_ts = pd.Timestamp(split_oos_date)
    is_mask = df["dt"] < split_ts
    oos_mask = df["dt"] >= split_ts

    f_ids = [m["id"] for m in ALPHA_FACTOR_META]

    # 高效按日截面 Rank IC 计算（向量化：先按日排名，再算每日皮尔逊相关）
    def _daily_rank_ic(sub_df: pd.DataFrame, factor_cols: list[str], ret_cols: list[str]) -> dict[str, dict[str, tuple[float, float, float]]]:
        res: dict[str, dict[str, tuple[float, float, float]]] = {fc: {} for fc in factor_cols}
        # 对每日横截面做 rank
        ranked = sub_df.groupby("dt")[factor_cols + ret_cols].rank(pct=True)
        ranked["dt"] = sub_df["dt"].values
        # 逐日计算相关系数
        by_dt = ranked.groupby("dt")
        for fc in factor_cols:
            for rc in ret_cols:
                # 向量化协方差 / 标准差
                x = ranked[fc]
                y = ranked[rc]
                mx = by_dt[fc].transform("mean")
                my = by_dt[rc].transform("mean")
                dx = x - mx
                dy = y - my
                num = (dx * dy).groupby(ranked["dt"]).sum()
                den = np.sqrt((dx * dx).groupby(ranked["dt"]).sum() * (dy * dy).groupby(ranked["dt"]).sum())
                ics = (num / den.replace(0, np.nan)).dropna()
                if len(ics) > 5:
                    mean_ic = float(ics.mean())
                    std_ic = float(ics.std(ddof=1))
                    icir = mean_ic / std_ic if std_ic > 1e-6 else 0.0
                    pos_r = float((ics > 0).mean() * 100.0)
                else:
                    mean_ic, icir, pos_r = 0.0, 0.0, 50.0
                res[fc][rc] = (round(mean_ic, 4), round(icir, 3), round(pos_r, 1))
        return res

    ic_is = _daily_rank_ic(df[is_mask], f_ids, ["r1", "r3", "r5", "r10"]) if is_mask.any() else {}
    ic_oos = _daily_rank_ic(df[oos_mask], f_ids, ["r1", "r3", "r5", "r10"]) if oos_mask.any() else {}

    # 计算 OOS 十分位 Top10% - Bottom10% 5日多空收益
    oos_df = df[oos_mask]
    summary_rows: list[dict[str, Any]] = []
    for meta in ALPHA_FACTOR_META:
        fid = meta["id"]
        is5 = (ic_is.get(fid, {}) or {}).get("r5", (0.0, 0.0, 50.0))
        oos1 = (ic_oos.get(fid, {}) or {}).get("r1", (0.0, 0.0, 50.0))
        oos3 = (ic_oos.get(fid, {}) or {}).get("r3", (0.0, 0.0, 50.0))
        oos5 = (ic_oos.get(fid, {}) or {}).get("r5", (0.0, 0.0, 50.0))
        oos10 = (ic_oos.get(fid, {}) or {}).get("r10", (0.0, 0.0, 50.0))

        # 最佳周期
        best_h, best_ic = max([("T+1", oos1[0]), ("T+3", oos3[0]), ("T+5", oos5[0]), ("T+10", oos10[0])], key=lambda x: x[1])

        # OOS Top 10% vs Bottom 10% (5日)
        ls5 = 0.0
        if not oos_df.empty:
            q90 = oos_df[fid].quantile(0.90)
            q10 = oos_df[fid].quantile(0.10)
            top_m = float(oos_df[oos_df[fid] >= q90]["r5"].mean())
            bot_m = float(oos_df[oos_df[fid] <= q10]["r5"].mean())
            ls5 = round(top_m - bot_m, 2)

        # 自动体检评级
        if oos5[0] >= 0.04 and is5[0] > 0.02 and oos5[1] >= 0.25:
            verdict = "🔥 核心保留(强Alpha)"
        elif best_ic >= 0.025 and (is5[0] > 0 or oos5[0] > 0.02):
            verdict = "✅ 有效可用"
        elif best_ic >= 0.01:
            verdict = "🟡 弱有效(仅辅助/特定场景)"
        else:
            verdict = "❌ 截面失效(建议降权/仅作择时条件)"

        summary_rows.append({
            "因子ID": fid,
            "因子名称": meta["name"],
            "归属簇": meta["group"],
            "样本内5日IC": is5[0],
            "样本外1日IC": oos1[0],
            "样本外3日IC": oos3[0],
            "样本外5日IC": oos5[0],
            "样本外10日IC": oos10[0],
            "OOS_ICIR(5日)": oos5[1],
            "OOS正IC占比(%)": oos5[2],
            "OOS_5日多空差(%)": ls5,
            "最佳持有期": best_h,
            "体检结论": verdict,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("样本外5日IC", ascending=False).reset_index(drop=True)

    # 因子相关性矩阵（在 OOS 抽样 80,000 行上算 Spearman Rank 相关性，毫秒级）
    sample_oos = oos_df[f_ids].sample(n=min(80000, len(oos_df)), random_state=42) if not oos_df.empty else df[f_ids].head(50000)
    corr_df = sample_oos.rank().corr().round(2)

    redundant_pairs: list[dict[str, Any]] = []
    for i in range(len(f_ids)):
        for j in range(i + 1, len(f_ids)):
            cval = float(corr_df.iloc[i, j])
            if abs(cval) >= 0.70:
                redundant_pairs.append({
                    "因子A": f_ids[i],
                    "因子B": f_ids[j],
                    "相关系数": cval,
                    "建议": "⚠️ 高度共线(≥0.70)，建议同簇只留 ICIR 更高者或正交合并",
                })
    redundant_df = pd.DataFrame(redundant_pairs).sort_values("相关系数", key=lambda s: s.abs(), ascending=False) if redundant_pairs else pd.DataFrame()

    return {
        "ok": True,
        "elapsed_sec": round(time.time() - t0, 2),
        "is_days": int(df[is_mask]["dt"].nunique()),
        "oos_days": int(df[oos_mask]["dt"].nunique()),
        "total_rows": len(df),
        "summary_df": summary_df,
        "corr_df": corr_df,
        "redundant_df": redundant_df,
    }

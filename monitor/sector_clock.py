"""16大主线动态板块时钟 & 三大买入场景选股引擎（monitor/sector_clock.py）.

核心功能（严格零未来函数、100%基于本地 CNEquity 数据湖 + 实时免费/tdx盘口）：
1. 主业优先 4 顺位 16 大 STANDARD_THEMES 归类（修复紫金矿业/盾安环境/创维数字等泛概念误归类）。
2. 动态板块时钟：
   - 仅跟踪近期活跃主线（10日涨停数或板块动能居前）；
   - 结合历史滚动调整中位数(T50/D50) × 市场阶段系数，动态判定 4 维左侧共振（时间/空间/缩量/恐慌）；
   - 叠加「系统性跌停潮深空间锁」（3日跌停≥90且当日≥25时锁死浅回调，仅放行深跌企稳）；
   - 叠加第7课「跷跷板属性（顺/逆指数）」与「成交额拥挤度分位」。
3. 三大买入场景一站式扫描（内置 7 项排雷盾 + 双轨分流 + 历史同涨停搭档股 + 客观选股理由）：
   - 🌅 场景 1A：轨道B 妖股断板首阴弱转强（年化>80%主板10cm，早盘竞价+1%~+5%，半仓T+1超短）
   - 🌅 场景 1B：昨日选出 → 次日早盘缩量绿盘承接低吸（-0.5%~-2.5%守MA10，50%试仓+尾盘确认）
   - ⚡ 场景 2：早盘板块异动共振 + 历史同涨停搭档股（与大盘红绿脱钩；严格卡死+0.8%~+3.2%防追高）
   - 💎 场景 3A：尾盘左侧 4 维共振（支持缩量小绿盘 -3.5%~+1.5%，加仓档 1.3x~1.5x）
   - 🌇 场景 3B：尾盘右侧双放量二次缩量回踩·三浪蓄势（支持缩量小绿盘 -3.5%~+2.5%，标准仓 1.0x）
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from pathlib import Path
import time
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from config import BASE_DIR
from data_provider.supplement_fetcher import (
    fetch_shortline_pools,
    fetch_tencent_intraday_profiles,
    fetch_tencent_realtime_snapshots,
)
from data_provider.tdx_aidata_fetcher import TdxAiDataFetcher
from monitor.zt_summary import (
    STANDARD_THEMES,
    THEME_MERGE_RULES,
    load_guru_theme_tags,
    load_theme_overrides,
)

# 主业 L2 强锚定映射：当个股属于明确的核心实体/传统/硬件行业且近期无强新题材涨停归因时，
# 优先按主业 L2 归类，防止泛概念词把紫金矿业(贵金属)->光伏、盾安环境(家电零部件)->5G、创维数字(消费电子)->消费误归类。
PRIMARY_L2_STRONG_MAP: dict[str, str] = {
    "贵金属": "有色/化工/周期",
    "工业金属": "有色/化工/周期",
    "小金属": "有色/化工/周期",
    "能源金属": "光伏/新能源",
    "煤炭开采": "有色/化工/周期",
    "油气开采Ⅱ": "有色/化工/周期",
    "炼化及贸易": "有色/化工/周期",
    "普钢": "有色/化工/周期",
    "特钢Ⅱ": "有色/化工/周期",
    "化学原料": "有色/化工/周期",
    "化学制品": "有色/化工/周期",
    "化学纤维": "有色/化工/周期",
    "农化制品": "有色/化工/周期",
    "白色家电": "新零售/大消费",
    "小家电": "新零售/大消费",
    "家电零部件Ⅱ": "新零售/大消费",
    "厨卫电器": "新零售/大消费",
    "黑色家电": "AI终端/消费电子",
    "消费电子": "AI终端/消费电子",
    "光学光电子": "AI终端/消费电子",
    "半导体": "芯片/半导体",
    "元件": "芯片/半导体",
    "电子化学品Ⅱ": "芯片/半导体",
    "光伏设备": "光伏/新能源",
    "电池": "光伏/新能源",
    "风电设备": "光伏/新能源",
    "电网设备": "电力/储能",
    "电力": "电力/储能",
    "乘用车": "汽车/零部件",
    "商用车": "汽车/零部件",
    "汽车零部件": "汽车/零部件",
    "自动化设备": "机器人",
    "电机Ⅱ": "机器人",
    "通信设备": "5G/算力通信",
    "航空装备Ⅱ": "低空/商业航天",
    "航天装备Ⅱ": "低空/商业航天",
    "军工电子Ⅱ": "低空/商业航天",
    "地面兵装Ⅱ": "低空/商业航天",
    "化学制药": "医药/医疗",
    "中药Ⅱ": "医药/医疗",
    "生物制品": "医药/医疗",
    "医疗器械": "医药/医疗",
    "医疗服务": "医药/医疗",
    "白酒Ⅱ": "新零售/大消费",
    "食品加工": "新零售/大消费",
    "一般零售": "新零售/大消费",
    "旅游及景区": "新零售/大消费",
    "酒店餐饮": "新零售/大消费",
    "房地产开发": "房地产/基建",
    "基础建设": "房地产/基建",
    "建筑材料": "房地产/基建",
    "装修装饰Ⅱ": "房地产/基建",
}

# 兜底 L2 映射（软件/通用设备/计算机等高度依赖题材概念的行业，先看概念再落 L2）
FALLBACK_L2_MAP: dict[str, str] = {
    "软件开发": "AI应用/DeepSeek",
    "IT服务Ⅱ": "AI应用/DeepSeek",
    "计算机设备": "量子科技/AI安全",
    "通信服务": "量子科技/AI安全",
    "通用设备": "机器人",
    "专用设备": "机器人",
    "影视院线": "新零售/大消费",
    "广告营销": "AI应用/DeepSeek",
    "游戏Ⅱ": "AI应用/DeepSeek",
    "数字媒体": "AI应用/DeepSeek",
    "出版": "AI应用/DeepSeek",
    "渔业": "新零售/大消费",
    "养殖业": "新零售/大消费",
}

# 内存缓存（避免页面切换重复全湖 DuckDB 聚合，10 分钟或换日自动刷新）
_CLOCK_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_CLOCK_CACHE_TTL_SEC = 600.0
_THEME_MAP_CACHE: dict[str, Any] = {"ts": 0.0, "df": None}
_LHB_ANCHOR_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}
_LHB_ANCHOR_TTL_SEC = 900.0


def _match_theme_keywords(text: str) -> str | None:
    if not text:
        return None
    for th, kws in THEME_MERGE_RULES:
        for kw in kws:
            if kw in text:
                return th
    return None


def _lake_globs() -> dict[str, str]:
    lake = BASE_DIR / "data" / "cnequity-all" / "staging"
    return {
        "bars": (lake / "daily_bars/**/*.parquet").as_posix(),
        "ind": (lake / "industry_members/**/*.parquet").as_posix(),
        "inst": (lake / "instruments/**/*.parquet").as_posix(),
        "unlock": (lake / "share_unlock_schedule/**/*.parquet").as_posix(),
        "idx": (lake / "index_bars/**/*.parquet").as_posix(),
    }


def build_standard_theme_map(
    force_refresh: bool = False,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """构建全 A 股（非北交所、非 ST/退市）的 16 大标准主线归类表（主业优先 + 严格时序 Point-in-Time）.

    归类优先级（实盘实时模式 `as_of_date=None`）：
    1. 用户手动纠偏 `custom_theme_overrides.json`
    2. 大神复盘标签 `guru_theme_tags.json`
    3. 近期明确涨停原因 `zt_reason` 命中（如确因新题材涨停）
    4. 主业强锚定 L2（PRIMARY_L2_STRONG_MAP，杜绝紫金矿业/盾安环境/创维数字被泛概念词劫持）
    5. 通达信概念/板块成员关键词匹配
    6. 兜底 L2 映射（FALLBACK_L2_MAP）

    历史回测时序模式（传入 `as_of_date`）：
    - 严禁读取未来日期的 `tdx_meta_cache.json` / `guru_theme_tags.json` / `overrides`；
    - `industry_members` 严格过滤 `as_of_date <= DATE '{as_of_date}'`；
    - 仅基于当日可见的申万/东财 L2/L3 行业与证券简称规则归类，100% 杜绝标签未来函数！
    """
    now_ts = time.time()
    if (
        as_of_date is None
        and (not force_refresh)
        and _THEME_MAP_CACHE["df"] is not None
        and (now_ts - _THEME_MAP_CACHE["ts"] < 1800)
    ):
        return _THEME_MAP_CACHE["df"].copy()

    globs = _lake_globs()
    if not (BASE_DIR / "data" / "cnequity-all").exists():
        return pd.DataFrame(columns=["symbol", "name", "l2", "l3", "theme"])

    con = duckdb.connect()
    ind_date_filter = ""
    if as_of_date:
        has_hist_ind = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{globs['ind']}', hive_partitioning=true) WHERE as_of_date <= DATE '{as_of_date}'"
        ).fetchone()[0]
        if has_hist_ind > 0:
            ind_date_filter = f"WHERE as_of_date <= DATE '{as_of_date}'"
    inst_ind = con.execute(f"""
        WITH inst AS (
            SELECT symbol, MAX(name) AS name
            FROM read_parquet('{globs["inst"]}', hive_partitioning=true)
            GROUP BY symbol
            HAVING NOT ends_with(symbol, '.BJ')
               AND NOT regexp_matches(COALESCE(MAX(name), ''), '(?i)(ST|退)')
        ),
        ind AS (
            SELECT symbol, arg_max(l2_name, as_of_date) AS l2, arg_max(l3_name, as_of_date) AS l3
            FROM read_parquet('{globs["ind"]}', hive_partitioning=true)
            {ind_date_filter}
            GROUP BY symbol
        )
        SELECT i.symbol, i.name, COALESCE(d.l2, '') AS l2, COALESCE(d.l3, '') AS l3
        FROM inst i LEFT JOIN ind d ON i.symbol = d.symbol
    """).df()

    # 历史时序回测模式：严禁引用当前日期才生成的缓存/人工标签，彻底杜绝标签未来函数
    pit_mode = as_of_date is not None
    overrides = {} if pit_mode else load_theme_overrides()
    guru_tags = {} if pit_mode else load_guru_theme_tags()
    if pit_mode:
        stock_meta: dict[str, Any] = {}
        member_secs: dict[str, list[str]] = {}
    else:
        tdx_path = BASE_DIR / "data" / "tdx_meta_cache.json"
        tdx_cache = json.loads(tdx_path.read_text(encoding="utf-8")) if tdx_path.exists() else {}
        stock_meta = tdx_cache.get("stock_meta") or {}
        sector_members = tdx_cache.get("sector_members") or {}
        code_to_sec = {v: k for k, v in (tdx_cache.get("sectors") or {}).items()}
        member_secs = {}
        for sc, codes in sector_members.items():
            sn = code_to_sec.get(sc, "")
            if sn:
                for c6 in codes:
                    member_secs.setdefault(str(c6).split(".")[0], []).append(sn)

    rows = []
    for r in inst_ind.to_dict(orient="records"):
        sym = r["symbol"]
        c6 = sym.split(".")[0]
        l2 = r["l2"]
        l3 = r["l3"]
        meta = stock_meta.get(c6) or {}

        # 顺位 1~2：人工与大神复盘最高优先
        th = overrides.get(c6) or guru_tags.get(c6)

        # 顺位 3：若有真实涨停归因(zt_reason)，且属于强核心主线（如机器人/量子/DeepSeek/华为），优先按涨停归因
        if not th:
            zt_reason = str(meta.get("zt_reason") or "").strip()
            if zt_reason:
                th = _match_theme_keywords(zt_reason)

        # 顺位 4：强实体主业 L2 锚定（修复紫金矿业/盾安环境/创维数字等泛概念串台）
        if not th and l2 in PRIMARY_L2_STRONG_MAP:
            th = PRIMARY_L2_STRONG_MAP[l2]

        # 顺位 5：概念词 + 板块成员匹配（面向软件/通用设备/计算机等高度题材化行业）
        if not th:
            concepts_txt = " ".join(list(meta.get("concepts") or [])[:12])
            sec_txt = " ".join(member_secs.get(c6) or [])
            th = _match_theme_keywords(f"{concepts_txt} {sec_txt}")

        # 顺位 6：L3/L2 兜底
        if not th:
            th = _match_theme_keywords(f"{l3} {l2} {r['name']}") or FALLBACK_L2_MAP.get(l2)

        if th in STANDARD_THEMES:
            rows.append({
                "symbol": sym,
                "name": r["name"],
                "l2": l2,
                "l3": l3,
                "theme": th,
            })

    out = pd.DataFrame(rows)
    if as_of_date is None:
        _THEME_MAP_CACHE["ts"] = now_ts
        _THEME_MAP_CACHE["df"] = out
    return out.copy()


def _calibrate_theme_cycle_params(sec_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """基于历史滚动波段，统计每个主线的典型回调天数中位数(T50)与回调幅度中位数(D50)."""
    out: dict[str, dict[str, float]] = {}
    for th, g in sec_df.groupby("theme"):
        g = g.sort_values("dt").reset_index(drop=True)
        if len(g) < 60:
            out[th] = {"t50": 6.0, "d50": 8.0}
            continue
        nav = (1.0 + g["sec_ret"].fillna(0.0) / 100.0).cumprod().values
        # 识别滚动 20 日高点后的独立回调段（回撤 >= 3.5% 且随后修复 >= 3.5%）
        peak = nav[0]
        peak_i = 0
        in_dd = False
        trough = nav[0]
        trough_i = 0
        durations, depths = [], []
        for i in range(1, len(nav)):
            v = nav[i]
            if not in_dd:
                if v >= peak:
                    peak = v
                    peak_i = i
                elif (v / peak - 1.0) <= -0.035:
                    in_dd = True
                    trough = v
                    trough_i = i
            else:
                if v < trough:
                    trough = v
                    trough_i = i
                elif (v / trough - 1.0) >= 0.035 or (i - trough_i) >= 8:
                    dd_pct = abs((trough / peak - 1.0) * 100.0)
                    dd_days = max(1, trough_i - peak_i)
                    if 2 <= dd_days <= 30 and 3.5 <= dd_pct <= 35.0:
                        durations.append(float(dd_days))
                        depths.append(float(dd_pct))
                    peak = v
                    peak_i = i
                    in_dd = False
        t50 = float(np.median(durations)) if len(durations) >= 4 else 6.0
        d50 = float(np.median(depths)) if len(depths) >= 4 else 8.0
        out[th] = {"t50": round(np.clip(t50, 3.0, 14.0), 1), "d50": round(np.clip(d50, 4.5, 16.0), 1)}
    return out


def compute_dynamic_sector_clock(
    as_of_date: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """计算 16 大 STANDARD_THEMES 的动态板块时钟、大盘阶段、跌停潮深空间锁与跷跷板属性.

    严格零未来函数：若传入 `as_of_date`（YYYY-MM-DD），只读取 `<= as_of_date` 的数据。
    """
    now_ts = time.time()
    if (
        as_of_date is None
        and not force_refresh
        and _CLOCK_CACHE["data"] is not None
        and (now_ts - _CLOCK_CACHE["ts"] < _CLOCK_CACHE_TTL_SEC)
    ):
        return _CLOCK_CACHE["data"]

    lake_dir = BASE_DIR / "data" / "cnequity-all"
    if not lake_dir.exists():
        return {"ok": False, "error": "本地 CNEquity 数据湖未就绪"}

    theme_df = build_standard_theme_map(force_refresh=force_refresh, as_of_date=as_of_date)
    if theme_df.empty:
        return {"ok": False, "error": "未能构建 16 大主线映射"}

    globs = _lake_globs()
    con = duckdb.connect()
    con.execute("SET threads TO 8;")
    con.register("theme_map", theme_df)

    if as_of_date:
        sec_start_expr = f"DATE '{as_of_date}' - INTERVAL 730 DAY"
        mkt_start_expr = f"DATE '{as_of_date}' - INTERVAL 400 DAY"
        date_cond = f"AND d.trade_date <= DATE '{as_of_date}'"
    else:
        sec_start_expr = "DATE '2024-01-01'"
        mkt_start_expr = "DATE '2025-01-01'"
        date_cond = ""

    # 1. 拉取近 2 年 16 大主线每日聚合统计（严格按 (symbol, trade_date) 去重）
    sec_daily = con.execute(f"""
        WITH b AS (
            SELECT d.symbol, tm.theme, CAST(d.trade_date AS DATE) AS dt,
                   CAST(d.open AS DOUBLE) AS open, CAST(d.high AS DOUBLE) AS high,
                   CAST(d.low AS DOUBLE) AS low, CAST(d.close AS DOUBLE) AS close,
                   CAST(d.amount AS DOUBLE) AS amount
            FROM read_parquet('{globs["bars"]}', hive_partitioning=true) d
            INNER JOIN theme_map tm ON d.symbol = tm.symbol
            WHERE d.trade_date >= {sec_start_expr} {date_cond}
              AND d.close > 0 AND d.open > 0 AND d.high >= d.low
            QUALIFY row_number() OVER (PARTITION BY d.symbol, d.trade_date ORDER BY d.amount DESC) = 1
        ),
        s_ret AS (
            SELECT symbol, theme, dt, open, high, low, close, amount,
                   LAG(close, 1) OVER (PARTITION BY symbol ORDER BY dt) AS pre_c
            FROM b
        ),
        tagged AS (
            SELECT *,
                   CASE WHEN starts_with(symbol, '300') OR starts_with(symbol, '301') OR starts_with(symbol, '688') THEN 1.20 ELSE 1.10 END AS zt_mult,
                   CASE WHEN starts_with(symbol, '300') OR starts_with(symbol, '301') OR starts_with(symbol, '688') THEN 0.80 ELSE 0.90 END AS dt_mult
            FROM s_ret
            WHERE pre_c IS NOT NULL AND pre_c > 0
        )
        SELECT theme, CAST(dt AS VARCHAR) AS dt,
               COUNT(*) AS cnt,
               AVG((close / pre_c - 1.0) * 100.0) AS sec_ret,
               SUM(amount) / 1e8 AS sec_amt_yi,
               SUM(CASE WHEN close >= ROUND(pre_c * zt_mult, 2) - 0.005 THEN 1 ELSE 0 END) AS zt_cnt,
               SUM(CASE WHEN high >= ROUND(pre_c * zt_mult, 2) - 0.005 AND close < ROUND(pre_c * zt_mult, 2) - 0.005 THEN 1 ELSE 0 END) AS zb_cnt,
               SUM(CASE WHEN close <= ROUND(pre_c * dt_mult, 2) + 0.005 THEN 1 ELSE 0 END) AS dt_cnt,
               AVG(CASE WHEN high > low THEN (LEAST(open, close) - low) / (high - low) ELSE 0.0 END) AS avg_lower_wick
        FROM tagged
        GROUP BY theme, dt
        ORDER BY theme, dt
    """).df()

    if sec_daily.empty:
        return {"ok": False, "error": "数据湖中无有效板块日线"}

    # 2. 全市场情绪 & 沪深300基准日线
    mkt_daily = con.execute(f"""
        WITH b AS (
            SELECT d.symbol, CAST(d.trade_date AS DATE) AS dt,
                   CAST(d.close AS DOUBLE) AS close, CAST(d.high AS DOUBLE) AS high,
                   CAST(d.amount AS DOUBLE) AS amount
            FROM read_parquet('{globs["bars"]}', hive_partitioning=true) d
            WHERE d.trade_date >= {mkt_start_expr} {date_cond}
              AND NOT ends_with(d.symbol, '.BJ')
              AND d.close > 0
            QUALIFY row_number() OVER (PARTITION BY d.symbol, d.trade_date ORDER BY d.amount DESC) = 1
        ),
        r AS (
            SELECT symbol, dt, close, high, amount,
                   LAG(close, 1) OVER (PARTITION BY symbol ORDER BY dt) AS pre_c,
                   CASE WHEN starts_with(symbol, '300') OR starts_with(symbol, '301') OR starts_with(symbol, '688') THEN 1.20 ELSE 1.10 END AS zt_mult,
                   CASE WHEN starts_with(symbol, '300') OR starts_with(symbol, '301') OR starts_with(symbol, '688') THEN 0.80 ELSE 0.90 END AS dt_mult
            FROM b
        )
        SELECT CAST(dt AS VARCHAR) AS dt,
               COUNT(*) AS total_cnt,
               SUM(CASE WHEN close > pre_c THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS up_ratio,
               MEDIAN((close / pre_c - 1.0) * 100.0) AS med_ret,
               MEDIAN(CASE WHEN starts_with(symbol, '300') OR starts_with(symbol, '301') OR starts_with(symbol, '688')
                           THEN (close / pre_c - 1.0) * 100.0 END) AS sc_ret,
               MEDIAN(CASE WHEN NOT (starts_with(symbol, '300') OR starts_with(symbol, '301') OR starts_with(symbol, '688'))
                           THEN (close / pre_c - 1.0) * 100.0 END) AS main_ret,
               SUM(amount) / 1e8 AS total_amt_yi,
               SUM(CASE WHEN close >= ROUND(pre_c * zt_mult, 2) - 0.005 THEN 1 ELSE 0 END) AS mkt_zt,
               SUM(CASE WHEN close <= ROUND(pre_c * dt_mult, 2) + 0.005 THEN 1 ELSE 0 END) AS mkt_dt
        FROM r
        WHERE pre_c IS NOT NULL AND pre_c > 0
        GROUP BY dt
        ORDER BY dt
    """).df()

    idx_df = con.execute(f"""
        SELECT CAST(d.trade_date AS VARCHAR) AS dt, CAST(d.close AS DOUBLE) AS idx_close
        FROM read_parquet('{globs["idx"]}', hive_partitioning=true) d
        WHERE d.symbol IN ('000300.SH', '000001.SH') AND d.trade_date >= {mkt_start_expr} {date_cond}
        QUALIFY row_number() OVER (PARTITION BY d.trade_date ORDER BY CASE WHEN d.symbol='000300.SH' THEN 1 ELSE 2 END) = 1
        ORDER BY d.trade_date
    """).df()

    mkt_daily = mkt_daily.merge(idx_df, on="dt", how="left").sort_values("dt").reset_index(drop=True)
    mkt_daily["idx_ret"] = mkt_daily["idx_close"].pct_change() * 100.0
    mkt_daily["idx_ma5"] = mkt_daily["idx_close"].rolling(5).mean()
    mkt_daily["idx_ma20"] = mkt_daily["idx_close"].rolling(20).mean()
    mkt_daily["mkt_dt_3d"] = mkt_daily["mkt_dt"].rolling(3).sum()
    mkt_daily["up_ratio_3d"] = mkt_daily["up_ratio"].rolling(3).mean()

    # V2.5 第一层：全A等权 + 双创(科创+创业)双锚指数 + 四维自适应连续评分 + 🟠冰点触底蓄势 + 风格风向标
    mkt_daily["eq_nav"] = (1.0 + mkt_daily["med_ret"].fillna(0.0) / 100.0).cumprod() * 1000.0
    mkt_daily["eq_ma5"] = mkt_daily["eq_nav"].rolling(5, min_periods=3).mean()
    mkt_daily["eq_ma20"] = mkt_daily["eq_nav"].rolling(20, min_periods=10).mean()
    mkt_daily["eq_slope5"] = (mkt_daily["eq_ma20"] / mkt_daily["eq_ma20"].shift(5) - 1.0) * 100.0

    mkt_daily["sc_nav"] = (1.0 + mkt_daily["sc_ret"].fillna(0.0) / 100.0).cumprod() * 1000.0
    mkt_daily["sc_ma5"] = mkt_daily["sc_nav"].rolling(5, min_periods=3).mean()
    mkt_daily["sc_ma20"] = mkt_daily["sc_nav"].rolling(20, min_periods=10).mean()
    mkt_daily["sc_slope5"] = (mkt_daily["sc_ma20"] / mkt_daily["sc_ma20"].shift(5) - 1.0) * 100.0

    mkt_daily["main_nav"] = (1.0 + mkt_daily["main_ret"].fillna(0.0) / 100.0).cumprod() * 1000.0
    mkt_daily["sc_ret_5d"] = (mkt_daily["sc_nav"] / mkt_daily["sc_nav"].shift(5) - 1.0) * 100.0
    mkt_daily["main_ret_5d"] = (mkt_daily["main_nav"] / mkt_daily["main_nav"].shift(5) - 1.0) * 100.0

    mkt_daily["amt_ma20"] = mkt_daily["total_amt_yi"].rolling(20, min_periods=5).mean()
    mkt_daily["amt_ratio"] = mkt_daily["total_amt_yi"] / mkt_daily["amt_ma20"].clip(lower=1.0)
    mkt_daily["amt_dod"] = mkt_daily["total_amt_yi"] / mkt_daily["total_amt_yi"].shift(1).clip(lower=1.0)

    dt_vals = mkt_daily["mkt_dt"].values
    dt_rank60_list = [float((dt_vals[max(0, i - 59) : i + 1] <= dt_vals[i]).mean()) for i in range(len(dt_vals))]
    mkt_daily["dt_rank60"] = dt_rank60_list

    v25_scores: list[float] = []
    v25_parts: list[dict[str, float]] = []
    for row in mkt_daily.to_dict(orient="records"):
        if pd.isna(row["eq_ma20"]) or row["eq_ma20"] <= 0:
            v25_scores.append(50.0)
            v25_parts.append({"trend": 15.0, "vp": 12.5, "breadth": 12.5, "risk": 10.0})
            continue
        # 1. 趋势结构(30分) = 全A等权(18分) + 双创进攻(12分)
        eq_bias = (row["eq_nav"] / row["eq_ma20"] - 1.0) * 100.0
        eq_slp = float(row["eq_slope5"] or 0.0)
        eq_sc = (
            float(np.clip((eq_bias + 4.0) / 8.0, 0.0, 1.0)) * 8.5
            + float(np.clip((eq_slp + 2.0) / 4.0, 0.0, 1.0)) * 6.0
            + (3.5 if row["eq_nav"] >= row["eq_ma5"] >= row["eq_ma20"] else (1.8 if row["eq_nav"] >= row["eq_ma20"] else 0.0))
        )
        sc_ma20 = float(row["sc_ma20"] or row["sc_nav"])
        sc_bias = (row["sc_nav"] / sc_ma20 - 1.0) * 100.0 if sc_ma20 > 0 else 0.0
        sc_slp = float(row["sc_slope5"] or 0.0)
        sc_sc = (
            float(np.clip((sc_bias + 5.0) / 10.0, 0.0, 1.0)) * 5.5
            + float(np.clip((sc_slp + 2.5) / 5.0, 0.0, 1.0)) * 4.0
            + (2.5 if row["sc_nav"] >= row["sc_ma5"] >= sc_ma20 else (1.2 if row["sc_nav"] >= sc_ma20 else 0.0))
        )
        trend_sc = round(eq_sc + sc_sc, 1)

        # 2. 量能与量价配合(25分)（引入成交额环比缓冲：区分“放量砸盘”与“天量普涨次日环比缩量分歧”）
        ar = float(row["amt_ratio"] or 1.0)
        dod = float(row["amt_dod"]) if pd.notna(row.get("amt_dod")) else 1.0
        med = float(row["med_ret"] or 0.0)
        if med >= 0.3:
            vp_sc = float(np.clip(14.0 + (ar - 0.75) * 20.0, 12.0, 25.0))
        elif med <= -0.3:
            base_dn = float(np.clip(12.0 - (ar - 0.75) * 22.0, 0.0, 13.0))
            depth_pen = float(np.clip((-med - 0.5) * 3.0, 0.0, 8.0))
            vp_sc = max(0.0, base_dn - depth_pen)
            # 若较昨日明显缩量(<=0.90x)且跌幅温和(>-1.8%)，按良性缩量分歧给予缓冲，不误杀成放量砸盘
            if dod <= 0.90 and med > -1.8:
                vp_sc = max(vp_sc, float(np.clip(12.0 - abs(med) * 2.5 + (0.90 - dod) * 15.0, 6.0, 13.5)))
        else:
            vp_sc = float(np.clip(13.0 + (ar - 0.90) * 8.0, 10.0, 18.0))
        vp_sc = round(vp_sc, 1)

        # 3. 市场广度与赚钱效应(25分)
        up_now = float(row["up_ratio"])
        up_3 = float(row["up_ratio_3d"]) if pd.notna(row["up_ratio_3d"]) else up_now
        breadth_sc = round(float(np.clip((up_now * 0.7 + up_3 * 0.3) / 100.0, 0.0, 1.0)) * 25.0, 1)

        # 4. 自适应风险(20分)
        zt_c, dt_c = int(row["mkt_zt"]), int(row["mkt_dt"])
        zt_ratio = zt_c / (zt_c + dt_c) if (zt_c + dt_c) > 0 else 0.5
        dt_safe = 1.0 - float(row["dt_rank60"])
        risk_sc = round((zt_ratio * 0.65 + dt_safe * 0.35) * 20.0, 1)

        tot = round(trend_sc + vp_sc + breadth_sc + risk_sc, 1)
        v25_scores.append(tot)
        v25_parts.append({"trend": trend_sc, "vp": vp_sc, "breadth": breadth_sc, "risk": risk_sc})

    mkt_daily["v25_score"] = v25_scores
    mkt_daily["low_cnt_5d"] = (mkt_daily["v25_score"] < 35.0).astype(int).rolling(5, min_periods=1).sum()
    mkt_daily["dt_peak_4d"] = mkt_daily["mkt_dt"].rolling(4, min_periods=1).max()

    latest_dt = str(mkt_daily["dt"].iloc[-1])
    last_mkt = mkt_daily.iloc[-1]
    last_parts = v25_parts[-1]
    mkt_score = float(last_mkt["v25_score"])
    mkt_dt_today = int(last_mkt["mkt_dt"])
    mkt_dt_3d = int(last_mkt["mkt_dt_3d"]) if pd.notna(last_mkt["mkt_dt_3d"]) else mkt_dt_today
    mkt_zt_today = int(last_mkt["mkt_zt"])
    total_amt_yi = float(last_mkt["total_amt_yi"])
    amt_ratio_today = round(float(last_mkt["amt_ratio"] or 1.0), 2)
    amt_dod_today = round(float(last_mkt["amt_dod"]) if pd.notna(last_mkt.get("amt_dod")) else 1.0, 2)
    med_ret_today = round(float(last_mkt["med_ret"] or 0.0), 2)
    up_ratio = float(last_mkt["up_ratio"])
    eq_above_ma5 = bool(pd.notna(last_mkt["eq_ma5"]) and last_mkt["eq_nav"] >= last_mkt["eq_ma5"])
    eq_above_ma20 = bool(pd.notna(last_mkt["eq_ma20"]) and last_mkt["eq_nav"] >= last_mkt["eq_ma20"])
    sc_above_ma20 = bool(pd.notna(last_mkt["sc_ma20"]) and last_mkt["sc_nav"] >= last_mkt["sc_ma20"])
    idx_above_ma20 = eq_above_ma20

    # 系统性跌停潮深空间锁（3日跌停>=90且当日>=25）
    crash_wave_lock = bool(mkt_dt_3d >= 90 and mkt_dt_today >= 25)

    # 🟠 冰点触底蓄势检测（连续低分 + 地量 / 跌停衰减 / 极端情绪冰点）
    low5 = int(last_mkt["low_cnt_5d"])
    dt_pk4 = float(last_mkt["dt_peak_4d"] or 0.0)
    bot_reasons: list[str] = []
    if low5 >= 3 and mkt_score < 38.0:
        if amt_ratio_today <= 0.88:
            bot_reasons.append(f"地量({amt_ratio_today:.2f}x)")
        if dt_pk4 >= 20 and mkt_dt_today <= dt_pk4 * 0.65:
            bot_reasons.append(f"跌停衰减({mkt_dt_today}/{int(dt_pk4)})")
        if up_ratio <= 15.0:
            bot_reasons.append(f"极端冰点(涨{up_ratio:.1f}%)")
    bottom_ready = bool(len(bot_reasons) >= 1)
    bottom_reason = "+".join(bot_reasons)

    # ⚡ 弱市修复窗检测（下跌结构 MA20 下方，但已站稳 MA5 + 涨停/跌停比健康 + 未放量破位 → 捕捉 B 浪短线修复）
    zt_dt_ok = bool(mkt_dt_today <= 20 and mkt_zt_today >= max(35, int(mkt_dt_today * 2.5)))
    not_dump_today = bool(med_ret_today > -2.0 and not (med_ret_today <= -0.8 and amt_dod_today >= 1.05))
    weak_rebound = bool((not eq_above_ma20) and eq_above_ma5 and (not crash_wave_lock) and zt_dt_ok and not_dump_today)
    weak_rebound_reason = (
        f"MA20下站稳MA5 · 涨停{mkt_zt_today}/跌停{mkt_dt_today} · 环比量{amt_dod_today:.2f}x"
        if weak_rebound else ""
    )

    # 风格风向标（双创近5日相对主板超额 + 双创趋势）
    sc_excess_5d = round(float((last_mkt["sc_ret_5d"] or 0.0) - (last_mkt["main_ret_5d"] or 0.0)), 2)
    if sc_excess_5d >= 1.5 and sc_above_ma20:
        style_compass = "🚀 进攻成长风（优先双创/科技主线）"
    elif sc_excess_5d <= -1.5 or (not sc_above_ma20 and not eq_above_ma20):
        style_compass = "🛡️ 防御避险风（优先红利/消费/稀土/黄金/电力，慎接科技飞刀）"
    else:
        style_compass = "🔄 均衡轮动风（按涨停密度与主线强度自然排序）"

    # V2.8 实证校准连续总分 → 仓位基调映射（2024-2026 三年全正收益 +80.29% / 回撤 -15.66% 校准）
    if mkt_score >= 60.0:
        allowed_slots = 4
        gate_label = f"🟢 顺势进攻({mkt_score:.1f}分 · 满4仓)"
        gate_reason = (
            f"趋势{last_parts['trend']}/30 · 量价{last_parts['vp']}/25(量比{amt_ratio_today}x) · "
            f"广度{last_parts['breadth']}/25(涨{up_ratio:.1f}%) · 风险{last_parts['risk']}/20，顺势满4仓配合移动止盈止损吃主升"
        )
    elif bottom_ready and (not crash_wave_lock):
        allowed_slots = 2
        gate_label = f"🟠 冰点蓄势({mkt_score:.1f}分 · 开2仓高胜率窗)"
        gate_reason = (
            f"连续低分({low5}/5天)且出现触底信号[{bottom_reason}]（实证T+5胜率57.3%/均益+2.18%）："
            f"高赔率左侧出手窗，允许开2仓优选模式一低位优质股"
        )
    elif mkt_score >= 50.0:
        allowed_slots = 1
        if weak_rebound:
            gate_label = f"⚡ 弱市修复({mkt_score:.1f}分 · 限1仓/T+2快出)"
            gate_reason = (
                f"[{weak_rebound_reason}] MA20下方短期情绪修复：限1仓轻仓试探，严守T+1/T+2兑现与防守位"
            )
        else:
            gate_label = f"🟡 震荡防守({mkt_score:.1f}分 · 严控1仓)"
            gate_reason = (
                f"趋势{last_parts['trend']}/30 · 量价{last_parts['vp']}/25(量比{amt_ratio_today}x) · "
                f"广度{last_parts['breadth']}/25(涨{up_ratio:.1f}%) · 风险{last_parts['risk']}/20，震荡期严控1仓只做最拔尖前排"
            )
    elif mkt_score >= 45.0 and weak_rebound:
        allowed_slots = 1
        gate_label = f"⚡ 弱市修复({mkt_score:.1f}分 · 限1仓/T+2快出)"
        gate_reason = (
            f"[{weak_rebound_reason}] 下跌趋势中的短线情绪修复窗：仅限1仓快进快出，摸第一止盈位或T+2兑现防二次下杀"
        )
    else:
        allowed_slots = 0
        gate_label = f"🔴 防守关闸({mkt_score:.1f}分 · 0仓/旧仓破MA5减)"
        gate_reason = (
            f"趋势{last_parts['trend']}/30 · 量价{last_parts['vp']}/25(量比{amt_ratio_today}x/环比{amt_dod_today}x) · "
            f"广度{last_parts['breadth']}/25(涨{up_ratio:.1f}%) · 风险{last_parts['risk']}/20(跌停{mkt_dt_today})，"
            f"严控空仓不开新仓，已有老仓收紧至MA5防守防主跌浪"
        )

    # 市场阶段判定与周期系数
    if mkt_score < 35.0 or crash_wave_lock:
        market_regime = "冰点/退潮"
        regime_mult = 1.35
    elif mkt_score >= 65.0 and mkt_zt_today >= 65 and mkt_dt_today <= 15:
        market_regime = "主升强势"
        regime_mult = 0.75
    else:
        market_regime = "震荡轮动"
        regime_mult = 1.00

    # 3. 历史周期标定 + 逐主线计算动态时钟
    cycle_params = _calibrate_theme_cycle_params(sec_daily)
    mkt_lookup = mkt_daily.set_index("dt")[["total_amt_yi", "idx_ret"]]
    theme_stock_counts = theme_df.groupby("theme")["symbol"].nunique().to_dict()

    theme_rows = []
    for th in STANDARD_THEMES:
        g = sec_daily[sec_daily["theme"] == th].sort_values("dt").reset_index(drop=True)
        if len(g) < 30:
            continue
        g = g.merge(mkt_lookup, on="dt", how="left")
        g["nav"] = (1.0 + g["sec_ret"].fillna(0.0) / 100.0).cumprod()
        g["amt_share"] = np.where(g["total_amt_yi"] > 0, g["sec_amt_yi"] / g["total_amt_yi"] * 100.0, 0.0)

        # 近 25 日窗口找高点与调整进度
        win = g.tail(25).reset_index(drop=True)
        peak_idx = int(win["nav"].idxmax())
        peak_nav = float(win.loc[peak_idx, "nav"])
        peak_amt = float(win["sec_amt_yi"].max())
        cur = win.iloc[-1]
        cur_nav = float(cur["nav"])

        dd_days = int(len(win) - 1 - peak_idx)
        dd_pct = round((cur_nav / peak_nav - 1.0) * 100.0, 2)  # 负值
        dd_abs = abs(min(0.0, dd_pct))
        vol_vs_peak = round(float(cur["sec_amt_yi"]) / peak_amt, 2) if peak_amt > 0 else 1.0

        # 近期活跃度（10 日累计涨停、涨停密度 & 10 日收益）
        zt_10d = int(g["zt_cnt"].tail(10).sum())
        stk_cnt = max(1, int(theme_stock_counts.get(th, 50)))
        zt_density_10d = round(zt_10d / stk_cnt * 100.0, 2)
        zt_today = int(cur["zt_cnt"])
        zb_today = int(cur["zb_cnt"])
        zb_rate_today = round(zb_today / (zt_today + zb_today) * 100.0, 1) if (zt_today + zb_today) > 0 else 0.0
        ret_5d = round((cur_nav / float(g["nav"].iloc[-6]) - 1.0) * 100.0, 2) if len(g) >= 6 else 0.0
        ret_10d = round((cur_nav / float(g["nav"].iloc[-11]) - 1.0) * 100.0, 2) if len(g) >= 11 else 0.0

        # 跷跷板属性（近 20 日与沪深300相关性）与拥挤度分位（60 日成交额占比分位）
        recent20 = g.tail(20)
        corr_idx = float(recent20["sec_ret"].corr(recent20["idx_ret"])) if recent20["idx_ret"].notna().sum() >= 10 else 0.5
        if np.isnan(corr_idx):
            corr_idx = 0.5
        if corr_idx <= 0.25:
            seesaw_tag = "逆指数/防守跷跷板"
        elif corr_idx >= 0.65:
            seesaw_tag = "顺指数共振"
        else:
            seesaw_tag = "独立轮动"

        share_60 = g["amt_share"].tail(60)
        crowding_pct = round(float((share_60 <= cur["amt_share"]).mean() * 100.0), 0) if len(share_60) >= 10 else 50.0

        # 动态目标周期与 4 维左侧共振判定
        cp = cycle_params.get(th, {"t50": 6.0, "d50": 8.0})
        t_need = round(max(2.0, cp["t50"] * 0.60 * regime_mult), 1)
        d_need = round(max(3.5, cp["d50"] * 0.65 * regime_mult), 1)

        # 跌停潮锁生效时，强行抬高深空间门槛
        if crash_wave_lock:
            t_eff = max(t_need, 7.0)
            d_eff = max(d_need, 14.0, round(cp["d50"] * 1.6, 1))
        else:
            t_eff = t_need
            d_eff = d_need

        dim_time = dd_days >= t_eff
        dim_space = dd_abs >= d_eff
        dim_shrink = vol_vs_peak <= 0.68
        # 恐慌释放信号：近 3 日内出现过单日跌超 2% 或跌停>=2，且今日止跌/收下影/跌幅收窄至 >-1.8%
        last3 = g.tail(3)
        had_panic = bool((last3["sec_ret"] <= -2.0).any() or (last3["dt_cnt"] >= 2).any() or dd_abs >= d_eff)
        dim_panic = bool(had_panic and (float(cur["sec_ret"]) >= -1.8 or float(cur["avg_lower_wick"]) >= 0.32))
        dim_score = int(dim_time) + int(dim_space) + int(dim_shrink) + int(dim_panic)

        is_active = bool(zt_10d >= 8 or zt_today >= 3 or ret_10d >= 4.0)

        if dd_days <= 2 and dd_abs < 2.5 and (zt_today >= 2 or ret_5d >= 2.0):
            stage = "🔥主升强势"
            action_hint = "右侧跟随/双放量三浪(3B)/早盘共振(2)"
        elif dim_score == 4 and is_active:
            stage = "💎4维左侧共振"
            action_hint = "尾盘左侧试错档(3A · 0.5x，主力留给3B)"
        elif crash_wave_lock and dd_days >= 2 and dd_abs >= 3.5 and dim_score < 4:
            stage = "🔒跌停潮锁定"
            action_hint = "浅回调禁抄底(等待深空间≥14%)"
        elif dim_score == 3 and is_active and not crash_wave_lock:
            stage = "⏳接近左侧(3/4)"
            action_hint = "重点观察，等最后1维确认或做3B缩量回踩"
        elif is_active:
            stage = "🔄震荡轮动"
            action_hint = "只做3B缩量回踩或场景2早盘+1%~+3%"
        else:
            stage = "💤非活跃/休整"
            action_hint = "冷门板块跳过，聚焦活跃主线"

        theme_rows.append({
            "主线板块": th,
            "活跃": "✅" if is_active else "—",
            "高弹性活跃": "—",  # 下面按 16 主线横向涨停密度/涨幅排名回填
            "阶段判定": stage,
            "10日涨停": zt_10d,
            "涨停密度(%)": zt_density_10d,
            "今日涨停": zt_today,
            "炸板率(%)": zb_rate_today,
            "今日涨跌(%)": round(float(cur["sec_ret"]), 2),
            "回调天数": dd_days,
            "自高点回撤(%)": dd_pct,
            "量能比峰值": vol_vs_peak,
            "动态标尺(天/幅)": f"{t_eff:.0f}天 / -{d_eff:.1f}%",
            "4维命中": f"{dim_score}/4",
            "跷跷板属性": seesaw_tag,
            "拥挤分位(%)": int(crowding_pct),
            "策略动作建议": action_hint,
            # 内部计算字段
            "_is_active": is_active,
            "_is_elastic_active": False,
            "_zt_density_10d": zt_density_10d,
            "_ret_10d": ret_10d,
            "_dim_score": dim_score,
            "_dd_days": dd_days,
            "_dd_pct": dd_pct,
            "_vol_vs_peak": vol_vs_peak,
            "_zt_10d": zt_10d,
            "_zt_today": zt_today,
            "_zb_rate": zb_rate_today,
            "_sec_ret": round(float(cur["sec_ret"]), 2),
            "_stage": stage,
            "_seesaw": seesaw_tag,
        })

    clock_df = pd.DataFrame(theme_rows)
    if not clock_df.empty:
        # V2.3 P0-2 分轨主线：高弹性严格按涨停密度 Top5(≥3.5%) 或 10日涨幅 Top5(≥1.5%)，剔除大板块伪活跃
        dens_rank = clock_df["_zt_density_10d"].rank(ascending=False, method="min")
        ret10_rank = clock_df["_ret_10d"].rank(ascending=False, method="min")
        el_act = ((dens_rank <= 5) & (clock_df["_zt_density_10d"] >= 3.5)) | ((ret10_rank <= 5) & (clock_df["_ret_10d"] >= 1.5))
        clock_df["_is_elastic_active"] = el_act
        clock_df["高弹性活跃"] = np.where(el_act, "🔥", "—")
        clock_df = clock_df.sort_values(
            by=["_is_active", "_is_elastic_active", "_dim_score", "_zt_density_10d"],
            ascending=[False, False, False, False],
        ).reset_index(drop=True)

    result = {
        "ok": True,
        "as_of_date": latest_dt,
        "market_regime": market_regime,
        "regime_mult": regime_mult,
        "crash_wave_lock": crash_wave_lock,
        "mkt_score": mkt_score,
        "mkt_score_breakdown": last_parts,
        "bottom_ready": bottom_ready,
        "bottom_reason": bottom_reason,
        "weak_rebound": weak_rebound,
        "weak_rebound_reason": weak_rebound_reason,
        "style_compass": style_compass,
        "sc_excess_5d": sc_excess_5d,
        "allowed_slots": allowed_slots,
        "gate_label": gate_label,
        "gate_reason": gate_reason,
        "market_summary": {
            "mkt_zt": mkt_zt_today,
            "mkt_dt": mkt_dt_today,
            "mkt_dt_3d": mkt_dt_3d,
            "up_ratio": round(up_ratio, 1),
            "med_ret": med_ret_today,
            "total_amt_yi": round(total_amt_yi, 0),
            "amt_ratio_20": amt_ratio_today,
            "amt_dod_ratio": amt_dod_today,
            "eq_above_ma5": eq_above_ma5,
            "idx_above_ma20": idx_above_ma20,
            "sc_above_ma20": sc_above_ma20,
        },
        "clock_df": clock_df,
        "lake_freshness": check_lake_freshness(latest_dt),
    }
    if as_of_date is None:
        _CLOCK_CACHE["ts"] = now_ts
        _CLOCK_CACHE["data"] = result
    return result


def check_lake_freshness(lake_date: str | None = None) -> dict[str, Any]:
    """校验本地 CNEquity 日线湖新鲜度：自动对比最近一个已收盘工作日，滞后立即告警."""
    now_dt = datetime.now()
    hhmm = int(now_dt.strftime("%H%M"))
    wd = now_dt.weekday()

    if wd == 5:  # 周六
        exp_dt = now_dt - timedelta(days=1)
    elif wd == 6:  # 周日
        exp_dt = now_dt - timedelta(days=2)
    elif hhmm >= 1530:
        exp_dt = now_dt
    else:
        exp_dt = now_dt - timedelta(days=3 if wd == 0 else 1)
    expected_str = exp_dt.strftime("%Y-%m-%d")

    if not lake_date:
        try:
            globs = _lake_globs()
            con = duckdb.connect()
            mx = con.execute(
                f"SELECT CAST(MAX(trade_date) AS VARCHAR) FROM read_parquet('{globs['bars']}', hive_partitioning=true)"
            ).fetchone()[0]
            lake_date = str(mx or "")[:10]
        except Exception:
            lake_date = ""

    if not lake_date:
        return {
            "ok": False,
            "is_stale": True,
            "severity": "critical",
            "lake_date": "未知",
            "expected_date": expected_str,
            "lag_bdays": 99,
            "message": f"🚨 本地日线湖未就绪（期望最新 {expected_str}），请先同步日线！",
            "sync_cmd": f".venv/bin/cnequity sync --config data/cnequity-all/cnequity.toml --datasets daily_bars,index_bars --end {expected_str}",
        }

    try:
        d_lake = datetime.strptime(lake_date[:10], "%Y-%m-%d").date()
        d_exp = exp_dt.date()
        if d_lake >= d_exp:
            lag_bdays = 0
        else:
            lag_bdays = 0
            cur = d_lake + timedelta(days=1)
            while cur <= d_exp:
                if cur.weekday() < 5:
                    lag_bdays += 1
                cur += timedelta(days=1)
    except Exception:
        lag_bdays = 0

    is_stale = lag_bdays >= 1
    if not is_stale:
        return {
            "ok": True,
            "is_stale": False,
            "severity": "ok",
            "lake_date": lake_date[:10],
            "expected_date": expected_str,
            "lag_bdays": 0,
            "message": f"✅ 本地日线湖已是最新（{lake_date[:10]}）",
            "sync_cmd": "",
        }

    next_start = (datetime.strptime(lake_date[:10], "%Y-%m-%d") + timedelta(days=1)).strftime("%Y-%m-%d")
    sync_cmd = (
        f".venv/bin/cnequity sync --config data/cnequity-all/cnequity.toml "
        f"--datasets daily_bars,index_bars --start {next_start} --end {expected_str}"
    )
    in_market = bool(wd < 5 and 915 <= hhmm <= 1505)
    severity = "critical" if (lag_bdays >= 2 or in_market) else "warn"
    msg = (
        f"🚨 本地日线湖滞后 {lag_bdays} 个交易日（当前仅至 `{lake_date[:10]}`，应至少覆盖 `{expected_str}`）！"
        f"继续使用会导致第一层大盘闸门、MA均线与选股失真，请先同步日线。"
    )
    return {
        "ok": True,
        "is_stale": True,
        "severity": severity,
        "lake_date": lake_date[:10],
        "expected_date": expected_str,
        "lag_bdays": lag_bdays,
        "message": msg,
        "sync_cmd": sync_cmd,
    }


def fetch_lhb_heat_anchor(force_refresh: bool = False) -> dict[str, Any]:
    """全市场龙虎榜买卖比 & 游资认准板块锚定（严格只作超短妖股热度锚定，不参与任何选股排序打分）."""
    now_ts = time.time()
    if (
        not force_refresh
        and _LHB_ANCHOR_CACHE["data"] is not None
        and (now_ts - _LHB_ANCHOR_CACHE["ts"] < _LHB_ANCHOR_TTL_SEC)
    ):
        return _LHB_ANCHOR_CACHE["data"]

    rows_clean: list[dict[str, Any]] = []
    trade_date = ""
    src_label = ""

    # 1. 优先 0 积分拉取东财最新交易日龙虎榜
    try:
        import httpx

        url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
        params = {
            "sortColumns": "TRADE_DATE,BILLBOARD_NET_AMT",
            "sortTypes": "-1,-1",
            "pageSize": "150",
            "pageNumber": "1",
            "reportName": "RPT_DAILYBILLBOARD_DETAILSNEW",
            "columns": "SECURITY_CODE,SECUCODE,SECURITY_NAME_ABBR,TRADE_DATE,BILLBOARD_BUY_AMT,BILLBOARD_SELL_AMT,BILLBOARD_NET_AMT",
        }
        with httpx.Client(trust_env=False, timeout=6.0) as cli:
            resp = cli.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"})
            data_list = (resp.json().get("result") or {}).get("data") or []
        if data_list:
            trade_date = str(data_list[0].get("TRADE_DATE") or "")[:10]
            seen_sym: set[str] = set()
            for it in data_list:
                dt_i = str(it.get("TRADE_DATE") or "")[:10]
                if dt_i != trade_date:
                    continue
                sym = str(it.get("SECUCODE") or "").strip().upper()
                if not sym or sym.endswith(".BJ") or sym in seen_sym:
                    continue
                seen_sym.add(sym)
                buy_v = float(it.get("BILLBOARD_BUY_AMT") or 0.0) / 1e8
                sell_v = float(it.get("BILLBOARD_SELL_AMT") or 0.0) / 1e8
                net_v = float(it.get("BILLBOARD_NET_AMT") or 0.0) / 1e8
                rows_clean.append({
                    "symbol": sym,
                    "name": str(it.get("SECURITY_NAME_ABBR") or sym),
                    "buy_yi": buy_v,
                    "sell_yi": sell_v,
                    "net_yi": net_v,
                })
            src_label = "eastmoney_live"
    except Exception:
        rows_clean = []

    # 2. 兜底回退本地 CNEquity dragon_tiger 最新一日
    if not rows_clean:
        try:
            lhb_glob = (BASE_DIR / "data" / "cnequity-all" / "staging" / "dragon_tiger/**/*.parquet").as_posix()
            con = duckdb.connect()
            df_l = con.execute(f"""
                WITH latest AS (
                    SELECT MAX(trade_date) AS mx FROM read_parquet('{lhb_glob}', hive_partitioning=true)
                )
                SELECT CAST(d.trade_date AS VARCHAR) AS dt, d.symbol,
                       SUM(d.buy_amount)/1e8 AS buy_yi,
                       SUM(d.sell_amount)/1e8 AS sell_yi,
                       SUM(d.net_amount)/1e8 AS net_yi
                FROM read_parquet('{lhb_glob}', hive_partitioning=true) d, latest
                WHERE d.trade_date = latest.mx AND NOT ends_with(d.symbol, '.BJ')
                GROUP BY d.trade_date, d.symbol
            """).df()
            if not df_l.empty:
                trade_date = str(df_l["dt"].iloc[0])[:10]
                for r in df_l.to_dict(orient="records"):
                    rows_clean.append({
                        "symbol": str(r["symbol"]),
                        "name": str(r["symbol"]),
                        "buy_yi": float(r["buy_yi"] or 0.0),
                        "sell_yi": float(r["sell_yi"] or 0.0),
                        "net_yi": float(r["net_yi"] or 0.0),
                    })
                src_label = "local_lake"
        except Exception:
            pass

    if not rows_clean:
        return {"ok": False, "error": "暂未获取到龙虎榜数据"}

    ldf = pd.DataFrame(rows_clean)
    lhb_cnt = len(ldf)
    tot_buy = round(float(ldf["buy_yi"].sum()), 1)
    tot_sell = round(float(ldf["sell_yi"].sum()), 1)
    tot_net = round(float(ldf["net_yi"].sum()), 1)
    bs_ratio = round(tot_buy / tot_sell, 2) if tot_sell > 0 else 1.0
    net_buy_cnt = int((ldf["net_yi"] > 0).sum())
    net_buy_pct = round(net_buy_cnt * 100.0 / max(1, lhb_cnt), 1)

    # 映射 16 大主线，聚合游资净买入最集中的 Top 3 板块（不参与个股排序，仅展示风向）
    top_sectors: list[dict[str, Any]] = []
    try:
        tm = build_standard_theme_map()
        if not tm.empty:
            m_df = ldf.merge(tm[["symbol", "name", "theme"]], on="symbol", how="left", suffixes=("", "_tm"))
            m_df["disp_name"] = m_df["name"].where(m_df["name"] != m_df["symbol"], m_df["name_tm"].fillna(m_df["symbol"]))
            m_df = m_df[m_df["theme"].notna()].copy()
            if not m_df.empty:
                sec_grp = (
                    m_df.groupby("theme")
                    .agg(
                        net_yi=("net_yi", "sum"),
                        buy_cnt=("net_yi", lambda s: int((s > 0).sum())),
                        tot_cnt=("net_yi", "count"),
                    )
                    .sort_values("net_yi", ascending=False)
                )
                for th_name, srow in sec_grp.head(3).iterrows():
                    if float(srow["net_yi"]) <= 0:
                        continue
                    reps = (
                        m_df[(m_df["theme"] == th_name) & (m_df["net_yi"] > 0)]
                        .sort_values("net_yi", ascending=False)["disp_name"]
                        .head(2)
                        .tolist()
                    )
                    top_sectors.append({
                        "theme": str(th_name),
                        "net_yi": round(float(srow["net_yi"]), 2),
                        "buy_cnt": int(srow["buy_cnt"]),
                        "tot_cnt": int(srow["tot_cnt"]),
                        "reps": reps,
                    })
    except Exception:
        top_sectors = []

    if bs_ratio <= 1.03 or (bs_ratio < 1.10 and net_buy_pct <= 48.0):
        heat_level = "cold"
        heat_label = f"🔴 游资退潮/都在卖（买卖比 {bs_ratio:.2f} · 净买占比 {net_buy_pct:.0f}%）"
        action_hint = "全市场龙虎榜整体净卖出/偏冷，提醒：明日早盘不要轻易去搞妖股弱转强，严防接力退潮！"
    elif bs_ratio >= 1.15 and net_buy_pct >= 55.0:
        heat_level = "hot"
        heat_label = f"🟢 游资积极干活/都在买（买卖比 {bs_ratio:.2f} · 净买占比 {net_buy_pct:.0f}%）"
        action_hint = "游资真金白银全面净扫货，超短线热度高！重点看下方游资认准的主线方向，明日早盘妖股按 09:25~09:35 信号果断做。"
    elif bs_ratio >= 1.12 and net_buy_pct < 50.0:
        heat_level = "neutral"
        heat_label = f"🟡 游资抱团分化（买卖比 {bs_ratio:.2f} / 净买 {tot_net:+.1f}亿，但仅 {net_buy_pct:.0f}% 票净买）"
        action_hint = "大资金集中抱团前排核心、过半后排杂毛在净卖！明日妖股只盯下方游资认准的 3 条主线核心，绝不碰后排杂毛。"
    else:
        heat_level = "neutral"
        heat_label = f"🟡 游资分歧/温和中性（买卖比 {bs_ratio:.2f} · 净买占比 {net_buy_pct:.0f}%）"
        action_hint = "龙虎榜买卖均衡，超短线属结构性轮动，明日妖股仅做最硬的早盘转强信号，不盲目普追。"

    res = {
        "ok": True,
        "source": src_label,
        "trade_date": trade_date,
        "lhb_cnt": lhb_cnt,
        "tot_buy_yi": tot_buy,
        "tot_sell_yi": tot_sell,
        "tot_net_yi": tot_net,
        "bs_ratio": bs_ratio,
        "net_buy_cnt": net_buy_cnt,
        "net_buy_pct": net_buy_pct,
        "heat_level": heat_level,
        "heat_label": heat_label,
        "action_hint": action_hint,
        "top_sectors": top_sectors,
    }
    _LHB_ANCHOR_CACHE["ts"] = now_ts
    _LHB_ANCHOR_CACHE["data"] = res
    return res


def overlay_live_market_clock(clock: dict[str, Any]) -> dict[str, Any]:
    """0 积分盘中/盘后实时校准第一层大盘基调、双创风格与实时热板（彻底告别横幅停在旧湖日期）."""
    if not clock or not clock.get("ok"):
        return clock
    out = dict(clock)
    try:
        etfs = {
            "510300.SH": "沪深300",
            "512100.SH": "中证1000",
            "588000.SH": "科创50",
            "159915.SZ": "创业板",
        }
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_snaps = ex.submit(fetch_tencent_realtime_snapshots, list(etfs.keys()))
            f_pools = ex.submit(fetch_shortline_pools)
            snaps = f_snaps.result()
            pools = f_pools.result()

        def _pct(sym: str) -> tuple[float, float]:
            s = snaps.get(sym, {})
            now, pre, avg = float(s.get("Now", 0) or 0), float(s.get("LastClose", 0) or 0), float(s.get("Average", 0) or 0)
            p = round((now / pre - 1.0) * 100.0, 2) if (now > 0 and pre > 0) else 0.0
            va = round((now / avg - 1.0) * 100.0, 2) if (now > 0 and avg > 0) else 0.0
            return p, va

        p300, va300 = _pct("510300.SH")
        p1000, va1000 = _pct("512100.SH")
        p588, va588 = _pct("588000.SH")
        p159, va159 = _pct("159915.SZ")
        sc_pct = round((p588 + p159) / 2.0, 2)
        sc_vs_300 = round(sc_pct - p300, 2)

        zt_live = int(pools.get("zt_cnt", 0)) if pools.get("ok") else 0
        zb_live = int(pools.get("zb_cnt", 0)) if pools.get("ok") else 0
        dt_live = int(pools.get("dt_cnt", 0)) if pools.get("ok") else 0
        seal_live = float(pools.get("seal_rate", 0.0)) if pools.get("ok") else 0.0
        live_date = str(pools.get("trade_date") or datetime.now().strftime("%Y-%m-%d"))
        live_top_inds = [f"{k}({v}板)" for k, v in (pools.get("top_industries") or [])[:3]]

        now_dt = datetime.now()
        hhmm = int(now_dt.strftime("%H%M"))
        is_morning = 925 <= hhmm <= 1130
        is_afternoon = 1300 <= hhmm <= 1500
        phase_tag = "🌅早盘实时" if is_morning else ("🌇午盘/尾盘实时" if is_afternoon else f"📋最新收盘({live_date})")

        # 基于实时盘口 + 涨跌停情绪动态校准当日评分（0~100）
        base_sc = float(clock.get("mkt_score", 50.0) or 50.0)
        zt_ratio_live = zt_live / (zt_live + dt_live) if (zt_live + dt_live) > 0 else 0.5
        # 实时涨跌与情绪偏移量（-28 ~ +28 分平滑调节）
        idx_drive = float(np.clip((p1000 * 0.5 + sc_pct * 0.3 + p300 * 0.2) * 8.0, -20.0, 20.0))
        mood_drive = float(np.clip((zt_ratio_live - 0.55) * 35.0, -18.0, 15.0))
        live_score = round(float(np.clip(base_sc * 0.45 + 50.0 * 0.55 + idx_drive + mood_drive, 0.0, 100.0)), 1)

        # 早盘实时否决 / 冰点修复 / 弱市修复窗识别
        live_veto = bool((p1000 <= -1.0 or sc_pct <= -1.2) and dt_live >= 15)
        live_rebound = bool(p1000 >= 0.5 and va1000 >= 0.0 and zt_live >= 25 and dt_live <= 8)
        base_below_ma20 = not bool((clock.get("market_summary") or {}).get("idx_above_ma20", True))
        live_weak_reb = bool(
            base_below_ma20
            and (not live_veto)
            and (
                live_rebound
                or (clock.get("weak_rebound") and p1000 > -1.5 and dt_live <= 20 and zt_live >= max(30, int(dt_live * 2.5)))
            )
        )

        if live_veto:
            live_slots = 0
            live_gate = f"⛔ {live_score:.0f}分·盘中否决(0仓)" if is_morning else f"🔴 {live_score:.0f}分·0仓关闸"
        elif live_score >= 60.0:
            live_slots = 4
            live_gate = f"🟢 {live_score:.0f}分·满4仓"
        elif clock.get("bottom_ready"):
            live_slots = 2
            live_gate = f"🟠 {live_score:.0f}分·冰点开2仓"
        elif live_score >= 50.0:
            live_slots = 1
            if live_weak_reb or (is_morning and live_rebound):
                live_gate = f"⚡ {live_score:.0f}分·弱市修复(限1仓)"
            else:
                live_gate = f"🟡 {live_score:.0f}分·震荡限1仓"
        elif live_score >= 45.0 and (live_weak_reb or (is_morning and live_rebound)):
            live_slots = 1
            live_gate = f"⚡ {live_score:.0f}分·弱市修复(限1仓)"
        else:
            live_slots = 0
            live_gate = f"🔴 {live_score:.0f}分·0仓关闸(破MA5减)"

        # 实时双创风格风向标
        if sc_vs_300 >= 0.6 and sc_pct > 0:
            live_style = "🚀 进攻成长风"
        elif sc_vs_300 <= -0.6 or sc_pct <= -1.2:
            live_style = "🛡️ 防御避险风"
        else:
            live_style = "🔄 均衡轮动风"

        out["live_overlay"] = {
            "phase_tag": phase_tag,
            "captured_at": now_dt.strftime("%H:%M:%S"),
            "live_date": live_date,
            "live_score": live_score,
            "live_slots": live_slots,
            "live_gate": live_gate,
            "live_style": live_style,
            "sc_vs_300": sc_vs_300,
            "p300": p300,
            "p1000": p1000,
            "sc_pct": sc_pct,
            "zt_live": zt_live,
            "zb_live": zb_live,
            "dt_live": dt_live,
            "seal_live": seal_live,
            "live_top_inds": live_top_inds,
            "detail": (
                f"{phase_tag}({now_dt.strftime('%H:%M:%S')}) | 沪深300 {p300:+.2f}% · 中证1000 {p1000:+.2f}% · 双创 {sc_pct:+.2f}% "
                f"| 涨停 {zt_live} / 炸板 {zb_live} / 跌停 {dt_live}（封板率 {seal_live:.0f}%）"
            ),
        }
    except Exception:
        pass
    return out


def _load_co_zt_partners(con: duckdb.DuckDBPyConnection, globs: dict[str, str], leader_syms: list[str]) -> dict[str, tuple[str, int]]:
    """查询近半年(180天)内与当前涨停龙头共同涨停次数最多的「历史同涨停搭档股」."""
    if not leader_syms:
        return {}
    syms_sql = ",".join(f"'{s}'" for s in leader_syms[:30])
    try:
        df = con.execute(f"""
            WITH b AS (
                SELECT symbol, CAST(trade_date AS DATE) AS dt, CAST(close AS DOUBLE) AS close,
                       CAST(amount AS DOUBLE) AS amount
                FROM read_parquet('{globs["bars"]}', hive_partitioning=true)
                WHERE trade_date >= CURRENT_DATE - INTERVAL 180 DAY AND trade_date < CURRENT_DATE AND close > 0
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


def _calc_overhead_ratio_20(h_seq, l_seq, c_seq, a_seq, cur_px: float) -> float:
    """日内 [Low, High] 线性区间分布版上方套牢盘占比（0.0 ~ 1.0），平滑消除单日重心一刀切对回踩阳线腰部的误杀."""
    if a_seq is None or len(a_seq) == 0:
        return 0.5
    h_arr = np.asarray(h_seq, dtype=np.float64)
    l_arr = np.asarray(l_seq, dtype=np.float64)
    c_arr = np.asarray(c_seq, dtype=np.float64)
    a_arr = np.asarray(a_seq, dtype=np.float64)
    tot_a = float(np.sum(a_arr))
    if tot_a <= 0:
        return 0.5
    rng = h_arr - l_arr
    frac = np.where(
        rng > 1e-6,
        np.clip((h_arr - float(cur_px)) / np.maximum(rng, 1e-6), 0.0, 1.0),
        np.where(c_arr > float(cur_px), 1.0, 0.0),
    )
    return float(np.sum(a_arr * frac) / tot_a)


def _calc_bear_overhead_ratio_20(o_seq, h_seq, l_seq, c_seq, a_seq, cur_px: float) -> float:
    """机构级「阴量真套牢」占比（0.0 ~ 1.0）：区分主力阳线买盘锁仓(折算0.30) vs 阴线/长上影派发真套牢(按1.0计压)."""
    if a_seq is None or len(a_seq) == 0:
        return 0.35
    o_arr = np.asarray(o_seq, dtype=np.float64)
    h_arr = np.asarray(h_seq, dtype=np.float64)
    l_arr = np.asarray(l_seq, dtype=np.float64)
    c_arr = np.asarray(c_seq, dtype=np.float64)
    a_arr = np.asarray(a_seq, dtype=np.float64)
    tot_a = float(np.sum(a_arr))
    if tot_a <= 0:
        return 0.35
    rng = h_arr - l_arr
    frac = np.where(
        rng > 1e-6,
        np.clip((h_arr - float(cur_px)) / np.maximum(rng, 1e-6), 0.0, 1.0),
        np.where(c_arr > float(cur_px), 1.0, 0.0),
    )
    up_wick = np.where(rng > 1e-6, (h_arr - np.maximum(o_arr, c_arr)) / np.maximum(rng, 1e-6), 0.0)
    is_bear_bar = (c_arr < o_arr) | (up_wick >= 0.45)
    chip_w = np.where(is_bear_bar, 1.0, 0.30)
    return float(np.sum(a_arr * frac * chip_w) / tot_a)


def _estimate_intraday_u_frac(now_dt: datetime) -> float:
    """按 A 股真实日内 U 型成交占比曲线折算全天等效量比（消除早盘线性 mins/240 造成的 3 倍虚高量比）."""
    hhmm = int(now_dt.strftime("%H%M"))
    if 925 <= hhmm < 930:
        return 0.05
    if hhmm < 925 or hhmm >= 1500:
        return 1.0
    if 1130 < hhmm < 1300:
        return 0.58
    if hhmm <= 1130:
        t_min = max(0.0, float((now_dt.hour - 9) * 60 + (now_dt.minute - 30)))
    else:
        t_min = 120.0 + max(0.0, float((now_dt.hour - 13) * 60 + now_dt.minute))
    # 实证 U 型累计成交占比锚点（交易分钟 -> 占全天累计比例）
    knots_x = [0.0, 5.0, 15.0, 30.0, 60.0, 120.0, 150.0, 180.0, 210.0, 240.0]
    knots_y = [0.05, 0.10, 0.18, 0.28, 0.40, 0.58, 0.66, 0.74, 0.85, 1.00]
    return float(np.interp(t_min, knots_x, knots_y))


def run_three_scenarios_scanner(
    quote_source: str = "tencent",
    max_per_scene: int = 6,
    exclude_symbols: set[str] | None = None,
    max_stretch_z: float = 1.8,
    theme_bonus_map: dict[str, float] | None = None,
    theme_bonus_reasons: dict[str, str] | None = None,
    anchor_boost_symbols: dict[str, str] | None = None,
    focus_boosted_themes_only: bool = False,
    total_limit: int | None = None,
    anchor_confirmed_themes: set[str] | None = None,
    anchor_vetoed_themes: set[str] | None = None,
    news_catalyst_themes: set[str] | None = None,
    anomaly_theme_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """一站式运行「动态板块时钟 + 三大买入场景（1A / 1B / 2 / 3A / 3B）+ 7项排雷盾」.

    特点：
    - 严守 7 项排雷盾（ST/解禁/流动性/追高/空头排列/跌停潮锁/双轨分流）；
    - 场景 2 严格与大盘红绿脱钩（支持逆指数防守板块），同时死卡早盘涨幅 `+0.8% ~ +3.2%` 杜绝追高坑；
    - 场景 3A/3B 原生支持「当天缩量小绿盘回踩（-3.5% ~ +2.5%，量比 ≤ 0.80x）」；
    - 每只标的自动附带客观可追溯的 `选股理由`、`建议仓位`、`建议防守位`、`第一止盈位`。
    """
    clock = compute_dynamic_sector_clock()
    if not clock.get("ok"):
        return clock

    clock_df: pd.DataFrame = clock["clock_df"]
    active_themes = set(clock_df[clock_df["_is_active"]]["主线板块"].tolist())
    elastic_themes = set(clock_df[clock_df["_is_elastic_active"]]["主线板块"].tolist())
    left_4d_themes = set(clock_df[(clock_df["_is_active"]) & (clock_df["_dim_score"] == 4)]["主线板块"].tolist())
    theme_info_map = {r["主线板块"]: r for r in clock_df.to_dict(orient="records")}

    # 第三层硬红线：仅选沪深主板 10cm（彻底排除北交所 .BJ、创业板 300/301、科创板 688）
    full_theme_df = build_standard_theme_map()
    full_theme_df = full_theme_df[
        (~full_theme_df["symbol"].str.startswith(("300", "301", "688", "689")))
        & (~full_theme_df["symbol"].str.endswith(".BJ"))
    ].copy()
    if full_theme_df.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    # 第 2 层提前拉取实时涨停/炸板池：同步统计「16大主线」与「L2细分子行业」当日封板，杜绝大篮子伪共振！
    pools = fetch_shortline_pools()
    live_zt_by_theme: dict[str, list[str]] = {}
    live_zb_by_theme: dict[str, int] = {}
    live_zt_by_l2: dict[str, list[str]] = {}
    all_sym_to_theme = dict(zip(full_theme_df["symbol"], full_theme_df["theme"]))
    all_sym_to_l2 = dict(zip(full_theme_df["symbol"], full_theme_df["l2"]))
    live_leader_syms: list[str] = []

    if pools.get("ok"):
        for item in (pools.get("zt_items") or pools.get("zt_list") or []):
            c6 = str(item.get("c", "")).strip()
            if len(c6) == 6:
                s_full = f"{c6}.SH" if c6.startswith("6") else f"{c6}.SZ"
                th = all_sym_to_theme.get(s_full)
                l2_name = str(all_sym_to_l2.get(s_full) or "").strip()
                if th:
                    live_zt_by_theme.setdefault(th, []).append(s_full)
                    live_leader_syms.append(s_full)
                if l2_name:
                    live_zt_by_l2.setdefault(l2_name, []).append(s_full)
        for item in (pools.get("zb_items") or pools.get("zb_list") or []):
            c6 = str(item.get("c", "")).strip()
            if len(c6) == 6:
                s_full = f"{c6}.SH" if c6.startswith("6") else f"{c6}.SZ"
                th = all_sym_to_theme.get(s_full)
                if th:
                    live_zb_by_theme[th] = live_zb_by_theme.get(th, 0) + 1

    # 识别一线高热度持续真主线（10日涨停密度>=12% 或 10日涨停>=35 或 高弹性活跃主线）
    super_hot_themes: set[str] = {
        th for th in active_themes
        if (
            th in elastic_themes
            or float(theme_info_map.get(th, {}).get("_zt_density_10d", 0.0) or 0.0) >= 12.0
            or int(theme_info_map.get(th, {}).get("_zt_10d", 0) or 0) >= 35
        )
    }

    # 判定当天实时强板预选（后续结合盘中大部队等权涨幅 & 分时均价共识，严防少数小票偷袭伪强板，同时支持一线热主线盘中分歧回流）
    hot_s2_themes: dict[str, dict[str, Any]] = {}
    for th, zt_l in live_zt_by_theme.items():
        zb_c = live_zb_by_theme.get(th, 0)
        zbr = round(zb_c / (len(zt_l) + zb_c) * 100.0, 1) if (len(zt_l) + zb_c) > 0 else 0.0
        is_super = th in super_hot_themes
        # 一线高热度真主线：封板 >= 1 即纳入实时观察（支持早盘下杀后盘中真回流捕获）；
        # 非一线冷门支线：必须封板 >= 3 且炸板率 < 25%（宁缺毋滥，杜绝 2 只小票伪强板）
        if (is_super and len(zt_l) >= 1 and zbr < 40.0) or ((not is_super) and len(zt_l) >= 3 and zbr < 25.0):
            hot_s2_themes[th] = {
                "zt_cnt": len(zt_l),
                "zb_rate": zbr,
                "leaders": zt_l,
                "is_super_hot": is_super,
            }
    # 若实时池为空（收盘后/周末），用本地最新日线涨停数兜底
    if not hot_s2_themes:
        for th in active_themes:
            ti = theme_info_map.get(th, {})
            is_super = th in super_hot_themes
            min_zt_fb = 2 if is_super else 3
            if ti.get("_zt_today", 0) >= min_zt_fb and ti.get("_zb_rate", 100) < 35.0:
                hot_s2_themes[th] = {
                    "zt_cnt": ti["_zt_today"],
                    "zb_rate": ti["_zb_rate"],
                    "leaders": [],
                    "is_super_hot": is_super,
                }

    # 板块方向锚定：锚定兑现加方向共识、锚定证伪直接剔除，不再向个股硬塞无意义情绪分
    _confirmed_set = set(anchor_confirmed_themes or set())
    _vetoed_set = set(anchor_vetoed_themes or set())
    _news_set = set(news_catalyst_themes or set())
    _anom_cnt_map = dict(anomaly_theme_counts or {})
    boosted_pos_themes = {th for th, sc in (theme_bonus_map or {}).items() if float(sc or 0.0) > 0} | _confirmed_set | _news_set
    if focus_boosted_themes_only and boosted_pos_themes:
        target_themes = set(boosted_pos_themes) - _vetoed_set
    else:
        target_themes = (active_themes | elastic_themes | set(hot_s2_themes.keys()) | boosted_pos_themes) - _vetoed_set
    theme_df = full_theme_df[full_theme_df["theme"].isin(target_themes)].copy()
    if theme_df.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    sym_to_name = dict(zip(theme_df["symbol"], theme_df["name"]))

    globs = _lake_globs()
    con = duckdb.connect()
    con.execute("SET threads TO 8;")
    con.register("active_tm", theme_df)

    # 30日解禁排雷表
    unlock_syms: set[str] = set()
    try:
        udf = con.execute(f"""
            SELECT symbol, unlock_ratio
            FROM read_parquet('{globs["unlock"]}', hive_partitioning=true)
            WHERE unlock_date >= CURRENT_DATE AND unlock_date <= CURRENT_DATE + INTERVAL 30 DAY
        """).df()
        for r in udf.to_dict(orient="records"):
            rat = float(r.get("unlock_ratio") or 0)
            rat_pct = rat * 100.0 if 0 < rat < 0.5 else rat
            if rat_pct >= 1.0:
                unlock_syms.add(str(r["symbol"]))
    except Exception:
        pass

    # 拉取目标板块（活跃主线 + 当天突发热板）近 100 天历史个股日线（附带细分子行业 l2）
    bars = con.execute(f"""
        SELECT d.symbol, tm.name, tm.theme, tm.l2, CAST(d.trade_date AS VARCHAR) AS dt,
               CAST(d.open AS DOUBLE) AS open, CAST(d.high AS DOUBLE) AS high,
               CAST(d.low AS DOUBLE) AS low, CAST(d.close AS DOUBLE) AS close,
               CAST(d.amount AS DOUBLE) AS amount
        FROM read_parquet('{globs["bars"]}', hive_partitioning=true) d
        INNER JOIN active_tm tm ON d.symbol = tm.symbol
        WHERE d.trade_date >= CURRENT_DATE - INTERVAL 100 DAY
          AND d.trade_date < CURRENT_DATE
          AND d.close > 0
        QUALIFY row_number() OVER (PARTITION BY d.symbol, d.trade_date ORDER BY d.amount DESC) = 1
        ORDER BY d.symbol, d.trade_date
    """).df()

    if bars.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    co_partner_map = _load_co_zt_partners(con, globs, live_leader_syms) if live_leader_syms else {}

    # 严格零未来函数统计 L2 细分子行业近 10 个历史交易日涨停关注度（供左侧 3A 热点排序加分）
    l2_zt_10d_hist: dict[str, int] = {}
    recent_10_dts = sorted(bars["dt"].unique())[-10:]
    if recent_10_dts:
        cutoff_10d = recent_10_dts[0]
        for sym_k, gk in bars.groupby("symbol", sort=False):
            if sym_k.startswith(("300", "301", "688", "689")) or sym_k.endswith(".BJ"):
                continue
            l2k = str(gk["l2"].iloc[-1] or "").strip() if "l2" in gk.columns else ""
            if not l2k or len(gk) < 2:
                continue
            ck = gk["close"].values
            dtk = gk["dt"].values
            for idx_k in range(max(1, len(ck) - 10), len(ck)):
                if dtk[idx_k] >= cutoff_10d and ck[idx_k - 1] > 0 and ck[idx_k] >= round(ck[idx_k - 1] * 1.10, 2) - 0.005:
                    l2_zt_10d_hist[l2k] = l2_zt_10d_hist.get(l2k, 0) + 1

    # 计算每只股票历史技术特征（严格基于本地已收盘 K 线）
    exclude_set = set(exclude_symbols or set())
    mkt_dt_prev = int(clock["market_summary"]["mkt_dt"])
    mkt_total_amt_yi = float(clock["market_summary"].get("total_amt_yi") or 15000.0)
    # 全市场流动性自适应缩放系数（以 1.5 万亿为 1.0 基准；缩量市自动下调、放量市自动上移，不写死固定阈值）
    mkt_liq_scale = float(np.clip(mkt_total_amt_yi / 15000.0, 0.55, 1.50))
    zombie_floor_yi = max(0.50, round(0.80 * mkt_liq_scale, 2))
    dyn_right_liq_yi = max(0.90, round(1.50 * mkt_liq_scale, 2))
    dyn_left_hist_yi = max(0.60, round(1.00 * mkt_liq_scale, 2))
    dyn_core_yi = max(5.0, round(8.0 * mkt_liq_scale, 2))  # 第五层：自适应大中军门槛线
    mkt_score_cur = float(clock.get("mkt_score", 50.0) or 50.0)
    # 随第一层大盘总分动态伸缩过热容忍度（绿灯进攻期放宽，防守期收紧）
    heat_mult = 1.20 if mkt_score_cur >= 60.0 else (0.85 if mkt_score_cur < 35.0 else 1.00)
    candidates: list[dict[str, Any]] = []

    for sym, g in bars.groupby("symbol", sort=False):
        if sym in exclude_set or sym in unlock_syms or len(g) < 30:
            continue
        if sym.startswith(("300", "301", "688", "689")) or sym.endswith(".BJ"):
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
        # 仅剔除常年无人问津的微盘僵尸股；若近3天刚放量起爆(>0.8亿)允许进入起爆回踩观察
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
        # 20日真实波幅 ATR20（严格历史）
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

        # RSI6
        diffs = np.diff(c[-20:])
        avg_g = float(pd.Series(np.where(diffs > 0, diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        avg_l = float(pd.Series(np.where(diffs < 0, -diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        rsi6 = 100.0 - 100.0 / (1.0 + avg_g / avg_l) if avg_l > 0 else 100.0

        # 排雷6：空头瀑布排列（仅左侧4维超跌豁免）
        is_bear_knife = (ma5 < ma10 < ma20) and (c[-1] < ma5) and (rsi6 > 20.0)

        # 轨道 B 妖股特征 & 第 1 层活跃基因底座特征（近期涨停 / 放量中大阳 / 5日明显放量）
        is_10cm = not sym.startswith(("300", "301", "688", "689"))
        zt_mult = 1.10 if is_10cm else 1.20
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

        # 黄金买点因子：近 1~3 日刚出放量起爆阳线（涨停或>=5%倍量阳），等待缩量回踩不破起爆底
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
        is_s1a_pre = bool(
            is_10cm
            and ann_vol20 > 80.0
            and avg_amt5_yi >= max(2.0, round(3.0 * mkt_liq_scale, 2))
            and c[-1] <= 80.0
            and zt_5d >= 2
            and (not zt_flags[-1])
            and zt_flags[-2]
            and (-8.0 <= prev_ret <= -0.5)
            and c[-1] >= ma5 * 0.995
            and mkt_dt_prev < 25
        )

        # 提前计算 5 日量比，供下方真退潮与场景 1B 复用（修复未定义/跨股串值隐患）
        vr5_hist = float(a[-1] / np.mean(a[-6:-1])) if len(a) >= 6 and np.mean(a[-6:-1]) > 0 else 1.0

        # 第三层 V2.6：个股自适应拉伸度 Stretch_Z 连续扣分（替代固定百分比，随个股自身波动率动态衡量过热）
        soft_risk_pen = 0.0
        soft_risk_pen_left = 0.0  # 左侧 3A 不惩罚空头排列与超跌
        soft_risk_tags: list[str] = []
        z_warn_line = round(1.2 * (1.05 if heat_mult > 1.0 else (0.90 if heat_mult < 1.0 else 1.0)), 2)
        if stretch_z > z_warn_line:
            hp = min(22.0, (stretch_z - z_warn_line) * 18.0 + 3.0)
            soft_risk_pen += hp
            soft_risk_pen_left += hp * 0.5
            soft_risk_tags.append(f"⚠️偏热(Z={stretch_z:.2f})")

        # 只有「破 MA20」或「深回撤 <= -18%」或「放量滞涨/派发(vr5_hist>=1.15)」才判真退潮；守 MA20 缩量回踩属良性洗盘不误杀！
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

        # 防坑 1：近 7 日放量长阴 / 长上影派发 / 高开低走巨量真阴实体（如 12-10 中科金财）未收复前高 → 重扣软风险分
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

        # 宽入口：基于个股自适应拉伸度 Stretch_Z 阻断统计极端透支（告别固定涨跌幅百分比）
        eff_max_z = float(max_stretch_z)
        is_track_a_open = bool(stretch_z <= max(2.4, eff_max_z + 0.7))

        # 场景 3B 双进攻·二次缩量回踩特征（有效进攻日 = 放量中大阳 OR 缩量/放量涨停板）
        avg_amt20 = float(np.mean(a[-21:-1])) if len(a) >= 21 else float(np.mean(a))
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
        # 左侧冰点绝不拿5日缩量一票否决：只要20日常态活跃或近20日曾放量，缩到地量反而是加分项
        has_left_base = (avg_amt20_yi >= dyn_left_hist_yi) or (peak_amt20_yi >= dyn_left_hist_yi * 2.0)

        # 第四层 V2.5：取消 pos60>=55% 硬锁与过死边界，宽入口进入后按统一连续综合分+K线承接排序
        is_s3b_pre = bool(
            is_track_a_open
            and has_right_liq
            and atk_w1 >= 1 and atk_w2 >= 1 and higher_low
            and c[-1] >= ma10 * 0.975 and ma20 >= ma60 * 0.96
        )
        is_s3a_pre = bool(
            is_track_a_open
            and th in left_4d_themes
            and has_left_base
        )
        # 近 20 日高低收与成交额（用于当日实时按 [Low, High] 区间分布计算上方套牢筹码占比，消除单日重心一刀切误杀）
        h20_arr = h[-20:].tolist() if len(c) >= 20 else h.tolist()
        l20_arr = l[-20:].tolist() if len(c) >= 20 else l.tolist()
        c20_arr = c[-20:].tolist() if len(c) >= 20 else c.tolist()
        amt20_arr = a[-20:].tolist() if len(a) >= 20 else a.tolist()
        is_bear_align = bool(ma5 < ma10 < ma20)

        # 场景 2 宽入口（动态两步法：先让活跃主线内有流动性、未透支的标的进入实时盘口扫描，再按盘面真实资金进攻方向与性价比精选）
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
            is_track_a_open
            and has_right_liq
            and ma10 >= ma20 * 0.985
            and c[-1] >= ma10 * 0.98
            and vr5_hist <= 0.95
        )

        # 活跃基因池专属入口：近20日有涨停/放量攻击的活跃票，只要守MA20缩量回踩即可入活跃池
        is_active_pullback_pre = bool(
            is_track_a_open
            and is_active_gene
            and has_right_liq
            and c[-1] >= ma20 * 0.975
        )
        # 起爆后 1~3 日极度缩量回踩不破起爆底（如 11-19 尾盘买点）
        is_ign_pullback_pre = bool(
            is_track_a_open
            and ign_open > 0
            and ign_amt_yi >= 0.80
            and (not has_dump_overhead)
            and c[-1] >= ign_open * 0.985
        )

        # V2.7 实证量价三剑客 + VSA 努力与结果综合排序分（经 2023-2026 四年全主板 10cm X光盲测验证）
        vp_corr20 = 0.0
        if len(c) >= 20 and np.std(c[-20:]) > 1e-8 and np.std(a[-20:]) > 1e-8:
            vp_corr20 = float(-np.corrcoef(c[-20:], a[-20:])[0, 1])
            if np.isnan(vp_corr20):
                vp_corr20 = 0.0
        vol_shrink_5_20 = (avg_amt5_yi / avg_amt20_yi) if avg_amt20_yi > 0 else 1.0
        obv20_rev = 0.0
        if len(c) >= 21 and np.sum(a[-20:]) > 0:
            signs_20 = np.sign(np.diff(c[-21:]))
            obv20_rev = float(-np.sum(signs_20 * a[-20:]) / np.sum(a[-20:]))
        body_pct_last = abs(c[-1] - o[-1]) / c[-1] if c[-1] > 0 else 0.01
        vsa_eff_raw = float(np.log(np.clip((a[-1] / max(avg_amt20, 1e-6)) / (body_pct_last + 0.006), 0.1, 200.0))) if avg_amt20 > 0 else 0.0
        vsa_effort_pos = vsa_eff_raw * (0.5 - pos60 / 100.0)

        # V2.7.1 惯性钓鱼长上影 / 高位放量出货庄股基因检测（33,936 笔实证：T+2大亏率翻倍，⚡场景2一票否决）
        wick15_cnt = 0
        for k in range(max(0, len(c) - 15), len(c)):
            rng_w = h[k] - l[k]
            if rng_w > 0 and ((h[k] - max(o[k], c[k])) / rng_w) >= 0.55:
                wick15_cnt += 1
        is_fishing_trap = bool(wick15_cnt >= 3 or (vp_corr20 <= -0.45 and pos60 >= 70.0))

        vp_alpha_bonus = round(
            float(np.clip(vp_corr20, -1.0, 1.0)) * 10.0
            + float(np.clip(1.0 - vol_shrink_5_20, -0.5, 0.7)) * 16.0
            + float(np.clip(obv20_rev, -0.6, 0.6)) * 8.0
            + float(np.clip(vsa_effort_pos, -1.5, 1.5)) * 4.0,
            1,
        )
        vp_tag = "💎控盘锁仓" if (vp_corr20 >= 0.25 and vol_shrink_5_20 <= 0.75) else ""

        if is_s1a_pre or is_s3b_pre or is_s3a_pre or is_s2_pre or is_s1b_pre or is_active_pullback_pre or is_ign_pullback_pre:
            candidates.append({
                "symbol": sym,
                "name": str(g["name"].iloc[-1]),
                "theme": th,
                "l2": l2_sub,
                "l2_zt_cnt": int(l2_zt_cnt),
                "l2_zt_10d": int(l2_zt_10d_hist.get(l2_sub, 0) + l2_zt_cnt) if l2_sub else 0,
                "last_close": float(c[-1]),
                "last_low": float(l[-1]),
                "avg_amt5_yi": round(avg_amt5_yi, 2),
                "avg_amt20_yi": round(avg_amt20_yi, 2),
                "peak_amt20_yi": round(peak_amt20_yi, 2),
                "ann_vol20": round(ann_vol20, 1),
                "ma5": round(ma5, 2),
                "ma10": round(ma10, 2),
                "ma20": round(ma20, 2),
                "ma60": round(ma60, 2),
                "ma20_slope5": ma20_slope5,
                "high5_close": round(high5_close, 2),
                "is_bear_align": is_bear_align,
                "h20_arr": h20_arr,
                "l20_arr": l20_arr,
                "c20_arr": c20_arr,
                "amt20_arr": amt20_arr,
                "ret20": round(ret20, 1),
                "stretch_z": stretch_z,
                "atr_bias20": round(atr_bias20, 2),
                "boll_z20": round(boll_z20, 2),
                "ret5_z": round(ret5_z, 2),
                "vp_corr20": round(vp_corr20, 2),
                "vp_alpha_bonus": vp_alpha_bonus,
                "vp_tag": vp_tag,
                "wick15_cnt": int(wick15_cnt),
                "is_fishing_trap": is_fishing_trap,
                "dd_from_hi20": round(dd_from_hi20, 1),
                "pos60": round(pos60, 1),
                "prev_ret": round(prev_ret, 2),
                "zt_5d": int(zt_5d),
                "zt_20d": int(zt_20d),
                "zt_60d": int(zt_60d),
                "had_2b_60": bool(had_2b_60),
                "vol_atk_15d": int(vol_atk_15d),
                "vol_atk_40d": int(vol_atk_40d),
                "is_true_fade": bool(is_true_fade),
                "is_active_gene": is_active_gene,
                "active_gene_tag": active_gene_tag,
                "active_gene_score": active_gene_score,
                "atk_w1": int(atk_w1),
                "atk_w2": int(atk_w2),
                "vr5_hist": round(vr5_hist, 2),
                "soft_risk_pen": soft_risk_pen,
                "soft_risk_pen_left": soft_risk_pen_left,
                "soft_risk_tag": soft_risk_tag_str,
                "dump_bar_high": round(dump_bar_high, 2),
                "has_dump_overhead": has_dump_overhead,
                "ign_open": round(ign_open, 2),
                "ign_amt_yi": round(ign_amt_yi, 2),
                "ign_days": int(ign_days),
                "is_s1a_pre": is_s1a_pre,
                "is_s1b_pre": is_s1b_pre,
                "is_s2_pre": is_s2_pre,
                "is_s3a_pre": is_s3a_pre,
                "is_s3b_pre": is_s3b_pre,
                "is_active_pullback_pre": is_active_pullback_pre,
                "is_ign_pullback_pre": is_ign_pullback_pre,
            })

    if not candidates:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    cand_df = pd.DataFrame(candidates)
    # 批量拉取实时盘口（附带中证1000 ETF 用于识别当日是否普涨日，防止普涨日逆势绿盘股混入低吸池）
    syms = cand_df["symbol"].tolist()
    fetch_syms = syms + (["512100.SH"] if "512100.SH" not in syms else [])
    if quote_source == "tdx":
        fetcher = TdxAiDataFetcher()
        snaps = {}
        for i in range(0, len(fetch_syms), 80):
            snaps.update(fetcher.get_realtime_snapshots(fetch_syms[i:i + 80]))
    else:
        snaps = fetch_tencent_realtime_snapshots(fetch_syms)

    s1000 = snaps.get("512100.SH", {})
    n1000, p1000_c = float(s1000.get("Now", 0) or 0), float(s1000.get("LastClose", 0) or 0)
    mkt_live_pct = round((n1000 / p1000_c - 1.0) * 100.0, 2) if (n1000 > 0 and p1000_c > 0) else 0.0
    is_strong_mkt_day = bool(mkt_live_pct >= 1.5)

    # 按 A 股真实日内 U 型成交占比曲线折算等效全天量比（消除早盘前 15 分钟线性放大 3 倍的虚假量比）
    now_dt = datetime.now()
    hhmm = int(now_dt.strftime("%H%M"))
    day_frac = _estimate_intraday_u_frac(now_dt)

    # =========================================================================
    # 动态两步法 · 第一步：实时探测「此刻资金正在进攻的 Top 1~2 方向」
    # 兼容两类核心资金进攻形态：
    #   1) 🔥 封板抢筹主攻（竞价/早盘封板多 + 炸板少 + 大部队真翻红）
    #   2) ⚡ 低开暴力拉回 / 快速上攻（板块普遍从开盘或日内低点暴力拉升 + 过半买回分时均价上方）
    # =========================================================================
    theme_live_stats: dict[str, dict[str, float]] = {}
    _th_pcts: dict[str, list[float]] = {}
    _th_vwap_ok: dict[str, list[int]] = {}
    _th_rebounds: dict[str, list[float]] = {}
    _th_amt_yi: dict[str, float] = {}
    for r0 in cand_df.to_dict(orient="records"):
        sp0 = snaps.get(r0["symbol"], {})
        np0 = float(sp0.get("Now", 0) or 0)
        pc0 = float(sp0.get("LastClose", 0) or 0)
        op0 = float(sp0.get("Open", 0) or np0)
        lo0 = float(sp0.get("Min", 0) or np0)
        av0 = float(sp0.get("Average", 0) or 0)
        am0 = float(sp0.get("Amount", 0) or 0) / 1e4
        if np0 > 0 and pc0 > 0:
            th0 = r0["theme"]
            _th_pcts.setdefault(th0, []).append((np0 / pc0 - 1.0) * 100.0)
            if av0 > 0:
                _th_vwap_ok.setdefault(th0, []).append(1 if np0 >= av0 * 0.998 else 0)
            base_low = min(op0, lo0) if (op0 > 0 and lo0 > 0) else (lo0 or op0)
            if base_low > 0:
                _th_rebounds.setdefault(th0, []).append(max(0.0, (np0 - base_low) / pc0 * 100.0))
            _th_amt_yi[th0] = _th_amt_yi.get(th0, 0.0) + am0

    for th0, plst in _th_pcts.items():
        v_lst = _th_vwap_ok.get(th0) or []
        rb_lst = _th_rebounds.get(th0) or []
        theme_live_stats[th0] = {
            "avg_pct": round(float(np.mean(plst)), 2),
            "vwap_ratio": round(float(np.mean(v_lst)), 2) if v_lst else 0.5,
            "rebound_avg": round(float(np.mean(rb_lst)), 2) if rb_lst else 0.0,
            "amt_live_yi": round(_th_amt_yi.get(th0, 0.0) / max(day_frac, 0.05), 1),
            "n_samples": len(plst),
        }

    # 为所有活跃主线统一计算实时「资金进攻分」，仅开放达标的前 2 个主攻方向（宁缺毋滥；叠加板块锚定与全主板异动聚集）
    ranked_attack_themes: list[dict[str, Any]] = []
    for th0 in sorted(target_themes):
        if th0 in _vetoed_set:
            continue
        st0 = theme_live_stats.get(th0)
        if not st0 or st0["n_samples"] < 3:
            continue
        ti0 = theme_info_map.get(th0, {})
        zt_c0 = len(live_zt_by_theme.get(th0, []))
        zb_c0 = live_zb_by_theme.get(th0, 0)
        if zt_c0 == 0 and not live_zt_by_theme:
            zt_c0 = int(ti0.get("_zt_today", 0) or 0)
            zbr0 = float(ti0.get("_zb_rate", 0.0) or 0.0)
        else:
            zbr0 = round(zb_c0 / (zt_c0 + zb_c0) * 100.0, 1) if (zt_c0 + zb_c0) > 0 else 0.0
        is_super = th0 in super_hot_themes
        is_anch_ok = th0 in _confirmed_set
        is_news_ok = th0 in _news_set
        anom_hits = int(_anom_cnt_map.get(th0, 0))
        dens10 = float(ti0.get("_zt_density_10d", 0.0) or 0.0)
        avg_p0 = st0["avg_pct"]
        vwap_r0 = st0["vwap_ratio"]
        reb0 = st0["rebound_avg"]
        amt_est0 = st0["amt_live_yi"]

        # 三股自然资金力量 + 板块锚定兑现 + 全主板异动聚集度（只锚定板块方向，不乱给个股加情绪分）
        seal_force = min(zt_c0, 5) * 8.0 * max(0.2, 1.0 - zbr0 / 100.0)
        surge_force = min(reb0, 4.5) * 5.0 + max(vwap_r0 - 0.45, 0.0) * 36.0 + max(avg_p0, -0.5) * 4.5
        heat_force = min(dens10, 30.0) * 0.55 + (6.0 if is_super else 0.0) + min(amt_est0 / 80.0, 6.0)
        anom_force = min(anom_hits * 4.5, 14.0)
        anchor_force = (14.0 if is_anch_ok else 0.0) + (5.0 if is_news_ok else 0.0)
        atk_score = round(seal_force + surge_force + heat_force + anom_force + anchor_force, 1)

        # 判定是否形成有效资金进攻（封板主攻 OR 低开暴力反攻 OR 锚定兑现站稳均价 OR 多只异动聚集点火）
        is_burst = bool(
            zt_c0 >= (2 if (is_super or is_anch_ok) else 3)
            and zbr0 < (35.0 if (is_super or is_anch_ok) else 25.0)
            and vwap_r0 >= 0.52
            and avg_p0 >= (0.3 if (is_super or is_anch_ok) else 0.6)
        )
        is_rebound_attack = bool(
            vwap_r0 >= 0.56
            and (
                ((is_super or is_anch_ok) and reb0 >= 1.6 and (zt_c0 >= 1 or avg_p0 >= 0.3 or anom_hits >= 2))
                or ((not is_super) and reb0 >= 2.5 and avg_p0 >= 0.8)
                or (anom_hits >= 3 and avg_p0 >= 0.5)
            )
        )
        if (is_burst or is_rebound_attack or (is_anch_ok and vwap_r0 >= 0.55 and avg_p0 >= 0.2)) and atk_score >= 28.0:
            mode_lbl = (
                "🎯锚定兑现·主攻" if is_anch_ok
                else ("🔥封板主攻" if (is_burst and zt_c0 >= 2)
                      else ("🚨异动聚集·点火" if (anom_hits >= 3 and zt_c0 < 2)
                            else ("⚡低开暴力反攻" if reb0 >= 2.2 else "🔄主线资金回流")))
            )
            if is_news_ok and "早报" not in mode_lbl:
                mode_lbl = f"{mode_lbl}·📰早报"
            ranked_attack_themes.append({
                "theme": th0,
                "mode": mode_lbl,
                "score": atk_score,
                "zt_cnt": zt_c0,
                "zb_rate": zbr0,
                "avg_pct": avg_p0,
                "vwap_ratio": round(vwap_r0 * 100.0, 0),
                "rebound_avg": reb0,
                "anom_hits": anom_hits,
                "is_super": is_super,
                "is_anchor_confirmed": is_anch_ok,
                "is_news_catalyst": is_news_ok,
            })

    ranked_attack_themes.sort(key=lambda x: x["score"], reverse=True)
    active_attack_dirs = ranked_attack_themes[:2]  # 宁缺毋滥：只聚焦此刻资金进攻最强的 Top 1~2 方向
    s2_theme_verdict: dict[str, tuple[bool, str, float]] = {
        d["theme"]: (True, d["mode"], min(22.0, round((d["score"] - 25.0) * 0.6, 1)))
        for d in active_attack_dirs
    }

    picks_by_scene: dict[str, list[dict[str, Any]]] = {
        "🌅场景1A·轨道B妖股弱转强": [],
        "🌅场景1B·早盘缩量绿盘低吸": [],
        "⚡场景2·早盘板块共振(控高)": [],
        "💎场景3A·尾盘左侧4维(0.5x试错)": [],
        "🌇场景3B·双放量三浪(主力推荐)": [],
    }

    for r in cand_df.to_dict(orient="records"):
        sym = r["symbol"]
        s = snaps.get(sym, {})
        now_p = float(s.get("Now", 0) or r["last_close"])
        pre_c = float(s.get("LastClose", 0) or r["last_close"])
        opn_p = float(s.get("Open", 0) or now_p)
        lo_p = float(s.get("Min", 0) or r["last_low"])
        avg_p = float(s.get("Average", 0) or now_p)
        amt_yi_now = float(s.get("Amount", 0) or 0) / 1e4
        if now_p <= 0 or pre_c <= 0:
            continue

        pct = round((now_p / pre_c - 1.0) * 100.0, 2)
        open_pct = round((opn_p / pre_c - 1.0) * 100.0, 2) if opn_p > 0 else pct
        vs_vwap = round((now_p / avg_p - 1.0) * 100.0, 2) if avg_p > 0 else 0.0
        est_amt_yi = (amt_yi_now / day_frac) if amt_yi_now > 0 else (r["avg_amt5_yi"] * r["vr5_hist"])
        vr5 = round(est_amt_yi / r["avg_amt5_yi"], 2) if r["avg_amt5_yi"] > 0 else r["vr5_hist"]
        th = r["theme"]
        ti = theme_info_map.get(th, {})

        def _window_status(buy_window: str) -> str:
            """严格按交易时序标注状态；动态早盘/盘中资金进攻场景不锁死固定分钟窗，随时按当下盘面重算."""
            if hhmm < 925 or hhmm >= 1500:
                return "📋 盘后复盘预案"
            if "实时动态" in buy_window:
                return "✅ 盘中实时动态"
            if "09:25~09:45" in buy_window:
                return "✅ 当前窗口可买" if 925 <= hhmm <= 945 else "⛔ 已过早盘竞价窗"
            if "09:35~10:30" in buy_window:
                if 935 <= hhmm <= 1030:
                    return "✅ 当前窗口可买"
                return "⏳ 待09:35开盘" if hhmm < 935 else "⛔ 已过早盘低吸窗"
            if "14:45~14:55" in buy_window:
                return "✅ 当前尾盘可买" if 1445 <= hhmm <= 1457 else "⏳ 仅观察(待14:45尾盘确认)"
            return "⏳ 观察"

        def _make_row(
            scene: str, pos_hint: str, buy_window: str, def_px: float, tp1_px: float,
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
            sent_sc = float((theme_bonus_map or {}).get(th, 0.0) or 0.0)
            sent_reason = str((theme_bonus_reasons or {}).get(th, "") or "")
            anchor_tag = str((anchor_boost_symbols or {}).get(sym, "") or "")
            sym_bonus = 6.0 if "封板" in anchor_tag else (4.0 if ("走强" in anchor_tag or "助攻" in anchor_tag) else (2.5 if anchor_tag else 0.0))
            total_sent = round(sent_sc + sym_bonus, 1)
            sent_note_parts = [p for p in [anchor_tag, sent_reason] if p]
            sent_note = " | ".join(sent_note_parts)
            final_reason = f"[{sent_note}] {reason}" if (sent_note and theme_bonus_map is not None) else reason
            return {
                "选股分层": tier_label,
                "活跃基因": str(r.get("active_gene_tag", "📐 稳健形态")),
                "买入场景": scene,
                "风格定位": "",
                "时序状态": _window_status(buy_window),
                "主线板块": th,
                "symbol": sym,
                "name": r["name"],
                "现价": round(now_p, 2),
                "涨跌(%)": pct,
                "预估量比": vr5,
                "拉伸Z": float(r.get("stretch_z", 0.0)),
                "5日均额(亿)": r["avg_amt5_yi"],
                "20日均额(亿)": r["avg_amt20_yi"],
                "60日涨停": zt60,
                "情绪加分": total_sent,
                "情绪催化": sent_note or "—",
                "建议仓位": pos_hint,
                "执行窗口": buy_window,
                "建议防守位": round(def_px, 2),
                "第一止盈位": round(tp1_px, 2),
                "分时均价": round(avg_p, 2),
                "形态风险": r.get("soft_risk_tag", "✅形态健康"),
                "选股理由": final_reason,
                "_core_score": core_score + total_sent,
                "_elastic_score": elastic_score + total_sent,
                "_avg20": float(r["avg_amt20_yi"]),
                "_zt60": zt60,
                "_is_active_gene": is_ag,
                "_active_gene_score": float(r.get("active_gene_score", 0.0)),
            }

        # V2.7 第五层：实证量价三剑客 (VP_Golden_2F + OBV反转 + VSA努力结果) + 防光脚阴线底线
        hi_p = float(s.get("Max", 0) or now_p)
        k_support = ((now_p - lo_p) / (hi_p - lo_p)) if (hi_p > lo_p and lo_p > 0) else 0.5
        # X光体检调优：日线 K_Support 无条件 IC=-0.012，故由 0~20 降权为仅防光脚阴线底线(-8 ~ +6)
        k_support_sc = -8.0 if k_support < 0.20 else round(k_support * 6.0, 1)
        vp_alpha = float(r.get("vp_alpha_bonus", 0.0))
        vp_tag_s = f"·{r['vp_tag']}" if r.get("vp_tag") else ""
        soft_pen = float(r.get("soft_risk_pen", 0.0))
        # 60日涨停基因平滑倒U曲线（1板+8 / 2板+12 / 3板+9 / 4板+4 / ≥5板归0，消除2→3板悬崖且不奖励过热老妖）
        zt60_val = int(r.get("zt_60d", 0))
        fresh_zt_bonus = {0: 0.0, 1: 8.0, 2: 12.0, 3: 9.0, 4: 4.0}.get(zt60_val, 0.0)
        dd20_abs = abs(float(r.get("dd_from_hi20", 0.0)))
        ret20_clip = max(-10.0, min(15.0, float(r.get("ret20", 0.0))))

        # 1A: 轨道B妖股弱转强
        if r["is_s1a_pre"] and (1.0 <= open_pct <= 5.0) and (pct <= 7.5):
            def_p = max(now_p * 0.955, r["ma5"] * 0.99)
            sc_val = r["avg_amt5_yi"] * 10 + open_pct
            picks_by_scene["🌅场景1A·轨道B妖股弱转强"].append(_make_row(
                "🌅场景1A·轨道B妖股弱转强", "半仓(0.5x)·T+1超短", "09:25~09:45",
                def_p, now_p * 1.08,
                f"主板10cm人气妖股(年化{r['ann_vol20']:.0f}%/均额{r['avg_amt5_yi']}亿)：5日{r['zt_5d']}板+T-2涨停+T-1首阴({r['prev_ret']:+.1f}%)守MA5({r['ma5']})，今日高开{open_pct:+.1f}%弱转强（限半仓T+1兑现）",
                core_score=sc_val,
                elastic_score=fresh_zt_bonus + open_pct * 3 + r["zt_5d"] * 10,
            ))

        # =========================================================================
        # 动态两步法 · 第二步：在资金进攻方向内，仅留 2 条底线 + 统一性价比排序（不堆条件！）
        #   底线 1（资金真托着走）：站稳分时均价 + 没大幅冲高砸盘(<=1.8%) + 还没涨停(-1%~+6%) + 有放量或暴力拉回
        #   底线 2（底座没烂）：站稳短/中均线(MA5或MA20) + 无未突破的7日长阴压制
        # =========================================================================
        overhead_ratio = _calc_overhead_ratio_20(
            r.get("h20_arr") or [],
            r.get("l20_arr") or [],
            r.get("c20_arr") or [],
            r.get("amt20_arr") or [],
            now_p,
        )
        sz_val = float(r.get("stretch_z", 0.0))
        dump_hi_px = float(r.get("dump_bar_high", 0.0) or 0.0)
        live_dump_overhead = bool(dump_hi_px > 0 and now_p < dump_hi_px * 0.995)
        fade_from_hi = round((hi_p - now_p) / pre_c * 100.0, 2) if (hi_p > now_p and pre_c > 0) else 0.0
        base_lo_i = min(opn_p, lo_p) if (opn_p > 0 and lo_p > 0) else (lo_p or opn_p)
        rebound_from_low = round((now_p - base_lo_i) / pre_c * 100.0, 2) if (base_lo_i > 0 and pre_c > 0) else 0.0

        s2_th_ok, s2_th_mode, s2_atk_bonus = s2_theme_verdict.get(th, (False, "", 0.0))

        # 方向锚定后，只选「🔥活跃股性(有过涨停/放量/同板搭档)」或「📈形态漂亮(多头轻套牢)」二选一，踢掉平庸大象票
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
            # 统一性价比分：进攻动能（放量/拉升） + 位置筹码性价比（轻套牢/低Z） - 透明风险扣分
            attack_sc = min(vr5, 4.0) * 5.0 + min(max(rebound_from_low, 0.0), 5.0) * 3.5 + min(max(vs_vwap, 0.0), 3.0) * 3.0
            value_sc = (1.0 - overhead_ratio) * 22.0 + max(0.0, 16.0 - abs(sz_val - 0.65) * 10.0) + (8.0 if (is_hot_active and is_nice_shape) else 0.0)
            fish_pen = 18.0 if r.get("is_fishing_trap", False) else 0.0
            fish_tag = "⚠️惯性长上影 " if fish_pen > 0 else ""
            def_p = max(avg_p * 0.985, min(r["ma5"], r["ma20"]) * 0.99, now_p * 0.96)
            th_st_cur = theme_live_stats.get(th, {})
            atk_style = f"低开拉回+{rebound_from_low:.1f}%" if open_pct < -0.5 else f"进攻U量比{vr5:.2f}x"
            picks_by_scene["⚡场景2·早盘板块共振(控高)"].append(_make_row(
                "⚡场景2·动态资金进攻(看高做低)", "观察/轻仓跟风", "📡 盘中实时动态",
                def_p, now_p * 1.06,
                f"{fish_tag}{s2_th_mode}[{th}](均涨{th_st_cur.get('avg_pct',0):+.1f}%)·[{qual_tag}]：{atk_style}，站均价{vs_vwap:+.1f}%/回落{fade_from_hi:.1f}%，套牢{overhead_ratio*100:.0f}%/Z={sz_val:.2f}{partner_note}",
                core_score=s2_atk_bonus + l2_boost + gene_boost + partner_bonus + attack_sc + value_sc + min(r["avg_amt20_yi"], 25.0) * 0.5 - soft_pen * 1.2 - fish_pen,
                elastic_score=s2_atk_bonus + l2_boost + gene_boost + partner_bonus + attack_sc + value_sc + fresh_zt_bonus - soft_pen * 1.2 - fish_pen,
                tier_label="⚡早盘热板·活跃优先",
            ))

        # 3A: 尾盘左侧 4 维共振（超跌充分 + 极致地量 + 止跌承接 + 60日热点记忆 × L2板块近10日关注度排序加分，真退潮不加分）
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
            core_sc = oversold_bonus + hot_attn_total + vp_alpha + (1.0 - vr5) * 24.0 + k_support_sc + min(r["avg_amt20_yi"], 20.0) * 0.8 - left_pen
            elastic_sc = oversold_bonus + hot_attn_total + vp_alpha + (1.0 - vr5) * 26.0 + k_support_sc - left_pen
            picks_by_scene["💎场景3A·尾盘左侧4维(0.5x试错)"].append(_make_row(
                "💎场景3A·尾盘左侧4维(0.5x试错)", "试错档(0.5x)·主力留给3B", "14:45~14:55",
                def_p, now_p * 1.06,
                f"主线[{th}]4维左侧共振(调{ti.get('_dd_days',0)}天/{ti.get('_dd_pct',0):+.1f}%){hot_note}：距高深调-{dd20_abs:.1f}%，地量止跌(量比{vr5:.2f}x/承接{k_support*100:.0f}%)",
                core_score=core_sc,
                elastic_score=elastic_sc,
            ))

        # 防坑 2：全市场普涨日（中证1000>=+1.5%），只要显著跑输大盘>=2.5%（无论微绿还是假红滞涨）属资金弃盘，严禁当作良性低吸
        is_counter_weak = bool(is_strong_mkt_day and (pct - mkt_live_pct) <= -2.5)

        # 3B: 尾盘右侧 · 双进攻二次缩量回踩（V2.5 宽入口 + K线承接质量 + 软风险透明扣分 + 普涨日逆势过滤）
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
                "🌇场景3B·双放量三浪(主力推荐)", "主力标准仓(1.0x)·大中军优先", "14:45~14:55",
                def_p, now_p * 1.06,
                f"主线[{th}]({ti.get('_stage','')}/密度{ti.get('_zt_density_10d',0):.1f}%){vp_tag_s}：两波进攻({r['atk_w1']}+{r['atk_w2']}次)且底抬高，今日{green_tag}({pct:+.1f}%/量比{vr5:.2f}x/量价分{vp_alpha:+.1f})守MA10({r['ma10']})",
                core_score=vp_alpha + (1.0 - vr5) * 24.0 + k_support_sc + min(r["avg_amt20_yi"], 20.0) * 1.0 - dd20_abs * 1.2 + ret20_clip * 0.6 - soft_pen,
                elastic_score=vp_alpha + fresh_zt_bonus + (1.0 - vr5) * 24.0 + k_support_sc - dd20_abs * 1.4 - soft_pen,
            ))

        # 黄金买点：起爆阳线后 1~3 日极度缩量回踩不破起爆底（优先送入活跃基因池）
        ign_open = float(r.get("ign_open", 0.0) or 0.0)
        ign_amt_yi = float(r.get("ign_amt_yi", 0.0) or 0.0)
        ign_shrink = round(est_amt_yi / ign_amt_yi, 2) if (ign_amt_yi > 0 and est_amt_yi > 0) else 1.0
        if (
            r.get("is_ign_pullback_pre")
            and (not is_counter_weak)
            and (-5.0 <= pct <= 2.0)
            and (ign_shrink <= 0.62)
            and (now_p >= ign_open * 0.985)
        ):
            def_p = round(ign_open * 0.985, 2)
            ign_sc = 24.0 + vp_alpha + float(r.get("active_gene_score", 0.0)) + (1.0 - ign_shrink) * 28.0 + k_support_sc - soft_pen
            picks_by_scene["🌇场景3B·双放量三浪(主力推荐)"].append(_make_row(
                "🎯活跃池·起爆极度缩量回踩", "主力低吸档(1.0x)·守起爆底", "14:45~14:55",
                def_p, now_p * 1.075,
                f"起爆缩量回踩[{th}]：{r.get('ign_days', 1)}日前放量起爆(底{ign_open:.2f})，今日量缩至起爆日{ign_shrink*100:.0f}%({pct:+.1f}%)精准守起爆底",
                core_score=ign_sc + min(r["avg_amt20_yi"], 20.0) * 0.6,
                elastic_score=ign_sc + fresh_zt_bonus,
                tier_label="🔥活跃基因池(涨停/放量)",
            ))

        # 1B: 次日早盘缩量绿盘承接低吸（宽入口 + K线承接 + 普涨日逆势弱势过滤）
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
                "🌅场景1B·早盘缩量绿盘低吸", "早盘50%试仓+尾盘50%确认", "09:35~10:30",
                def_p, now_p * 1.06,
                f"主线[{th}]多头趋势股{vp_tag_s}：今日小幅绿盘({pct:+.1f}%)缩量回踩(量比{vr5:.2f}x/量价分{vp_alpha:+.1f})守住MA10({r['ma10']})，适合分批低吸",
                core_score=vp_alpha + (1.0 - vr5) * 24.0 + k_support_sc + min(r["avg_amt20_yi"], 20.0) * 1.0 - dd20_abs * 1.2 + ret20_clip * 0.6 - soft_pen,
                elastic_score=vp_alpha + fresh_zt_bonus + (1.0 - vr5) * 24.0 + k_support_sc - dd20_abs * 1.4 - soft_pen,
            ))

        # 活跃基因池专属兜底：近期有过涨停或明显放量攻击的主线股，今日缩量回踩守MA20（拦截长阴派发未收复与普涨日滞涨股）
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
            ag_sc = vp_alpha + float(r.get("active_gene_score", 0.0)) + (1.0 - vr5) * 24.0 + k_support_sc - soft_pen
            picks_by_scene["🌇场景3B·双放量三浪(主力推荐)"].append(_make_row(
                "🔥活跃池·涨停/放量回踩", "活跃股性档(0.8x)·尾盘低吸", "14:45~14:55",
                def_p, now_p * 1.065,
                f"活跃基因[{r['active_gene_tag']}]·主线[{th}]{vp_tag_s}：近期资金反复介入，今日缩量回踩({pct:+.1f}%/量比{vr5:.2f}x/量价分{vp_alpha:+.1f})守MA20({r['ma20']})",
                core_score=ag_sc + min(r["avg_amt20_yi"], 20.0) * 0.8,
                elastic_score=ag_sc + fresh_zt_bonus,
                tier_label="🔥活跃基因池(涨停/放量)",
            ))

    # V2.6 三层分池独立配额输出：⚡早盘热板优先池 → 🔥活跃基因池(涨停/放量) → 📐策略形态池(趋势/低吸)
    all_raw_items: list[dict[str, Any]] = []
    for sc, items in picks_by_scene.items():
        all_raw_items.extend(items)

    final_rows: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    scene_counts: dict[str, int] = {}

    def _tag_style(it: dict[str, Any]) -> dict[str, Any]:
        row_clean = {k: v for k, v in it.items() if not k.startswith("_")}
        if it["_avg20"] >= dyn_core_yi:
            row_clean["风格定位"] = "🏛️大中军主力"
        else:
            zt_tag = f"·{it['_zt60']}板基因" if it["_zt60"] > 0 else ""
            row_clean["风格定位"] = f"🚀高弹性严选{zt_tag}"
        return row_clean

    # 池 1：⚡ 早盘热板·活跃优先（热板内活跃基因 + 同涨停搭档排最前）
    tier1_pool = sorted(
        [it for it in all_raw_items if it["选股分层"] == "⚡早盘热板·活跃优先"],
        key=lambda x: (1 if x["_is_active_gene"] else 0, max(x["_core_score"], x["_elastic_score"])),
        reverse=True,
    )
    tier2_pool = sorted(
        [it for it in all_raw_items if it["选股分层"] == "🔥活跃基因池(涨停/放量)"],
        key=lambda x: max(x["_core_score"], x["_elastic_score"]),
        reverse=True,
    )
    tier3_pool = sorted(
        [it for it in all_raw_items if it["选股分层"] == "📐策略形态池(趋势/低吸)"],
        key=lambda x: max(x["_core_score"], x["_elastic_score"]),
        reverse=True,
    )

    if total_limit is not None and total_limit > 0:
        # 精选模式（如总候选 12 支）：先按 5/4/3 保底配额分配三池，不足则由其余高分池顺延补足至 total_limit
        q1 = max(1, round(total_limit * 0.42))
        q2 = max(1, round(total_limit * 0.33))
        q3 = max(1, total_limit - q1 - q2)
        quota_plan = [
            ("⚡早盘热板·活跃优先", tier1_pool, q1),
            ("🔥活跃基因池(涨停/放量)", tier2_pool, q2),
            ("📐策略形态池(趋势/低吸)", tier3_pool, q3),
        ]
        scene_counts = {k: 0 for k, _, _ in quota_plan}
        for label, pool, cap in quota_plan:
            for it in pool:
                if it["symbol"] in seen_syms or scene_counts[label] >= cap or len(final_rows) >= total_limit:
                    continue
                seen_syms.add(it["symbol"])
                final_rows.append(_tag_style(it))
                scene_counts[label] += 1
        # 若有池子未满额，按全局综合分顺延补足（优先热板 -> 活跃 -> 策略）
        if len(final_rows) < total_limit:
            rem_all = sorted(
                [it for it in (tier1_pool + tier2_pool + tier3_pool) if it["symbol"] not in seen_syms],
                key=lambda x: (1 if x["选股分层"] == "⚡早盘热板·活跃优先" else 0, max(x["_core_score"], x["_elastic_score"])),
                reverse=True,
            )
            for it in rem_all:
                if it["symbol"] in seen_syms or len(final_rows) >= total_limit:
                    continue
                seen_syms.add(it["symbol"])
                final_rows.append(_tag_style(it))
                lbl = it["选股分层"]
                scene_counts[lbl] = scene_counts.get(lbl, 0) + 1
    else:
        t1_cnt = 0
        for it in tier1_pool:
            if it["symbol"] in seen_syms:
                continue
            seen_syms.add(it["symbol"])
            final_rows.append(_tag_style(it))
            t1_cnt += 1
            if t1_cnt >= max_per_scene:
                break
        scene_counts["⚡早盘热板·活跃优先"] = t1_cnt

        t2_cnt = 0
        for it in tier2_pool:
            if it["symbol"] in seen_syms:
                continue
            seen_syms.add(it["symbol"])
            final_rows.append(_tag_style(it))
            t2_cnt += 1
            if t2_cnt >= max_per_scene:
                break
        scene_counts["🔥活跃基因池(涨停/放量)"] = t2_cnt

        t3_cnt = 0
        for it in tier3_pool:
            if it["symbol"] in seen_syms:
                continue
            seen_syms.add(it["symbol"])
            final_rows.append(_tag_style(it))
            t3_cnt += 1
            if t3_cnt >= max_per_scene:
                break
        scene_counts["📐策略形态池(趋势/低吸)"] = t3_cnt

    out_df = pd.DataFrame(final_rows)
    # 第三层硬红线闭环：在最终候选股上自动挂载「减持 + 财报季业绩预亏」硬排雷（剔除 danger 级硬雷）
    if not out_df.empty:
        try:
            from quant.risk_shield import attach_risk_shield
            out_df = attach_risk_shield(out_df, symbol_col="symbol", hide_danger=True, check_earnings_online=True)
        except Exception:
            pass

    return {
        "ok": True,
        "clock": clock,
        "df": out_df,
        "scene_counts": scene_counts,
        "hot_s2_themes": [d["theme"] for d in active_attack_dirs],
        "attack_directions": active_attack_dirs,
        "vetoed_themes": sorted(_vetoed_set),
        "left_4d_themes": sorted(left_4d_themes),
    }


def _build_theme_heat_pct_map(clock: dict[str, Any]) -> dict[str, float]:
    """根据当日 16 大主线 10 日涨停密度做截面百分位排名（0~100），牛熊自动换档，零硬编码涨停个数."""
    clk_df: pd.DataFrame = clock.get("clock_df", pd.DataFrame())
    if clk_df is None or clk_df.empty or "主线板块" not in clk_df.columns:
        return {}
    col = "_zt_density_10d" if "_zt_density_10d" in clk_df.columns else ("涨停密度(%)" if "涨停密度(%)" in clk_df.columns else None)
    if col is None:
        return {}
    s = pd.to_numeric(clk_df[col], errors="coerce").fillna(0.0)
    pct = s.rank(pct=True) * 100.0
    return {str(th): round(float(v), 1) for th, v in zip(clk_df["主线板块"].tolist(), pct.tolist())}


def _compute_adaptive_bign_features(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    amt_yi: np.ndarray,
    rets_all: np.ndarray,
    tr: np.ndarray,
    zt_flags: np.ndarray,
    bear_ov20: float,
    pos60: float,
    is_true_fade: bool,
    has_dump: bool,
    is_fishing_trap: bool,
) -> dict[str, Any]:
    """全自适应双尺度（ATR20 × CloseVol）真起爆阳线「抬底大N拐头」单股严格 PIT 计算（0 绝对涨跌幅硬编码）."""
    n = len(c)
    empty = {
        "is_bign_turn": False,
        "bign_days_surge": 99,
        "bign_hl_atr": 0.0,
        "bign_dd_atr": 0.0,
        "bign_dry": 1.0,
        "bign_ret_atr": 0.0,
        "bign_ret_z": 0.0,
        "bign_engulf": 0.0,
        "bign_s_base": 0.0,
    }
    if n < 25 or is_true_fade or has_dump or is_fishing_trap or pos60 > 75.0:
        return empty
    c_now, o_now = float(c[-1]), float(o[-1])
    if c_now <= o_now:
        return empty
    pre_c = float(c[-2])
    if pre_c <= 0:
        return empty

    atr20 = max(float(np.mean(tr[-20:])), 1e-4)
    atr20_pct = max(atr20 / pre_c * 100.0, 1.0)
    close_vol20 = max(float(np.median(np.abs(rets_all[-20:]))), 1.0)
    ret1 = float(rets_all[-1])
    ret_atr = ret1 / atr20_pct
    ret_z = ret1 / close_vol20

    # 灵魂铁律：近 2~10 日必须有「主力真·放量起爆阳线」（ATR 或收盘波动异常放量上攻 / 涨停）
    days_since_surge = 99
    surge_hi = 0.0
    surge_amt = 0.0
    for k in range(n - 3, max(4, n - 11), -1):
        if c[k] <= o[k] or c[k - 1] <= 0:
            continue
        atr_k = max(float(np.mean(tr[max(0, k - 19):k + 1])), 1e-4)
        atr_pct_k = max(atr_k / float(c[k - 1]) * 100.0, 1.0)
        cvol_k = max(float(np.median(np.abs(rets_all[max(0, k - 19):k + 1]))), 1.0)
        rk = float(rets_all[k])
        vr5_k = float(amt_yi[k] / max(float(np.mean(amt_yi[max(0, k - 5):k])), 1e-6))
        is_zt_k = int(zt_flags[k]) == 1
        if ((rk / atr_pct_k >= 1.35) or (rk / cvol_k >= 1.85) or is_zt_k) and (vr5_k >= 1.20 or is_zt_k):
            days_since_surge = (n - 1) - k
            surge_hi = float(h[k])
            surge_amt = float(amt_yi[k])
            break

    if not (2 <= days_since_surge <= 10) or surge_hi <= 0 or surge_amt <= 0:
        return empty

    lo_pull4 = float(np.min(l[-4:]))
    prior_end = max(1, n - 6)
    prior_start = max(0, prior_end - 20)
    lo_prior20 = float(np.min(l[prior_start:prior_end]))
    hl_atr = (lo_pull4 - lo_prior20) / atr20
    dd_atr = (surge_hi - pre_c) / atr20
    prev_dry = float(amt_yi[-2] / max(surge_amt, 1e-6))
    neg_cnt3 = int(sum(1 for j in (-2, -3, -4) if rets_all[j] < 0))

    prev_body_top = max(float(o[-2]), pre_c)
    prev_body_bot = min(float(o[-2]), pre_c)
    engulf_ratio = (c_now - prev_body_bot) / max(prev_body_top - prev_body_bot, atr20 * 0.25)

    # 两条自然自适应拐头路径：常规 ATR 强阳 OR 极致缩量后的强实体吞没反包（零遗漏高波妖股）
    turn_ok = (0.85 <= ret_atr <= 2.30 and engulf_ratio >= 0.90) or (
        1.20 <= ret_z <= 4.0 and engulf_ratio >= 1.50 and prev_dry <= 0.50
    )
    is_bign = bool(
        hl_atr > 0.0
        and (0.70 <= dd_atr <= 4.50)
        and prev_dry <= 0.75
        and neg_cnt3 >= 2
        and turn_ok
        and float(amt_yi[-1]) >= float(amt_yi[-2]) * 1.05
    )

    s_hl = float(np.clip(hl_atr / 1.5, 0.0, 1.0)) * 100.0
    s_dry = (
        float(np.clip((0.85 - prev_dry) / 0.55, 0.0, 1.0)) * 65.0
        + float(np.clip((45.0 - bear_ov20) / 45.0, 0.0, 1.0)) * 35.0
    )
    turn_str = max(
        float(np.clip((ret_atr - 0.55) / 1.15, 0.0, 1.0)),
        float(np.clip((ret_z - 1.0) / 1.8, 0.0, 1.0)),
    )
    s_turn = turn_str * 55.0 + float(np.clip(engulf_ratio / 1.4, 0.0, 1.0)) * 45.0
    # 前三维度贡献 75%，剩余 25% 由外层叠加当日牛熊自适应主线热度分位 theme_heat_pct
    s_base = round(0.25 * s_hl + 0.25 * s_dry + 0.25 * s_turn, 2)

    return {
        "is_bign_turn": is_bign,
        "bign_days_surge": int(days_since_surge),
        "bign_hl_atr": round(hl_atr, 2),
        "bign_dd_atr": round(dd_atr, 2),
        "bign_dry": round(prev_dry, 2),
        "bign_ret_atr": round(ret_atr, 2),
        "bign_ret_z": round(ret_z, 2),
        "bign_engulf": round(engulf_ratio, 2),
        "bign_s_base": s_base,
    }


def _format_theme_temp_badge(
    theme: str,
    live_theme_stats: dict[str, dict[str, float]],
    live_resonating_themes: set[str],
    live_weak_themes: set[str],
    has_live_stats: bool,
) -> str:
    """统一板块实时体温标识（强共振正向加分，偏弱严守 0 扣分、只给清晰标识）."""
    if not has_live_stats:
        return "📋 待开盘探测"
    st = live_theme_stats.get(theme)
    if not st:
        return "⚪ 板块中性"
    avg_p = float(st.get("avg_pct", 0.0))
    zt_n = int(st.get("zt_cnt", 0))
    zt_s = f"/板{zt_n}" if zt_n > 0 else ""
    if theme in live_resonating_themes:
        return f"🔥 板块强共振({avg_p:+.1f}%{zt_s})"
    if theme in live_weak_themes:
        return f"❄️ 板块偏弱·暂非买点({avg_p:+.1f}%)"
    return f"⚪ 板块中性({avg_p:+.1f}%{zt_s})"


def _compute_live_theme_temperature(
    snaps: dict[str, dict[str, Any]],
    probe_syms: list[str],
    sym2theme: dict[str, str],
) -> tuple[set[str], set[str], dict[str, dict[str, float]]]:
    """统一测算 16 大主线实时体温：返回 (强共振板块集合, 偏弱板块集合, 各板块统计)."""
    live_resonating_themes: set[str] = set()
    live_weak_themes: set[str] = set()
    live_theme_stats: dict[str, dict[str, float]] = {}
    if not snaps or not probe_syms:
        return live_resonating_themes, live_weak_themes, live_theme_stats

    zt_by_theme: dict[str, int] = {}
    try:
        _pools_m1 = fetch_shortline_pools()
        for _it in (_pools_m1.get("zt_items") or _pools_m1.get("zt_list") or []):
            _c6 = str(_it.get("c") or _it.get("code") or "").strip()[:6]
            if not _c6:
                continue
            _sfull = f"{_c6}.SH" if _c6.startswith(("6", "9")) else f"{_c6}.SZ"
            _tname = sym2theme.get(_sfull)
            if _tname:
                zt_by_theme[_tname] = zt_by_theme.get(_tname, 0) + 1
    except Exception:
        pass

    by_th_pcts: dict[str, list[float]] = {}
    by_th_rebs: dict[str, list[float]] = {}
    for _psym in set(probe_syms):
        _th = sym2theme.get(_psym)
        _sp = snaps.get(_psym)
        if not _th or not _sp:
            continue
        _np = float(_sp.get("Now", 0) or 0)
        _pc = float(_sp.get("LastClose", 0) or 0)
        _lo = float(_sp.get("Min", 0) or _np)
        if _np > 0 and _pc > 0:
            by_th_pcts.setdefault(_th, []).append((_np / _pc - 1.0) * 100.0)
            if _lo > 0:
                by_th_rebs.setdefault(_th, []).append((_np / _lo - 1.0) * 100.0)

    for _th, _plist in by_th_pcts.items():
        if len(_plist) < 3:
            continue
        _avg_p = float(np.mean(_plist))
        _red_r = float(np.mean([x > 0 for x in _plist]) * 100.0)
        _reb_a = float(np.mean(by_th_rebs.get(_th) or [0.0]))
        _zt_n = int(zt_by_theme.get(_th, 0))
        _is_res = bool(
            (_avg_p >= 0.40 and _red_r >= 58.0)
            or (_zt_n >= 2 and _avg_p >= 0.30)
            or (_zt_n >= 2 and _reb_a >= 2.5 and _avg_p >= -0.30)
        )
        _is_weak = bool((not _is_res) and _avg_p <= -0.80 and _red_r < 30.0 and _zt_n < 2)
        live_theme_stats[_th] = {
            "avg_pct": round(_avg_p, 2),
            "red_ratio": round(_red_r, 1),
            "rebound": round(_reb_a, 2),
            "zt_cnt": _zt_n,
        }
        if _is_res:
            live_resonating_themes.add(_th)
        elif _is_weak:
            live_weak_themes.add(_th)
    return live_resonating_themes, live_weak_themes, live_theme_stats


def run_unified_mode1_screener(
    quote_source: str = "tencent",
    top_n: int = 20,
    max_per_tag: int = 6,
    max_per_theme: int = 4,
    max_dragon: int = 25,
    max_bign_radar: int = 20,
    max_stretch_z: float = 1.5,
    exclude_symbols: set[str] | None = None,
    large_cap_yi: float = 300.0,
    max_large_cap: int = 10,
    exclude_large_from_main: bool = False,
    use_live_bar: bool = False,
) -> dict[str, Any]:
    """模式一 V2.8.6：晚上日K选一版 → 早上叠加实时板块强弱全池子动态重排（偏弱板块只标不扣分）→ 尾盘支持一键拼接今日实时准日K全市场重算."""
    clock = compute_dynamic_sector_clock()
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
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "dragon_df": pd.DataFrame(), "tag_counts": {}}

    globs = _lake_globs()
    con = duckdb.connect()
    con.execute("SET threads TO 8;")
    con.register("m1_tm", full_theme_df[["symbol", "name", "theme", "l2"]])

    unlock_syms: set[str] = set()
    try:
        udf = con.execute(f"""
            SELECT symbol, unlock_ratio
            FROM read_parquet('{globs["unlock"]}', hive_partitioning=true)
            WHERE unlock_date >= CURRENT_DATE AND unlock_date <= CURRENT_DATE + INTERVAL 30 DAY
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
        INNER JOIN m1_tm tm ON d.symbol = tm.symbol
        WHERE d.trade_date >= CURRENT_DATE - INTERVAL 115 DAY
          AND d.trade_date <= CURRENT_DATE
          AND d.close > 0 AND d.amount > 0
        QUALIFY row_number() OVER (PARTITION BY d.symbol, d.trade_date ORDER BY d.amount DESC) = 1
        ORDER BY d.symbol, d.trade_date
    """).df()
    if bars.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "dragon_df": pd.DataFrame(), "tag_counts": {}}

    latest_lake_dt = str(bars["dt"].max())
    exclude_set = set(exclude_symbols or set()) | unlock_syms

    now_dt = datetime.now()
    hhmm = int(now_dt.strftime("%H%M"))
    today_str = now_dt.strftime("%Y-%m-%d")

    # 路 2：尾盘/盘中实时准日 K 拼接引擎（0 积分 2~3 秒全主板拉取今日实时 K 线拼入末尾，真正用今日走势重算全套指标！）
    live_bar_applied = False
    live_bar_note = ""
    full_live_snaps: dict[str, dict[str, Any]] = {}
    if use_live_bar:
        if today_str <= latest_lake_dt:
            live_bar_note = f"本地湖已含今日({latest_lake_dt})完整收盘日K，直接使用最新日K重算"
        elif now_dt.weekday() >= 5 or hhmm < 930:
            live_bar_note = "当前非交易时段（未开盘），已回退至最新完整日K底池"
        else:
            all_bar_syms = bars["symbol"].unique().tolist()
            try:
                full_live_snaps = (
                    fetch_tencent_realtime_snapshots(all_bar_syms)
                    if quote_source == "tencent"
                    else fetch_tdx_realtime_quotes(all_bar_syms)
                )
            except Exception:
                full_live_snaps = {}
            if full_live_snaps:
                u_frac_eod = _estimate_intraday_u_frac(now_dt) if hhmm < 1457 else 1.0
                meta_map = (
                    bars.drop_duplicates("symbol", keep="last")
                    .set_index("symbol")[["name", "theme", "l2", "close", "amount"]]
                    .to_dict(orient="index")
                )
                synth_rows: list[dict[str, Any]] = []
                for sym_s, sp_s in full_live_snaps.items():
                    meta_s = meta_map.get(sym_s)
                    if not meta_s:
                        continue
                    np_s = float(sp_s.get("Now", 0) or 0)
                    op_s = float(sp_s.get("Open", 0) or np_s)
                    hi_s = float(sp_s.get("Max", 0) or max(np_s, op_s))
                    lo_s = float(sp_s.get("Min", 0) or min(np_s, op_s))
                    amt_wan_s = float(sp_s.get("Amount", 0) or 0)
                    if np_s <= 0 or op_s <= 0 or amt_wan_s <= 0:
                        continue
                    amt_yuan_est = (amt_wan_s * 1e4) / max(u_frac_eod, 0.12)
                    synth_rows.append({
                        "symbol": sym_s,
                        "name": meta_s["name"],
                        "theme": meta_s["theme"],
                        "l2": meta_s["l2"],
                        "dt": today_str,
                        "open": op_s,
                        "high": max(hi_s, op_s, np_s),
                        "low": min(lo_s, op_s, np_s) if lo_s > 0 else min(op_s, np_s),
                        "close": np_s,
                        "amount": amt_yuan_est,
                    })
                if len(synth_rows) >= 200:
                    synth_df = pd.DataFrame(synth_rows)
                    bars = pd.concat([bars, synth_df], ignore_index=True).sort_values(["symbol", "dt"]).reset_index(drop=True)
                    latest_lake_dt = today_str
                    live_bar_applied = True
                    live_bar_note = f"🌇 已实时拼接今日({today_str} {now_dt.strftime('%H:%M')})全主板 {len(synth_rows)} 只准日K重算"
                else:
                    live_bar_note = "实时行情返回不足，已回退至昨日完整日K底池"

    last_day_df = bars[bars["dt"] == latest_lake_dt]
    mkt_up_ratio = float((last_day_df["close"] > last_day_df["open"]).mean() * 100.0) if not last_day_df.empty else 50.0

    feats: list[dict[str, Any]] = []
    for sym, g in bars.groupby("symbol", sort=False):
        if sym in exclude_set or len(g) < 25:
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
            "symbol": sym,
            "name": str(g["name"].iloc[-1]),
            "theme": str(g["theme"].iloc[-1]),
            "l2": str(g["l2"].iloc[-1]),
            "last_close": c_now,
            "last_open": o_now,
            "last_low": l_now,
            "is_falling_bar": is_falling_bar,
            "ret1": round(ret1, 2),
            "ret5": round(ret5, 2),
            "ma5": round(ma5, 2),
            "ma10": round(ma10, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "ma20_slope": round(ma20_slope, 2),
            "amt5": round(amt5, 2),
            "amt20": round(amt20, 2),
            "vr5": round(vr5, 2),
            "stretch_z": round(stretch_z, 2),
            "pos60": round(pos60, 1),
            "dd20": round(dd20, 1),
            "overhead20": round(overhead20, 1),
            "bear_ov20": round(bear_ov20, 1),
            "dryup_ratio": round(dryup_ratio, 2),
            "is_wyckoff_washout": is_wyckoff_washout,
            "zt60": zt60,
            "zt10": zt10,
            "zt5": zt5,
            "prev3_zt": prev3_zt,
            "atk40": atk40,
            "atk15": atk15,
            "is_true_fade": is_true_fade,
            "has_dump": has_dump,
            "is_fishing_trap": is_fishing_trap,
            "wick15_cnt": wick15_cnt,
            "vol_compress": round(vol_compress, 2),
            "left_ice_score": round(left_ice_score, 2),
            "is_vol_bot_raw": is_vol_bot_raw,
            "k_support": k_support,
            "f_vol_shrink": f_vol_shrink,
            "f_vp_corr": f_vp_corr,
            "f_signed_amt": f_signed_amt,
            "f_vsa": f_vsa,
            **bign_info,
        })

    if not feats:
        return {"ok": True, "clock": clock, "as_of_date": latest_lake_dt, "df": pd.DataFrame(), "bign_radar_df": pd.DataFrame(), "dragon_df": pd.DataFrame(), "tag_counts": {}}

    fdf = pd.DataFrame(feats)
    fdf["rk_shrink"] = fdf["f_vol_shrink"].rank(pct=True) * 100.0
    fdf["rk_vpcorr"] = fdf["f_vp_corr"].rank(pct=True) * 100.0
    fdf["rk_signed"] = fdf["f_signed_amt"].rank(pct=True) * 100.0
    fdf["rk_vsa"] = fdf["f_vsa"].rank(pct=True) * 100.0
    fdf["vp_golden"] = 0.55 * fdf["rk_shrink"] + 0.45 * fdf["rk_vpcorr"]

    # V2 实证 100 分静态底分（完全对齐 2024-2026 +80.29% 回测）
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

    # 提取第二层 4 维左侧板块冰点主线（与个股自身周期冰点双轨并行、双重共振加分）
    clk_df_m1: pd.DataFrame = clock.get("clock_df", pd.DataFrame())
    left_4d_themes: set[str] = (
        set(clk_df_m1[(clk_df_m1["_is_active"]) & (clk_df_m1["_dim_score"] == 4)]["主线板块"].tolist())
        if (clk_df_m1 is not None and not clk_df_m1.empty and "_dim_score" in clk_df_m1.columns)
        else set()
    )

    not_bear = ~((fdf["last_close"] < fdf["ma20"]) & (fdf["ma20"] < fdf["ma60"]) & (fdf["ma20_slope"] < -0.3))
    # 取消静态 overhead20<=40% 一刀切：深回踩活跃股全部放行，交由阴量真套牢(bear_ov20)与威科夫缩量洗盘认证评分排序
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
    # ① 严格全市场批量共振·超级冰点（OOS 2025-2026 T+5 +1.09% / 胜率 59.0%，高优 +5 分）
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
    # ② 板块 4 维左侧冰点共振（针对整条活跃主线回调见底，叠加 60 日热点记忆 +3 分）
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
    # ③ 低位缩量压缩避险底（补齐 ~has_dump 与 ~is_falling_bar 拒绝巨量长阴派发与创新低中阴飞刀：实证三年收益+12.3%、回撤降至-12.07%、盈亏比2.04）
    is_sharp_low = (fdf["ret5"] <= -7.5) & (fdf["ret1"].between(-2.5, 2.5)) & (fdf["vr5"] <= 0.85) & (fdf["pos60"] <= 40.0)
    is_comp_low = (fdf["pos60"] <= 30.0) & (fdf["vol_compress"] <= 0.70) & (fdf["vr5"] <= 0.80) & (fdf["ret1"].between(-2.0, 2.0))
    m_low_comp = (
        (~m_active) & (~m_trend) & (~m_res_ice) & (~m_sector_ice)
        & (is_sharp_low | is_comp_low)
        & (~fdf["is_true_fade"]) & (~fdf["has_dump"]) & (~fdf["is_fishing_trap"]) & (~fdf["is_falling_bar"])
        & (fdf["amt20"] >= 1.5)
    )
    # 超级共振冰点(+5分) + 板块冰点热点记忆(+3分) + 板块×超级共振双冰点(+4分)
    fdf["is_dual_ice"] = m_sector_ice & m_res_ice
    sec_hot_mem = m_sector_ice & ((fdf["zt60"] >= 1) | (fdf["atk40"] >= 1))
    # 牛熊自适应主线热度分位 -> 完整四维 100 分大 N 拐头分 BigN_Score
    theme_heat_map = _build_theme_heat_pct_map(clock)
    fdf["theme_heat_pct"] = fdf["theme"].map(lambda x: theme_heat_map.get(str(x), 50.0))
    fdf["bign_score"] = (fdf["bign_s_base"] + 0.25 * fdf["theme_heat_pct"]).round(1)
    # 主榜顶级少数 📈大N拐头（BigN_Score >= 75.0，仅放顶级高共识标的，既增厚样本外爆发力又不破坏低回撤防线）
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

    # 独立早盘观察池：🐉妖股弱转强 V2.8.9（218万行 2024-2026 严格PIT 4分支体系）：
    # 1) 放量真阴分歧 (last_close < last_open, vr5>=1.25, ret1 in [-6.5, 2.0]；3年强高开T+2 +0.26%)
    # 2) 🏆 温和缩量锁仓首阴金矿 (last_close < last_open, vr5 in [0.80, 1.05), ret1 in [-6.5, 2.0]；严卡次日强高开+2%~+6%才买：24 +0.80% / 25 +0.50% / 26熊市 +1.14%，3年T+2 +0.90%/T+5 +0.93%！严禁包含<0.80无承接或1.05~1.25阴跌出货区)
    # 3) 放量十字星/小实体假阳分歧 (vr5>=1.8, ret1 in [-2.0, 2.5], |实体|<=2.5%，T+1胜率49.6%/均+0.42%)
    # 4) 大阴守MA5反包预备 (last_close < last_open, ret1 in [-10.2, -6.5), vr5>=1.20, close>=ma5*0.99, zt60>=2；次日严卡高开+2%~+6%防A杀)
    # 5) 放宽高位主升 pos60<=97.0 (88~97区间T+1胜率50.9%/均+0.70%/T+5 +0.72%，捕捉无套牢盘真妖王)
    _body_abs_pct = ((fdf["last_close"] - fdf["last_open"]).abs() / fdf["last_open"].replace(0, np.nan) * 100.0).fillna(99.0)
    _is_neg_div = (fdf["last_close"] < fdf["last_open"]) & (fdf["vr5"] >= 1.25) & (fdf["ret1"].between(-6.5, 2.0))
    _is_shrink_lock_div = (fdf["last_close"] < fdf["last_open"]) & (fdf["vr5"] >= 0.80) & (fdf["vr5"] < 1.05) & (fdf["ret1"].between(-6.5, 2.0))
    _is_doji_div = (fdf["last_close"] >= fdf["last_open"]) & (fdf["vr5"] >= 1.80) & (fdf["ret1"].between(-2.0, 2.5)) & (_body_abs_pct <= 2.5)
    _is_deep_neg_div = (
        (fdf["last_close"] < fdf["last_open"])
        & (fdf["ret1"] >= -10.2) & (fdf["ret1"] < -6.5)
        & (fdf["vr5"] >= 1.20)
        & (fdf["last_close"] >= fdf["ma5"] * 0.99)
        & (fdf["zt60"] >= 2)
    )
    fdf["is_shrink_lock_div"] = _is_shrink_lock_div
    fdf["is_deep_neg_div"] = _is_deep_neg_div
    m_dragon = (
        (fdf["prev3_zt"] >= 1)
        & (_is_neg_div | _is_shrink_lock_div | _is_doji_div | _is_deep_neg_div)
        & (fdf["last_close"] >= fdf["ma20"] * 0.98)
        & (fdf["pos60"] <= 97.0)
        & (~fdf["is_true_fade"])
    )

    # 隐形假破位洗盘预备池（V2.8.4 实证：昨日缩量假破位 -5.0%~-3.5% 平时绝不入静态底池，唯有次日早盘板块共振+红开/站均价才动态激活，OOS T+5 +1.94%/胜率53.2%）
    m_fake_break = (
        (~m_active) & (~m_trend) & (~m_sector_ice) & (~m_res_ice) & (~m_low_comp) & (~m_bign_top)
        & ((fdf["zt60"] >= 1) | (fdf["atk15"] >= 1))
        & (fdf["zt5"] == 0)
        & (~fdf["is_true_fade"]) & (~fdf["has_dump"]) & (~fdf["is_fishing_trap"])
        & (fdf["ret1"] >= -5.0) & (fdf["ret1"] < -3.5)
        & (fdf["vr5"] <= 1.05)
        & (fdf["last_close"] >= fdf["ma20"] * 0.970)
        & (fdf["stretch_z"].between(-1.0, max_stretch_z))
        & (fdf["pos60"] <= 82.0)
    )

    is_live_session = bool((not live_bar_applied) and now_dt.weekday() < 5 and 925 <= hhmm <= 1505 and today_str > latest_lake_dt)
    has_live_market = bool(is_live_session or live_bar_applied)
    u_frac = _estimate_intraday_u_frac(now_dt) if is_live_session else 1.0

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
    main_cand["_is_fake_break"] = False
    main_cand["tag_rk"] = main_cand.groupby("类型标签")["static_score"].rank(ascending=False, method="first")
    # 盘中或「去掉大中军重排」时均扩大预捞候选池，确保踢掉 >=300亿 中军后仍有充足中小盘优质股递补满 Top N！
    pool_limit = max(top_n + 90, 120) if has_live_market else (max(top_n * 5, 110) if exclude_large_from_main else max(top_n + 45, 70))
    per_tag_pre = max(max_per_tag + 18, 25) if has_live_market else (max(max_per_tag * 4, 24) if exclude_large_from_main else max(max_per_tag + 8, 16))
    main_sel = main_cand[main_cand["tag_rk"] <= per_tag_pre].sort_values("static_score", ascending=False).head(pool_limit).copy()

    fake_sel = pd.DataFrame()
    if is_live_session and m_fake_break.any():
        fake_sel = fdf[m_fake_break].sort_values("static_score", ascending=False).head(30).copy()
        fake_sel["类型标签"] = "⚡假破位共振"
        fake_sel["_is_fake_break"] = True
        main_sel = pd.concat([main_sel, fake_sel], ignore_index=True)

    # 独立「📈自适应大N拐头雷达池」：盘中先捞 Top 40，叠加当日实时板块强弱+承接重排后再取 Top max_bign_radar
    bign_pre_cap = max(max_bign_radar + 20, 40) if has_live_market else max(max_bign_radar + 8, 28)
    bign_pool = fdf[fdf["is_bign_turn"] & (fdf["bign_score"] >= 60.0)].sort_values("bign_score", ascending=False)
    bign_keep_idx: list[int] = []
    bign_th_cnt: dict[str, int] = {}
    for _bi, _br in bign_pool.iterrows():
        _bth = str(_br["theme"])
        if bign_th_cnt.get(_bth, 0) >= (8 if has_live_market else 5):
            continue
        bign_keep_idx.append(_bi)
        bign_th_cnt[_bth] = bign_th_cnt.get(_bth, 0) + 1
        if len(bign_keep_idx) >= bign_pre_cap:
            break
    bign_sel = bign_pool.loc[bign_keep_idx].copy() if bign_keep_idx else pd.DataFrame()

    dragon_pre_cap = max(max_dragon + 10, 35) if has_live_market else max(max_dragon + 5, 30)
    dragon_sel = fdf[m_dragon].sort_values(["prev3_zt", "amt20", "static_score"], ascending=[False, False, False]).head(dragon_pre_cap).copy()

    # 盘中顺带抽样各主线流动性前 10 只代表股，0 积分一次批量测算「实时板块体温（强共振/中性/偏弱）」
    theme_probe_syms: list[str] = []
    if has_live_market:
        for _th, _tg in fdf.groupby("theme", sort=False):
            theme_probe_syms.extend(_tg.sort_values("amt20", ascending=False)["symbol"].head(10).tolist())

    bign_syms = bign_sel["symbol"].tolist() if not bign_sel.empty else []
    all_q_syms = list(dict.fromkeys(main_sel["symbol"].tolist() + bign_syms + dragon_sel["symbol"].tolist() + theme_probe_syms))
    snaps: dict[str, dict[str, Any]] = dict(full_live_snaps) if full_live_snaps else {}
    missing_q_syms = [x for x in all_q_syms if x not in snaps]
    if missing_q_syms:
        try:
            fetched_extra = fetch_tencent_realtime_snapshots(missing_q_syms) if quote_source == "tencent" else fetch_tdx_realtime_quotes(missing_q_syms)
            snaps.update(fetched_extra)
        except Exception:
            pass

    sym2theme = dict(zip(full_theme_df["symbol"], full_theme_df["theme"]))
    live_resonating_themes: set[str] = set()
    live_weak_themes: set[str] = set()
    live_theme_stats: dict[str, dict[str, float]] = {}
    if has_live_market and snaps:
        live_resonating_themes, live_weak_themes, live_theme_stats = _compute_live_theme_temperature(
            snaps=snaps,
            probe_syms=theme_probe_syms,
            sym2theme=sym2theme,
        )

    # 妖股池早盘双买窗(09:30~10:30)持续拉取 1 分钟分时画像，用于防飞刀 + 一买/洗盘二买触发
    dragon_profiles: dict[str, dict[str, Any]] = {}
    if is_live_session and 930 <= hhmm <= 1030 and not dragon_sel.empty:
        try:
            dragon_profiles = fetch_tencent_intraday_profiles(dragon_sel["symbol"].tolist())
        except Exception:
            dragon_profiles = {}

    main_rows: list[dict[str, Any]] = []
    for r in main_sel.to_dict(orient="records"):
        sym = r["symbol"]
        is_fake_b = bool(r.get("_is_fake_break", False))
        s = snaps.get(sym, {})
        now_p = float(s.get("Now", 0) or r["last_close"])
        pre_c = float(s.get("LastClose", 0) or r["last_close"])
        opn_p = float(s.get("Open", 0) or now_p)
        hi_p = float(s.get("Max", 0) or now_p)
        avg_p = float(s.get("Average", 0) or now_p)
        amt_yi_now = float(s.get("Amount", 0) or 0) / 1e4
        total_cap_yi = round(float(s.get("TotalCapYi", 0) or 0), 1)
        circ_cap_yi = round(float(s.get("CircCapYi", 0) or 0), 1)

        pct = round((now_p / pre_c - 1.0) * 100.0, 2) if pre_c > 0 else float(r["ret1"])
        open_pct_live = round((opn_p / pre_c - 1.0) * 100.0, 2) if pre_c > 0 else 0.0
        vs_vwap = round((now_p / avg_p - 1.0) * 100.0, 2) if avg_p > 0 else 0.0
        fade_pct = round((hi_p / now_p - 1.0) * 100.0, 2) if (hi_p > 0 and now_p > 0) else 0.0
        est_amt_yi = (amt_yi_now / u_frac) if (is_live_session and amt_yi_now > 0) else (r["amt5"] * r["vr5"])
        vr5_live = round(est_amt_yi / max(r["amt5"], 0.01), 2)

        th_now = str(r["theme"])
        in_live_res = bool(has_live_market and th_now in live_resonating_themes)
        th_temp_badge = _format_theme_temp_badge(
            th_now, live_theme_stats, live_resonating_themes, live_weak_themes, has_live_market
        )

        # 隐形假破位预备池：唯有盘中板块共振 + 个股自身红开或翻红站稳均价才动态激活，否则静默过滤不干扰主榜
        if is_fake_b:
            if not (in_live_res and ((open_pct_live >= 0.0 and vs_vwap >= -0.3) or (pct >= 0.5 and vs_vwap >= 0.0)) and fade_pct <= 1.8 and pct <= 7.0):
                continue

        is_ice_like = r["类型标签"] in ("❄️超级共振冰点", "🧊低位缩量底", "💎板块冰点")
        ma_def = r["ma10"] if not is_ice_like else r["ma20"]
        def_px = round(max(now_p * 0.952, ma_def * 0.985 if (ma_def > 0 and ma_def < now_p * 0.99) else now_p * 0.952), 2)
        tp1_px = round(now_p * 1.07, 2)

        if live_bar_applied:
            # 尾盘准日 K 模式：已经用今日完整走势重算过底分；强共振板块再叠加正向重排加分，偏弱板块严守 0 扣分只给标识
            v_delta = 10.0 if in_live_res else 0.0
            v_state = "🌇 尾盘准日K·板块共振(+10)" if in_live_res else "🌇 尾盘准日K已重算"
        elif not is_live_session:
            v_delta = 0.0
            v_state = "📋 日K底池·待盘中验真"
        elif is_fake_b:
            v_delta = 18.0
            v_state = f"⚡ 假破位·早盘共振反核(开{open_pct_live:+.1f}%)"
        else:
            def_check = (r["last_low"] * 0.985) if is_ice_like else (r["ma20"] * 0.985)
            if now_p < def_check or pct <= -4.5:
                v_delta = -25.0
                v_state = "🔻 盘中破位·低看一眼"
            elif vs_vwap >= 0.0 and fade_pct <= 1.8 and pct >= 0.0:
                if in_live_res:
                    v_delta = 22.0
                    v_state = "🚀 板块共振·守线走强(+12)"
                else:
                    v_delta = 10.0
                    v_state = "🟢 守线走强·可盘中买"
            elif -2.5 <= pct <= 0.5 and vr5_live <= 0.90:
                if in_live_res and pct >= -1.5:
                    v_delta = 8.0
                    v_state = "⚡ 板块共振·缩量守线(+4)"
                else:
                    v_delta = 4.0
                    v_state = "🟡 缩量守线·等尾盘"
            else:
                v_delta = -12.0
                v_state = "🟠 承接转弱·慎追"

        final_sc = round(float(r["static_score"]) + v_delta, 1)
        res_prefix = ""
        if is_fake_b:
            _ts = live_theme_stats.get(th_now, {})
            res_prefix = f"⚡昨日假破位({r['ret1']:+.1f}%)×早盘[{th_now}]共振(均{_ts.get('avg_pct',0):+.1f}%/板{_ts.get('zt_cnt',0)}) · "
        elif in_live_res and v_delta >= 8.0:
            _ts = live_theme_stats.get(th_now, {})
            res_prefix = f"🚀盘中[{th_now}]板块共振重排加分(均{_ts.get('avg_pct',0):+.1f}%/板{_ts.get('zt_cnt',0)}) · "
        dual_tag = "💎板块+❄️共振双冰点 · " if r.get("is_dual_ice") else (
            "❄️全市场批量共振冰点(+5) · " if r["类型标签"] == "❄️超级共振冰点" else (
                "💎主线4维板块冰点 · " if r["类型标签"] == "💎板块冰点" else ""
            )
        )
        wash_tag = "🌀威科夫洗盘 · " if r.get("is_wyckoff_washout") else ""
        gene_txt = (
            f"60日{int(r['zt60'])}板/攻{int(r['atk40'])}次" if (r["zt60"] > 0 or r["atk40"] > 0)
            else f"阴套{r['bear_ov20']:.0f}%/波幅{r['vol_compress']:.2f}"
        )
        if is_fake_b:
            gene_txt = f"⚡假破位共振 · {gene_txt}"
        elif r["类型标签"] == "📈大N拐头":
            gene_txt = f"📈大N({r.get('bign_score', 0):.0f}分·吞{r.get('bign_engulf', 0):.1f}x) · {gene_txt}"
        elif r.get("is_dual_ice"):
            gene_txt = f"💎双冰点 · {gene_txt}"
        elif r.get("is_wyckoff_washout"):
            gene_txt = f"🌀洗盘 · {gene_txt}"
        bign_prefix = (
            f"📈自适应大N拐头({r.get('bign_score', 0):.1f}分：前{int(r.get('bign_days_surge', 0))}日起爆→缩峰{r.get('bign_dry', 0)*100:.0f}%/抬底+{r.get('bign_hl_atr', 0):.2f}ATR/吞没{r.get('bign_engulf', 0):.1f}x/热板{r.get('theme_heat_pct', 50):.0f}% · 宜次日回踩均线低吸) · "
            if r["类型标签"] == "📈大N拐头"
            else ""
        )
        reason = (
            f"{res_prefix}{bign_prefix}{dual_tag}{wash_tag}底分{r['static_score']:.0f}(量价{r['dim_vp']:.0f}+形态{r['dim_shape']:.0f}+筹码{r['dim_chip']:.0f}) · "
            f"阴量真套牢{r['bear_ov20']:.0f}%/缩峰{r['dryup_ratio']*100:.0f}%/Z={r['stretch_z']:+.2f}/位{r['pos60']:.0f}% · "
            f"防守{def_px:.2f} / 第一止盈{tp1_px:.2f}(+7%先落一半余仓保本)"
        )
        main_rows.append({
            "类型标签": r["类型标签"],
            "板块体温": th_temp_badge,
            "盘中验真": v_state,
            "综合分": final_sc,
            "日K底分": float(r["static_score"]),
            "验真修正": v_delta,
            "symbol": sym,
            "name": r["name"],
            "主线板块": r["theme"],
            "活跃底牌": gene_txt,
            "现价": round(now_p, 2),
            "涨跌(%)": pct,
            "预估量比": vr5_live,
            "拉伸Z": float(r["stretch_z"]),
            "分时均价": round(avg_p, 2),
            "建议防守位": def_px,
            "第一止盈位": tp1_px,
            "5日均额(亿)": r["amt5"],
            "20日均额(亿)": r["amt20"],
            "总市值(亿)": total_cap_yi,
            "流通市值(亿)": circ_cap_yi,
            "选股理由": reason,
            "买入场景": f"模式一·{r['类型标签']}",
            "建议仓位": "单票25%(受第一层仓位总闸约束)",
        })

    all_main_df = pd.DataFrame(main_rows)
    out_df = pd.DataFrame()
    large_cap_df = pd.DataFrame()
    if not all_main_df.empty:
        try:
            from quant.risk_shield import attach_risk_shield
            all_main_df = attach_risk_shield(all_main_df, symbol_col="symbol", hide_danger=True, check_earnings_online=True)
        except Exception:
            pass
        all_main_df = all_main_df.sort_values(["综合分", "日K底分"], ascending=[False, False]).reset_index(drop=True)

        # 大市值视图提取：V2.8.3 实证默认主榜全池公平竞争（不强制踢出≥300亿核心行业中军，3年+100.87% vs 强踢+14.93%）；
        # 同时单独提供 Top max_large_cap 大市值中军参考表，若用户勾选 exclude_large_from_main 则切换纯中小盘弹性榜
        if large_cap_yi > 0 and "总市值(亿)" in all_main_df.columns:
            is_large_mask = all_main_df["总市值(亿)"].fillna(0.0) >= float(large_cap_yi)
            lc_pool = all_main_df[is_large_mask].copy()
            sm_pool = all_main_df[~is_large_mask].copy() if exclude_large_from_main else all_main_df.copy()
        else:
            lc_pool = pd.DataFrame()
            sm_pool = all_main_df.copy()

        # 主榜（全池或去大中军弹性池）按标签与板块配额精选 Top N；当 top_n>8 时单标签上限自适应放宽，凑不满则按综合分递补满条数
        eff_max_per_tag = max(max_per_tag, (top_n + 2) // 3)
        keep_idx = []
        keep_set: set[int] = set()
        cnt_by_tag: dict[str, int] = {}
        cnt_by_theme: dict[str, int] = {}
        for idx_r, row_r in sm_pool.iterrows():
            tg = str(row_r["类型标签"])
            th_r = str(row_r["主线板块"])
            if cnt_by_tag.get(tg, 0) >= eff_max_per_tag or cnt_by_theme.get(th_r, 0) >= max_per_theme:
                continue
            keep_idx.append(idx_r)
            keep_set.add(idx_r)
            cnt_by_tag[tg] = cnt_by_tag.get(tg, 0) + 1
            cnt_by_theme[th_r] = cnt_by_theme.get(th_r, 0) + 1
            if len(keep_idx) >= top_n:
                break
        if len(keep_idx) < top_n:
            for idx_r, row_r in sm_pool.iterrows():
                if idx_r in keep_set:
                    continue
                th_r = str(row_r["主线板块"])
                if cnt_by_theme.get(th_r, 0) >= max_per_theme:
                    continue
                keep_idx.append(idx_r)
                keep_set.add(idx_r)
                cnt_by_theme[th_r] = cnt_by_theme.get(th_r, 0) + 1
                if len(keep_idx) >= top_n:
                    break
        out_df = sm_pool.loc[keep_idx].sort_values(["综合分", "日K底分"], ascending=[False, False]).reset_index(drop=True) if keep_idx else pd.DataFrame()

        # 独立大市值中军精选池（不占主榜名额，每板块最多 3 只，挑最优秀的 Top max_large_cap）
        if not lc_pool.empty and max_large_cap > 0:
            lc_keep = []
            lc_theme_cnt: dict[str, int] = {}
            for idx_r, row_r in lc_pool.iterrows():
                th_r = str(row_r["主线板块"])
                if lc_theme_cnt.get(th_r, 0) >= 3:
                    continue
                lc_keep.append(idx_r)
                lc_theme_cnt[th_r] = lc_theme_cnt.get(th_r, 0) + 1
                if len(lc_keep) >= max_large_cap:
                    break
            large_cap_df = lc_pool.loc[lc_keep].sort_values(["综合分", "日K底分"], ascending=[False, False]).reset_index(drop=True) if lc_keep else pd.DataFrame()
    tag_counts = out_df["类型标签"].value_counts().to_dict() if not out_df.empty else {}

    dragon_rows: list[dict[str, Any]] = []
    dragon_buy_alerts: list[dict[str, Any]] = []
    is_auction_win = bool(is_live_session and 925 <= hhmm < 930)
    is_first5m_win = bool(is_live_session and 930 <= hhmm <= 936)
    is_early_buy_win = bool(is_live_session and 925 <= hhmm <= 940)
    is_washout_rebound_win = bool(is_live_session and 940 < hhmm <= 1030)

    for r in dragon_sel.to_dict(orient="records"):
        sym = r["symbol"]
        s = snaps.get(sym, {})
        prof = dragon_profiles.get(sym, {})
        now_p = float(s.get("Now", 0) or r["last_close"])
        pre_c = float(s.get("LastClose", 0) or r["last_close"])
        opn_p = float(s.get("Open", 0) or now_p)
        avg_p = float(s.get("Average", 0) or now_p)
        open_pct = round((opn_p / pre_c - 1.0) * 100.0, 2) if (is_live_session and pre_c > 0 and opn_p > 0) else 0.0
        pct = round((now_p / pre_c - 1.0) * 100.0, 2) if pre_c > 0 else float(r["ret1"])
        vs_vwap = round((now_p / avg_p - 1.0) * 100.0, 2) if avg_p > 0 else 0.0
        vs_open = round((now_p / opn_p - 1.0) * 100.0, 2) if opn_p > 0 else 0.0
        is_knife = bool(prof.get("is_falling_knife", False))
        is_deep_neg_bar = bool(r.get("is_deep_neg_div", False) or float(r["ret1"]) < -6.5)
        is_shrink_lock_bar = bool(r.get("is_shrink_lock_div", False))

        buy_action = "📋 盘后预案"
        if not is_live_session:
            if is_shrink_lock_bar:
                d_state = "🏆 缩量锁仓首阴(vr5 0.8~1.05)：明日09:25仅限强高开+2%~+6%买(低/平开一律弃)"
                d_pri = 2
            elif is_deep_neg_bar:
                d_state = "⏳ 大阴守MA5反包预案：明日09:25仅限高开+2%~+6%真弱转强才买(低开严禁)"
                d_pri = 1
            else:
                d_state = "⏳ 明日09:25盯竞价 & 09:30~09:35前5分(满足即直出买入信号)"
                d_pri = 1
        elif is_shrink_lock_bar and open_pct < 2.0:
            buy_action = "⛔ 放弃(未强高开)"
            d_state = f"⚪ 缩量锁仓首阴(vr5={r['vr5']:.2f}x)未强高开({open_pct:+.1f}%<+2%)·按PIT铁律弃"
            d_pri = 0
        elif is_deep_neg_bar and open_pct < 0.0:
            buy_action = "⛔ 放弃(大阴低开)"
            d_state = f"🔻 昨日大阴({r['ret1']:+.1f}%)且今日低开({open_pct:+.1f}%)·防A杀一票否决"
            d_pri = 0
        elif open_pct < -3.5:
            buy_action = "⛔ 放弃(核按)"
            d_state = f"🔻 核按深低开({open_pct:+.1f}%)·严防接飞刀"
            d_pri = 0
        elif open_pct > 6.0:
            buy_action = "⛔ 放弃(过高)"
            d_state = f"⛔ 极高开({open_pct:+.1f}%)·盈亏比差禁追高"
            d_pri = 0
        elif is_early_buy_win:
            # 09:25~09:40 黄金决断窗：判定达标毫不犹豫直接给买入信号
            hold_ok = True if is_auction_win else (now_p >= opn_p * 0.998 and vs_vwap >= -0.2 and not is_knife)
            if is_shrink_lock_bar:
                # 🏆 V2.8.9 温和缩量锁仓首阴金矿专属闸门：已过 open_pct in [+2.0%, +6.0%]，守开盘/均线直接最高优一买
                if 2.0 <= open_pct <= 6.0 and hold_ok and pct <= 8.0:
                    buy_action = "🚨 立即买入"
                    d_state = f"🏆 立即买入·缩量锁仓强高开(vr5={r['vr5']:.2f}x/开{open_pct:+.1f}%/现{pct:+.1f}%)"
                    d_pri = 6
                else:
                    buy_action = "❌ 放弃(高开回落)"
                    d_state = f"❌ 缩量首阴强高开转弱(开{open_pct:+.1f}%→现{pct:+.1f}%/均{vs_vwap:+.1f}%)·直接弃"
                    d_pri = 0
            elif is_deep_neg_bar:
                # 大阴守MA5专属硬闸门：唯有高开+2.0%~+6.0%超级该弱不弱才直给一买，绝不碰低开
                if 2.0 <= open_pct <= 6.0 and hold_ok and pct <= 8.0:
                    buy_action = "🚨 立即买入"
                    d_state = f"🚨 立即买入·大阴高开真反包(昨{r['ret1']:+.1f}%→开{open_pct:+.1f}%/现{pct:+.1f}%)"
                    d_pri = 5
                elif (not is_auction_win) and (0.0 <= open_pct < 2.0) and pct >= 2.5 and vs_vwap >= 0.3 and not is_knife:
                    buy_action = "🚨 立即买入"
                    d_state = f"🚨 立即买入·大阴前5分暴力反包(开{open_pct:+.1f}%→现{pct:+.1f}%)"
                    d_pri = 5
                elif is_auction_win and (0.0 <= open_pct < 2.0):
                    buy_action = "⏳ 盯09:30~09:35"
                    d_state = f"⏳ 大阴平/微高开({open_pct:+.1f}%)·盯前5分放量拉破+2.5%才买"
                    d_pri = 3
                else:
                    buy_action = "❌ 放弃(转弱)"
                    d_state = f"❌ 大阴反包失败(开{open_pct:+.1f}%→现{pct:+.1f}%)·防退潮直接弃"
                    d_pri = 0
            elif -3.5 <= open_pct <= -0.5 and hold_ok:
                buy_action = "🚨 立即买入"
                d_state = f"🚨 立即买入·小低开该弱不弱(开{open_pct:+.1f}%/现{pct:+.1f}%/均{vs_vwap:+.1f}%)"
                d_pri = 5
            elif 2.5 <= open_pct <= 6.0 and hold_ok and pct <= 7.5:
                buy_action = "🚨 立即买入"
                d_state = f"🚨 立即买入·高开真弱转强(开{open_pct:+.1f}%/现{pct:+.1f}%/均{vs_vwap:+.1f}%)"
                d_pri = 5
            elif (not is_auction_win) and (-0.5 < open_pct < 2.5) and vs_open >= 1.2 and vs_vwap >= 0.3 and pct <= 6.5 and not is_knife:
                buy_action = "🚨 立即买入"
                d_state = f"🚨 立即买入·前5分放量转强(开{open_pct:+.1f}%→现{pct:+.1f}%/均{vs_vwap:+.1f}%)"
                d_pri = 5
            elif is_auction_win and (-0.5 < open_pct < 2.5):
                buy_action = "⏳ 盯09:30~09:35"
                d_state = f"⏳ 平/微高开({open_pct:+.1f}%)·盯前5分放量突破+1.2%即买"
                d_pri = 3
            else:
                buy_action = "❌ 放弃(转弱)"
                d_state = f"❌ 开盘走弱(开{open_pct:+.1f}%→现{pct:+.1f}%/均{vs_vwap:+.1f}%)·不犹豫直接弃"
                d_pri = 0
        elif is_washout_rebound_win:
            # 09:40~10:30 早盘妖股洗盘二次转强持续盯盘窗：必须持续跟踪并动态给预期与判定
            if (0.5 <= pct <= 4.2) and vs_vwap >= 0.1 and not is_knife:
                buy_action = "🚨 二买转强"
                d_state = f"🚨 触发洗盘二买·放量翻上均价(开{open_pct:+.1f}%→现{pct:+.1f}%/均{vs_vwap:+.1f}%)"
                d_pri = 5
            elif (-3.0 <= pct <= 4.2) and vs_vwap < 0.1 and not is_knife:
                buy_action = "👀 盯洗盘转强"
                d_state = f"👀 洗盘蓄势(现{pct:+.1f}%/距均{vs_vwap:+.1f}%)·预期翻上均价{avg_p:.2f}出二买"
                d_pri = 3
            elif pct > 4.2 and vs_vwap >= 0.0:
                buy_action = "⛔ 已拉高禁追"
                d_state = f"✅ 已加速拉升(开{open_pct:+.1f}%→现{pct:+.1f}%)·偏离均价禁追高"
                d_pri = 2
            else:
                buy_action = "❌ 放弃(走弱)"
                d_state = f"❌ 洗盘破位/急跌(现{pct:+.1f}%/均{vs_vwap:+.1f}%)·不接飞刀直接弃"
                d_pri = 0
        else:
            # 已过 10:30 早盘双买窗：仅复盘强弱，严禁午盘/尾盘追高
            if pct >= 3.0 and vs_vwap >= 0.0:
                buy_action = "⛔ 已过买窗"
                d_state = f"✅ 早盘已转强(开{open_pct:+.1f}%→现{pct:+.1f}%)·已过10:30买窗禁追高"
                d_pri = 2
            else:
                buy_action = "❌ 放弃"
                d_state = f"⚪ 已过10:30早盘窗(开{open_pct:+.1f}%→现{pct:+.1f}%)·尾盘绝不追"
                d_pri = 0

        d_th = str(r["theme"])
        d_in_res = bool(has_live_market and d_th in live_resonating_themes)
        d_temp_badge = _format_theme_temp_badge(
            d_th, live_theme_stats, live_resonating_themes, live_weak_themes, has_live_market
        )
        # 妖股池早盘全池重排：板块强共振同档优先(+1)，偏弱板块严守 0 扣分只给标识
        d_sort_pri = d_pri * 10 + (3 if d_in_res else 0)
        def_px = round(max(now_p * 0.95, r["ma20"] * 0.985), 2)
        tp1_px = round(now_p * 1.06, 2)
        d_row = {
            "_pri": d_sort_pri,
            "执行指令": buy_action,
            "板块体温": d_temp_badge,
            "竞价核验状态": d_state,
            "symbol": sym,
            "name": r["name"],
            "主线板块": d_th,
            "近3日板/60日板": f"{int(r['prev3_zt'])}板 / {int(r['zt60'])}板",
            "昨日分歧阴线": f"{r['ret1']:+.1f}% (量比{r['vr5']:.2f}x)",
            "开盘(%)": open_pct,
            "现价": round(now_p, 2),
            "涨跌(%)": pct,
            "分时均价": round(avg_p, 2),
            "建议防守位": def_px,
            "第一止盈位": tp1_px,
            "纪律提醒": (
                "🏆缩量锁仓金矿(3年T+2 +0.90%)：仅限09:25强高开+2%~+6%守均买，低/平开一律弃"
                if is_shrink_lock_bar
                else "早盘双买窗：09:25~09:40一买 + 09:40~10:30洗盘翻上均价二买(全程盯预期)，绝不尾盘追"
            ),
            "选股理由": (
                f"🏆妖股缩量锁仓首阴：前3日{int(r['prev3_zt'])}板+昨温和缩阴({r['ret1']:+.1f}%/量比{r['vr5']:.2f}x)守MA20({r['ma20']})"
                if is_shrink_lock_bar
                else (
                    f"🔥妖股大阴守MA5反包：前3日{int(r['prev3_zt'])}板+昨大阴({r['ret1']:+.1f}%/量比{r['vr5']:.2f}x)守MA5({r['ma5']})"
                    if is_deep_neg_bar
                    else f"🐉妖股弱转强观察：前3日{int(r['prev3_zt'])}板+昨日放量分歧({r['ret1']:+.1f}%/量比{r['vr5']:.2f}x)守MA20({r['ma20']})"
                )
            ),
        }
        dragon_rows.append(d_row)
        if buy_action in ("🚨 立即买入", "🚨 二买转强"):
            dragon_buy_alerts.append({k: v for k, v in d_row.items() if not k.startswith("_")})
    dragon_df = pd.DataFrame(dragon_rows)
    if not dragon_df.empty:
        try:
            from quant.risk_shield import attach_risk_shield
            dragon_df = attach_risk_shield(dragon_df, symbol_col="symbol", hide_danger=True, check_earnings_online=False)
        except Exception:
            pass
        dragon_df = dragon_df.sort_values(["_pri", "涨跌(%)"], ascending=[False, False]).head(max_dragon).drop(columns=["_pri"]).reset_index(drop=True)

    # 独立子表：📈 自适应大 N 拐头雷达池（全 ATR × CloseVol 真起爆阳 + 极致缩量强反包，次日早盘回踩均线承接/板块共振低吸专用）
    bign_radar_rows: list[dict[str, Any]] = []
    if not bign_sel.empty:
        for br in bign_sel.to_dict(orient="records"):
            bsym = br["symbol"]
            bs = snaps.get(bsym, {})
            b_now = float(bs.get("Now", 0) or br["last_close"])
            b_pre = float(bs.get("LastClose", 0) or br["last_close"])
            b_avg = float(bs.get("Average", 0) or b_now)
            b_hi = float(bs.get("Max", 0) or b_now)
            b_cap = round(float(bs.get("TotalCapYi", 0) or 0), 1)
            b_pct = round((b_now / b_pre - 1.0) * 100.0, 2) if b_pre > 0 else float(br["ret1"])
            b_vwap = round((b_now / b_avg - 1.0) * 100.0, 2) if b_avg > 0 else 0.0
            b_fade = round((b_hi / b_now - 1.0) * 100.0, 2) if (b_hi > 0 and b_now > 0) else 0.0
            b_th = str(br["theme"])
            b_in_res = bool(has_live_market and b_th in live_resonating_themes)
            b_temp_badge = _format_theme_temp_badge(
                b_th, live_theme_stats, live_resonating_themes, live_weak_themes, has_live_market
            )
            b_live_bonus = 0.0
            if live_bar_applied:
                b_live_bonus = 8.0 if b_in_res else 0.0
                b_state = "🌇 尾盘准日K·板块共振(+8)" if b_in_res else "🌇 尾盘准日K首阳确认·次日回踩低吸"
            elif not is_live_session:
                b_state = "📋 盘后首阳确认·次日盯回踩均线承接"
            elif b_pct <= -4.0 or b_now < float(br["last_open"]) * 0.985:
                b_live_bonus = -15.0
                b_state = "🔻 盘中跌破拐头阳底·放弃"
            elif b_in_res and b_vwap >= 0.0 and -1.0 <= b_pct <= 5.5 and b_fade <= 1.8:
                b_live_bonus = 10.0
                b_state = "🚀 板块共振·守线走强(+10)"
            elif -2.0 <= b_pct <= 2.5 and b_vwap >= -0.4:
                b_live_bonus = 8.0 if b_in_res else 4.0
                b_state = "⚡ 板块共振·回踩承接(+8)" if b_in_res else "🟢 回踩均线·承接低吸窗口(+4)"
            elif b_pct > 5.5:
                b_live_bonus = -4.0
                b_state = "⚠️ 已加速拉升·禁追高"
            else:
                b_live_bonus = 4.0 if b_in_res else 0.0
                b_state = "🟡 震荡消化·观察均线支撑"
            b_def = round(max(float(br["last_open"]) * 0.985, b_now * 0.945), 2)
            b_tp1 = round(b_now * 1.08, 2)
            b_base_sc = float(br["bign_score"])
            b_final_sc = round(b_base_sc + b_live_bonus, 1)
            b_tier = "🏆主榜顶级(≥75)" if b_base_sc >= 75.0 else "📡雷达观察(60~74)"
            bign_radar_rows.append({
                "分层": b_tier,
                "板块体温": b_temp_badge,
                "大N评分": b_final_sc,
                "日K大N分": b_base_sc,
                "盘中承接状态": b_state,
                "symbol": bsym,
                "name": br["name"],
                "总市值(亿)": b_cap,
                "主线板块": b_th,
                "板块热度": f"{float(br['theme_heat_pct']):.0f}%",
                "首阳拐头": f"{float(br['ret1']):+.2f}% (吞{float(br['bign_engulf']):.1f}x)",
                "抬底/缩峰": f"+{float(br['bign_hl_atr']):.2f}ATR / 缩{float(br['bign_dry'])*100:.0f}%",
                "现价": round(b_now, 2),
                "涨跌(%)": b_pct,
                "分时均价": round(b_avg, 2),
                "建议防守位": b_def,
                "第一止盈位": b_tp1,
                "选股理由": (
                    f"前{int(br['bign_days_surge'])}日主力起爆→缩量回调至峰{float(br['bign_dry'])*100:.0f}%/抬高底+{float(br['bign_hl_atr']):.2f}ATR"
                    f"→拐头阳{float(br['ret1']):+.1f}%(ATR={float(br['bign_ret_atr']):.2f}x/Z={float(br['bign_ret_z']):.2f}x/吞没{float(br['bign_engulf']):.1f}x)"
                    f"·主线热度{float(br['theme_heat_pct']):.0f}%（次日宜回踩分时均价承接低吸，防守{b_def:.2f}）"
                ),
            })
    bign_radar_df = pd.DataFrame(bign_radar_rows)
    if not bign_radar_df.empty:
        try:
            from quant.risk_shield import attach_risk_shield
            bign_radar_df = attach_risk_shield(bign_radar_df, symbol_col="symbol", hide_danger=True, check_earnings_online=False)
        except Exception:
            pass
        # 全池重排后按每板块最多 5 只精选 Top max_bign_radar（若勾选「去掉大中军重排」，同步剔除 >=300亿 中军让弹性大N递补）
        if exclude_large_from_main and large_cap_yi > 0 and "总市值(亿)" in bign_radar_df.columns:
            bign_radar_df = bign_radar_df[bign_radar_df["总市值(亿)"].fillna(0.0) < float(large_cap_yi)].copy()
        bign_radar_df = bign_radar_df.sort_values(["大N评分", "日K大N分"], ascending=[False, False]).reset_index(drop=True)
        b_final_idx = []
        b_th_final: dict[str, int] = {}
        for _bi2, _br2 in bign_radar_df.iterrows():
            _t2 = str(_br2["主线板块"])
            if b_th_final.get(_t2, 0) >= 5:
                continue
            b_final_idx.append(_bi2)
            b_th_final[_t2] = b_th_final.get(_t2, 0) + 1
            if len(b_final_idx) >= max_bign_radar:
                break
        bign_radar_df = bign_radar_df.loc[b_final_idx].reset_index(drop=True) if b_final_idx else pd.DataFrame()

    return {
        "ok": True,
        "clock": clock,
        "as_of_date": latest_lake_dt,
        "lake_freshness": clock.get("lake_freshness") or check_lake_freshness(latest_lake_dt),
        "is_live_session": is_live_session,
        "live_bar_applied": live_bar_applied,
        "live_bar_note": live_bar_note,
        "captured_at": now_dt.strftime("%H:%M:%S"),
        "df": out_df,
        "bign_radar_df": bign_radar_df,
        "large_cap_df": large_cap_df,
        "dragon_df": dragon_df,
        "dragon_buy_alerts": dragon_buy_alerts,
        "lhb_heat_anchor": fetch_lhb_heat_anchor(),
        "tag_counts": tag_counts,
        "left_4d_themes": sorted(left_4d_themes),
        "live_resonating_themes": sorted(live_resonating_themes),
        "live_weak_themes": sorted(live_weak_themes),
    }

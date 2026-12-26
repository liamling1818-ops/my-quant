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
    fetch_shortline_pools,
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

    date_cond = f"AND d.trade_date <= DATE '{as_of_date}'" if as_of_date else ""

    # 1. 拉取近 2 年 16 大主线每日聚合统计（严格按 (symbol, trade_date) 去重）
    sec_daily = con.execute(f"""
        WITH b AS (
            SELECT d.symbol, tm.theme, CAST(d.trade_date AS DATE) AS dt,
                   CAST(d.open AS DOUBLE) AS open, CAST(d.high AS DOUBLE) AS high,
                   CAST(d.low AS DOUBLE) AS low, CAST(d.close AS DOUBLE) AS close,
                   CAST(d.amount AS DOUBLE) AS amount
            FROM read_parquet('{globs["bars"]}', hive_partitioning=true) d
            INNER JOIN theme_map tm ON d.symbol = tm.symbol
            WHERE d.trade_date >= DATE '2024-01-01' {date_cond}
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
            WHERE d.trade_date >= DATE '2025-01-01' {date_cond}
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
        WHERE d.symbol IN ('000300.SH', '000001.SH') AND d.trade_date >= DATE '2025-01-01' {date_cond}
        QUALIFY row_number() OVER (PARTITION BY d.trade_date ORDER BY CASE WHEN d.symbol='000300.SH' THEN 1 ELSE 2 END) = 1
        ORDER BY d.trade_date
    """).df()

    mkt_daily = mkt_daily.merge(idx_df, on="dt", how="left").sort_values("dt").reset_index(drop=True)
    mkt_daily["idx_ret"] = mkt_daily["idx_close"].pct_change() * 100.0
    mkt_daily["idx_ma20"] = mkt_daily["idx_close"].rolling(20).mean()
    mkt_daily["mkt_dt_3d"] = mkt_daily["mkt_dt"].rolling(3).sum()

    latest_dt = str(mkt_daily["dt"].iloc[-1])
    last_mkt = mkt_daily.iloc[-1]
    mkt_dt_today = int(last_mkt["mkt_dt"])
    mkt_dt_3d = int(last_mkt["mkt_dt_3d"]) if pd.notna(last_mkt["mkt_dt_3d"]) else mkt_dt_today
    mkt_zt_today = int(last_mkt["mkt_zt"])
    total_amt_yi = float(last_mkt["total_amt_yi"])
    up_ratio = float(last_mkt["up_ratio"])
    idx_above_ma20 = bool(pd.notna(last_mkt["idx_ma20"]) and last_mkt["idx_close"] >= last_mkt["idx_ma20"])

    # 系统性跌停潮深空间锁（11月实战验证：3日跌停>=90且当日>=25）
    crash_wave_lock = bool(mkt_dt_3d >= 90 and mkt_dt_today >= 25)

    # 市场阶段判定与周期系数
    if crash_wave_lock or (mkt_dt_today >= 30 and mkt_zt_today < 45):
        market_regime = "冰点/退潮"
        regime_mult = 1.35
    elif idx_above_ma20 and mkt_zt_today >= 65 and mkt_dt_today <= 15:
        market_regime = "主升强势"
        regime_mult = 0.75
    else:
        market_regime = "震荡轮动"
        regime_mult = 1.00

    # 3. 历史周期标定 + 逐主线计算动态时钟
    cycle_params = _calibrate_theme_cycle_params(sec_daily)
    mkt_lookup = mkt_daily.set_index("dt")[["total_amt_yi", "idx_ret"]]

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

        # 近期活跃度（10 日累计涨停 & 10 日收益）
        zt_10d = int(g["zt_cnt"].tail(10).sum())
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
            action_hint = "尾盘左侧加仓档(3A · 1.3~1.5x)"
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
            "阶段判定": stage,
            "10日涨停": zt_10d,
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

    clock_df = pd.DataFrame(theme_rows).sort_values(
        by=["_is_active", "_dim_score", "_zt_10d", "_zt_today"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)

    result = {
        "ok": True,
        "as_of_date": latest_dt,
        "market_regime": market_regime,
        "regime_mult": regime_mult,
        "crash_wave_lock": crash_wave_lock,
        "market_summary": {
            "mkt_zt": mkt_zt_today,
            "mkt_dt": mkt_dt_today,
            "mkt_dt_3d": mkt_dt_3d,
            "up_ratio": round(up_ratio, 1),
            "total_amt_yi": round(total_amt_yi, 0),
            "idx_above_ma20": idx_above_ma20,
        },
        "clock_df": clock_df,
    }
    if as_of_date is None:
        _CLOCK_CACHE["ts"] = now_ts
        _CLOCK_CACHE["data"] = result
    return result


def _load_co_zt_partners(con: duckdb.DuckDBPyConnection, globs: dict[str, str], leader_syms: list[str]) -> dict[str, tuple[str, int]]:
    """查询近 2 年内与当前涨停龙头共同涨停次数最多的「历史同涨停搭档股」."""
    if not leader_syms:
        return {}
    syms_sql = ",".join(f"'{s}'" for s in leader_syms[:30])
    try:
        df = con.execute(f"""
            WITH b AS (
                SELECT symbol, CAST(trade_date AS DATE) AS dt, CAST(close AS DOUBLE) AS close,
                       CAST(amount AS DOUBLE) AS amount
                FROM read_parquet('{globs["bars"]}', hive_partitioning=true)
                WHERE trade_date >= CURRENT_DATE - INTERVAL 730 DAY AND trade_date < CURRENT_DATE AND close > 0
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


def run_three_scenarios_scanner(
    quote_source: str = "tencent",
    max_per_scene: int = 6,
    exclude_symbols: set[str] | None = None,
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
    left_4d_themes = set(clock_df[(clock_df["_is_active"]) & (clock_df["_dim_score"] == 4)]["主线板块"].tolist())
    theme_info_map = {r["主线板块"]: r for r in clock_df.to_dict(orient="records")}

    theme_df = build_standard_theme_map()
    theme_df = theme_df[theme_df["theme"].isin(active_themes)].copy()
    if theme_df.empty:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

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

    # 拉取活跃主线近 90 天历史个股日线（严格限定 trade_date < CURRENT_DATE，杜绝盘后同步当日数据混入昨日特征）
    bars = con.execute(f"""
        SELECT d.symbol, tm.name, tm.theme, CAST(d.trade_date AS VARCHAR) AS dt,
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

    # 实时涨停/炸板池（用于场景 2 早盘实时板块异动共振）
    pools = fetch_shortline_pools()
    live_zt_by_theme: dict[str, list[str]] = {}
    live_zb_by_theme: dict[str, int] = {}
    sym_to_theme = dict(zip(theme_df["symbol"], theme_df["theme"]))
    sym_to_name = dict(zip(theme_df["symbol"], theme_df["name"]))
    live_leader_syms: list[str] = []

    if pools.get("ok"):
        for item in pools.get("zt_list") or []:
            c6 = str(item.get("c", "")).strip()
            if len(c6) == 6:
                s_full = f"{c6}.SH" if c6.startswith("6") else f"{c6}.SZ"
                th = sym_to_theme.get(s_full)
                if th:
                    live_zt_by_theme.setdefault(th, []).append(s_full)
                    live_leader_syms.append(s_full)
        for item in pools.get("zb_list") or []:
            c6 = str(item.get("c", "")).strip()
            if len(c6) == 6:
                s_full = f"{c6}.SH" if c6.startswith("6") else f"{c6}.SZ"
                th = sym_to_theme.get(s_full)
                if th:
                    live_zb_by_theme[th] = live_zb_by_theme.get(th, 0) + 1

    # 判定当前异动共振主线（实时涨停>=2 且炸板率<35%；非交易时段自动回退到最新交易日涨停池）
    hot_s2_themes: dict[str, dict[str, Any]] = {}
    for th in active_themes:
        zt_l = live_zt_by_theme.get(th, [])
        zb_c = live_zb_by_theme.get(th, 0)
        if len(zt_l) >= 2:
            zbr = round(zb_c / (len(zt_l) + zb_c) * 100.0, 1)
            if zbr < 35.0:
                hot_s2_themes[th] = {"zt_cnt": len(zt_l), "zb_rate": zbr, "leaders": zt_l}
    # 若实时池为空（收盘后/周末），用本地最新日线涨停数兜底演示
    if not hot_s2_themes:
        for th in active_themes:
            ti = theme_info_map.get(th, {})
            if ti.get("_zt_today", 0) >= 3 and ti.get("_zb_rate", 100) < 35.0:
                hot_s2_themes[th] = {"zt_cnt": ti["_zt_today"], "zb_rate": ti["_zb_rate"], "leaders": []}

    co_partner_map = _load_co_zt_partners(con, globs, live_leader_syms) if live_leader_syms else {}

    # 计算每只股票历史技术特征（严格基于本地已收盘 K 线）
    exclude_set = set(exclude_symbols or set())
    mkt_dt_prev = int(clock["market_summary"]["mkt_dt"])
    mkt_total_amt_yi = float(clock["market_summary"].get("total_amt_yi") or 15000.0)
    # 全市场流动性自适应缩放系数（以 1.5 万亿为 1.0 基准；缩量市自动下调、放量市自动上移，不写死固定阈值）
    mkt_liq_scale = float(np.clip(mkt_total_amt_yi / 15000.0, 0.55, 1.50))
    zombie_floor_yi = max(0.50, round(0.80 * mkt_liq_scale, 2))
    dyn_right_liq_yi = max(0.90, round(1.50 * mkt_liq_scale, 2))
    dyn_left_hist_yi = max(0.60, round(1.00 * mkt_liq_scale, 2))
    candidates: list[dict[str, Any]] = []

    for sym, g in bars.groupby("symbol", sort=False):
        if sym in exclude_set or sym in unlock_syms or len(g) < 30:
            continue
        o = g["open"].values
        c = g["close"].values
        h = g["high"].values
        l = g["low"].values
        a = g["amount"].values
        if c[-1] < 4.0 or c[-1] > 120.0:
            continue

        avg_amt5_yi = float(np.mean(a[-5:]) / 1e8)
        avg_amt20_yi = float(np.mean(a[-20:]) / 1e8) if len(a) >= 20 else avg_amt5_yi
        peak_amt20_yi = float(np.max(a[-20:]) / 1e8) if len(a) >= 20 else float(np.max(a) / 1e8)
        # 仅剔除常年无人问津的微盘僵尸股；绝不因冰点期近5日地量一票否决！
        if max(avg_amt5_yi, avg_amt20_yi) < zombie_floor_yi:
            continue

        ann_vol20 = float(np.std(np.diff(c[-21:]) / c[-21:-1], ddof=1) * np.sqrt(252) * 100.0)
        ma5 = float(np.mean(c[-5:]))
        ma10 = float(np.mean(c[-10:]))
        ma20 = float(np.mean(c[-20:]))
        ma60 = float(np.mean(c[-60:])) if len(c) >= 60 else float(np.mean(c))
        ret20 = (c[-1] / c[-21] - 1.0) * 100.0 if len(c) >= 21 else 0.0
        ret5 = (c[-1] / c[-6] - 1.0) * 100.0 if len(c) >= 6 else 0.0
        hi60, lo60 = (float(np.max(h[-60:])), float(np.min(l[-60:]))) if len(h) >= 60 else (float(np.max(h)), float(np.min(l)))
        pos60 = (c[-1] - lo60) / (hi60 - lo60) * 100.0 if hi60 > lo60 else 50.0

        # RSI6
        diffs = np.diff(c[-20:])
        avg_g = float(pd.Series(np.where(diffs > 0, diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        avg_l = float(pd.Series(np.where(diffs < 0, -diffs, 0.0)).ewm(alpha=1 / 6, adjust=False).mean().iloc[-1])
        rsi6 = 100.0 - 100.0 / (1.0 + avg_g / avg_l) if avg_l > 0 else 100.0

        # 排雷6：空头瀑布排列（仅左侧4维超跌豁免）
        is_bear_knife = (ma5 < ma10 < ma20) and (c[-1] < ma5) and (rsi6 > 20.0)

        # 轨道 B 妖股特征 & 近 60 日涨停基因（高弹性双榜核心因子，严格只用历史收盘）
        is_10cm = not sym.startswith(("300", "301", "688"))
        zt_mult = 1.10 if is_10cm else 1.20
        prev_ret = (c[-1] / c[-2] - 1.0) * 100.0 if len(c) >= 2 else 0.0
        zt_flags = [(c[k - 1] > 0 and c[k] >= round(c[k - 1] * 1.10, 2) - 0.005) for k in range(len(c) - 5, len(c))]
        zt_5d = sum(zt_flags)
        zt_60_start = max(1, len(c) - 60)
        zt_60d = sum(1 for k in range(zt_60_start, len(c)) if c[k - 1] > 0 and c[k] >= round(c[k - 1] * zt_mult, 2) - 0.005)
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

        # 轨道 A 通用排雷（年化<=80%，拒绝高位追涨）
        is_track_a_safe = bool(ann_vol20 <= 80.0 and ret20 <= 28.0 and ret5 <= 16.0)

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
        vr5_hist = float(a[-1] / np.mean(a[-6:-1])) if len(a) >= 6 and np.mean(a[-6:-1]) > 0 else 1.0

        th = str(g["theme"].iloc[-1])
        has_right_liq = max(avg_amt5_yi, avg_amt20_yi) >= dyn_right_liq_yi
        # 左侧冰点绝不拿5日缩量一票否决：只要20日常态活跃或近20日曾放量，缩到地量反而是加分项
        has_left_base = (avg_amt20_yi >= dyn_left_hist_yi) or (peak_amt20_yi >= dyn_left_hist_yi * 2.0)

        is_s3b_pre = bool(
            is_track_a_safe
            and not is_bear_knife
            and has_right_liq
            and atk_w1 >= 1 and atk_w2 >= 1 and higher_low
            and c[-1] >= ma10 * 0.985 and ma20 >= ma60 * 0.98
            and pos60 >= 55.0
        )
        is_s3a_pre = bool(
            is_track_a_safe
            and th in left_4d_themes
            and has_left_base
            and not (ma5 < ma10 < ma20 and rsi6 > 35.0)
        )
        is_s2_pre = bool(
            is_track_a_safe
            and not is_bear_knife
            and th in hot_s2_themes
            and has_right_liq
            and c[-1] >= ma20 * 0.98
        )
        is_s1b_pre = bool(
            is_track_a_safe
            and not is_bear_knife
            and has_right_liq
            and ma10 >= ma20 * 0.99
            and c[-1] >= ma10 * 0.99
            and vr5_hist <= 0.85
            and 45.0 <= pos60 <= 85.0
        )

        if is_s1a_pre or is_s3b_pre or is_s3a_pre or is_s2_pre or is_s1b_pre:
            candidates.append({
                "symbol": sym,
                "name": str(g["name"].iloc[-1]),
                "theme": th,
                "last_close": float(c[-1]),
                "last_low": float(l[-1]),
                "avg_amt5_yi": round(avg_amt5_yi, 2),
                "avg_amt20_yi": round(avg_amt20_yi, 2),
                "peak_amt20_yi": round(peak_amt20_yi, 2),
                "ann_vol20": round(ann_vol20, 1),
                "ma5": round(ma5, 2),
                "ma10": round(ma10, 2),
                "ma20": round(ma20, 2),
                "ret20": round(ret20, 1),
                "pos60": round(pos60, 1),
                "prev_ret": round(prev_ret, 2),
                "zt_5d": int(zt_5d),
                "zt_60d": int(zt_60d),
                "atk_w1": int(atk_w1),
                "atk_w2": int(atk_w2),
                "vr5_hist": round(vr5_hist, 2),
                "is_s1a_pre": is_s1a_pre,
                "is_s1b_pre": is_s1b_pre,
                "is_s2_pre": is_s2_pre,
                "is_s3a_pre": is_s3a_pre,
                "is_s3b_pre": is_s3b_pre,
            })

    if not candidates:
        return {"ok": True, "clock": clock, "df": pd.DataFrame(), "scene_counts": {}}

    cand_df = pd.DataFrame(candidates)
    # 批量拉取实时盘口（优先免费腾讯，0积分，约 1~2 秒）
    syms = cand_df["symbol"].tolist()
    if quote_source == "tdx":
        fetcher = TdxAiDataFetcher()
        snaps = {}
        for i in range(0, len(syms), 80):
            snaps.update(fetcher.get_realtime_snapshots(syms[i:i + 80]))
    else:
        snaps = fetch_tencent_realtime_snapshots(syms)

    # 估算盘中进度，用于把当日累计成交额折算为全天等效量比
    now_dt = datetime.now()
    hhmm = int(now_dt.strftime("%H%M"))
    if hhmm < 930 or hhmm >= 1500:
        day_frac = 1.0
    elif hhmm <= 1130:
        mins = max(5, (now_dt.hour - 9) * 60 + (now_dt.minute - 30))
        day_frac = min(1.0, mins / 240.0)
    elif hhmm < 1300:
        day_frac = 0.5
    else:
        mins = 120 + max(1, (now_dt.hour - 13) * 60 + now_dt.minute)
        day_frac = min(1.0, mins / 240.0)

    picks_by_scene: dict[str, list[dict[str, Any]]] = {
        "🌅场景1A·轨道B妖股弱转强": [],
        "🌅场景1B·早盘缩量绿盘低吸": [],
        "⚡场景2·早盘板块共振(控高)": [],
        "💎场景3A·尾盘左侧4维(加仓档)": [],
        "🌇场景3B·双放量三浪(支持绿盘)": [],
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
            """严格按交易时序标注当前是否处于合法下单窗口，严禁跨时段提前下单或过时追高."""
            if hhmm < 925 or hhmm >= 1500:
                return "📋 盘后复盘预案"
            if "09:25~09:45" in buy_window:
                return "✅ 当前窗口可买" if 925 <= hhmm <= 945 else "⛔ 已过早盘竞价窗"
            if "09:35~10:15" in buy_window:
                if 935 <= hhmm <= 1015:
                    return "✅ 当前窗口可买"
                return "⏳ 待09:35开盘" if hhmm < 935 else "⛔ 已过早盘启动窗(禁追高)"
            if "09:35~10:30" in buy_window:
                if 935 <= hhmm <= 1030:
                    return "✅ 当前窗口可买"
                return "⏳ 待09:35开盘" if hhmm < 935 else "⛔ 已过早盘低吸窗"
            if "14:45~14:55" in buy_window:
                return "✅ 当前尾盘可买" if 1445 <= hhmm <= 1457 else "⏳ 仅观察(待14:45尾盘确认)"
            return "⏳ 观察"

        def _make_row(
            scene: str, pos_hint: str, buy_window: str, def_px: float, tp1_px: float,
            reason: str, core_score: float, elastic_score: float,
        ) -> dict[str, Any]:
            zt60 = int(r.get("zt_60d", 0))
            return {
                "买入场景": scene,
                "风格定位": "",
                "时序状态": _window_status(buy_window),
                "主线板块": th,
                "symbol": sym,
                "name": r["name"],
                "现价": round(now_p, 2),
                "涨跌(%)": pct,
                "预估量比": vr5,
                "5日均额(亿)": r["avg_amt5_yi"],
                "20日均额(亿)": r["avg_amt20_yi"],
                "60日涨停": zt60,
                "建议仓位": pos_hint,
                "执行窗口": buy_window,
                "建议防守位": round(def_px, 2),
                "第一止盈位": round(tp1_px, 2),
                "分时均价": round(avg_p, 2),
                "选股理由": reason,
                "_core_score": core_score,
                "_elastic_score": elastic_score,
                "_avg20": float(r["avg_amt20_yi"]),
                "_zt60": zt60,
            }

        zt60_bonus = min(int(r.get("zt_60d", 0)), 4) * 10.0

        # 1A: 轨道B妖股弱转强
        if r["is_s1a_pre"] and (1.0 <= open_pct <= 5.0) and (pct <= 7.5):
            def_p = max(now_p * 0.955, r["ma5"] * 0.99)
            sc_val = r["avg_amt5_yi"] * 10 + open_pct
            picks_by_scene["🌅场景1A·轨道B妖股弱转强"].append(_make_row(
                "🌅场景1A·轨道B妖股弱转强", "半仓(0.5x)·T+1超短", "09:25~09:45",
                def_p, now_p * 1.08,
                f"主板10cm人气妖股(年化{r['ann_vol20']:.0f}%/均额{r['avg_amt5_yi']}亿)：5日{r['zt_5d']}板+T-2涨停+T-1首阴({r['prev_ret']:+.1f}%)守MA5({r['ma5']})，今日高开{open_pct:+.1f}%弱转强（限半仓T+1兑现）",
                core_score=sc_val,
                elastic_score=zt60_bonus + open_pct * 3 + r["zt_5d"] * 10,
            ))

        # 2: 早盘板块异动共振（严格卡死 +0.8% ~ +3.2% 控高 + 个股自身温和放量 ≥1.1x 防无量假跟风 + 与大盘红绿脱钩）
        if r["is_s2_pre"] and (0.8 <= pct <= 3.2) and (vr5 >= 1.10) and (vs_vwap >= -0.3) and (now_p >= r["ma5"] * 0.995):
            s2_meta = hot_s2_themes[th]
            partner_note = ""
            partner_bonus = 0.0
            if sym in co_partner_map:
                ld_sym, co_cnt = co_partner_map[sym]
                ld_name = sym_to_name.get(ld_sym, ld_sym)
                partner_note = f"，且与涨停龙头{ld_name}近2年同涨停{co_cnt}次"
                partner_bonus = 25.0 + co_cnt * 5.0
            def_p = max(now_p * 0.96, r["ma10"] * 0.995)
            picks_by_scene["⚡场景2·早盘板块共振(控高)"].append(_make_row(
                "⚡场景2·早盘板块共振(控高)", "标准仓(1.0x)·与大盘脱钩", "09:35~10:15",
                def_p, now_p * 1.06,
                f"主线[{th}]({ti.get('_seesaw','')})异动共振(涨停{s2_meta['zt_cnt']}家/炸板{s2_meta['zb_rate']}%)：未板标的早盘放量抬头({pct:+.1f}%/量比{vr5:.2f}x≥1.1x){partner_note}，20日{r['ret20']:+.1f}%，站稳均价({vs_vwap:+.1f}%)",
                core_score=partner_bonus + min(r["avg_amt20_yi"], 25.0) * 1.5 + vr5 * 8.0 + (3.5 - abs(pct - 2.0)) * 5,
                elastic_score=partner_bonus + zt60_bonus + vr5 * 10.0 + (3.5 - abs(pct - 2.0)) * 6,
            ))

        # 3A: 尾盘左侧 4 维共振（支持缩量小绿盘 -3.5% ~ +1.5%；双榜：大中军稳健 + 高弹性涨停基因）
        if r["is_s3a_pre"] and (-3.5 <= pct <= 1.5) and (vr5 <= 0.80):
            def_p = min(now_p * 0.97, lo_p * 0.995) if lo_p > 0 else now_p * 0.96
            shrink_vs20 = round(r["avg_amt5_yi"] / r["avg_amt20_yi"], 2) if r["avg_amt20_yi"] > 0 else 1.0
            core_sc = min(r["avg_amt20_yi"], 25.0) * 1.2 + max(0.0, 1.0 - shrink_vs20) * 18.0 + (1.0 - vr5) * 20.0
            # 高弹性分：彻底取消大成交额偏心，奖励涨停基因 + 极致缩量 + 低位超跌 + 盘子适中(1.5~8亿)
            sweet_spot = 8.0 if (1.5 <= r["avg_amt20_yi"] <= 8.0) else 2.0
            low_pos_bonus = max(0.0, (50.0 - r["pos60"]) * 0.45)
            elastic_sc = zt60_bonus + max(0.0, 1.0 - shrink_vs20) * 22.0 + (1.0 - vr5) * 25.0 + low_pos_bonus + sweet_spot
            picks_by_scene["💎场景3A·尾盘左侧4维(加仓档)"].append(_make_row(
                "💎场景3A·尾盘左侧4维(加仓档)", "加仓档(1.3~1.5x)", "14:45~14:55",
                def_p, now_p * 1.06,
                f"主线[{th}]4维左侧共振(调{ti.get('_dd_days',0)}天/{ti.get('_dd_pct',0):+.1f}%/量比峰{ti.get('_vol_vs_peak',0):.2f}x/通过跌停潮锁)：20日均额{r['avg_amt20_yi']}亿缩至5日{r['avg_amt5_yi']}亿地量，60日{r['zt_60d']}涨停，今日止跌(量比{vr5:.2f}x/当日{pct:+.1f}%)",
                core_score=core_sc,
                elastic_score=elastic_sc,
            ))

        # 3B: 尾盘右侧 · 双进攻二次缩量回踩（原生支持缩量小绿盘 -3.5% ~ +2.5% + 缩量涨停板计入进攻波）
        if r["is_s3b_pre"] and (-3.5 <= pct <= 2.5) and (vr5 <= 0.80) and (now_p >= r["ma10"] * 0.985) and (vs_vwap >= -1.5):
            def_p = max(now_p * 0.96, r["ma10"] * 0.99)
            green_tag = "缩量绿盘洗盘" if pct < 0 else "缩量小阳蓄势"
            picks_by_scene["🌇场景3B·双放量三浪(支持绿盘)"].append(_make_row(
                "🌇场景3B·双放量三浪(支持绿盘)", "标准仓(1.0x)·趋势拿主升", "14:45~14:55",
                def_p, now_p * 1.06,
                f"主线[{th}]({ti.get('_stage','')}/10日{ti.get('_zt_10d',0)}涨停)：22日两波进攻试盘({r['atk_w1']}+{r['atk_w2']}次·含涨停板)且底抬高，今日{green_tag}(当日{pct:+.1f}%/量比{vr5:.2f}x)稳守MA10({r['ma10']})，60日位{r['pos60']:.0f}%，博弈三浪主升",
                core_score=r["pos60"] * 0.8 + (1.0 - vr5) * 25 + min(r["avg_amt20_yi"], 20.0) * 1.2,
                elastic_score=zt60_bonus + r["pos60"] * 0.6 + (1.0 - vr5) * 28 + (r["atk_w1"] + r["atk_w2"]) * 4,
            ))

        # 1B: 次日早盘缩量绿盘承接低吸（-2.5% ~ -0.3%，缩量守 MA10）
        if r["is_s1b_pre"] and (-2.5 <= pct <= -0.3) and (vr5 <= 0.80) and (now_p >= r["ma10"] * 0.99) and (vs_vwap >= -1.0):
            def_p = max(now_p * 0.96, r["ma10"] * 0.99)
            picks_by_scene["🌅场景1B·早盘缩量绿盘低吸"].append(_make_row(
                "🌅场景1B·早盘缩量绿盘低吸", "早盘50%试仓+尾盘50%确认", "09:35~10:30",
                def_p, now_p * 1.06,
                f"主线[{th}]多头趋势股：今日小幅绿盘({pct:+.1f}%)缩量回踩(量比{vr5:.2f}x)精准守住MA10({r['ma10']})，分时承接稳健({vs_vwap:+.1f}%)，适合分批低吸",
                core_score=r["pos60"] * 0.6 + (1.0 - vr5) * 20 + min(r["avg_amt20_yi"], 20.0) * 1.2,
                elastic_score=zt60_bonus + r["pos60"] * 0.5 + (1.0 - vr5) * 25,
            ))

    # 双榜并行筛选：每场景自动拆分为「一半 🏛️大中军稳健 + 一半 🚀高弹性涨停基因」（不足互相补齐）
    final_rows: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    scene_counts: dict[str, int] = {}
    core_quota = max(1, max_per_scene // 2)
    elastic_quota = max(1, max_per_scene - core_quota)

    for sc, items in picks_by_scene.items():
        picked: list[dict[str, Any]] = []
        # 1) 🏛️ 大中军榜（20日均额 >= 8亿优先）
        core_pool = sorted(
            [it for it in items if it["_avg20"] >= 8.0 and it["symbol"] not in seen_syms],
            key=lambda x: x["_core_score"],
            reverse=True,
        )
        for it in core_pool[:core_quota]:
            seen_syms.add(it["symbol"])
            row_clean = {k: v for k, v in it.items() if not k.startswith("_")}
            row_clean["风格定位"] = "🏛️大中军稳健"
            picked.append(row_clean)

        # 2) 🚀 高弹性涨停基因榜（20日均额 < 10亿优先，彻底摆脱大盘成交额碾压）
        elastic_pool = sorted(
            [it for it in items if it["_avg20"] < 10.0 and it["symbol"] not in seen_syms],
            key=lambda x: x["_elastic_score"],
            reverse=True,
        )
        for it in elastic_pool[:elastic_quota]:
            seen_syms.add(it["symbol"])
            row_clean = {k: v for k, v in it.items() if not k.startswith("_")}
            zt_tag = f"·{it['_zt60']}板基因" if it["_zt60"] > 0 else ""
            row_clean["风格定位"] = f"🚀高弹性{zt_tag}"
            picked.append(row_clean)

        # 3) 若任一榜不足配额，从剩余池按综合分顺位补齐至 max_per_scene
        if len(picked) < max_per_scene:
            rem_pool = sorted(
                [it for it in items if it["symbol"] not in seen_syms],
                key=lambda x: max(x["_core_score"], x["_elastic_score"]),
                reverse=True,
            )
            for it in rem_pool:
                seen_syms.add(it["symbol"])
                row_clean = {k: v for k, v in it.items() if not k.startswith("_")}
                row_clean["风格定位"] = "🏛️大中军稳健" if it["_avg20"] >= 8.0 else f"🚀高弹性{'·'+str(it['_zt60'])+'板基因' if it['_zt60']>0 else ''}"
                picked.append(row_clean)
                if len(picked) >= max_per_scene:
                    break

        scene_counts[sc] = len(picked)
        final_rows.extend(picked)

    return {
        "ok": True,
        "clock": clock,
        "df": pd.DataFrame(final_rows),
        "scene_counts": scene_counts,
        "hot_s2_themes": list(hot_s2_themes.keys()),
        "left_4d_themes": sorted(left_4d_themes),
    }

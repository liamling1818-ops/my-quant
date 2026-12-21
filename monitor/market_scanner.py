"""全 A 股（除 ST）涨停热点题材、强股形态（回踩/底部/N字）与连板断板扫描引擎.

数据来源（100% 真实，绝不编造）：
1. 全 A 股近期日线：读取本地免费的 CNEquity 全市场数据湖（data/cnequity-all/cnequity.toml）。
2. 全 A 股名称（过滤 ST）、560 个官方板块、个股题材归因、最新涨停原因、最新公告与减持排雷：
   调用通达信官方 `tdxAIDATA`，并将结果按日缓存到本地 `data/tdx_meta_cache.json`，大幅节省积分。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import numpy as np
import pandas as pd

from config import BASE_DIR
from data_provider.base import to_market_symbol
from data_provider.tdx_aidata_fetcher import ensure_tdx_token

ALL_LAKE_CONFIG = BASE_DIR / "data" / "cnequity-all" / "cnequity.toml"
META_CACHE_FILE = BASE_DIR / "data" / "tdx_meta_cache.json"

# 过滤掉纯地区/宽泛风格类板块，只保留真正有题材轮动意义的概念与行业板块
IGNORED_SECTOR_TYPES = {"地区", "指数", "风格"}
IGNORED_SECTOR_KEYWORDS = (
    "板块", "沪股通", "深股通", "融资融券", "转融券", "富时罗素", "标普",
    "MSCI", "机构重仓", "证金", "汇金", "昨日涨停", "昨日连板", "昨日触板",
    "百元股", "破净", "高股息", "低价股", "微盘股", "中字头", "国企改革",
    "股权激励", "业绩预增", "预盈预增", "定增", "创投概念", "专精特新",
)


def _limit_threshold_pct(code6: str) -> float:
    """根据股票代码前缀返回近似涨停幅度阈值（用于精准识别非 ST 涨停）."""
    if code6.startswith(("30", "68")):
        return 19.6  # 创业板 / 科创板 20%
    if code6.startswith(("4", "8", "9")):
        return 29.5  # 北交所 30%
    return 9.7       # 沪深主板 10%


def _is_st_name(name: str) -> bool:
    u = str(name or "").upper()
    return ("ST" in u) or ("退" in u)


class TdxMetaCache:
    """缓存通达信全 A 股列表、板块列表、个股题材归因与公告，按日期自动复用省积分."""

    def __init__(self, cache_path: Path = META_CACHE_FILE):
        self.cache_path = cache_path
        self.data = self._load()

    def _load(self) -> dict:
        if self.cache_path.exists():
            try:
                with self.cache_path.open("r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "stock_list_date": "",
            "stocks": {},       # "002045" -> "国光电器"
            "sectors_date": "",
            "sectors": {},      # "机器人概念" -> "880904.SH"
            "sector_members": {},  # "880904.SH" -> ["002045", ...]
            "stock_meta": {},   # "002045" -> {"date": "...", "concepts": [...], "zt_reason": ..., "notice": ..., "reduce": ...}
        }

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    def _tqs(self):
        ensure_tdx_token()
        from tdxaidata import tqs

        return tqs

    def get_all_non_st_stocks(self, force_refresh: bool = False) -> dict[str, str]:
        """获取全 A 股（已自动剔除 ST/*ST/退市），返回 {6位代码: 名称}."""
        today = date.today().strftime("%Y-%m-%d")
        if not force_refresh and self.data.get("stock_list_date") == today and self.data.get("stocks"):
            return self.data["stocks"]

        tqs = self._tqs()
        raw = tqs.get_stock_list(market="5", list_type=1) or []
        stocks: dict[str, str] = {}
        for item in raw:
            code_full = str(item.get("Code", ""))
            name = str(item.get("Name", "")).strip()
            code6 = code_full.split(".")[0]
            # 只保留 A 股个股代码（剔除 ST 与非个股）
            if len(code6) == 6 and code6.startswith(("00", "30", "60", "68", "8", "4", "92")):
                if not _is_st_name(name):
                    stocks[code6] = name

        self.data["stock_list_date"] = today
        self.data["stocks"] = stocks
        self.save()
        return stocks

    def get_sector_map(self, force_refresh: bool = False) -> dict[str, str]:
        """获取通达信 560 个官方板块名称 -> 代码映射."""
        today = date.today().strftime("%Y-%m-%d")
        if not force_refresh and self.data.get("sectors_date") == today and self.data.get("sectors"):
            return self.data["sectors"]

        tqs = self._tqs()
        raw = tqs.get_sector_list(list_type=1) or []
        sec_map = {
            str(item.get("Name", "")).strip(): str(item.get("Code", "")).strip()
            for item in raw
            if item.get("Name") and item.get("Code")
        }
        self.data["sectors_date"] = today
        self.data["sectors"] = sec_map
        self.save()
        return sec_map

    def get_sector_members(self, block_code: str) -> list[str]:
        """获取指定通达信板块代码下的所有 6 位成分股代码（带缓存）."""
        cached = self.data.get("sector_members", {}).get(block_code)
        if cached:
            return cached
        tqs = self._tqs()
        raw = tqs.get_stock_list_in_sector(block_code=block_code, block_type=0, list_type=0) or []
        members = [str(c).split(".")[0] for c in raw if isinstance(c, str)]
        self.data.setdefault("sector_members", {})[block_code] = members
        self.save()
        return members

    def get_stock_meta(self, code6: str, max_age_days: int = 3) -> dict:
        """获取单只股票的概念题材、最新涨停原因、最新公告与减持排雷（带缓存，省积分）."""
        cached = self.data.get("stock_meta", {}).get(code6)
        today = date.today()
        if cached and cached.get("date") and ("themes" in cached):
            try:
                cached_dt = datetime.strptime(cached["date"], "%Y-%m-%d").date()
                if (today - cached_dt).days <= max_age_days:
                    return cached
            except Exception:
                pass

        tqs = self._tqs()
        msym = to_market_symbol(code6)
        concepts: list[str] = []
        block_codes: dict[str, str] = {}
        try:
            rels = tqs.get_relation(msym) or []
            for r in rels:
                btype = str(r.get("BlockType", ""))
                bname = str(r.get("BlockName", "")).strip()
                bcode = str(r.get("BlockCode", "")).strip()
                if btype in IGNORED_SECTOR_TYPES:
                    continue
                if not bname or any(ig in bname for ig in IGNORED_SECTOR_KEYWORDS):
                    continue
                concepts.append(bname)
                if bcode:
                    block_codes[bname] = bcode
        except Exception:
            pass

        zt_reason = ""
        notice = ""
        reduce_plan = ""
        themes: list[str] = []
        try:
            misc = tqs.get_misc_data(msym) or {}
            zt_reason = str(misc.get("最新涨停", "") or "").strip()
            notice = str(misc.get("最新公告", "") or "").strip()
            reduce_plan = str(misc.get("减持计划", "") or "").strip()
            if misc.get("所属主题"):
                themes = [
                    s.strip()
                    for s in str(misc["所属主题"]).split(",")
                    if s.strip() and not any(ig in s for ig in IGNORED_SECTOR_KEYWORDS)
                ][:15]
            # 如果 get_relation 没拿到，用 所属板块 补底
            if not concepts and misc.get("所属板块"):
                raw_secs = [s.strip() for s in str(misc["所属板块"]).split(",") if s.strip()]
                concepts = [
                    s for s in raw_secs if not any(ig in s for ig in IGNORED_SECTOR_KEYWORDS)
                ][:10]
        except Exception:
            pass

        meta = {
            "date": today.strftime("%Y-%m-%d"),
            "concepts": concepts[:12],
            "themes": themes,
            "block_codes": block_codes,
            "zt_reason": zt_reason,
            "notice": notice,
            "reduce_plan": reduce_plan,
        }
        self.data.setdefault("stock_meta", {})[code6] = meta
        return meta


class AllMarketThemeScanner:
    """全 A 股（除 ST）涨停热点题材 + 强股（回踩/底部/N字）+ 连板断板扫描器."""

    def __init__(self, lake_config: Path = ALL_LAKE_CONFIG):
        self.lake_config = Path(lake_config)
        self.meta_cache = TdxMetaCache()

    def is_lake_ready(self) -> bool:
        return self.lake_config.exists() and (self.lake_config.parent / "lake").exists()

    def load_all_recent_bars(self, lookback_calendar_days: int = 95) -> pd.DataFrame:
        """从本地 CNEquity 全市场数据湖一次性加载全 A 股近期日线（0 积分，毫秒级）."""
        if not self.is_lake_ready():
            raise FileNotFoundError(
                f"全市场本地数据湖尚未就绪（未找到 {self.lake_config}），请等待初始化完成。"
            )
        from cnequity.query import load

        start_str = (date.today() - timedelta(days=lookback_calendar_days)).strftime("%Y-%m-%d")
        pl_df = load("daily_bars", start=start_str, config=str(self.lake_config))
        df = pl_df.to_pandas() if hasattr(pl_df, "to_pandas") else pd.DataFrame(pl_df)
        if df.empty:
            return df

        df["code6"] = df["symbol"].astype(str).str.split(".").str[0]
        df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
        df = df.sort_values(["code6", "trade_date"]).reset_index(drop=True)

        # 用通达信全 A 股非 ST 清单过滤（剔除 ST/*ST/退市与非个股）
        non_st_map = self.meta_cache.get_all_non_st_stocks()
        df = df[df["code6"].isin(non_st_map)].copy()
        df["name"] = df["code6"].map(non_st_map)

        # 计算每日涨跌幅（优先用 pre_close，缺失时用前一日 close）
        prev_close = df.groupby("code6")["close"].shift(1)
        base_pre = pd.to_numeric(df.get("pre_close"), errors="coerce").combine_first(prev_close)
        df["pct_chg"] = (df["close"] / base_pre.replace(0, np.nan) - 1.0) * 100.0
        df["limit_th"] = df["code6"].map(_limit_threshold_pct)
        # 涨停判定：涨幅达标 且 收盘封死最高价（允许 0.1% 精度误差）
        df["is_zt"] = (df["pct_chg"] >= df["limit_th"]) & (df["close"] >= df["high"] * 0.999)
        return df

    def scan(
        self,
        recent_zt_days: int = 5,
        manual_keywords: list[str] | None = None,
        max_meta_queries: int = 80,
    ) -> dict:
        """执行全 A 股盘后扫描，返回：
        - latest_date: 最新交易日
        - zt_today_df: 最新交易日涨停与连板高标表
        - hot_themes_df: 基于近期涨停股归因的热点题材排行榜
        - broken_board_df: 昨日 >=2 连板、今日断板低吸池
        - strong_pullback_df: 热点题材内强股（缩量回踩 / N字反包 / 阶段底部）
        """
        manual_kws = [k.strip() for k in (manual_keywords or []) if k.strip()]
        df = self.load_all_recent_bars(lookback_calendar_days=95)
        if df.empty:
            return {"error": "本地全市场数据湖暂无日线记录"}

        trade_dates = sorted(df["trade_date"].unique())
        latest_date = trade_dates[-1]
        prev_date = trade_dates[-2] if len(trade_dates) >= 2 else latest_date
        recent_dates = set(trade_dates[-recent_zt_days:])
        last15_dates = set(trade_dates[-15:])

        # 1. 计算每只股票的连板天数（截至最新日 & 截至昨日）
        streak_today: dict[str, int] = {}
        streak_prev: dict[str, int] = {}
        zt_cnt_15d: dict[str, int] = {}

        recent_zt_df = df[df["trade_date"].isin(last15_dates)]
        for code6, grp in recent_zt_df.groupby("code6", sort=False):
            zt_flags = grp["is_zt"].to_numpy()
            dates_arr = grp["trade_date"].to_numpy()
            zt_cnt_15d[code6] = int(zt_flags.sum())

            # 计算截至最新日连板数
            s_now = 0
            if dates_arr[-1] == latest_date:
                for f in reversed(zt_flags):
                    if f:
                        s_now += 1
                    else:
                        break
            streak_today[code6] = s_now

            # 计算截至昨日连板数（用于抓今日断板股）
            s_prev = 0
            if len(dates_arr) >= 2 and dates_arr[-2] == prev_date:
                for f in reversed(zt_flags[:-1]):
                    if f:
                        s_prev += 1
                    else:
                        break
            streak_prev[code6] = s_prev

        # 2. 找出最近 N 天所有涨停股 + 今日断板股，仅对这些核心活跃股查通达信题材与涨停归因（极省积分！）
        recent_zt_codes = (
            df[df["trade_date"].isin(recent_dates) & df["is_zt"]]["code6"]
            .value_counts()
            .index.tolist()
        )
        broken_codes = [
            c for c, sp in streak_prev.items() if sp >= 2 and streak_today.get(c, 0) == 0
        ]
        # 优先查今日涨停、高标、断板股、近5日多次涨停股
        today_zt_codes = df[(df["trade_date"] == latest_date) & df["is_zt"]]["code6"].tolist()
        priority_codes = list(
            dict.fromkeys(today_zt_codes + broken_codes + recent_zt_codes)
        )[:max_meta_queries]

        for c in priority_codes:
            self.meta_cache.get_stock_meta(c)
        self.meta_cache.save()

        # 3. 聚合近 N 日涨停股 -> 热点题材排行榜
        theme_zt_hits: Counter = Counter()
        theme_today_zt: Counter = Counter()
        theme_stocks: dict[str, list[str]] = defaultdict(list)
        theme_max_streak: dict[str, int] = defaultdict(int)
        theme_block_code: dict[str, str] = {}

        latest_rows_map = (
            df[df["trade_date"] == latest_date].set_index("code6").to_dict(orient="index")
        )

        recent_zt_events = df[df["trade_date"].isin(recent_dates) & df["is_zt"]]
        for _, row in recent_zt_events.iterrows():
            c = row["code6"]
            nm = row["name"]
            meta = self.meta_cache.data.get("stock_meta", {}).get(c)
            if not meta:
                continue
            st_today = streak_today.get(c, 0)
            for concept in meta.get("concepts", [])[:8]:
                theme_zt_hits[concept] += 1
                if row["trade_date"] == latest_date:
                    theme_today_zt[concept] += 1
                if nm not in theme_stocks[concept]:
                    theme_stocks[concept].append(nm)
                theme_max_streak[concept] = max(theme_max_streak[concept], st_today)
                if concept in meta.get("block_codes", {}):
                    theme_block_code[concept] = meta["block_codes"][concept]

        hot_theme_rows = []
        for theme, hits in theme_zt_hits.most_common(25):
            kw_hit = any(k in theme for k in manual_kws)
            hot_score = hits * 3 + theme_today_zt[theme] * 5 + theme_max_streak[theme] * 4
            if kw_hit:
                hot_score += 20  # 手动催化题材加权高亮
            hot_theme_rows.append(
                {
                    "题材/概念": f"⭐ {theme}" if kw_hit else theme,
                    "原始题材名": theme,
                    "板块代码": theme_block_code.get(theme, ""),
                    "热度分": hot_score,
                    f"近{recent_zt_days}日涨停人次": hits,
                    "今日涨停家数": theme_today_zt[theme],
                    "当前最高连板": theme_max_streak[theme],
                    "涨停代表股": "、".join(theme_stocks[theme][:6]),
                }
            )
        hot_themes_df = pd.DataFrame(hot_theme_rows)
        if not hot_themes_df.empty:
            hot_themes_df = hot_themes_df.sort_values("热度分", ascending=False).reset_index(drop=True)
        top_theme_names = set(hot_themes_df["原始题材名"].head(12).tolist()) if not hot_themes_df.empty else set()

        # 4. 最新交易日涨停与连板高标表
        zt_today_rows = []
        for c in today_zt_codes:
            r = latest_rows_map.get(c, {})
            meta = self.meta_cache.data.get("stock_meta", {}).get(c, {})
            zt_today_rows.append(
                {
                    "连板数": streak_today.get(c, 1),
                    "代码": c,
                    "名称": r.get("name", ""),
                    "收盘价": round(float(r.get("close", 0)), 2),
                    "涨幅(%)": round(float(r.get("pct_chg", 0)), 2),
                    "涨停原因(官方)": meta.get("zt_reason", "") or "—",
                    "所属热点概念": "、".join(meta.get("concepts", [])[:4]),
                    "最新公告": meta.get("notice", "")[:40],
                }
            )
        zt_today_df = pd.DataFrame(zt_today_rows)
        if not zt_today_df.empty:
            zt_today_df = zt_today_df.sort_values(["连板数", "涨幅(%)"], ascending=False).reset_index(drop=True)

        # 5. 连板股的断板低吸池（昨日 >= 2 连板，今日断板）
        broken_rows = []
        for c in broken_codes:
            grp = df[df["code6"] == c].tail(10)
            if grp.empty:
                continue
            r = grp.iloc[-1]
            ma5 = float(grp["close"].tail(5).mean())
            prev_row = grp.iloc[-2] if len(grp) >= 2 else r
            prev_mid = float((prev_row["open"] + prev_row["close"]) / 2.0)
            meta = self.meta_cache.data.get("stock_meta", {}).get(c, {})
            concepts = meta.get("concepts", [])
            in_hot = [t for t in concepts if t in top_theme_names]
            broken_rows.append(
                {
                    "昨日连板": streak_prev.get(c, 2),
                    "代码": c,
                    "名称": r["name"],
                    "现价": round(float(r["close"]), 2),
                    "今日涨幅(%)": round(float(r["pct_chg"]), 2),
                    "低吸参考(MA5/前板中位)": f"{ma5:.2f} / {prev_mid:.2f}",
                    "涨停原因(官方)": meta.get("zt_reason", "") or "—",
                    "热点概念": "、".join((in_hot or concepts)[:4]),
                    "减持排雷": meta.get("reduce_plan", "—")[:24],
                }
            )
        broken_board_df = pd.DataFrame(broken_rows)
        if not broken_board_df.empty:
            broken_board_df = broken_board_df.sort_values(["昨日连板", "今日涨幅(%)"], ascending=[False, False]).reset_index(drop=True)

        # 6. 活跃强股形态筛选（涨停基因/放量突破 -> 缩量回踩 / N字放量再攻 / 阶段性底部）
        # 候选池：近 15 日有过涨停的股票（全市场天然强股基因库，通常 200~400 只，扫描极快！）
        candidate_codes = [c for c, cnt in zt_cnt_15d.items() if cnt >= 1 and streak_today.get(c, 0) == 0]
        strong_rows = []

        cand_df = df[df["code6"].isin(candidate_codes)]
        for c, grp in cand_df.groupby("code6", sort=False):
            if len(grp) < 25:
                continue
            close = grp["close"].to_numpy(dtype=float)
            open_p = grp["open"].to_numpy(dtype=float)
            high = grp["high"].to_numpy(dtype=float)
            low = grp["low"].to_numpy(dtype=float)
            vol = grp["volume"].to_numpy(dtype=float)
            pct = grp["pct_chg"].to_numpy(dtype=float)
            is_zt = grp["is_zt"].to_numpy(dtype=bool)

            last_c = close[-1]
            ma5 = float(np.mean(close[-5:]))
            ma10 = float(np.mean(close[-10:]))
            ma20 = float(np.mean(close[-20:]))
            low60 = float(np.min(low[-min(len(low), 60):]))
            prev_vol5 = float(np.mean(vol[-6:-1])) if np.mean(vol[-6:-1]) > 0 else 1.0
            vol_ratio = float(vol[-1] / prev_vol5)
            bias20 = (last_c - ma20) / ma20 * 100.0 if ma20 > 0 else 0.0

            # 找到最近一次涨停距离今天的天数（1=昨天涨停，2~12=前阵子涨停）
            zt_indices = np.where(is_zt[-15:])[0]
            if len(zt_indices) == 0:
                continue
            days_since_zt = 14 - int(zt_indices[-1])  # 0=今天，1=昨天，2=前天...
            if days_since_zt < 2:
                continue  # 昨日刚涨停的交给断板池，这里专注回踩/N字/底部

            pattern_tags = []
            score = 50.0 + min(zt_cnt_15d.get(c, 1) * 6.0, 18.0)

            # 形态 A：涨停基因 + 缩量回踩支撑（MA10/MA20 附近）
            if (
                2 <= days_since_zt <= 10
                and vol_ratio <= 0.75
                and -3.0 <= bias20 <= 6.0
                and last_c >= ma20 * 0.98
                and pct[-1] <= 2.5
            ):
                pattern_tags.append("缩量回踩支撑")
                score += 18.0

            # 形态 B：N 字放量再攻（前有涨停 -> 中间回调 -> 今日放量中大阳）
            had_pullback = bool(np.any(pct[-days_since_zt:-1] < -1.0)) if days_since_zt >= 2 else False
            if (
                2 <= days_since_zt <= 12
                and had_pullback
                and pct[-1] >= 3.0
                and close[-1] > open_p[-1]
                and vol_ratio >= 1.3
                and last_c >= ma10
            ):
                pattern_tags.append("N字放量再攻")
                score += 22.0

            # 形态 C：阶段性底部企稳（距 60 日低点 <= 18%，站上 MA10/MA20 且有涨停启动基因）
            dist_from_low = (last_c / low60 - 1.0) * 100.0 if low60 > 0 else 99.0
            if dist_from_low <= 18.0 and last_c >= ma20 and pct[-1] >= -2.5:
                pattern_tags.append("阶段底部企稳")
                score += 12.0

            if not pattern_tags:
                continue

            # 买入/止损/止盈参考位
            buy_low = round(max(last_c * 0.975, min(ma10, ma20) * 0.995), 2)
            buy_high = round(last_c * 1.025, 2)
            if buy_low > buy_high:
                buy_low = round(last_c * 0.98, 2)
            stop_loss = round(min(ma20 * 0.975, last_c * 0.94), 2)
            take_profit = round(max(float(np.max(high[-15:])) * 1.03, last_c * 1.10), 2)

            strong_rows.append(
                {
                    "代码": c,
                    "名称": str(grp["name"].iloc[-1]),
                    "形态": " + ".join(pattern_tags),
                    "综合分": round(score, 1),
                    "现价": round(last_c, 2),
                    "今日涨幅(%)": round(float(pct[-1]), 2),
                    "量比(5日)": round(vol_ratio, 2),
                    "距上次涨停": f"{days_since_zt}天前(近15日{zt_cnt_15d[c]}板)",
                    "买入区间": f"{buy_low:.2f} ~ {buy_high:.2f}",
                    "止损/止盈": f"{stop_loss:.2f} / {take_profit:.2f}",
                    "buy_low": buy_low,
                    "buy_high": buy_high,
                    "stop_loss": stop_loss,
                    "take_profit": take_profit,
                }
            )

        strong_df = pd.DataFrame(strong_rows)
        if not strong_df.empty:
            # 先按形态分取前 35 只，再补查它们的通达信题材与热点匹配加分（省积分！）
            strong_df = strong_df.sort_values("综合分", ascending=False).head(35).reset_index(drop=True)
            enriched_themes = []
            enriched_zt_reasons = []
            enriched_notices = []
            boosted_scores = []

            for _, r in strong_df.iterrows():
                meta = self.meta_cache.get_stock_meta(r["代码"])
                concepts = meta.get("concepts", [])
                in_hot = [t for t in concepts if t in top_theme_names]
                kw_hit = any(
                    (k in r["名称"]) or any(k in t for t in concepts) or (k in meta.get("zt_reason", ""))
                    for k in manual_kws
                )
                sc = float(r["综合分"])
                if in_hot:
                    sc += 12.0  # 命中当下最热涨停题材加分
                if kw_hit:
                    sc += 15.0  # 命中用户手动催化关键词加分
                boosted_scores.append(round(min(sc, 100.0), 1))
                enriched_themes.append("、".join((in_hot or concepts)[:3]) or "—")
                enriched_zt_reasons.append(meta.get("zt_reason", "") or "—")
                enriched_notices.append(meta.get("notice", "")[:32] or "—")

            self.meta_cache.save()
            strong_df["综合分"] = boosted_scores
            strong_df["所属题材"] = enriched_themes
            strong_df["涨停原因"] = enriched_zt_reasons
            strong_df["最新公告"] = enriched_notices
            strong_df = strong_df.sort_values("综合分", ascending=False).reset_index(drop=True)

        return {
            "latest_date": latest_date,
            "total_stocks_scanned": int(df["code6"].nunique()),
            "zt_today_df": zt_today_df,
            "hot_themes_df": hot_themes_df,
            "broken_board_df": broken_board_df,
            "strong_pullback_df": strong_df,
        }

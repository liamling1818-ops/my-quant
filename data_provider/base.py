"""第 1 层：数据采集层基类与统一调度器（纯净双引擎：CNEquity 本地数据湖 + tdxAIDATA 实时/分钟线）."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
import pandas as pd

logger = logging.getLogger(__name__)

# 全系统统一的标准日线字段契约
STANDARD_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "pct_chg",
]


def is_etf(symbol: str) -> bool:
    """根据 6 位代码前缀判断是否为场内 ETF（沪市 51/56/58，深市 15）."""
    code = symbol.strip().split(".")[0]
    return code.startswith(("51", "56", "58", "15"))


def detect_exchange(symbol: str) -> str:
    """根据代码前缀判断交易所：SH（上交所）、SZ（深交所）或 BJ（北交所）."""
    if "." in symbol:
        return symbol.strip().split(".")[1].upper()
    code = symbol.strip()
    if code.startswith(("6", "5")):
        return "SH"
    if code.startswith(("4", "8", "9")):
        return "BJ"
    return "SZ"


def to_market_symbol(symbol: str) -> str:
    """统一标准化为带交易所后缀的代码，如 '600519' -> '600519.SH'."""
    if "." in symbol:
        code, ex = symbol.strip().split(".")
        return f"{code}.{ex.upper()}"
    return f"{symbol.strip()}.{detect_exchange(symbol)}"


class BaseFetcher(ABC):
    """所有行情数据源抓取器的抽象基类."""

    name: str = "BaseFetcher"
    priority: int = 99

    @abstractmethod
    def _fetch_raw(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """子类实现：拉取原始日线数据."""

    @abstractmethod
    def _normalize(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        """子类实现：将原始列名映射为 STANDARD_COLUMNS."""

    def fetch_daily(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """对外统一入口：拉取 → 字段标准化 → 类型清洗 → 按日期升序去重."""
        raw_df = self._fetch_raw(symbol, start_date, end_date)
        if raw_df is None or raw_df.empty:
            raise ValueError(f"[{self.name}] 未返回 {symbol} 的数据")

        df = self._normalize(raw_df)
        return self._clean(df)

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """强制校验并清洗为统一的数据类型与排序，并拦截明显脏数据（如 high < low）."""
        out = df.copy()
        for col in STANDARD_COLUMNS:
            if col not in out.columns:
                out[col] = 0.0

        out = out[STANDARD_COLUMNS].copy()
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        for col in ["open", "high", "low", "close", "volume", "amount", "pct_chg"]:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        # 吸收 CNEquity 的写入质检思想：过滤空价与 high < low 的脏行
        out = out.dropna(subset=["date", "open", "close"])
        out = out[out["high"] >= out["low"]]
        out = (
            out.drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )
        return out


class DataManager:
    """纯净双引擎调度器：历史日线优先读本地 CNEquity 数据湖，实时/分钟线与即时补充走 tdxAIDATA."""

    def __init__(self, fetchers: list[BaseFetcher] | None = None):
        from data_provider.cnequity_fetcher import CNEquityFetcher
        from data_provider.tdx_aidata_fetcher import TdxAiDataFetcher

        self.cnequity = CNEquityFetcher()
        self.tdx = TdxAiDataFetcher()
        if fetchers is None:
            fetchers = [self.cnequity, self.tdx]
        self.fetchers = sorted(fetchers, key=lambda f: f.priority)

    def get_daily_data(
        self,
        symbol: str,
        start_date: str = "2020-01-01",
        end_date: str = "2026-12-31",
    ) -> tuple[pd.DataFrame, str]:
        """历史日线统一入口：优先读本地 CNEquity 数据湖，缺失时自动用 tdxAIDATA 补充."""
        errors: list[str] = []
        for fetcher in self.fetchers:
            try:
                logger.info("[%s] 尝试获取 %s (%s ~ %s)", fetcher.name, symbol, start_date, end_date)
                df = fetcher.fetch_daily(symbol, start_date, end_date)
                logger.info("[%s] 获取成功：%s 共 %d 条", fetcher.name, symbol, len(df))
                return df, fetcher.name
            except Exception as exc:
                logger.warning("[%s] 获取 %s 失败: %s，切换下一个数据源", fetcher.name, symbol, exc)
                errors.append(f"{fetcher.name}: {exc}")

        raise RuntimeError(f"所有数据源均获取失败 ({symbol}) -> {' | '.join(errors)}")

    def get_realtime_snapshot(self, symbol: str) -> dict:
        """盘中实时快照（走通达信官方 tdxAIDATA）."""
        return self.tdx.get_realtime_snapshot(symbol)

    def get_minute_data(self, symbol: str, period: str = "5m", count: int = 240) -> pd.DataFrame:
        """分钟线（走通达信官方 tdxAIDATA，供盘中买点择时）."""
        return self.tdx.fetch_minute(symbol, period=period, count=count)

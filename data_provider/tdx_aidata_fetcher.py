"""通达信官方 tdxAIDATA 抓取器（优先级 P1：盘中实时快照、分时/分钟线、以及日线即时补充）."""

from __future__ import annotations

import configparser
from pathlib import Path
import pandas as pd

from config import settings
from data_provider.base import BaseFetcher, to_market_symbol


def ensure_tdx_token(token: str | None = None) -> None:
    """自动将 .env 中的 TDX_AIDATA_TOKEN 同步到 tdxaidata 包内的 lib/TdxAiData.ini."""
    tok = (token or settings.tdx_aidata_token).strip()
    if not tok:
        raise RuntimeError(
            "未配置 TDX_AIDATA_TOKEN：请在 my_quant/.env 中填入你在通达信 VIP 商城创建的 Key"
        )

    import tdxaidata

    ini_path = Path(tdxaidata.__file__).resolve().parent / "lib" / "TdxAiData.ini"
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str  # 保留原始大小写
    parser.read(ini_path, encoding="utf-8")
    if not parser.has_section("Token"):
        parser.add_section("Token")

    current = parser.get("Token", "token", fallback="").strip()
    if current != tok:
        parser.set("Token", "token", tok)
        with ini_path.open("w", encoding="utf-8") as f:
            parser.write(f, space_around_delimiters=False)


class TdxAiDataFetcher(BaseFetcher):
    name = "TdxAiDataFetcher"
    priority = 1

    def __init__(self, token: str | None = None, dividend_type: str = "front"):
        self.token = token
        self.dividend_type = dividend_type  # front=前复权, back=后复权, none=不复权

    def _get_tqs(self):
        ensure_tdx_token(self.token)
        from tdxaidata import tqs

        return tqs

    def _fetch_raw(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        tqs = self._get_tqs()
        market_sym = to_market_symbol(symbol)
        raw = tqs.get_market_data(
            field_list=["Open", "High", "Low", "Close", "Volume", "Amount"],
            stock_list=[market_sym],
            period="1d",
            start_time=start_date,
            end_time=end_date,
            dividend_type=self.dividend_type,
        )
        return self._unpack_market_data(raw, market_sym)

    def fetch_minute(
        self,
        symbol: str,
        period: str = "5m",
        start_date: str = "",
        end_date: str = "",
        count: int = 240,
    ) -> pd.DataFrame:
        """获取分钟级 K 线（如 1m / 5m / 15m / 30m / 60m），供盘中择时买点使用."""
        tqs = self._get_tqs()
        market_sym = to_market_symbol(symbol)
        raw = tqs.get_market_data(
            field_list=["Open", "High", "Low", "Close", "Volume", "Amount"],
            stock_list=[market_sym],
            period=period,
            start_time=start_date,
            end_time=end_date,
            count=count,
            dividend_type=self.dividend_type,
        )
        df = self._unpack_market_data(raw, market_sym)
        return self._normalize(df)

    def get_realtime_snapshot(self, symbol: str) -> dict:
        """获取单只股票/ETF 的盘中实时行情快照（现价、涨跌幅、成交量、五档盘口等）."""
        tqs = self._get_tqs()
        market_sym = to_market_symbol(symbol)
        return tqs.get_market_snapshot(market_sym)

    def get_realtime_snapshots(self, symbols: list[str]) -> dict:
        """批量获取多只标的的盘中实时快照（省积分、速度快）."""
        tqs = self._get_tqs()
        market_syms = [to_market_symbol(s) for s in symbols]
        return tqs.get_market_snapshot_batch(market_syms)

    @staticmethod
    def _unpack_market_data(raw, market_sym: str) -> pd.DataFrame:
        """将 tqs.get_market_data 返回的 dict[field -> DataFrame] 转为标准按行 DataFrame."""
        if isinstance(raw, pd.DataFrame):
            return raw.reset_index()

        if isinstance(raw, dict):
            # 情况 1: {field: DataFrame(index=dates, columns=[symbol])}
            first_val = next(iter(raw.values()), None)
            if isinstance(first_val, pd.DataFrame):
                cols = {}
                for field, fdf in raw.items():
                    if market_sym in fdf.columns:
                        cols[field.lower()] = fdf[market_sym]
                    elif len(fdf.columns) == 1:
                        cols[field.lower()] = fdf.iloc[:, 0]
                out = pd.DataFrame(cols)
                out.index.name = "date"
                return out.reset_index()
            # 情况 2: {symbol: DataFrame}
            if market_sym in raw and isinstance(raw[market_sym], pd.DataFrame):
                return raw[market_sym].reset_index()

        raise ValueError(f"无法解析 tdxAIDATA 返回的数据结构: {type(raw)}")

    def _normalize(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        rename_map = {
            "index": "date",
            "time": "date",
            "datetime": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
            "Amount": "amount",
        }
        df = raw_df.rename(columns=rename_map).copy()
        df.columns = [str(c).lower() for c in df.columns]
        if "pct_chg" not in df.columns and "close" in df.columns:
            df["pct_chg"] = pd.to_numeric(df["close"], errors="coerce").pct_change() * 100
        return df

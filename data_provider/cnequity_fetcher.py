"""CNEquity 本地数据湖抓取器（优先级 P0：盘后历史日线与严谨回测主源，零联网、内置复权）."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from config import settings
from data_provider.base import BaseFetcher, to_market_symbol


class CNEquityFetcher(BaseFetcher):
    name = "CNEquityFetcher"
    priority = 0

    def __init__(self, config_path: Path | str | None = None, adjust: str | None = "qfq"):
        self.config_path = Path(config_path or settings.cnequity_config)
        self.adjust = None if (adjust is None or str(adjust).lower() == "none") else adjust

    def _fetch_raw(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"CNEquity 数据湖尚未初始化（未找到配置: {self.config_path}）"
            )

        from cnequity.query import load

        market_sym = to_market_symbol(symbol)
        df = load(
            "daily_bars",
            symbols=[market_sym],
            start=start_date,
            end=end_date,
            adjust=self.adjust,
            config=str(self.config_path),
        )
        if hasattr(df, "to_pandas"):
            df = df.to_pandas()
        return df

    def _normalize(self, raw_df: pd.DataFrame) -> pd.DataFrame:
        df = raw_df.rename(columns={"trade_date": "date"}).copy()
        # CNEquity 在开启 qfq/hfq 时会将复权价放在 adj_* 列中，需覆盖标准 OHLC 列
        if self.adjust:
            for col in ("open", "high", "low", "close"):
                adj_col = f"adj_{col}"
                if adj_col in df.columns:
                    df[col] = pd.to_numeric(df[adj_col], errors="coerce").combine_first(
                        pd.to_numeric(df[col], errors="coerce")
                    )
        if "close" in df.columns:
            df["pct_chg"] = pd.to_numeric(df["close"], errors="coerce").pct_change() * 100
        return df

"""盯盘与选股统一数据调度服务（本地 SQLite 缓存优先 + tdxAIDATA 实时批量快照）."""

from __future__ import annotations

from datetime import date, timedelta
import pandas as pd

from data_provider.base import to_market_symbol
from data_provider.tdx_aidata_fetcher import TdxAiDataFetcher
from storage.db import MarketDB


def _clean_code(symbol: str) -> str:
    return symbol.strip().split(".")[0]


class MonitorDataService:
    """封装日线缓存同步与盘中实时批量快照解析."""

    def __init__(self):
        self.db = MarketDB()
        self.tdx = TdxAiDataFetcher(dividend_type="front")

    def get_cached_daily(self, symbol: str, lookback_days: int = 120) -> pd.DataFrame:
        """优先从本地 SQLite 读取日线（零联网、零积分消耗）."""
        sym = _clean_code(symbol)
        start = (date.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        return self.db.load_bars(sym, start_date=start, freq="1d")

    def sync_daily_bars(
        self,
        symbols: list[str],
        lookback_days: int = 120,
        progress_cb=None,
    ) -> dict[str, int]:
        """增量同步一批标的的最新前复权日线到 SQLite（已有数据的只补差额）."""
        today_str = date.today().strftime("%Y-%m-%d")
        default_start = (date.today() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        stats: dict[str, int] = {}

        total = len(symbols)
        for idx, raw_sym in enumerate(symbols, start=1):
            sym = _clean_code(raw_sym)
            try:
                latest_bar = self.db.get_latest_bar(sym, freq="1d")
                if latest_bar:
                    latest_date = latest_bar[0]
                    # 往前重叠 5 天用于增量覆盖校验
                    start_dt = (
                        pd.to_datetime(latest_date) - pd.Timedelta(days=5)
                    ).strftime("%Y-%m-%d")
                else:
                    start_dt = default_start

                df = self.tdx.fetch_daily(sym, start_date=start_dt, end_date=today_str)
                saved = self.db.save_bars(sym, df, freq="1d") if not df.empty else 0
                stats[sym] = saved
            except Exception:
                stats[sym] = -1

            if progress_cb:
                progress_cb(idx, total, sym, stats[sym])

        return stats

    def fetch_live_quotes(self, symbols: list[str]) -> dict[str, dict]:
        """批量拉取盘中/集合竞价实时快照，并解析为统一易读字典（1 次批量请求，最省积分）."""
        clean_syms = list(dict.fromkeys(_clean_code(s) for s in symbols if s))
        if not clean_syms:
            return {}

        raw_map = self.tdx.get_realtime_snapshots(clean_syms)
        parsed: dict[str, dict] = {}

        for sym in clean_syms:
            msym = to_market_symbol(sym)
            raw = raw_map.get(msym) or raw_map.get(sym) or {}
            if not isinstance(raw, dict) or not raw:
                continue

            last_close = _to_float(raw.get("LastClose"))
            open_p = _to_float(raw.get("Open"))
            now_p = _to_float(raw.get("Now"))
            # 集合竞价 9:15~9:25 期间如果 Now 为 0，尝试用买一价或开盘价兜底
            if now_p <= 0:
                buyp = raw.get("Buyp") or []
                now_p = open_p if open_p > 0 else (_to_float(buyp[0]) if buyp else 0.0)

            high_p = _to_float(raw.get("Max"))
            low_p = _to_float(raw.get("Min"))
            amount = _to_float(raw.get("Amount"))
            volume = _to_float(raw.get("Volume"))
            outside = _to_float(raw.get("Outside"))
            inside = _to_float(raw.get("Inside"))
            zangsu = _to_float(raw.get("Zangsu"))
            avg_p = _to_float(raw.get("Average"))

            pct_chg = ((now_p / last_close - 1.0) * 100.0) if (now_p > 0 and last_close > 0) else 0.0
            open_chg = ((open_p / last_close - 1.0) * 100.0) if (open_p > 0 and last_close > 0) else pct_chg
            total_io = outside + inside
            buy_pressure_pct = (outside / total_io * 100.0) if total_io > 0 else 50.0

            parsed[sym] = {
                "symbol": sym,
                "now": round(now_p, 3),
                "open": round(open_p, 3),
                "last_close": round(last_close, 3),
                "high": round(high_p, 3),
                "low": round(low_p, 3),
                "average": round(avg_p, 3),
                "pct_chg": round(pct_chg, 2),
                "open_chg": round(open_chg, 2),
                "volume": volume,
                "amount": amount,
                "zangsu": round(zangsu, 2),
                "buy_pressure_pct": round(buy_pressure_pct, 1),
                "buyp": raw.get("Buyp") or [],
                "buyv": raw.get("Buyv") or [],
                "sellp": raw.get("Sellp") or [],
                "sellv": raw.get("Sellv") or [],
                "refresh_time": str(raw.get("RefreshTime", "")),
            }

        return parsed


def _to_float(val) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0

"""第 2 层：SQLite 本地存储层（支持多粒度 freq 扩展 + 增量更新 + 除权除息自动检测重拉）."""

from __future__ import annotations

from datetime import date
import logging
from pathlib import Path
import pandas as pd
from sqlalchemy import Column, Float, String, create_engine, delete, func, select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import DeclarativeBase, Session

from config import settings
from data_provider.base import DataManager, STANDARD_COLUMNS

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class KlineBar(Base):
    """K 线行情表：联合主键 (symbol, freq, date)，默认 freq='1d'，预留分钟线扩展."""

    __tablename__ = "kline_bars"

    symbol = Column(String(16), primary_key=True)
    freq = Column(String(8), primary_key=True, default="1d")
    date = Column(String(20), primary_key=True)  # 日线: YYYY-MM-DD；未来分钟线: YYYY-MM-DD HH:MM:SS
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False, default=0.0)
    amount = Column(Float, nullable=False, default=0.0)
    pct_chg = Column(Float, nullable=True)
    source = Column(String(32), nullable=True)


class MarketDB:
    """本地 SQLite 行情数据库管理器."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path or settings.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{self.db_path}", future=True)
        Base.metadata.create_all(self.engine)

    def save_bars(
        self,
        symbol: str,
        df: pd.DataFrame,
        source: str = "unknown",
        freq: str = "1d",
    ) -> int:
        """批量写入或更新 K 线数据（Upsert），返回写入条数."""
        if df.empty:
            return 0

        records = []
        for row in df.to_dict(orient="records"):
            records.append(
                {
                    "symbol": symbol,
                    "freq": freq,
                    "date": str(row["date"]),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row.get("volume", 0.0) or 0.0),
                    "amount": float(row.get("amount", 0.0) or 0.0),
                    "pct_chg": None if pd.isna(row.get("pct_chg")) else float(row["pct_chg"]),
                    "source": source,
                }
            )

        stmt = sqlite_insert(KlineBar).values(records)
        stmt = stmt.on_conflict_do_update(
            index_elements=["symbol", "freq", "date"],
            set_={
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
                "amount": stmt.excluded.amount,
                "pct_chg": stmt.excluded.pct_chg,
                "source": stmt.excluded.source,
            },
        )
        with Session(self.engine) as session:
            session.execute(stmt)
            session.commit()
        return len(records)

    def load_bars(
        self,
        symbol: str,
        start_date: str | None = None,
        end_date: str | None = None,
        freq: str = "1d",
    ) -> pd.DataFrame:
        """从本地 SQLite 读取标准格式的 K 线 DataFrame."""
        stmt = (
            select(KlineBar)
            .where(KlineBar.symbol == symbol, KlineBar.freq == freq)
            .order_by(KlineBar.date.asc())
        )
        if start_date:
            stmt = stmt.where(KlineBar.date >= start_date)
        if end_date:
            stmt = stmt.where(KlineBar.date <= end_date)

        with Session(self.engine) as session:
            rows = session.scalars(stmt).all()

        if not rows:
            return pd.DataFrame(columns=STANDARD_COLUMNS)

        data = [
            {
                "date": r.date,
                "open": r.open,
                "high": r.high,
                "low": r.low,
                "close": r.close,
                "volume": r.volume,
                "amount": r.amount,
                "pct_chg": r.pct_chg,
            }
            for r in rows
        ]
        return pd.DataFrame(data, columns=STANDARD_COLUMNS)

    def get_latest_bar(self, symbol: str, freq: str = "1d") -> tuple[str, float] | None:
        """查询本地数据库中某标的最后一条记录的 (date, close)."""
        stmt = (
            select(KlineBar.date, KlineBar.close)
            .where(KlineBar.symbol == symbol, KlineBar.freq == freq)
            .order_by(KlineBar.date.desc())
            .limit(1)
        )
        with Session(self.engine) as session:
            row = session.execute(stmt).first()
        return (row[0], float(row[1])) if row else None

    def delete_symbol(self, symbol: str, freq: str = "1d") -> None:
        """清空某标的指定粒度的历史数据（用于除权除息后全量重拉）."""
        with Session(self.engine) as session:
            session.execute(
                delete(KlineBar).where(KlineBar.symbol == symbol, KlineBar.freq == freq)
            )
            session.commit()

    def sync_daily(
        self,
        symbol: str,
        start_date: str = "2020-01-01",
        end_date: str | None = None,
        data_manager: DataManager | None = None,
        force_full: bool = False,
    ) -> pd.DataFrame:
        """智能同步日线数据：本地缓存优先 + 增量更新 + 除权除息自动检测全量重拉."""
        end_date = end_date or date.today().strftime("%Y-%m-%d")
        dm = data_manager or DataManager()

        latest = None if force_full else self.get_latest_bar(symbol, freq="1d")

        # 情况 1：本地无数据或强制全量刷新
        if latest is None:
            logger.info("[MarketDB] %s 本地无缓存，执行全量拉取 (%s ~ %s)", symbol, start_date, end_date)
            df, src = dm.get_daily_data(symbol, start_date=start_date, end_date=end_date)
            self.delete_symbol(symbol, freq="1d")
            self.save_bars(symbol, df, source=src, freq="1d")
            return self.load_bars(symbol, start_date=start_date, end_date=end_date, freq="1d")

        last_date, last_close = latest

        # 情况 2：本地已覆盖到目标截止日，直接毫秒级读库
        if last_date >= end_date:
            logger.info("[MarketDB] %s 已命中本地缓存（最新日期 %s）", symbol, last_date)
            return self.load_bars(symbol, start_date=start_date, end_date=end_date, freq="1d")

        # 情况 3：执行增量拉取（特意从 last_date 当天开始拉，用于比对是否发生除权除息！）
        logger.info("[MarketDB] %s 增量拉取 (%s ~ %s)", symbol, last_date, end_date)
        inc_df, src = dm.get_daily_data(symbol, start_date=last_date, end_date=end_date)

        # 除权除息自动校验：比对重叠日 last_date 的前复权收盘价
        overlap = inc_df[inc_df["date"] == last_date]
        if not overlap.empty:
            new_last_close = float(overlap["close"].iloc[0])
            if abs(new_last_close - last_close) > 0.01:
                logger.warning(
                    "[MarketDB] 检测到 %s 在 %s 前复权收盘价变化 (%.3f -> %.3f)，"
                    "疑似发生分红/送股除权！自动触发全量重拉以消除历史虚高...",
                    symbol,
                    last_date,
                    last_close,
                    new_last_close,
                )
                full_df, full_src = dm.get_daily_data(symbol, start_date=start_date, end_date=end_date)
                self.delete_symbol(symbol, freq="1d")
                self.save_bars(symbol, full_df, source=full_src, freq="1d")
                return self.load_bars(symbol, start_date=start_date, end_date=end_date, freq="1d")

        # 价格一致：直接写入增量数据
        self.save_bars(symbol, inc_df, source=src, freq="1d")
        return self.load_bars(symbol, start_date=start_date, end_date=end_date, freq="1d")

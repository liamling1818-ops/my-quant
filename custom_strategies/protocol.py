"""私人选股与盯盘策略插件协议.

设计原则：
- 本目录与 `quant/` 完全独立，不依赖回测逻辑，只服务“盘后选出明日观察计划 + 次日实时关注度排行”。
- 任何新策略只需继承 `BaseCustomScreener` 并实现：
    1. `build_watch_plan(...)`: 盘后扫描板块与标的，输出明日观察清单与买卖计划；
    2. `score_live_candidate(...)`: 次日竞价/盘中结合实时快照与板块热度，给出关注度分数与操作提示。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime
import pandas as pd


@dataclass
class StockWatchItem:
    """单只明日观察标的及对应买卖计划."""

    symbol: str                  # 6 位代码，如 600519
    name: str                    # 简称
    sector: str                  # 所属板块名称
    base_score: float            # 盘后策略底分（0~100）
    last_close: float            # 最新收盘价
    buy_low: float               # 计划买入区间下沿
    buy_high: float              # 计划买入区间上沿
    stop_loss: float             # 计划止损价
    take_profit: float           # 计划止盈/压力价
    reason: str                  # 入选理由（大白话）
    sell_plan: str               # 卖出/风控纪律说明
    enabled: bool = True         # 是否参与次日盯盘

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "StockWatchItem":
        return cls(**data)


@dataclass
class SectorWatchItem:
    """明日重点观察板块."""

    sector: str
    etf_symbol: str
    etf_name: str
    score: float
    mom5_pct: float
    mom20_pct: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SectorWatchItem":
        return cls(**data)


@dataclass
class DailyWatchPlan:
    """盘后生成的《明日观察计划》持久化对象."""

    plan_date: str               # 计划适用日期（通常为下一交易日或生成日）
    strategy_name: str
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    sectors: list[SectorWatchItem] = field(default_factory=list)
    stocks: list[StockWatchItem] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "plan_date": self.plan_date,
            "strategy_name": self.strategy_name,
            "created_at": self.created_at,
            "sectors": [s.to_dict() for s in self.sectors],
            "stocks": [s.to_dict() for s in self.stocks],
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DailyWatchPlan":
        return cls(
            plan_date=data.get("plan_date", ""),
            strategy_name=data.get("strategy_name", ""),
            created_at=data.get("created_at", ""),
            sectors=[SectorWatchItem.from_dict(s) for s in data.get("sectors", [])],
            stocks=[StockWatchItem.from_dict(s) for s in data.get("stocks", [])],
            notes=data.get("notes", ""),
        )


class BaseCustomScreener(ABC):
    """自定义盘后选股 + 次日竞价/盘中盯盘打分插件基类."""

    name: str = "未命名自定义策略"
    description: str = ""

    @abstractmethod
    def build_watch_plan(
        self,
        sector_bars: dict[str, pd.DataFrame],
        stock_bars: dict[str, pd.DataFrame],
        catalog: dict,
        top_sectors: int = 4,
        top_stocks: int = 10,
    ) -> DailyWatchPlan:
        """盘后扫描板块与个股，生成明日观察计划（含买入/卖出价位建议）."""
        raise NotImplementedError

    @abstractmethod
    def score_live_candidate(
        self,
        item: StockWatchItem,
        live_quote: dict,
        sector_rank_pct: float,
        market_mood_score: float,
    ) -> dict:
        """次日竞价/盘中实时打分，返回：
        {
            "attention_score": float (0~100),
            "status": str (如 '🟢 触发买点' / '🟡 竞价强势观察' / '⚪ 区间外等待' / '🔴 破位放弃'),
            "action_hint": str (具体盯盘提示)
        }
        """
        raise NotImplementedError

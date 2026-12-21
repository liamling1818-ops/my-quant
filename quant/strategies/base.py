"""策略层统一抽象基类（第 3 层 · 量化核心层）.

职责边界：
- 策略只负责根据“当日及历史行情/因子”输出目标信号 `signal`：
    1  = 买入信号（希望建仓/持仓）
   -1  = 卖出信号（希望清仓/空仓）
    0  = 无动作（维持当前仓位）
- 策略不直接处理资金、股数、T+1 或次日撮合，这些统一由 `quant/backtest.py` 引擎把关，
  从架构上彻底杜绝未来函数。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import pandas as pd


class BaseStrategy(ABC):
    """所有量化策略的统一抽象基类."""

    name: str = "BaseStrategy"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """输入标准行情（或已含因子的 DataFrame），返回附加 `signal` 列的新 DataFrame."""
        raise NotImplementedError

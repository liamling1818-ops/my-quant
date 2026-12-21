"""趋势跟踪类策略实现（模块三 · 第 5 讲实战代码）."""

from __future__ import annotations

import pandas as pd

from quant.factors import add_all_factors
from quant.strategies.base import BaseStrategy


class DualMAStrategy(BaseStrategy):
    """经典双均线趋势跟踪策略（金叉买入、死叉卖出）.

    默认参数：MA5 上穿 MA20 买入，MA5 下穿 MA20 卖出。
    特点：截断亏损、让利润奔跑；大趋势吃鱼身，震荡市容易左右挨巴掌。
    """

    def __init__(self, fast: int = 5, slow: int = 20):
        if fast >= slow:
            raise ValueError("快线周期 fast 必须小于慢线周期 slow")
        self.fast = fast
        self.slow = slow
        self.name = f"双均线趋势(MA{fast}/MA{slow})"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = add_all_factors(df)
        ma_fast = out["close"].rolling(self.fast, min_periods=self.fast).mean()
        ma_slow = out["close"].rolling(self.slow, min_periods=self.slow).mean()

        prev_fast = ma_fast.shift(1)
        prev_slow = ma_slow.shift(1)

        golden_cross = (prev_fast <= prev_slow) & (ma_fast > ma_slow)
        death_cross = (prev_fast >= prev_slow) & (ma_fast < ma_slow)

        out["signal"] = 0
        out.loc[golden_cross, "signal"] = 1
        out.loc[death_cross, "signal"] = -1
        return out


class TrendPatternStrategy(BaseStrategy):
    """趋势 + 量价形态过滤策略（顺大势、不追高）.

    买入条件（满足其一，且乖离率不超标）：
      1. 放量突破（sig_volume_breakout）且 bias20 <= max_bias20；
      2. 缩量回踩（sig_shrink_pullback）。
    卖出条件：
      收盘价有效跌破 MA20（close < ma20）。
    """

    def __init__(self, max_bias20: float = 8.0):
        self.max_bias20 = max_bias20
        self.name = f"趋势形态过滤(BIAS20<={max_bias20:.0f}%)"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = add_all_factors(df)

        buy_cond = (
            (out["sig_volume_breakout"] & (out["bias20"] <= self.max_bias20))
            | out["sig_shrink_pullback"]
        )
        sell_cond = out["close"] < out["ma20"]

        out["signal"] = 0
        out.loc[buy_cond, "signal"] = 1
        out.loc[sell_cond, "signal"] = -1
        return out

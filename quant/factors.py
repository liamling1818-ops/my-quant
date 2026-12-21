"""量化因子与技术形态库（第 3 层 · 量化核心层）.

设计原则：
1. 纯函数、无副作用：输入标准 8 列行情 DataFrame，返回附加因子列的新 DataFrame，不掺杂买卖决策。
2. 严格杜绝未来函数：所有滚动统计、前高比较均只使用当日及历史数据（如前 N 日最高价使用 shift(1)）。
3. 贴合 A 股习惯：MACD 柱状图采用国内通达信/同花顺标准的 2 * (DIF - DEA) 口径。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    """校验必要列并按日期升序拷贝，避免修改调用方原始数据."""
    required = {"date", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"输入行情缺少必要列: {sorted(missing)}")

    out = df.copy()
    out = out.sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "pct_chg" not in out.columns:
        out["pct_chg"] = out["close"].pct_change() * 100.0
    else:
        out["pct_chg"] = pd.to_numeric(out["pct_chg"], errors="coerce")
    return out


def add_moving_averages(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (5, 10, 20, 60),
) -> pd.DataFrame:
    """计算简单移动平均线（MA）及多头排列标签（ma_bullish）."""
    out = df.copy()
    for w in windows:
        out[f"ma{w}"] = out["close"].rolling(window=w, min_periods=w).mean()

    if {5, 10, 20, 60}.issubset(windows):
        out["ma_bullish"] = (
            (out["ma5"] > out["ma10"])
            & (out["ma10"] > out["ma20"])
            & (out["ma20"] > out["ma60"])
        )
    return out


def add_bias(
    df: pd.DataFrame,
    windows: tuple[int, ...] = (5, 20),
) -> pd.DataFrame:
    """计算乖离率 BIAS（百分比），衡量股价偏离均线的远近（遛狗理论）."""
    out = df.copy()
    for w in windows:
        ma_col = f"ma{w}"
        ma = (
            out[ma_col]
            if ma_col in out.columns
            else out["close"].rolling(window=w, min_periods=w).mean()
        )
        out[f"bias{w}"] = (out["close"] - ma) / ma.replace(0, np.nan) * 100.0
    return out


def add_volume_factors(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """计算过去 N 日均量及均量倍数（今日成交量 / 过去 N 日平均成交量）.

    注意：使用 shift(1) 取“昨日及之前 N 天”的均量作为基准，避免今日巨量稀释自身倍数。
    """
    out = df.copy()
    prev_vol_ma = out["volume"].shift(1).rolling(window=window, min_periods=window).mean()
    out[f"vol_ma{window}"] = prev_vol_ma
    out["vol_ratio"] = out["volume"] / prev_vol_ma.replace(0, np.nan)
    return out


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """计算 MACD（A 股通达信口径：DIF、DEA、柱状图 = 2 * (DIF - DEA)）."""
    out = df.copy()
    ema_fast = out["close"].ewm(span=fast, adjust=False).mean()
    ema_slow = out["close"].ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = 2.0 * (dif - dea)

    out["macd_dif"] = dif
    out["macd_dea"] = dea
    out["macd_hist"] = hist
    return out


def add_rsi(df: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """计算相对强弱指标 RSI（0~100，Wilder 平滑口径）."""
    out = df.copy()
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # 当 avg_loss 为 0 且 avg_gain > 0 时（连涨无跌），RSI 应为 100
    rsi = rsi.where(avg_loss != 0, np.where(avg_gain > 0, 100.0, 50.0))
    out[f"rsi{window}"] = rsi
    return out


def add_bollinger(
    df: pd.DataFrame,
    window: int = 20,
    num_std: float = 2.0,
) -> pd.DataFrame:
    """计算布林带（中轨、上轨、下轨、相对带宽 boll_width）."""
    out = df.copy()
    mid = out["close"].rolling(window=window, min_periods=window).mean()
    std = out["close"].rolling(window=window, min_periods=window).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std

    out["boll_mid"] = mid
    out["boll_upper"] = upper
    out["boll_lower"] = lower
    out["boll_width"] = (upper - lower) / mid.replace(0, np.nan) * 100.0
    return out


def add_momentum(df: pd.DataFrame, windows: tuple[int, ...] = (20,)) -> pd.DataFrame:
    """计算动量因子（过去 N 个交易日的累计涨跌幅百分比）."""
    out = df.copy()
    for w in windows:
        out[f"mom{w}"] = out["close"].pct_change(periods=w) * 100.0
    return out


def add_pattern_signals(
    df: pd.DataFrame,
    breakout_window: int = 20,
    breakout_vol_ratio: float = 1.5,
    pullback_vol_ratio: float = 0.75,
) -> pd.DataFrame:
    """基于量价与趋势因子生成经典技术形态布尔标签（严格无未来函数）.

    - sig_volume_breakout（放量突破）：收盘价突破过去 N 日最高收盘价，且量能放大。
    - sig_shrink_pullback（缩量回踩）：处于多头排列，当日小跌/微调回踩至 20 日线附近且缩量。
    """
    out = df.copy()
    prev_high_close = (
        out["close"].shift(1).rolling(window=breakout_window, min_periods=breakout_window).max()
    )
    out[f"prev_high_{breakout_window}"] = prev_high_close

    out["sig_volume_breakout"] = (
        (out["close"] > prev_high_close)
        & (out["vol_ratio"] >= breakout_vol_ratio)
        & (out["pct_chg"] > 0)
    ).fillna(False)

    out["sig_shrink_pullback"] = (
        out.get("ma_bullish", pd.Series(False, index=out.index))
        & (out["pct_chg"] <= 0.5)
        & (out["bias20"] >= -2.0)
        & (out["bias20"] <= 3.0)
        & (out["vol_ratio"] <= pullback_vol_ratio)
    ).fillna(False)

    return out


def add_all_factors(df: pd.DataFrame) -> pd.DataFrame:
    """一键计算全部基础技术指标与经典形态标签."""
    out = _prepare_df(df)
    out = add_moving_averages(out)
    out = add_bias(out)
    out = add_volume_factors(out)
    out = add_macd(out)
    out = add_rsi(out)
    out = add_bollinger(out)
    out = add_momentum(out)
    out = add_pattern_signals(out)
    return out

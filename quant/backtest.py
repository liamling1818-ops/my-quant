"""A 股事件驱动仿真回测引擎（第 3 层 · 量化核心层）.

内置 5 条 A 股真实交易规则：
1. 防未来函数：第 t-1 日收盘产生的信号，在第 t 日开盘价撮合执行。
2. T+1 制度：当日买入的股份，次日及之后才允许卖出。
3. 100 股整数倍（1 手）：买入股数向下取整到 100 股的整数倍。
4. 真实交易成本：双向佣金（含最低 5 元门槛）+ 卖出印花税（ETF 可设为免税）+ 单边滑点。
5. 一字涨跌停限制：开盘一字涨停买不进、一字跌停卖不出。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np
import pandas as pd


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission_rate: float = 0.00025  # 佣金万 2.5
    min_commission: float = 5.0       # 最低佣金 5 元
    stamp_duty_rate: float = 0.0005   # 卖出印花税万 5（2023-08 减半后）
    is_etf: bool = False              # 场内 ETF 免印花税
    slippage_rate: float = 0.001      # 单边滑点 0.1%
    limit_pct: float = 0.10           # 涨跌停幅度（主板 10%，双创 20%）
    risk_free_rate: float = 0.02      # 年化无风险利率（用于计算夏普比率）


@dataclass
class TradeRecord:
    date: str
    action: str          # "BUY" 或 "SELL"
    price: float         # 含滑点的实际成交价
    shares: int
    amount: float        # 成交金额
    commission: float
    stamp_duty: float
    pnl: float | None = None  # 卖出时记录该笔完整回合的净盈亏


@dataclass
class BacktestResult:
    strategy_name: str
    symbol: str
    config: BacktestConfig
    equity_curve: pd.DataFrame
    trades: list[TradeRecord] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        """生成通俗易懂的中文策略体检报告."""
        m = self.metrics
        lines = [
            f"================ 策略体检报告：{self.strategy_name} ({self.symbol}) ================",
            f"回测区间: {self.equity_curve['date'].iloc[0]} ~ {self.equity_curve['date'].iloc[-1]} "
            f"({len(self.equity_curve)} 个交易日)",
            f"初始资金: {self.config.initial_cash:,.2f} 元  ->  期末资产: {m['final_equity']:,.2f} 元",
            f"策略总收益: {m['total_return_pct']:+.2f}%  |  年化收益(CAGR): {m['cagr_pct']:+.2f}%",
            f"基准躺平收益: {m['benchmark_return_pct']:+.2f}%  |  超额收益(Alpha): {m['alpha_pct']:+.2f}%",
            f"最大回撤: {m['max_drawdown_pct']:.2f}%  (基准最大回撤: {m['benchmark_max_drawdown_pct']:.2f}%)",
            f"夏普比率: {m['sharpe_ratio']:.2f}",
            f"完整交易回合: {int(m['round_trips'])} 次  |  胜率: {m['win_rate_pct']:.1f}%  |  盈亏比: {m['profit_loss_ratio']:.2f}",
            f"累计摩擦成本(佣金+印花税): {m['total_fees']:,.2f} 元",
            "=========================================================================",
        ]
        return "\n".join(lines)


class AShareBacktester:
    """单标的 A 股仿真回测引擎."""

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()

    def _calc_commission(self, amount: float) -> float:
        return max(amount * self.config.commission_rate, self.config.min_commission)

    def _is_one_word_limit_up(self, row: pd.Series, prev_close: float | None) -> bool:
        if prev_close is None or prev_close <= 0:
            return False
        limit_price = prev_close * (1.0 + self.config.limit_pct - 0.002)
        return (row["open"] == row["high"] == row["low"]) and (row["open"] >= limit_price)

    def _is_one_word_limit_down(self, row: pd.Series, prev_close: float | None) -> bool:
        if prev_close is None or prev_close <= 0:
            return False
        limit_price = prev_close * (1.0 - self.config.limit_pct + 0.002)
        return (row["open"] == row["high"] == row["low"]) and (row["open"] <= limit_price)

    def run(
        self,
        df_with_signals: pd.DataFrame,
        strategy_name: str = "Strategy",
        symbol: str = "UNKNOWN",
    ) -> BacktestResult:
        required = {"date", "open", "high", "low", "close", "signal"}
        missing = required - set(df_with_signals.columns)
        if missing:
            raise ValueError(f"回测数据缺少必要列: {sorted(missing)}")

        df = df_with_signals.sort_values("date").reset_index(drop=True)
        cfg = self.config

        cash = cfg.initial_cash
        shares = 0
        buy_date: str | None = None
        entry_cost_total = 0.0  # 当前持仓的总买入成本（含买入手续费）
        total_fees = 0.0
        trades: list[TradeRecord] = []
        round_trip_pnls: list[float] = []

        # 关键防未来函数：今天开盘只看“昨天收盘产生的信号”
        exec_signals = df["signal"].shift(1).fillna(0).astype(int)

        equity_rows: list[dict] = []
        first_close = float(df["close"].iloc[0])

        for i, row in df.iterrows():
            date_str = str(row["date"])
            open_p = float(row["open"])
            close_p = float(row["close"])
            prev_close = float(df["close"].iloc[i - 1]) if i > 0 else None
            sig = int(exec_signals.iloc[i])

            # 1. 买入撮合（当前空仓 且 昨日出买入信号 且 非一字涨停）
            if sig == 1 and shares == 0 and not self._is_one_word_limit_up(row, prev_close):
                exec_price = open_p * (1.0 + cfg.slippage_rate)
                # 先估算最大可买 100 股整数倍，再微调确保扣完佣金现金不为负
                max_lots = int(cash // (exec_price * 100))
                while max_lots > 0:
                    buy_shares = max_lots * 100
                    amount = buy_shares * exec_price
                    comm = self._calc_commission(amount)
                    if amount + comm <= cash:
                        cash -= amount + comm
                        shares = buy_shares
                        buy_date = date_str
                        entry_cost_total = amount + comm
                        total_fees += comm
                        trades.append(
                            TradeRecord(
                                date=date_str,
                                action="BUY",
                                price=exec_price,
                                shares=buy_shares,
                                amount=amount,
                                commission=comm,
                                stamp_duty=0.0,
                            )
                        )
                        break
                    max_lots -= 1

            # 2. 卖出撮合（当前持仓 且 满足 T+1 且 昨日出卖出信号 且 非一字跌停）
            elif (
                sig == -1
                and shares > 0
                and buy_date != date_str
                and not self._is_one_word_limit_down(row, prev_close)
            ):
                exec_price = open_p * (1.0 - cfg.slippage_rate)
                amount = shares * exec_price
                comm = self._calc_commission(amount)
                stamp = 0.0 if cfg.is_etf else amount * cfg.stamp_duty_rate
                net_proceeds = amount - comm - stamp
                pnl = net_proceeds - entry_cost_total

                cash += net_proceeds
                total_fees += comm + stamp
                round_trip_pnls.append(pnl)
                trades.append(
                    TradeRecord(
                        date=date_str,
                        action="SELL",
                        price=exec_price,
                        shares=shares,
                        amount=amount,
                        commission=comm,
                        stamp_duty=stamp,
                        pnl=pnl,
                    )
                )
                shares = 0
                buy_date = None
                entry_cost_total = 0.0

            # 3. 每日收盘估值
            equity = cash + shares * close_p
            bench_equity = cfg.initial_cash * (close_p / first_close)
            equity_rows.append(
                {
                    "date": date_str,
                    "close": close_p,
                    "cash": cash,
                    "shares": shares,
                    "equity": equity,
                    "benchmark_equity": bench_equity,
                }
            )

        eq_df = pd.DataFrame(equity_rows)
        metrics = self._compute_metrics(eq_df, round_trip_pnls, total_fees)
        return BacktestResult(
            strategy_name=strategy_name,
            symbol=symbol,
            config=cfg,
            equity_curve=eq_df,
            trades=trades,
            metrics=metrics,
        )

    def _compute_metrics(
        self,
        eq_df: pd.DataFrame,
        round_trip_pnls: list[float],
        total_fees: float,
    ) -> dict[str, float]:
        cfg = self.config
        n_days = len(eq_df)
        final_equity = float(eq_df["equity"].iloc[-1])
        total_ret = final_equity / cfg.initial_cash - 1.0
        bench_ret = float(eq_df["benchmark_equity"].iloc[-1]) / cfg.initial_cash - 1.0

        years = max(n_days / 252.0, 1e-6)
        cagr = (1.0 + total_ret) ** (1.0 / years) - 1.0 if total_ret > -1.0 else -1.0

        # 最大回撤
        cummax = eq_df["equity"].cummax()
        dd = (cummax - eq_df["equity"]) / cummax
        max_dd = float(dd.max())

        b_cummax = eq_df["benchmark_equity"].cummax()
        b_dd = (b_cummax - eq_df["benchmark_equity"]) / b_cummax
        bench_max_dd = float(b_dd.max())

        # 年化夏普比率
        daily_ret = eq_df["equity"].pct_change().dropna()
        std = float(daily_ret.std(ddof=0))
        if std > 0:
            daily_rf = cfg.risk_free_rate / 252.0
            sharpe = float((daily_ret.mean() - daily_rf) / std * math.sqrt(252.0))
        else:
            sharpe = 0.0

        # 胜率与盈亏比（基于已平仓的完整买卖回合）
        n_trips = len(round_trip_pnls)
        wins = [p for p in round_trip_pnls if p > 0]
        losses = [abs(p) for p in round_trip_pnls if p <= 0]
        win_rate = (len(wins) / n_trips) if n_trips > 0 else 0.0
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0
        pl_ratio = (avg_win / avg_loss) if avg_loss > 0 else (float("inf") if avg_win > 0 else 0.0)

        return {
            "final_equity": final_equity,
            "total_return_pct": total_ret * 100.0,
            "cagr_pct": cagr * 100.0,
            "benchmark_return_pct": bench_ret * 100.0,
            "alpha_pct": (total_ret - bench_ret) * 100.0,
            "max_drawdown_pct": max_dd * 100.0,
            "benchmark_max_drawdown_pct": bench_max_dd * 100.0,
            "sharpe_ratio": sharpe,
            "round_trips": float(n_trips),
            "win_rate_pct": win_rate * 100.0,
            "profit_loss_ratio": pl_ratio,
            "total_fees": total_fees,
        }

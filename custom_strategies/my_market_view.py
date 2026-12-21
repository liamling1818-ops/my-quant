"""默认私人选股与盯盘策略插件（可随时按你对当前市场的理解修改，绝不影响 quant/ 核心库）.

当前默认思路（示例模板，欢迎随时按你的盘感替换）：
1. 盘后挑板块：按近 5 日 + 近 20 日动量 + 站上 20 日线，筛出当前资金最活跃的前 N 个强势板块。
2. 盘后挑标的：从股票池中综合打分（趋势站上 MA20、乖离率不追高、量能温和放大/缩量回踩、所属板块强势加分），
   并自动计算次日：
   - 关注买入区间：[前日收盘 - 2.5%, 前日收盘 + 2.5%]（或贴近 MA10/MA20 支撑）
   - 止损参考位：min(MA20 * 0.985, 前日收盘 * 0.95)
   - 止盈/压力参考位：max(近 20 日前高, 前日收盘 * 1.08)
3. 次日竞价 & 盘中打分：
   - 综合“盘后底分 + 当日所属板块热度 + 竞价/现价是否落在买点区间 + 主动买盘占比 + 涨速”，
     实时排出最值得你去盯盘的关注度 Top 榜。
"""

from __future__ import annotations

from datetime import datetime
import numpy as np
import pandas as pd

from custom_strategies.protocol import (
    BaseCustomScreener,
    DailyWatchPlan,
    SectorWatchItem,
    StockWatchItem,
)


def _calc_basic_stats(df: pd.DataFrame) -> dict | None:
    """只做轻量级技术特征计算（独立于 quant/，完全自包含）."""
    if df is None or len(df) < 25:
        return None
    d = df.sort_values("date").reset_index(drop=True)
    close = pd.to_numeric(d["close"], errors="coerce")
    vol = pd.to_numeric(d["volume"], errors="coerce")

    last_close = float(close.iloc[-1])
    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma10 = float(close.rolling(10).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    prev_high20 = float(close.iloc[-21:-1].max())
    mom5 = float((close.iloc[-1] / close.iloc[-6] - 1.0) * 100.0)
    mom20 = float((close.iloc[-1] / close.iloc[-21] - 1.0) * 100.0)
    bias20 = (last_close - ma20) / ma20 * 100.0 if ma20 > 0 else 0.0
    prev_vol_ma5 = float(vol.iloc[-6:-1].mean())
    vol_ratio = float(vol.iloc[-1] / prev_vol_ma5) if prev_vol_ma5 > 0 else 1.0
    pct_chg = float((close.iloc[-1] / close.iloc[-2] - 1.0) * 100.0)

    return {
        "last_date": str(d["date"].iloc[-1]),
        "last_close": last_close,
        "ma5": ma5,
        "ma10": ma10,
        "ma20": ma20,
        "prev_high20": prev_high20,
        "mom5": mom5,
        "mom20": mom20,
        "bias20": bias20,
        "vol_ratio": vol_ratio,
        "pct_chg": pct_chg,
    }


class MyCurrentMarketStrategy(BaseCustomScreener):
    name = "当前市场盯盘策略 (默认模板 v1)"
    description = "强势板块优先 + 顺势不追高选股 + 次日竞价/盘中实时关注度打分（可随时按你的理解自由修改）"

    def build_watch_plan(
        self,
        sector_bars: dict[str, pd.DataFrame],
        stock_bars: dict[str, pd.DataFrame],
        catalog: dict,
        top_sectors: int = 4,
        top_stocks: int = 10,
    ) -> DailyWatchPlan:
        # 1. 盘后板块强弱打分
        sector_items: list[SectorWatchItem] = []
        sector_score_map: dict[str, float] = {}

        for sec_name, info in catalog["sectors"].items():
            etf_sym = info["etf"]
            st = _calc_basic_stats(sector_bars.get(etf_sym))
            if not st:
                continue
            score = 50.0
            reasons = []
            if st["last_close"] > st["ma20"]:
                score += 15.0
                reasons.append("站上20日线")
            if st["ma5"] > st["ma20"]:
                score += 10.0
                reasons.append("短中期多头")
            score += float(np.clip(st["mom5"] * 2.5, -15, 15))
            score += float(np.clip(st["mom20"] * 0.8, -10, 10))
            score = round(float(np.clip(score, 0, 100)), 1)

            if st["mom5"] > 1.5:
                reasons.append(f"近5日强({st['mom5']:+.1f}%)")
            if st["vol_ratio"] >= 1.3:
                reasons.append(f"放量({st['vol_ratio']:.1f}x)")

            sector_score_map[sec_name] = score
            sector_items.append(
                SectorWatchItem(
                    sector=sec_name,
                    etf_symbol=etf_sym,
                    etf_name=info["name"],
                    score=score,
                    mom5_pct=round(st["mom5"], 2),
                    mom20_pct=round(st["mom20"], 2),
                    reason=" / ".join(reasons) if reasons else "震荡观察",
                )
            )

        sector_items.sort(key=lambda x: x.score, reverse=True)
        picked_sectors = sector_items[:top_sectors]
        hot_sector_names = {s.sector for s in picked_sectors}

        # 2. 盘后标的打分 + 自动生成明日买卖计划
        stock_items: list[StockWatchItem] = []
        for sym, meta in catalog["stocks"].items():
            st = _calc_basic_stats(stock_bars.get(sym))
            if not st:
                continue

            sec_name = meta["sector"]
            score = 45.0
            reasons = []

            # 板块共振加分
            if sec_name in hot_sector_names:
                score += 15.0
                reasons.append(f"主线板块[{sec_name}]")

            # 趋势与位置
            if st["ma5"] > st["ma10"] > st["ma20"]:
                score += 15.0
                reasons.append("均线多头")
            elif st["last_close"] > st["ma20"]:
                score += 8.0
                reasons.append("站上MA20")

            # 乖离率控制（不追太高）
            if -2.0 <= st["bias20"] <= 5.0:
                score += 12.0
                reasons.append(f"位置健康(BIAS20={st['bias20']:+.1f}%)")
            elif st["bias20"] > 10.0:
                score -= 10.0
                reasons.append(f"短期偏高(BIAS20={st['bias20']:+.1f}%)")

            # 量价形态
            if st["last_close"] > st["prev_high20"] and st["vol_ratio"] >= 1.4:
                score += 13.0
                reasons.append(f"放量突破({st['vol_ratio']:.1f}x)")
            elif st["last_close"] > st["ma20"] and st["pct_chg"] <= 0.5 and st["vol_ratio"] <= 0.8:
                score += 10.0
                reasons.append(f"缩量回踩({st['vol_ratio']:.2f}x)")

            score = round(float(np.clip(score, 0, 100)), 1)

            # 生成明日买卖参考价位（可根据你自己的习惯调整）
            c = st["last_close"]
            support = min(st["ma10"], st["ma20"])
            buy_low = round(max(c * 0.975, support * 0.995), 2)
            buy_high = round(c * 1.025, 2)
            if buy_low > buy_high:
                buy_low = round(c * 0.98, 2)
            stop_loss = round(min(st["ma20"] * 0.985, c * 0.95), 2)
            take_profit = round(max(st["prev_high20"] * 1.03, c * 1.08), 2)

            stock_items.append(
                StockWatchItem(
                    symbol=sym,
                    name=meta["name"],
                    sector=sec_name,
                    base_score=score,
                    last_close=round(c, 2),
                    buy_low=buy_low,
                    buy_high=buy_high,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    reason="；".join(reasons) if reasons else "常规跟踪",
                    sell_plan=f"跌破 {stop_loss:.2f} 止损；冲高 {take_profit:.2f} 附近分批止盈",
                )
            )

        stock_items.sort(key=lambda x: x.base_score, reverse=True)
        picked_stocks = stock_items[:top_stocks]

        return DailyWatchPlan(
            plan_date=datetime.now().strftime("%Y-%m-%d"),
            strategy_name=self.name,
            sectors=picked_sectors,
            stocks=picked_stocks,
            notes="盘后自动生成，可在页面内手动微调买点/止损位后保存给次日盯盘使用。",
        )

    def score_live_candidate(
        self,
        item: StockWatchItem,
        live_quote: dict,
        sector_rank_pct: float,
        market_mood_score: float,
    ) -> dict:
        now = float(live_quote.get("now", 0.0))
        open_p = float(live_quote.get("open", 0.0))
        last_close = float(live_quote.get("last_close", item.last_close))
        pct_chg = float(live_quote.get("pct_chg", 0.0))
        open_chg = ((open_p / last_close - 1.0) * 100.0) if (open_p > 0 and last_close > 0) else pct_chg
        buy_pressure = float(live_quote.get("buy_pressure_pct", 50.0))
        zangsu = float(live_quote.get("zangsu", 0.0))

        # 1. 基础分（40%）+ 板块当日热度（25%）+ 盘中/竞价形态（35%）
        score = item.base_score * 0.40 + sector_rank_pct * 0.25

        hints = []
        # 开盘/竞价表现加分（高开 0.5%~4% 温和强势最佳）
        if 0.5 <= open_chg <= 4.0:
            score += 18.0
            hints.append(f"竞价温和强势({open_chg:+.1f}%)")
        elif -2.0 <= open_chg < 0.5:
            score += 10.0
            hints.append(f"平开/微低开承接({open_chg:+.1f}%)")
        elif open_chg > 6.0:
            score -= 5.0
            hints.append(f"高开过多防追高({open_chg:+.1f}%)")
        elif open_chg < -3.0:
            score -= 12.0
            hints.append(f"大幅低开走弱({open_chg:+.1f}%)")

        # 主动买盘 & 涨速
        if buy_pressure >= 55.0:
            score += 8.0
            hints.append(f"主动买盘占优({buy_pressure:.0f}%)")
        if zangsu >= 0.8:
            score += 6.0
            hints.append(f"盘中异动拉升(涨速{zangsu:+.1f}%)")

        # 结合大盘情绪微调
        if market_mood_score < 40:
            score -= 5.0

        # 2. 结合计划价位判定实时状态
        if now <= 0:
            status = "⚪ 暂无报价"
            hints.append("等待开盘/竞价数据")
        elif now <= item.stop_loss:
            status = "🔴 跌破止损放弃"
            score = min(score, 25.0)
            hints.append(f"现价 {now:.2f} <= 止损 {item.stop_loss:.2f}")
        elif item.buy_low <= now <= item.buy_high:
            status = "🟢 触发买点区间"
            score += 10.0
            hints.append(f"落入计划买区 [{item.buy_low:.2f}~{item.buy_high:.2f}]")
        elif now > item.take_profit:
            status = "🟣 触及止盈压力"
            hints.append(f"已过压力位 {item.take_profit:.2f}，切勿追高")
        elif now > item.buy_high:
            status = "🟡 强势突破观察"
            hints.append(f"高于买区上沿 {item.buy_high:.2f}，等回踩承接")
        else:
            status = "🔵 低于买区等待企稳"
            hints.append(f"低于买区下沿 {item.buy_low:.2f}，看是否止跌")

        return {
            "attention_score": round(float(np.clip(score, 0, 100)), 1),
            "status": status,
            "action_hint": " | ".join(hints),
        }


def get_available_screeners() -> dict[str, BaseCustomScreener]:
    """注册你在 custom_strategies/ 中可用的全部私人策略插件."""
    s1 = MyCurrentMarketStrategy()
    return {s1.name: s1}

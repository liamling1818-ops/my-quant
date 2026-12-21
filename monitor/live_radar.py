"""次日竞价与盘中实时雷达引擎（大盘风向 + 板块热度排行 + 观察池关注度排行）."""

from __future__ import annotations

import pandas as pd

from custom_strategies.protocol import BaseCustomScreener, DailyWatchPlan
from monitor.data_service import MonitorDataService


class LiveMonitorRadar:
    """结合盘后计划与实时快照，输出三大核心实时视图."""

    def __init__(self, data_service: MonitorDataService):
        self.svc = data_service

    def refresh(
        self,
        plan: DailyWatchPlan | None,
        screener: BaseCustomScreener,
        catalog: dict,
        manual_keywords: list[str] | None = None,
    ) -> dict:
        manual_kws = [k.strip() for k in (manual_keywords or []) if k.strip()]
        # 1. 收集所有需要一次批量拉取快照的标的（大盘 + 板块 ETF + 计划热点板块指数 + 观察池标的）
        symbols: list[str] = []
        for m in catalog["market_benchmarks"]:
            symbols.append(m["symbol"])
        for sec in catalog["sectors"].values():
            symbols.append(sec["etf"])
        if plan:
            for ps in plan.sectors:
                if ps.etf_symbol:
                    symbols.append(ps.etf_symbol)
            for st in plan.stocks:
                if st.enabled:
                    symbols.append(st.symbol)

        quotes = self.svc.fetch_live_quotes(symbols)

        # 2. 当日市场行情风向分析
        market_rows = []
        pct_list = []
        for m in catalog["market_benchmarks"]:
            q = quotes.get(m["symbol"], {})
            pct = q.get("pct_chg", 0.0)
            pct_list.append(pct)
            market_rows.append(
                {
                    "代码": m["symbol"],
                    "指数ETF": m["name"],
                    "现价": q.get("now", 0.0),
                    "涨跌幅(%)": pct,
                    "开盘涨跌(%)": q.get("open_chg", 0.0),
                    "主动买盘(%)": q.get("buy_pressure_pct", 50.0),
                }
            )

        avg_mkt_pct = sum(pct_list) / len(pct_list) if pct_list else 0.0
        up_cnt = sum(1 for p in pct_list if p > 0)
        market_mood_score = max(0.0, min(100.0, 50.0 + avg_mkt_pct * 15.0))
        if avg_mkt_pct >= 0.8:
            market_label = "🔥 强势做多环境（大盘顺风）"
        elif avg_mkt_pct >= 0.1:
            market_label = "🌤️ 温和偏强（结构性机会）"
        elif avg_mkt_pct >= -0.6:
            market_label = "☁️ 震荡分化（精选主线，不追高）"
        else:
            market_label = "🌧️ 弱势防守（严控仓位，谨防核按钮）"

        # 3. 板块实时热度排行（基础行业 ETF + 盘后计划选出的热点概念板块指数）
        sector_rows = []
        seen_sec = set()
        sector_sources: list[tuple[str, str, str]] = [
            (sec_name, info["etf"], info["name"])
            for sec_name, info in catalog["sectors"].items()
        ]
        if plan:
            for ps in plan.sectors:
                if ps.sector not in seen_sec and ps.etf_symbol:
                    sector_sources.append((ps.sector, ps.etf_symbol, ps.etf_name or ps.sector))

        for sec_name, etf_sym, etf_name in sector_sources:
            if sec_name in seen_sec:
                continue
            seen_sec.add(sec_name)
            q = quotes.get(etf_sym.split(".")[0], {})
            pct = q.get("pct_chg", 0.0)
            open_chg = q.get("open_chg", 0.0)
            buy_p = q.get("buy_pressure_pct", 50.0)
            zangsu = q.get("zangsu", 0.0)
            kw_hit = any(k in sec_name for k in manual_kws)
            heat_score = round(
                max(
                    0.0,
                    min(
                        100.0,
                        50.0
                        + pct * 12.0
                        + (buy_p - 50.0) * 0.4
                        + zangsu * 5.0
                        + (10.0 if kw_hit else 0.0),
                    ),
                ),
                1,
            )
            sector_rows.append(
                {
                    "板块": f"⭐ {sec_name}" if kw_hit else sec_name,
                    "原始板块": sec_name,
                    "代表指数/ETF": f"{etf_name}({etf_sym.split('.')[0]})",
                    "涨跌幅(%)": pct,
                    "竞价/开盘(%)": open_chg,
                    "涨速(%)": zangsu,
                    "主动买盘(%)": buy_p,
                    "热度分": heat_score,
                }
            )

        sector_df = pd.DataFrame(sector_rows)
        sector_rank_pct_map: dict[str, float] = {}
        if not sector_df.empty:
            sector_df = sector_df.sort_values("热度分", ascending=False).reset_index(drop=True)
            n_sec = len(sector_df)
            for idx, r in sector_df.iterrows():
                rank_score = 100.0 - (idx / max(n_sec - 1, 1)) * 80.0
                sector_rank_pct_map[r["原始板块"]] = round(rank_score, 1)
            sector_df = sector_df.drop(columns=["原始板块"])

        # 4. 观察池实时关注度排行（叠加你的手动催化关键词加权）
        watch_rows = []
        if plan:
            for item in plan.stocks:
                if not item.enabled:
                    continue
                q = quotes.get(item.symbol, {})
                # 兼容多题材字段（如 "量子科技、信息安全"），取命中最高板块热度
                sec_parts = [s.strip() for s in item.sector.replace("、", ",").split(",") if s.strip()]
                sec_heat = max((sector_rank_pct_map.get(sp, 50.0) for sp in sec_parts), default=50.0)
                scored = screener.score_live_candidate(
                    item=item,
                    live_quote=q,
                    sector_rank_pct=sec_heat,
                    market_mood_score=market_mood_score,
                )
                kw_hits = [
                    k for k in manual_kws if (k in item.name) or (k in item.sector) or (k in item.reason)
                ]
                attn = min(100.0, round(scored["attention_score"] + (8.0 if kw_hits else 0.0), 1))
                hint = scored["action_hint"]
                if kw_hits:
                    hint = f"⭐催化[{','.join(kw_hits)}] | " + hint

                watch_rows.append(
                    {
                        "关注度": attn,
                        "实时状态": scored["status"],
                        "代码": item.symbol,
                        "名称": item.name,
                        "题材/板块": item.sector,
                        "现价": q.get("now", 0.0),
                        "涨跌幅(%)": q.get("pct_chg", 0.0),
                        "竞价/开盘(%)": q.get("open_chg", 0.0),
                        "主动买盘(%)": q.get("buy_pressure_pct", 50.0),
                        "计划买区": f"{item.buy_low:.2f} ~ {item.buy_high:.2f}",
                        "止损/止盈": f"{item.stop_loss:.2f} / {item.take_profit:.2f}",
                        "盘后底分": item.base_score,
                        "盯盘提示": hint,
                    }
                )

        watch_df = pd.DataFrame(watch_rows)
        if not watch_df.empty:
            watch_df = watch_df.sort_values("关注度", ascending=False).reset_index(drop=True)

        return {
            "market_label": market_label,
            "market_mood_score": round(market_mood_score, 1),
            "market_avg_pct": round(avg_mkt_pct, 2),
            "market_up_cnt": up_cnt,
            "market_total_cnt": len(pct_list),
            "market_df": pd.DataFrame(market_rows),
            "sector_df": sector_df,
            "watch_df": watch_df,
            "quotes": quotes,
        }

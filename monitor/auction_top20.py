"""集合竞价涨幅排名前 20 扫描与策略综合打分引擎（0 积分全主板实时竞价 × 资金量 × 板块聚合 × 本地日K策略评分）."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from config import BASE_DIR
from data_provider.supplement_fetcher import fetch_tencent_realtime_snapshots
from data_provider.tdx_aidata_fetcher import TdxAiDataFetcher
from monitor.sector_clock import (
    _calc_bear_overhead_ratio_20,
    build_standard_theme_map,
)


def scan_auction_top20_scored(
    top_n: int = 20,
    quote_source: str = "tencent",
    exclude_limit_up: bool = False,
) -> dict[str, Any]:
    """扫描沪深主板 10cm 集合竞价（开盘）涨幅排名前 20，录入资金量与板块聚合度，并按量化策略逐只打分（0~100）."""
    now_dt = datetime.now()
    hhmm = int(now_dt.strftime("%H%M"))

    # 1. 构建纯主板 10cm 非 ST/非退市股票池（含 16 大主线板块 + 东财细分子行业）
    theme_df = build_standard_theme_map()
    if theme_df is None or theme_df.empty:
        return {"ok": False, "error": "本地股票板块映射未就绪"}

    theme_df = theme_df[
        (~theme_df["symbol"].str.startswith(("300", "301", "688", "689")))
        & (~theme_df["symbol"].str.endswith(".BJ"))
        & (~theme_df["name"].astype(str).str.upper().str.contains("ST|退", regex=True, na=False))
    ].copy()
    all_syms = theme_df["symbol"].tolist()
    meta_map = theme_df.set_index("symbol")[["name", "theme", "l2"]].to_dict(orient="index")

    # 2. 0 积分并发批量拉取全主板实时盘口（~2.5 秒）
    try:
        if quote_source == "tdx":
            fetcher = TdxAiDataFetcher()
            snaps: dict[str, dict[str, Any]] = {}
            for i in range(0, len(all_syms), 80):
                snaps.update(fetcher.get_realtime_snapshots(all_syms[i:i + 80]))
        else:
            snaps = fetch_tencent_realtime_snapshots(all_syms)
    except Exception as exc:
        return {"ok": False, "error": f"拉取实时竞价行情失败: {exc}"}

    if not snaps:
        return {"ok": False, "error": "未能获取到实时盘口快照"}

    # 3. 提取真实集合竞价涨幅（09:15~09:24 竞价撮合中若 Open=0 则用实时撮合价 Now；09:25 后用真实开盘价 Open）
    is_in_auction = bool(915 <= hhmm < 925)
    raw_rows: list[dict[str, Any]] = []
    for sym, sp in snaps.items():
        meta = meta_map.get(sym)
        if not meta:
            continue
        pre_c = float(sp.get("LastClose", 0) or 0)
        opn_p = float(sp.get("Open", 0) or 0)
        now_p = float(sp.get("Now", 0) or 0)
        avg_p = float(sp.get("Average", 0) or 0)
        amt_wan = float(sp.get("Amount", 0) or 0)
        cap_yi = float(sp.get("TotalCapYi", 0) or 0)
        circ_yi = float(sp.get("CircCapYi", 0) or 0)
        if pre_c <= 0:
            continue

        auc_px = (opn_p if opn_p > 0 else now_p) if is_in_auction else opn_p
        if auc_px <= 0:
            continue
        open_pct = (auc_px / pre_c - 1.0) * 100.0
        now_pct = ((now_p / pre_c - 1.0) * 100.0) if now_p > 0 else open_pct
        if open_pct > 11.2 or open_pct < -11.2:
            # 过滤新股首日/异常除权数据
            continue
        is_zt_open = bool(auc_px >= round(pre_c * 1.10, 2) - 0.005 or open_pct >= 9.85)
        if exclude_limit_up and is_zt_open:
            continue

        raw_rows.append({
            "symbol": sym,
            "name": str(meta["name"]),
            "theme": str(meta["theme"]),
            "l2": str(meta.get("l2") or ""),
            "pre_close": pre_c,
            "open_px": auc_px,
            "now_px": now_p if now_p > 0 else auc_px,
            "avg_px": avg_p if avg_p > 0 else (now_p if now_p > 0 else auc_px),
            "open_pct": round(open_pct, 2),
            "now_pct": round(now_pct, 2),
            "amt_wan": round(amt_wan, 1),
            "amt_yi": round(amt_wan / 1e4, 2),
            "total_cap_yi": round(cap_yi, 1),
            "circ_cap_yi": round(circ_yi, 1),
            "is_zt_open": is_zt_open,
        })

    if not raw_rows:
        return {"ok": True, "df": pd.DataFrame(), "sector_summary": [], "captured_at": now_dt.strftime("%H:%M:%S")}

    top_df = (
        pd.DataFrame(raw_rows)
        .sort_values(["open_pct", "amt_wan"], ascending=[False, False])
        .head(int(top_n))
        .reset_index(drop=True)
    )

    # 统计 Top 20 板块抢筹聚合度（同一主线出现越多，资金共识越强）
    theme_counts = top_df["theme"].value_counts().to_dict()
    sector_summary = [
        {
            "主线板块": th,
            "入榜家数": int(cnt),
            "竞价均涨(%)": round(float(top_df[top_df["theme"] == th]["open_pct"].mean()), 2),
            "合计资金(亿)": round(float(top_df[top_df["theme"] == th]["amt_yi"].sum()), 2),
            "代表标的": " / ".join(top_df[top_df["theme"] == th]["name"].head(3).tolist()),
        }
        for th, cnt in sorted(theme_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # 4. 从本地 CNEquity 数据湖极速读取这 Top 20 只股票的近 75 天历史日 K，严格按我方策略体系逐只打分
    lake = BASE_DIR / "data" / "cnequity-all"
    bars_glob = (lake / "staging/daily_bars/**/*.parquet").as_posix()
    syms_sql = ",".join(repr(s) for s in top_df["symbol"].tolist())
    bars_map: dict[str, pd.DataFrame] = {}
    if lake.exists():
        try:
            con = duckdb.connect()
            bdf = con.execute(f"""
                SELECT symbol, CAST(trade_date AS VARCHAR) AS dt,
                       CAST(open AS DOUBLE) AS open, CAST(high AS DOUBLE) AS high,
                       CAST(low AS DOUBLE) AS low, CAST(close AS DOUBLE) AS close,
                       CAST(amount AS DOUBLE) AS amount
                FROM read_parquet('{bars_glob}', hive_partitioning=true)
                WHERE symbol IN ({syms_sql})
                  AND trade_date >= CURRENT_DATE - INTERVAL 120 DAY
                  AND close > 0 AND amount > 0
                QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
                ORDER BY symbol, trade_date
            """).df()
            for sym_k, gk in bdf.groupby("symbol", sort=False):
                bars_map[str(sym_k)] = gk.reset_index(drop=True)
        except Exception:
            bars_map = {}

    is_pre_open_amt = bool(915 <= hhmm <= 930)
    scored_rows: list[dict[str, Any]] = []

    for rank_i, r in enumerate(top_df.to_dict(orient="records"), start=1):
        sym = r["symbol"]
        th = r["theme"]
        th_cnt = int(theme_counts.get(th, 1))
        g = bars_map.get(sym)

        # 默认历史特征
        pos60 = 50.0
        bear_ov20 = 25.0
        zt60 = 0
        prev3_zt = 0
        prev_ret = 0.0
        prev_is_yin = False
        amt5_yi = 1.0
        amt20_yi = 1.0
        ma10 = r["pre_close"]
        ma20 = r["pre_close"]
        stretch_z = 0.0
        wick15_cnt = 0
        has_dump = False
        is_true_fade = False
        is_fishing_trap = False

        if g is not None and len(g) >= 20:
            # 若数据湖已包含今日收盘，剔除今日只用历史日K评估竞价前底座，保持严格盘前口径
            today_str = now_dt.strftime("%Y-%m-%d")
            gh = g[g["dt"] < today_str] if (len(g) > 20 and str(g["dt"].iloc[-1]) == today_str) else g
            if len(gh) < 20:
                gh = g
            c = gh["close"].values
            o = gh["open"].values
            h = gh["high"].values
            l = gh["low"].values
            amt_yi_arr = gh["amount"].values / 1e8
            n = len(c)
            c_last = float(c[-1])
            pre_arr = np.roll(c, 1)
            pre_arr[0] = c[0]
            rets_all = (c / np.maximum(pre_arr, 1e-6) - 1.0) * 100.0
            prev_ret = float(rets_all[-1])
            prev_is_yin = bool(c[-1] < o[-1])

            amt5_yi = max(float(np.mean(amt_yi_arr[-5:])), 0.05)
            amt20_yi = max(float(np.mean(amt_yi_arr[-20:])), 0.05)
            ma10 = float(np.mean(c[-10:]))
            ma20 = float(np.mean(c[-20:]))

            h60, l60 = float(np.max(h[-60:])), float(np.min(l[-60:]))
            pos60 = (c_last - l60) / max(h60 - l60, 1e-6) * 100.0
            h20 = float(np.max(h[-20:]))
            dd20 = (c_last / max(h20, 1e-6) - 1.0) * 100.0
            ret5 = (c_last / float(c[-6]) - 1.0) * 100.0 if n >= 6 else 0.0

            tr = np.maximum(h - l, np.maximum(np.abs(h - pre_arr), np.abs(l - pre_arr)))
            atr14 = float(np.mean(tr[-14:]))
            std20 = float(np.std(c[-20:], ddof=1))
            atr_pct14 = atr14 / max(c_last, 1e-6) * 100.0
            stretch_z = float(
                0.45 * ((c_last - ma20) / max(atr14 * 1.5, 1e-6))
                + 0.30 * ((c_last - ma20) / max(std20, 1e-6))
                + 0.25 * (ret5 / max(atr_pct14 * np.sqrt(5.0), 0.5))
            )

            zt_flags = (c >= np.round(pre_arr * 1.10, 2) - 0.005).astype(int)
            zt_flags[0] = 0
            zt60 = int(np.sum(zt_flags[-60:]))
            prev3_zt = int(np.sum(zt_flags[-3:]))
            had_2b_15 = bool(np.any((zt_flags[-15:] == 1) & (np.roll(zt_flags[-15:], 1) == 1))) if n >= 16 else False
            is_true_fade = bool(had_2b_15 and dd20 <= -14.0 and ret5 <= -8.0)

            rng = np.maximum(h - l, 1e-6)
            amp_all = rng / np.maximum(pre_arr, 1e-6) * 100.0
            up_wick = (h - np.maximum(o, c)) / rng
            wick15_cnt = int(np.sum((up_wick[-15:] >= 0.55) & (amp_all[-15:] >= 3.0)))

            for k in range(max(1, n - 7), n):
                op_k = (o[k] / max(c[k - 1], 1e-6) - 1.0) * 100.0
                rk = rets_all[k]
                vr_k = amt_yi_arr[k] / amt20_yi
                if (rk <= -4.5 and c[k] < o[k] and vr_k >= 1.5) or (op_k >= 3.0 and c[k] < o[k] * 0.96 and vr_k >= 1.8):
                    if r["open_px"] < h[k] * 0.995:
                        has_dump = True
                        break

            bear_ov20 = _calc_bear_overhead_ratio_20(o[-20:], h[-20:], l[-20:], c[-20:], amt_yi_arr[-20:], r["open_px"]) * 100.0
            r20_s = rets_all[-20:]
            a20_s = amt_yi_arr[-20:]
            ret_amt_corr = float(np.corrcoef(r20_s, a20_s)[0, 1]) if (np.std(r20_s) > 1e-9 and np.std(a20_s) > 1e-9) else 0.0
            is_fishing_trap = bool(wick15_cnt >= 3 or (ret_amt_corr <= -0.45 and pos60 >= 70.0))

        # === 按我方策略体系四维综合打分（0~100） ===
        # 1) 筹码与位置健康度（35分）
        s_chip = float(np.clip((45.0 - bear_ov20) / 45.0, 0.0, 1.0)) * 20.0 + float(np.clip((85.0 - pos60) / 65.0, 0.0, 1.0)) * 15.0

        # 2) 股性活跃与形态匹配（25分）
        is_dragon_rzq = bool(prev3_zt >= 1 and prev_is_yin and (-6.5 <= prev_ret <= 2.0) and (2.0 <= r["open_pct"] <= 6.5))
        is_fake_rev = bool(zt60 >= 1 and (-5.0 <= prev_ret < -2.5) and r["open_pct"] >= 1.5 and (not is_fishing_trap))
        if is_dragon_rzq:
            s_gene = 25.0
            strat_tag = "🐉妖股弱转强"
        elif is_fake_rev:
            s_gene = 23.0
            strat_tag = "⚡假破位反核"
        elif r["is_zt_open"] and zt60 >= 1:
            s_gene = 21.0
            strat_tag = "🔒连板/一字顶板"
        elif zt60 >= 1:
            s_gene = min(20.0, 10.0 + zt60 * 3.5)
            strat_tag = "🔥活跃股高开"
        else:
            s_gene = 10.0
            strat_tag = "🚀首板/消息抢筹"

        # 3) 资金量承接力度（20分）：竞价期看绝对金额(>=1500万算真金抢筹)与5日均额比；盘中看成交额相对5日均额
        amt_yi_val = float(r["amt_yi"])
        amt_wan_val = float(r["amt_wan"])
        if is_pre_open_amt:
            auc_ratio = (amt_yi_val / max(amt5_yi, 0.1)) * 100.0  # 竞价额占5日均额%（通常 >=5% 为放量抢筹）
            s_fund = float(np.clip(amt_wan_val / 3000.0, 0.0, 1.0)) * 10.0 + float(np.clip(auc_ratio / 8.0, 0.0, 1.0)) * 10.0
            fund_str = f"{amt_wan_val:.0f}万 (占5日均{auc_ratio:.1f}%)"
        else:
            vol_x = amt_yi_val / max(amt5_yi, 0.1)
            s_fund = float(np.clip(amt_yi_val / 3.0, 0.0, 1.0)) * 10.0 + float(np.clip(vol_x / 1.8, 0.0, 1.0)) * 10.0
            fund_str = f"{amt_yi_val:.2f}亿 ({vol_x:.2f}x5日)"

        # 4) 板块抢筹聚合度（20分）：同一主线在竞价 Top 20 中占几席
        s_sec = min(20.0, 6.0 + (th_cnt - 1) * 5.0)

        # 5) 实证排雷红灯扣分
        risk_flags: list[str] = []
        pen = 0.0
        if is_fishing_trap:
            pen += 18.0
            risk_flags.append(f"⚠️钓鱼上影({wick15_cnt}次)")
        if has_dump:
            pen += 16.0
            risk_flags.append("⚠️7日巨阴压制")
        if is_true_fade:
            pen += 20.0
            risk_flags.append("⚠️高位退潮")
        if stretch_z > 1.8:
            pen += 10.0
            risk_flags.append(f"⚠️过热(Z={stretch_z:.1f})")
        if amt_wan_val < 500.0 and is_pre_open_amt:
            pen += 10.0
            risk_flags.append("⚠️小单偷拉(<500万)")
        if r["open_pct"] > 7.0 and (not r["is_zt_open"]):
            pen += 6.0
            risk_flags.append("⚠️高开偏大防砸")

        final_score = round(float(np.clip(s_chip + s_gene + s_fund + s_sec - pen, 0.0, 100.0)), 1)
        if pen >= 16.0:
            strat_tag = f"⚠️{strat_tag}·慎追"

        def_px = round(max(r["open_px"] * 0.952, ma20 * 0.985 if ma20 < r["open_px"] * 0.99 else r["open_px"] * 0.952), 2)
        tp1_px = round(r["open_px"] * 1.07, 2)

        scored_rows.append({
            "竞价排名": f"#{rank_i}",
            "策略评分": final_score,
            "策略归类": strat_tag,
            "symbol": sym,
            "name": r["name"],
            "竞价涨幅(%)": r["open_pct"],
            "现价": round(r["now_px"], 2),
            "实时涨跌(%)": r["now_pct"],
            "资金量": fund_str,
            "总市值(亿)": r["total_cap_yi"],
            "主线板块": th,
            "细分行业": r["l2"] or "—",
            "板块聚合": f"{th_cnt}只上榜",
            "60日涨停": zt60,
            "风险提示": " ".join(risk_flags) if risk_flags else "✅排雷通过",
            "分时均价": round(r["avg_px"], 2),
            "建议防守位": def_px,
            "第一止盈位": tp1_px,
            "选股理由": (
                f"竞价+{r['open_pct']:.2f}%[{th}·{th_cnt}只抱团]｜"
                f"筹码{s_chip:.0f}+股性{s_gene:.0f}+资金{s_fund:.0f}+板块{s_sec:.0f}"
                + (f"-扣分{pen:.0f}" if pen > 0 else "")
                + f"｜阴套{bear_ov20:.0f}%/位{pos60:.0f}%/Z={stretch_z:+.2f}/昨日{prev_ret:+.1f}%"
            ),
        })

    out_df = pd.DataFrame(scored_rows)
    return {
        "ok": True,
        "captured_at": now_dt.strftime("%H:%M:%S"),
        "is_in_auction": is_in_auction,
        "df": out_df,
        "sector_summary": sector_summary,
    }

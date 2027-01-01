"""live-trading-copilot 随附 0 积分全维盘中战情采集器.

一键采齐 7 维真实数据（绝不编造数字）：
1. 第一层大盘实时时钟 + 上证支撑/压力破位 + 全市场情绪先锋 + 盘前策略板块锚定实时兑现核验
2. 第二层 16 大主线实时板块体温（🔥强共振 / ⚪中性 / ❄️偏弱仅标不扣分）
3. 集合竞价涨幅 Top 20（策略打分 + 资金量 + 板块抢筹聚合）
4. 全候选池实时重排（模式一主榜 / 📈大N拐头雷达 / 🏛️大市值中军 / 🐉妖股弱转强，支持 --eod-live-bar 尾盘准日K与 --exclude-large 去大中军）
5. 全主板实时异动池（⚡瞬时火箭点火 / 🌊深水V反反核）
6. 个人盯盘队列（SQLite live_watch_queue）实时盘口、埋伏特权标记与 AI 锚点
7. 个人持仓 / 指定关注股（--focus）的 1 分钟分时轨迹画像（近5m/15m涨跌、距高回落、是否下杀接飞刀、反T偏离度）
"""

from __future__ import annotations

import argparse
from datetime import datetime
import sys
from pathlib import Path
from typing import Any

# 确保仓库根目录在 sys.path 中
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import duckdb
import numpy as np
import pandas as pd

from config import BASE_DIR
from ai.sentiment_anchor_engine import (
    evaluate_anchors_and_sentiment_live,
    extract_news_bullish_themes,
    fetch_daily_news_brief,
    load_premarket_plan,
)
from data_provider.supplement_fetcher import (
    fetch_tencent_intraday_profiles,
    fetch_tencent_realtime_snapshots,
)
from monitor.auction_top20 import scan_auction_top20_scored
from monitor.intraday_anomaly_radar import scan_mainboard_anomalies
from monitor.sector_clock import (
    compute_dynamic_sector_clock,
    overlay_live_market_clock,
    run_unified_mode1_screener,
)
from monitor.top8_funnel_engine import run_inner_top8_tick, run_outer_funnel_step
from monitor.watchlist_bus import list_watch_radar_live


def _norm_sym(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    if "." not in s and s.isdigit() and 1 <= len(s) <= 6:
        s = s.zfill(6)
        return f"{s}.SH" if s.startswith(("6", "5")) else f"{s}.SZ"
    return s


def _load_hist_kline_structure(symbols: list[str]) -> dict[str, dict[str, Any]]:
    """从本地 CNEquity 数据湖批量提取每只重点股的历史 K 线关键结构锚点（均线/高低压支/起爆阳底/筹码POC/ATR14/近5日K线）."""
    if not symbols:
        return {}
    lake = BASE_DIR / "data" / "cnequity-all"
    if not lake.exists():
        return {}
    bars_glob = (lake / "staging/daily_bars/**/*.parquet").as_posix()
    sym_sql = ",".join(repr(s) for s in sorted(set(symbols)))
    try:
        con = duckdb.connect()
        bdf = con.execute(f"""
            SELECT symbol, CAST(trade_date AS VARCHAR) AS dt,
                   CAST(open AS DOUBLE) AS open, CAST(high AS DOUBLE) AS high,
                   CAST(low AS DOUBLE) AS low, CAST(close AS DOUBLE) AS close,
                   CAST(amount AS DOUBLE) AS amount
            FROM read_parquet('{bars_glob}', hive_partitioning=true)
            WHERE symbol IN ({sym_sql})
              AND trade_date >= CURRENT_DATE - INTERVAL 140 DAY
              AND close > 0 AND amount > 0
            QUALIFY row_number() OVER (PARTITION BY symbol, trade_date ORDER BY amount DESC) = 1
            ORDER BY symbol, trade_date
        """).df()
    except Exception:
        return {}

    out: dict[str, dict[str, Any]] = {}
    for sym, g in bdf.groupby("symbol", sort=False):
        if len(g) < 15:
            continue
        o = g["open"].values
        h = g["high"].values
        l = g["low"].values
        c = g["close"].values
        amt = g["amount"].values / 1e8
        dts = g["dt"].values
        n = len(c)

        pre = np.roll(c, 1)
        pre[0] = c[0]
        rets = (c / np.maximum(pre, 1e-6) - 1.0) * 100.0
        tr = np.maximum(h - l, np.maximum(np.abs(h - pre), np.abs(l - pre)))
        atr14 = float(np.mean(tr[-14:]))
        atr14_pct = atr14 / max(float(c[-1]), 1e-6) * 100.0

        ma5 = float(np.mean(c[-5:]))
        ma10 = float(np.mean(c[-10:]))
        ma20 = float(np.mean(c[-20:])) if n >= 20 else ma10
        ma60 = float(np.mean(c[-60:])) if n >= 60 else ma20
        ma5_slope = (ma5 / float(np.mean(c[-8:-3])) - 1.0) * 100.0 if n >= 8 else 0.0
        ma20_slope = (ma20 / float(np.mean(c[-23:-3])) - 1.0) * 100.0 if n >= 23 else 0.0

        h5, l5 = float(np.max(h[-5:])), float(np.min(l[-5:]))
        h10, l10 = float(np.max(h[-10:])), float(np.min(l[-10:]))
        h20, l20 = float(np.max(h[-20:])) if n >= 20 else h10, float(np.min(l[-20:])) if n >= 20 else l10
        h60, l60 = float(np.max(h[-60:])) if n >= 60 else h20, float(np.min(l[-60:])) if n >= 60 else l20

        # 近 20 日成交额加权筹码重心（POC 近似值）
        win20_mid = (h[-20:] + l[-20:] + 2.0 * c[-20:]) / 4.0 if n >= 20 else (h + l + 2.0 * c) / 4.0
        win20_amt = amt[-20:] if n >= 20 else amt
        poc20 = float(np.sum(win20_mid * win20_amt) / max(float(np.sum(win20_amt)), 1e-6))

        # 近 15 日最近一根放量起爆阳线 / 涨停板（主力成本防线）
        amt20 = max(float(np.mean(amt[-20:])), 0.05)
        ign_dt, ign_open, ign_mid, ign_high = "", 0.0, 0.0, 0.0
        for k in range(n - 1, max(0, n - 16), -1):
            is_zt_k = c[k] >= round(pre[k] * 1.10, 2) - 0.005
            is_big_yang = c[k] > o[k] and rets[k] >= 4.5 and amt[k] >= amt20 * 1.4
            if is_zt_k or is_big_yang:
                ign_dt = str(dts[k])[-5:]
                ign_open = float(o[k])
                ign_mid = float((o[k] + c[k]) / 2.0)
                ign_high = float(h[k])
                break

        # 近 7 日放量长阴压制位
        dump_hi = 0.0
        for k in range(max(1, n - 7), n):
            if (rets[k] <= -4.5 and c[k] < o[k] and amt[k] >= amt20 * 1.4) or (rets[k] <= -6.5):
                dump_hi = max(dump_hi, float(h[k]))

        # 近 5 日简明 K 线走势串（日期:涨跌%/量额）
        recent5 = [
            f"{str(dts[k])[-5:]}({rets[k]:+.1f}%/{amt[k]:.1f}亿)"
            for k in range(max(0, n - 5), n)
        ]

        out[str(sym)] = {
            "ma5": round(ma5, 2),
            "ma10": round(ma10, 2),
            "ma20": round(ma20, 2),
            "ma60": round(ma60, 2),
            "ma5_slope": round(ma5_slope, 2),
            "ma20_slope": round(ma20_slope, 2),
            "atr14": round(atr14, 2),
            "atr14_pct": round(atr14_pct, 2),
            "h5": round(h5, 2),
            "l5": round(l5, 2),
            "h10": round(h10, 2),
            "l10": round(l10, 2),
            "h20": round(h20, 2),
            "l20": round(l20, 2),
            "h60": round(h60, 2),
            "l60": round(l60, 2),
            "poc20": round(poc20, 2),
            "ign_dt": ign_dt,
            "ign_open": round(ign_open, 2),
            "ign_mid": round(ign_mid, 2),
            "ign_high": round(ign_high, 2),
            "dump_hi": round(dump_hi, 2),
            "recent5_str": " → ".join(recent5),
        }
    return out


def _print_table(df: pd.DataFrame, cols: list[str], max_rows: int = 10) -> None:
    if df is None or df.empty:
        print("  (空)")
        return
    use_cols = [c for c in cols if c in df.columns]
    if not use_cols:
        print("  (无匹配列)")
        return
    print(df[use_cols].head(max_rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="live-trading-copilot 0积分全维实时盘面采集器")
    parser.add_argument("--top-n", type=int, default=20, help="模式一主榜条数（默认20）")
    parser.add_argument("--exclude-large", action="store_true", help="去掉 >=300亿 大中军重排")
    parser.add_argument("--eod-live-bar", action="store_true", help="尾盘准日K模式（拼接全主板今日实时行情重算）")
    parser.add_argument("--focus", type=str, default="", help="额外重点盯盘/持仓代码，逗号分隔如 603000,003040")
    parser.add_argument("--skip-auction", action="store_true", help="跳过集合竞价Top20扫描以进一步提速")
    parser.add_argument("--top8-outer", action="store_true", help="仅跑外圈全母池(60~90只)优胜劣汰锁定Top8靶心+实盘持仓置顶")
    parser.add_argument("--top8-tick", action="store_true", help="仅跑内圈Top8+实盘持仓极速高频盯盘(~0.3s)")
    parser.add_argument("--quote-source", type=str, default="tencent", choices=["tencent", "tdx"])
    args = parser.parse_args()

    # 专享双频 Top 8 极速模式（供盘中 20s / 60s 哨兵直接调用）
    if args.top8_outer or args.top8_tick:
        res = (
            run_outer_funnel_step(quote_source=args.quote_source, exclude_large=args.exclude_large)
            if args.top8_outer
            else run_inner_top8_tick()
        )
        print(
            f"=== 🎯 TOP8 DYNAMIC FUNNEL ({res.get('mode')}) {res.get('captured_at')} "
            f"· 耗时 {res.get('elapsed_s')}s | {res.get('phase_label')} ==="
        )
        print(
            f"  母池:{res.get('mother_count', '-')} | ⚓起飞锚定:{res.get('anchor_count', 0)} | "
            f"⏳放量异动等回踩:{res.get('pulse_watch_count', 0)} | 🔻已淘汰:{res.get('eliminated_count', 0)}"
        )
        if res.get("alerts"):
            print("\n🚨 [触发动作建议]")
            for al in res["alerts"]:
                print(f"  * {al}")
        print("\n[🛡️ 实盘持仓独立置顶监控（不占 Top 8 名额）]")
        _print_table(
            res.get("holdings_df", pd.DataFrame()),
            ["动作建议", "symbol", "名称", "现价", "涨跌(%)", "分时均价", "偏均(%)", "成本价", "浮盈(%)", "防守位", "目标位", "成交额(亿)"],
            max_rows=10,
        )
        print("\n[🎯 恒定 Top 8 新机会高频靶心（≤8只 · 同板块限2席 · 放量异动等回踩）]")
        _print_table(
            res.get("top8_df", pd.DataFrame()),
            ["信号状态", "战斗力分", "在位保护", "symbol", "名称", "主线板块", "锚定协同", "现价", "涨跌(%)", "分时均价", "偏均(%)", "实时量比", "防守位", "成交额(亿)"],
            max_rows=8,
        )
        adf = res.get("anchor_df", pd.DataFrame())
        if isinstance(adf, pd.DataFrame) and not adf.empty:
            print("\n[⚓ 起飞锚定栏（已封板/涨≥6.8% 不追高，仅用于协同激活同板块高分辨识度）]")
            _print_table(adf, ["symbol", "name", "theme", "pct", "amt_yi"], max_rows=10)
        if res.get("new_events"):
            print("\n[🔄 本轮优胜劣汰变动]")
            for ev in res["new_events"]:
                print(f"  {ev}")
        return

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"================ 📡 LIVE TRADING COPILOT SNAPSHOT ({now_str}) ================")

    # 1. 第一层大盘实时时钟 + 盘前策略锚定/支撑/情绪先锋核验
    clk = overlay_live_market_clock(compute_dynamic_sector_clock())
    live_ov = clk.get("live_overlay") or {}
    print("\n[1] 🚦 第一层大盘与仓位总闸")
    if live_ov:
        print(
            f"  实时总闸: {live_ov.get('live_gate')} | 阶段: {live_ov.get('phase_tag')} ({live_ov.get('captured_at')}) | "
            f"风格: {live_ov.get('live_style')} (双创vs300 {live_ov.get('sc_vs_300', 0):+.2f}%)"
        )
        print(
            f"  情绪广度: 涨停 {live_ov.get('zt_live', 0)} / 跌停 {live_ov.get('dt_live', 0)} | "
            f"实时领涨行业: {', '.join(live_ov.get('live_top_inds') or []) or '-'}"
        )
        print(f"  大盘明细: {live_ov.get('detail', '')}")
    else:
        print(
            f"  日线湖总闸 ({clk.get('as_of_date')}): {clk.get('gate_label')} | 得分 {clk.get('mkt_score')} | "
            f"允许槽位 {clk.get('allowed_slots')} | 风格 {clk.get('style_compass')}"
        )

    plan = load_premarket_plan()
    ev_res: dict[str, Any] = {}
    try:
        raw_n = fetch_daily_news_brief()
        news_ana = extract_news_bullish_themes(raw_n, use_ai=False) if raw_n.get("ok") else {}
        ev_res = evaluate_anchors_and_sentiment_live(plan=plan, news_analysis=news_ana, simulate_prev_close=False)
    except Exception as exc:
        print(f"  (盘前锚定核验跳过: {exc})")

    ma = ev_res.get("market_anchor_eval") or {}
    if ma:
        pio = ma.get("pioneer") or {}
        print(
            f"  上证锚定: {ma.get('index_status', '-')} ({ma.get('index_pct', 0):+.2f}%) | "
            f"支撑 {ma.get('supports')} / 压力 {ma.get('resistances')} | "
            f"温度 {ma.get('premarket_temp', '-')}° | 情绪先锋 {pio.get('name', '-')} {pio.get('status', '')}"
        )
    sec_eval_df: pd.DataFrame = ev_res.get("sector_eval_df", pd.DataFrame())
    if isinstance(sec_eval_df, pd.DataFrame) and not sec_eval_df.empty:
        print("\n[2] 🎯 盘前板块锚定实时兑现核验")
        vis_cols = [c for c in sec_eval_df.columns if not str(c).startswith("_")]
        _print_table(sec_eval_df, vis_cols[:6], max_rows=10)

    # 2. 模式一全 4 池实时重排（含板块体温 + 强共振 / 偏弱主线）
    m1 = run_unified_mode1_screener(
        quote_source=args.quote_source,
        top_n=args.top_n,
        max_dragon=25,
        max_bign_radar=20,
        max_large_cap=10,
        exclude_large_from_main=args.exclude_large,
        use_live_bar=args.eod_live_bar,
    )
    print("\n[3] 🧭 第二层 16 大主线实时板块体温 & 模式一状态")
    print(
        f"  基准日: {m1.get('as_of_date')} | 实时验真: {m1.get('is_live_session')} | "
        f"尾盘准日K: {m1.get('live_bar_applied')} {m1.get('live_bar_note') or ''}"
    )
    print(f"  🔥 强共振加分主线: {', '.join(m1.get('live_resonating_themes') or []) or '暂无'}")
    print(f"  ❄️ 偏弱主线(仅标不扣分): {', '.join(m1.get('live_weak_themes') or []) or '暂无'}")
    print(f"  💎 4维左侧板块冰点: {', '.join(m1.get('left_4d_themes') or []) or '暂无'}")

    print(f"\n[4A] 🌟 模式一主榜优序 Top ({len(m1.get('df', []))})")
    _print_table(
        m1.get("df", pd.DataFrame()),
        ["类型标签", "板块体温", "盘中验真", "综合分", "symbol", "name", "总市值(亿)", "主线板块", "现价", "涨跌(%)", "分时均价", "建议防守位", "第一止盈位"],
        max_rows=args.top_n,
    )

    print(f"\n[4B] 📈 自适应大N拐头雷达池 ({len(m1.get('bign_radar_df', []))})")
    _print_table(
        m1.get("bign_radar_df", pd.DataFrame()),
        ["分层", "板块体温", "大N评分", "盘中承接状态", "symbol", "name", "主线板块", "首阳拐头", "现价", "涨跌(%)", "分时均价", "建议防守位"],
        max_rows=20,
    )

    print(f"\n[4C] 🐉 妖股弱转强观察池 ({len(m1.get('dragon_df', []))})")
    _print_table(
        m1.get("dragon_df", pd.DataFrame()),
        ["执行指令", "板块体温", "竞价核验状态", "symbol", "name", "主线板块", "开盘(%)", "现价", "涨跌(%)", "建议防守位"],
        max_rows=25,
    )

    # 3. 集合竞价涨幅 Top 20（策略打分版）
    if not args.skip_auction:
        auc = scan_auction_top20_scored(top_n=20, quote_source=args.quote_source, exclude_limit_up=False)
        print(f"\n[5] 🌅 集合竞价涨幅 Top 20（策略打分 · 快照 {auc.get('captured_at', '-')}）")
        if auc.get("ok"):
            ss = auc.get("sector_summary") or []
            if ss:
                print("  板块抢筹聚合: " + " | ".join(f"{x['主线板块']}({x['入榜家数']}只/均开{x['竞价均涨(%)']:+.1f}%/资金{x['合计资金(亿)']:.1f}亿)" for x in ss[:5]))
            _print_table(
                auc.get("df", pd.DataFrame()),
                ["竞价排名", "策略评分", "策略归类", "symbol", "name", "竞价涨幅(%)", "现价", "实时涨跌(%)", "资金量", "主线板块", "板块聚合", "风险提示"],
                max_rows=12,
            )

    # 4. 全主板实时异动池
    anom = scan_mainboard_anomalies(min_amt_yi=0.8, min_speed_pct=1.2, exclude_limit_up=True, max_per_type=6)
    print("\n[6] 🚨 全主板实时异动池（火箭点火 / 深水V反 / 放量异动）")
    if anom.get("ok"):
        _print_table(
            anom.get("df", pd.DataFrame()),
            ["异动类型", "symbol", "name", "所属板块", "现价", "涨跌(%)", "回踩买点", "建议防守位", "异动摘要"],
            max_rows=8,
        )

    # 5. 个人盯盘队列 + 重点持仓 1 分钟分时轨迹画像
    watch_df, watch_alerts = list_watch_radar_live(desktop_notify=False, quote_source=args.quote_source)
    print(f"\n[7] 🛡️ 个人 AI 盯盘池与持仓实时诊断 ({len(watch_df)} 只)")
    if watch_alerts:
        for al in watch_alerts[:6]:
            print(f"  ⚠️ 触发告警: {al.get('message')}")
    _print_table(
        watch_df,
        ["代码", "名称", "埋伏特权", "持仓状态", "参考成本", "浮盈(%)", "所属板块", "现价", "涨跌(%)", "分时均价", "相对均价(%)", "AI动态买点", "AI动态防守", "AI动态止盈", "盘口触发"],
        max_rows=15,
    )

    focus_syms = [_norm_sym(x) for x in args.focus.split(",") if _norm_sym(x)]
    if not watch_df.empty and "代码" in watch_df.columns:
        for s in watch_df["代码"].tolist():
            ns = _norm_sym(s)
            if ns and ns not in focus_syms:
                focus_syms.append(ns)
    # 顺带自动把模式一主榜前 3 与大N雷达前 2 纳入结构锚点，方便直接给候选靶心定 6 大精准点位
    for _df_extra, _lim in [(m1.get("df"), 3), (m1.get("bign_radar_df"), 2)]:
        if isinstance(_df_extra, pd.DataFrame) and not _df_extra.empty and "symbol" in _df_extra.columns:
            for s in _df_extra["symbol"].head(_lim).tolist():
                ns = _norm_sym(s)
                if ns and ns not in focus_syms:
                    focus_syms.append(ns)

    if focus_syms:
        print(f"\n[8] 📐 重点股/持仓/核心靶心：历史 K 线结构锚点 × 1 分钟分时均线定点位数据包 ({len(focus_syms)} 只)")
        snaps_f = fetch_tencent_realtime_snapshots(focus_syms[:16])
        profs_f = fetch_tencent_intraday_profiles(focus_syms[:16])
        kstruct_f = _load_hist_kline_structure(focus_syms[:16])
        for s in focus_syms[:16]:
            sp = snaps_f.get(s) or {}
            pf = profs_f.get(s) or {}
            ks = kstruct_f.get(s) or {}
            np_v = float(sp.get("Now", 0) or 0)
            pc_v = float(sp.get("LastClose", 0) or 0)
            op_v = float(sp.get("Open", 0) or np_v)
            hi_v = float(sp.get("Max", 0) or np_v)
            lo_v = float(sp.get("Min", 0) or np_v)
            av_v = float(sp.get("Average", 0) or np_v)
            pct_v = (np_v / pc_v - 1.0) * 100.0 if (np_v > 0 and pc_v > 0) else 0.0
            vw_v = (np_v / av_v - 1.0) * 100.0 if (np_v > 0 and av_v > 0) else 0.0
            knife = "🚨下杀勿接飞刀" if pf.get("is_falling_knife") else "✅无单边急跌"
            print(
                f"  ■ {s} | 现价 {np_v:.2f} ({pct_v:+.2f}%) | 开/高/低 {op_v:.2f}/{hi_v:.2f}/{lo_v:.2f} | "
                f"分时均价VWAP {av_v:.2f} (偏离 {vw_v:+.2f}%) | {knife}"
            )
            if ks:
                ign_s = f"起爆阳({ks['ign_dt']})底{ks['ign_open']:.2f}/半{ks['ign_mid']:.2f}/顶{ks['ign_high']:.2f}" if ks.get("ign_open", 0) > 0 else "近15日无起爆阳"
                dump_s = f" | ⚠️7日巨阴压制{ks['dump_hi']:.2f}" if ks.get("dump_hi", 0) > 0 else ""
                print(
                    f"      历史均线: MA5={ks['ma5']:.2f}(斜{ks['ma5_slope']:+.1f}%) / MA10={ks['ma10']:.2f} / "
                    f"MA20={ks['ma20']:.2f}(斜{ks['ma20_slope']:+.1f}%) / MA60={ks['ma60']:.2f} | ATR14={ks['atr14']:.2f}({ks['atr14_pct']:.1f}%)"
                )
                print(
                    f"      关键压支: 20日筹码重心POC={ks['poc20']:.2f} | 压(H5/H10/H20/H60)={ks['h5']:.2f}/{ks['h10']:.2f}/{ks['h20']:.2f}/{ks['h60']:.2f} | "
                    f"支(L5/L10/L20)={ks['l5']:.2f}/{ks['l10']:.2f}/{ks['l20']:.2f} | {ign_s}{dump_s}"
                )
                print(f"      近5日K线: {ks['recent5_str']}")
            print(
                f"      分时轨迹: 近5m {float(pf.get('recent_5m_pct', 0) or 0):+.2f}% / 近15m {float(pf.get('recent_15m_pct', 0) or 0):+.2f}% | "
                f"距低反弹 +{float(pf.get('rebound_from_low_pct', 0) or 0):.2f}% | 1m: {pf.get('recent_bars_tail', '-')}"
            )

    print("\n================ ✅ SNAPSHOT DONE ================")


if __name__ == "__main__":
    main()

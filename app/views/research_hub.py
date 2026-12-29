"""工作区一：🔬 量化研究板块（时光机历史回测选股 + 10年数据湖极速回测 + 一键发布策略到选股中心）."""

from __future__ import annotations

from datetime import date, datetime
import json
import random
import time

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from quant.factor_lab import load_factor_catalog, run_factor_xray_audit, update_factor_status
from quant.historical_screener import (
    get_available_trade_dates,
    load_time_machine_kline,
    run_historical_time_machine,
)
from quant.strategy_registry import (
    list_published_strategies,
    publish_strategy,
    run_10yr_fast_backtest,
)


def _render_time_machine_kline(
    symbol: str,
    name: str,
    as_of_date: str,
    buy_price: float = 0.0,
    defense_price: float = 0.0,
    target_price: float = 0.0,
    pre_days: int = 60,
    post_days: int = 20,
) -> None:
    """ECharts 时光机复盘 K 线：用醒目竖线标记「📍 选股日 T」，左侧为选股时可见历史，右侧为选股后真实走势."""
    res = load_time_machine_kline(symbol=symbol, as_of_date=as_of_date, pre_days=pre_days, post_days=post_days)
    if not res.get("ok"):
        st.info(res.get("error") or "暂无历史K线")
        return

    df: pd.DataFrame = res["df"]
    sig_dt: str = res["signal_date"]

    def _clean(series: pd.Series, nd: int = 3) -> list:
        return [None if pd.isna(v) else round(float(v), nd) for v in series.tolist()]

    payload = {
        "dates": df["dt"].astype(str).tolist(),
        "open": _clean(df["open"], 3),
        "close": _clean(df["close"], 3),
        "low": _clean(df["low"], 3),
        "high": _clean(df["high"], 3),
        "amt": _clean(df["amt_yi"], 2),
        "chg": _clean(df["chg"], 5),
        "ma": {
            "5": _clean(df["ma5"], 3),
            "10": _clean(df["ma10"], 3),
            "20": _clean(df["ma20"], 3),
            "60": _clean(df["ma60"], 3),
        },
        "signalDate": sig_dt,
        "anchors": {
            "buy": round(float(buy_price), 2) if buy_price and buy_price > 0 else None,
            "defense": round(float(defense_price), 2) if defense_price and defense_price > 0 else None,
            "target": round(float(target_price), 2) if target_price and target_price > 0 else None,
        },
    }
    chart_id = f"tm_kline_{symbol.replace('.', '_')}_{int(time.time() * 1000) % 100000}"
    data_json = json.dumps(payload, ensure_ascii=False)

    html = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8" />
      <script src="/app/static/echarts.min.js" onerror="var s=document.createElement('script');s.src='https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js';document.head.appendChild(s);"></script>
      <style>
        html, body {{ margin: 0; padding: 0; background: transparent; font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif; }}
        .hdr {{ display: flex; justify-content: space-between; align-items: baseline; padding: 2px 6px 4px 6px; font-size: 13px; color: #334155; }}
        .hdr b {{ font-size: 14px; color: #0f172a; }}
        .hdr .hint {{ font-size: 11px; color: #64748b; }}
        #{chart_id} {{ width: 100%; height: 470px; }}
      </style>
    </head>
    <body>
      <div class="hdr">
        <div><b>{name} ({symbol})</b> · 时光机复盘 K 线（📍 竖线左=选股日 {sig_dt} 前历史 / 右=后续真实走势）</div>
        <div class="hint">以 {sig_dt} 价格为锚相对复权 · 拖拽滑条或按住 Ctrl+滚轮缩放</div>
      </div>
      <div id="{chart_id}"></div>
      <script>
        (function init() {{
          if (!window.echarts) {{ setTimeout(init, 60); return; }}
          const d = {data_json};
          const rise = "#ef4444", fall = "#16a34a";
          const maColors = ["#8b8f98", "#d4a017", "#a855f7", "#3b82f6"];
          const maKeys = ["5", "10", "20", "60"];
          const fmtP = (x) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : (Math.abs(x) < 10 ? x.toFixed(3) : x.toFixed(2));
          const fmtAmt = (x) => (x === null || x === undefined) ? "—" : (x >= 1 ? x.toFixed(2) + "亿" : (x * 10000).toFixed(0) + "万");
          const fmtChg = (x) => (x === null || x === undefined) ? "—" : ((x > 0 ? "+" : "") + (x * 100).toFixed(2) + "%");
          const barRises = (i) => {{
            const o = d.open[i], c = d.close[i];
            if (o === null || c === null) return (d.chg[i] || 0) >= 0;
            return c === o ? (d.chg[i] || 0) >= 0 : c > o;
          }};

          const candles = d.dates.map((_, i) => [d.open[i], d.close[i], d.low[i], d.high[i]]);
          const markLines = [];
          if (d.signalDate) {{
            markLines.push({{
              xAxis: d.signalDate,
              name: "选股日",
              lineStyle: {{ color: "#7c3aed", type: "dashed", width: 1.8 }},
              label: {{ formatter: "📍选股日 " + d.signalDate, color: "#7c3aed", fontWeight: "bold", fontSize: 11, position: "insideEndTop" }}
            }});
          }}
          if (d.anchors.buy) markLines.push({{ yAxis: d.anchors.buy, name: "买点", lineStyle: {{ color: "#2563eb", type: "dashed", width: 1.2 }}, label: {{ formatter: "买点 " + fmtP(d.anchors.buy), color: "#2563eb", fontSize: 11, position: "insideEndTop" }} }});
          if (d.anchors.defense) markLines.push({{ yAxis: d.anchors.defense, name: "防守", lineStyle: {{ color: "#16a34a", type: "dashed", width: 1.2 }}, label: {{ formatter: "防守 " + fmtP(d.anchors.defense), color: "#16a34a", fontSize: 11, position: "insideEndBottom" }} }});
          if (d.anchors.target) markLines.push({{ yAxis: d.anchors.target, name: "止盈", lineStyle: {{ color: "#d97706", type: "dashed", width: 1.2 }}, label: {{ formatter: "止盈 " + fmtP(d.anchors.target), color: "#d97706", fontSize: 11, position: "insideEndTop" }} }});

          const sigIdx = d.dates.indexOf(d.signalDate);
          const markArea = (sigIdx >= 0 && sigIdx < d.dates.length - 1) ? {{
            silent: true,
            itemStyle: {{ color: "rgba(124, 58, 237, 0.05)" }},
            data: [[{{ xAxis: d.dates[sigIdx] }}, {{ xAxis: d.dates[d.dates.length - 1] }}]]
          }} : undefined;

          const series = [
            {{
              name: "K 线", type: "candlestick", data: candles, barMaxWidth: 14,
              itemStyle: {{ color: rise, color0: fall, borderColor: rise, borderColor0: fall }},
              markLine: markLines.length ? {{ symbol: ["none", "none"], silent: true, data: markLines }} : undefined,
              markArea,
            }},
            ...maKeys.map((k, idx) => ({{
              name: "MA" + k, type: "line", data: d.ma[k], showSymbol: false, smooth: false,
              lineStyle: {{ width: 1.2, color: maColors[idx] }}, itemStyle: {{ color: maColors[idx] }},
            }})),
            {{
              name: "成交额", type: "bar", xAxisIndex: 1, yAxisIndex: 1, barMaxWidth: 14,
              data: d.amt.map((v, i) => ({{ value: v, itemStyle: {{ color: barRises(i) ? rise : fall, opacity: 0.72 }} }})),
            }},
          ];

          const row = (k, val, color) =>
            '<div style="display:flex;justify-content:space-between;gap:18px;line-height:1.55"><span style="opacity:.68">' + k +
            '</span><span style="font-variant-numeric:tabular-nums;font-weight:500' + (color ? ';color:' + color : '') + '">' + val + '</span></div>';

          const chart = echarts.init(document.getElementById("{chart_id}"));
          chart.setOption({{
            animation: false,
            legend: {{ top: 0, left: 6, itemWidth: 14, itemHeight: 2, textStyle: {{ color: "#475569", fontSize: 11 }}, data: maKeys.map((k) => "MA" + k) }},
            axisPointer: {{ link: [{{ xAxisIndex: "all" }}], label: {{ backgroundColor: "#1e293b", color: "#f8fafc", fontSize: 11 }} }},
            tooltip: {{
              trigger: "axis", axisPointer: {{ type: "cross" }},
              backgroundColor: "rgba(255,255,255,0.96)", borderColor: "#cbd5e1", borderWidth: 1,
              textStyle: {{ color: "#0f172a", fontSize: 12 }},
              formatter: (params) => {{
                const first = Array.isArray(params) ? params[0] : params;
                const i = first && typeof first.dataIndex === "number" ? first.dataIndex : -1;
                if (i < 0 || i >= d.dates.length) return "";
                const tone = (d.chg[i] || 0) > 0 ? rise : (d.chg[i] || 0) < 0 ? fall : "#0f172a";
                const tag = (d.dates[i] === d.signalDate) ? "  📍选股日" : ((sigIdx >= 0 && i > sigIdx) ? ("  (T+" + (i - sigIdx) + ")") : "");
                return [
                  '<div style="font-weight:600;margin-bottom:4px;border-bottom:1px solid #e2e8f0;padding-bottom:3px">' + d.dates[i] + tag + '</div>',
                  row("开盘", fmtP(d.open[i])), row("最高", fmtP(d.high[i])),
                  row("最低", fmtP(d.low[i])), row("收盘", fmtP(d.close[i]), tone),
                  row("涨跌幅", fmtChg(d.chg[i]), tone),
                  row("成交额", fmtAmt(d.amt[i])),
                  ...maKeys.map((k, idx) => row("MA" + k, fmtP(d.ma[k][i]), maColors[idx])),
                ].join("");
              }},
            }},
            grid: [
              {{ left: 58, right: 16, top: 28, height: "56%" }},
              {{ left: 58, right: 16, top: "71%", height: "15%" }},
            ],
            xAxis: [
              {{ type: "category", data: d.dates, boundaryGap: true, axisLine: {{ lineStyle: {{ color: "#cbd5e1" }} }}, axisTick: {{ show: false }}, axisLabel: {{ show: false }}, splitLine: {{ show: false }} }},
              {{ type: "category", gridIndex: 1, data: d.dates, boundaryGap: true, axisLine: {{ lineStyle: {{ color: "#cbd5e1" }} }}, axisTick: {{ show: false }}, axisLabel: {{ color: "#64748b", fontSize: 11 }}, splitLine: {{ show: false }} }},
            ],
            yAxis: [
              {{ type: "value", scale: true, axisLabel: {{ color: "#64748b", fontSize: 11, formatter: (x) => fmtP(x) }}, axisLine: {{ show: false }}, splitLine: {{ lineStyle: {{ color: "#f1f5f9" }} }} }},
              {{ type: "value", gridIndex: 1, splitNumber: 2, axisLabel: {{ color: "#64748b", fontSize: 11, formatter: (x) => fmtAmt(x) }}, axisLine: {{ show: false }}, splitLine: {{ lineStyle: {{ color: "#f1f5f9" }} }} }},
            ],
            dataZoom: [
              {{ type: "inside", xAxisIndex: [0, 1], startValue: 0, endValue: d.dates.length - 1, zoomOnMouseWheel: "ctrl", moveOnMouseWheel: false }},
              {{ type: "slider", xAxisIndex: [0, 1], startValue: 0, endValue: d.dates.length - 1, height: 18, bottom: 6, borderColor: "#cbd5e1", textStyle: {{ color: "#64748b" }} }},
            ],
            series,
          }});
          window.addEventListener("resize", () => chart.resize());
        }})();
      </script>
    </body>
    </html>
    """
    components.html(html, height=505, scrolling=False)


def _render_time_machine_tab() -> None:
    """Tab 1：⏪ 历史任意时间点回测选股（时光机，严格无未来函数）."""
    st.subheader("⏪ 历史任意时间点回测选股（时光机 · 严格零未来函数）")
    st.caption(
        "🛡️ **无未来函数硬隔离**：选股阶段只读取 `≤ 选股日 T` 的历史行情、历史行业成分与当时已知解禁排期，绝不引用今日概念缓存或任何 `> T` 的数据；"
        "选出名单锁定后，再独立开卷核对 `T+1 ~ T+5` 复权真实收益（自动排除一字涨停买不进的情况）。"
    )

    trade_dates = get_available_trade_dates()
    if not trade_dates:
        st.error("本地 CNEquity 数据湖未就绪，无法使用历史回测选股。")
        return

    min_d = datetime.strptime(trade_dates[min(260, len(trade_dates) - 1)], "%Y-%m-%d").date()
    max_d = datetime.strptime(trade_dates[-1], "%Y-%m-%d").date()
    default_d = datetime.strptime(trade_dates[max(0, len(trade_dates) - 8)], "%Y-%m-%d").date()

    if "tm_pick_date" not in st.session_state:
        st.session_state["tm_pick_date"] = default_d

    # 快捷市况日期 & 随机盲测按钮
    q1, q2, q3, q4, q5 = st.columns([1.2, 1.2, 1.2, 1.2, 1.3])
    if q1.button("🔥 2024-09-24 放量启动", width="stretch", key="tm_q_240924"):
        st.session_state["tm_pick_date"] = date(2024, 9, 24)
        st.rerun()
    if q2.button("❄️ 2025-04-08 冰点反抽", width="stretch", key="tm_q_250408"):
        st.session_state["tm_pick_date"] = date(2025, 4, 8)
        st.rerun()
    if q3.button("🔄 2025-11-18 震荡轮动", width="stretch", key="tm_q_251118"):
        st.session_state["tm_pick_date"] = date(2025, 11, 18)
        st.rerun()
    if q4.button("📅 最近完整验证日", width="stretch", key="tm_q_recent"):
        st.session_state["tm_pick_date"] = default_d
        st.rerun()
    if q5.button("🎲 随机抽一天盲测", width="stretch", key="tm_q_random"):
        # 从近 3 年且至少留有 6 个后续交易日的日期中随机抽签
        pool = [d for d in trade_dates[:-6] if d >= "2023-01-01"] or trade_dates[:-6]
        if pool:
            st.session_state["tm_pick_date"] = datetime.strptime(random.choice(pool), "%Y-%m-%d").date()
            st.rerun()

    # 核心参数栏
    strategies = list_published_strategies(only_enabled=True)
    mode_options = [
        "🌟 新版模式一 V2（日K优序 Top 8 · 威科夫洗盘 + 🐉妖股弱转强 · 实盘同款）",
        "🎯 旧版 V2.6 三层分池（含早盘动态进攻 · 对照保留）",
    ] + [f"📦 单策略：{s['name']}" for s in strategies]
    label_to_sid = {f"📦 单策略：{s['name']}": s["strategy_id"] for s in strategies}

    c1, c2, c3, c4, c5, c6 = st.columns([1.05, 1.95, 1.05, 0.75, 0.80, 1.00])
    picked_date = c1.date_input(
        "选择历史日期 (T日)",
        min_value=min_d,
        max_value=max_d,
        key="tm_pick_date",
        help="若选到周末/节假日，将自动对齐到前一个有效交易日",
    )
    picked_mode_lbl = c2.selectbox("选择回测策略", options=mode_options, index=0, key="tm_mode_sel")
    buy_opt = c3.selectbox(
        "模拟买入基准",
        options=["T日尾盘收盘买入", "T+1日开盘竞价买入"],
        index=0,
        key="tm_buy_mode",
        help="尾盘选股推荐「T日尾盘收盘买入」；盘后选股次日买推荐「T+1日开盘竞价买入」",
    )
    cost_pct = c4.number_input("双边费率(%)", min_value=0.0, max_value=1.0, value=0.25, step=0.05, key="tm_cost")
    per_limit = c5.number_input("精选条数", min_value=4, max_value=16, value=8, step=2, key="tm_limit")
    max_stretch_z = c6.number_input(
        "控高上限 Z",
        min_value=1.0, max_value=2.6, value=1.5, step=0.1, key="tm_max_z",
        help="个股自适应拉伸度 Stretch_Z 上限（模式一 V2 推荐默认 1.5）",
    )

    run_tm = st.button("⏪ 穿越到该日 · 无未来函数选股并开卷验证", type="primary", width="stretch", key="tm_run_btn")

    if run_tm:
        if picked_mode_lbl.startswith("🌟"):
            mode_arg, sid = "mode1_v2", None
        elif picked_mode_lbl.startswith("🎯"):
            mode_arg, sid = "v26_three_tier", None
        else:
            mode_arg, sid = "published_strategy", label_to_sid.get(picked_mode_lbl)
        buy_mode = "t_close" if "T日尾盘" in buy_opt else "t1_open"
        with st.spinner(f"正在严格截断至 {picked_date.isoformat()} 运行零未来函数选股，并核对 T+1~T+5 复权走势..."):
            tm_res = run_historical_time_machine(
                as_of_date=picked_date.isoformat(),
                mode=mode_arg,
                strategy_id=sid,
                max_per_scene=int(per_limit),
                top_n=int(per_limit),
                buy_mode=buy_mode,
                cost_pct=float(cost_pct),
                max_stretch_z=float(max_stretch_z),
            )
        st.session_state["tm_last_res"] = tm_res
        st.session_state.pop("tm_kline_pick", None)

    tm_res = st.session_state.get("tm_last_res")
    if not tm_res:
        st.info("选择任意历史日期与策略，点击上方按钮即可查看「当日选出什么股 + 后面 1~5 天真实赚赔表现」。")
        return
    if not tm_res.get("ok"):
        st.error(tm_res.get("error") or "历史回测选股执行失败")
        return

    res_dt = tm_res["resolved_date"]
    req_dt = tm_res["requested_date"]
    if res_dt != req_dt:
        st.caption(f"ℹ️ 您选择的 `{req_dt}` 为非交易日，已自动对齐至前一个交易日 **`{res_dt}`**。")

    # 1. 当日历史大盘环境快照（严格截止 T 日）
    clk = tm_res.get("clock") or {}
    if clk.get("ok"):
        ms = clk.get("market_summary") or {}
        clk_df: pd.DataFrame = clk.get("clock_df", pd.DataFrame())
        top3 = clk_df[clk_df["_is_active"]]["主线板块"].head(3).tolist() if not clk_df.empty else []
        gate_txt = str(clk.get("gate_label") or f"🟡 {float(clk.get('mkt_score', 50.0) or 50.0):.0f}分·震荡防守")
        e1, e2, e3, e4 = st.columns([1.3, 1.3, 1.7, 1.7])
        with e1.container(border=True):
            st.caption(f"🚦 {res_dt} 当日大盘闸门")
            st.markdown(f"**{gate_txt}**")
        with e2.container(border=True):
            st.caption("🧭 当日风格风向标")
            st.markdown(f"**{str(clk.get('style_compass') or '🔄 均衡轮动').split('（')[0]}**")
        with e3.container(border=True):
            st.caption("🌡️ 全A涨跌停 / 上涨占比")
            st.markdown(f"**涨停 {ms.get('mkt_zt', 0)} / 跌停 {ms.get('mkt_dt', 0)}（涨 {ms.get('up_ratio', 0)}%）**")
        with e4.container(border=True):
            st.caption("🔥 当日活跃主线 Top 3")
            st.markdown(f"**{' · '.join(top3) if top3 else '暂无'}**")
        if clk.get("gate_reason"):
            st.caption(f"📌 **当日纪律**：{clk.get('gate_reason')}")

    # 2. 后验开卷成绩单 KPI
    perf = tm_res.get("perf") or {}
    df_out: pd.DataFrame = tm_res.get("df", pd.DataFrame())
    if df_out.empty:
        st.warning(f"在 `{res_dt}` 当日无标的通过全部排雷与策略纪律（宁缺毋滥，空仓观望也是策略的一部分）。")
        return

    def _fmt_pct(v: float | None, signed: bool = True) -> str:
        if v is None or pd.isna(v):
            return "—"
        return f"{v:+.2f}%" if signed else f"{v:.1f}%"

    st.markdown(f"#### 📊 选股后验成绩单（`{res_dt}` 入选 {perf.get('total', 0)} 只 · 实际可成交 {perf.get('tradable', 0)} 只 · 已扣费 {tm_res.get('cost_pct', 0.25):.2f}%）")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("T+1 收盘胜率", _fmt_pct(perf.get("t1_wr"), signed=False), delta=f"均益 {_fmt_pct(perf.get('t1_avg'))}" if perf.get("t1_avg") is not None else None)
    k2.metric("T+2 冲高≥1.5%率", _fmt_pct(perf.get("t2_hi15_wr"), signed=False))
    alpha2 = perf.get("alpha_t2")
    k3.metric("T+2 扣费均益", _fmt_pct(perf.get("t2_avg")), delta=f"超额300 {alpha2:+.2f}%" if alpha2 is not None else None)
    k4.metric("T+2 净胜率", _fmt_pct(perf.get("t2_wr"), signed=False))
    alpha5 = perf.get("alpha_t5")
    k5.metric("T+5 扣费均益", _fmt_pct(perf.get("t5_avg")), delta=f"超额300 {alpha5:+.2f}%" if alpha5 is not None else None)
    k6.metric("5日均最大回撤", _fmt_pct(perf.get("max_dd_avg")), delta=f"5日均冲高 {_fmt_pct(perf.get('t5_hi_avg'))}" if perf.get("t5_hi_avg") is not None else None)

    # 3. 分池 / 标签筛选
    view_df = df_out.copy()
    if tm_res.get("mode") == "mode1_v2" and "选股分层" in view_df.columns:
        tag_pick = st.radio(
            "标签筛选",
            options=["📋 全部优序 Top", "🔥活跃回踩", "📐多头蓄势", "💎板块冰点", "🧊个股冰点"],
            horizontal=True,
            label_visibility="collapsed",
            key="tm_m1_tag_radio",
        )
        if tag_pick != "📋 全部优序 Top":
            view_df = view_df[view_df["选股分层"] == tag_pick]
    elif tm_res.get("mode") == "v26_three_tier" and "选股分层" in view_df.columns:
        f1, f2 = st.columns([3.2, 1.3])
        tier_pick = f1.radio(
            "分池筛选",
            options=["📋 全部三池", "⚡ 早盘热板优先", "🔥 活跃基因池", "📐 策略形态池"],
            horizontal=True,
            label_visibility="collapsed",
            key="tm_tier_radio",
        )
        only_ok = f2.checkbox("✅ 仅看形态健康", value=False, key="tm_only_healthy")
        if "早盘热板" in tier_pick:
            view_df = view_df[view_df["选股分层"].astype(str).str.contains("早盘热板", na=False)]
        elif "活跃基因" in tier_pick:
            view_df = view_df[view_df["选股分层"].astype(str).str.contains("活跃基因", na=False)]
        elif "策略形态" in tier_pick:
            view_df = view_df[view_df["选股分层"].astype(str).str.contains("策略形态", na=False)]
        if only_ok and "形态风险" in view_df.columns:
            view_df = view_df[view_df["形态风险"].astype(str).str.contains("形态健康", na=False)]

    if view_df.empty:
        st.info("当前筛选条件下暂无标的。")
        return

    # 4. 交互式选股 + 后验收益明细表
    display_cols = [
        c for c in [
            "选股分层", "优序分", "symbol", "name", "主线板块", "活跃底牌", "买入场景",
            "T日收盘", "T日涨跌(%)", "拉伸Z", "成交状态",
            "T+1开盘(%)", "T+1最高(%)", "T+1收盘(%)",
            "T+2最高(%)", "T+2净收益(%)", "T+3净收益(%)",
            "T+5最高(%)", "T+5净收益(%)", "5日最大回撤(%)",
            "止盈/止损命中", "形态风险", "选股理由",
        ]
        if c in view_df.columns
    ]
    st.caption("💡 **点击表格任意一行**，即可在下方展开该股「选股日前 60 日 + 选股日后 20 日」的时光机复盘日 K 线图。")
    ev_tm = st.dataframe(
        view_df[display_cols],
        width="stretch",
        hide_index=True,
        height=min(620, 48 + 36 * len(view_df)),
        on_select="rerun",
        selection_mode="single-row",
        column_config={
            "选股理由": st.column_config.TextColumn("选股理由", width="large"),
        },
        key="tm_result_table",
    )

    # 5. 时光机 K 线复盘区（含选股日竖线 + 前后走势对比）
    sel_rows = (ev_tm.get("selection") or {}).get("rows") or []
    opt_labels = [f"{r['name']} ({r['symbol']})" for r in view_df.to_dict(orient="records")]
    opt_map = {f"{r['name']} ({r['symbol']})": r for r in view_df.to_dict(orient="records")}

    if sel_rows and 0 <= sel_rows[0] < len(opt_labels):
        st.session_state["tm_kline_pick"] = opt_labels[sel_rows[0]]
    elif st.session_state.get("tm_kline_pick") not in opt_map and opt_labels:
        st.session_state["tm_kline_pick"] = opt_labels[0]

    with st.expander("📈 时光机日 K 线复盘（📍 竖线标出选股日 T，直观验证买点与后续走势）", expanded=True):
        kc1, kc2, kc3 = st.columns([2.2, 1.0, 1.0])
        k_lbl = kc1.selectbox("选择复盘标的（点击上方列表行自动切换）", options=opt_labels, key="tm_kline_pick")
        pre_d = kc2.selectbox("选股前看", options=[30, 60, 90], index=1, format_func=lambda x: f"前 {x} 日", key="tm_k_pre")
        post_d = kc3.selectbox("选股后看", options=[10, 20, 40], index=1, format_func=lambda x: f"后 {x} 日", key="tm_k_post")
        kr = opt_map[k_lbl]
        _render_time_machine_kline(
            symbol=str(kr["symbol"]),
            name=str(kr["name"]),
            as_of_date=res_dt,
            buy_price=float(kr.get("T日收盘") or 0),
            defense_price=float(kr.get("建议防守位") or 0),
            target_price=float(kr.get("第一止盈位") or 0),
            pre_days=int(pre_d),
            post_days=int(post_d),
        )

    # 5.5 独立子表：📈 自适应大 N 拐头雷达池开卷验证（按 T+1 开盘承接介入验证后续表现）
    bn_tm: pd.DataFrame = tm_res.get("bign_radar_df", pd.DataFrame())
    if tm_res.get("mode") == "mode1_v2" and bn_tm is not None and not bn_tm.empty:
        st.divider()
        bperf = tm_res.get("bign_perf") or {}
        st.markdown(
            f"#### 📈 独立雷达池：自适应大 N 拐头开卷验证（按 T+1 开盘介入 · T+5 胜率 `{_fmt_pct(bperf.get('t5_wr'), False)}` · 均益 `{_fmt_pct(bperf.get('t5_avg'))}`）"
        )
        st.caption("💡 全 ATR×CloseVol 真起爆阳 + 抬底缩量洗盘 + 实体反包拐头（`≥75分` 同步入主榜，此处展示 Top 10 完整雷达）。")
        bn_cols = [
            c for c in [
                "选股分层", "大N评分", "symbol", "name", "主线板块", "板块热度", "首阳拐头", "抬底/缩峰",
                "T日收盘", "T+1开盘(%)", "T+2净收益(%)", "T+5净收益(%)", "5日最大涨幅(%)", "选股理由",
            ]
            if c in bn_tm.columns
        ]
        st.dataframe(bn_tm[bn_cols], width="stretch", hide_index=True, height=min(360, 48 + 38 * len(bn_tm)))

    # 6. 独立子表：🐉 妖股弱转强（严格按 T+1 开盘价买入开卷验证）
    ddf_tm: pd.DataFrame = tm_res.get("dragon_df", pd.DataFrame())
    if tm_res.get("mode") == "mode1_v2" and ddf_tm is not None and not ddf_tm.empty:
        st.divider()
        dperf = tm_res.get("dragon_perf") or {}
        st.markdown(
            f"#### 🐉 独立早盘观察池：妖股弱转强开卷验证（严格按 T+1 开盘买入 · T+1 胜率 `{_fmt_pct(dperf.get('t1_wr'), False)}` · 均益 `{_fmt_pct(dperf.get('t1_avg'))}`）"
        )
        st.caption("💡 实证铁律：重点盯 **T+1 开盘 `-3.5%~-0.5%` 小低开该弱不弱** 或 **`+2.5%~+6%` 高开弱转强**，仅博 T+1 溢价，不拿 5 日波段。")
        d_cols = [
            c for c in [
                "symbol", "name", "主线板块", "近3日板/60日板", "T日分歧阴线", "T日收盘",
                "成交状态", "T+1开盘(%)", "T+1最高(%)", "T+1收盘(%)", "T+2净收益(%)", "选股理由",
            ]
            if c in ddf_tm.columns
        ]
        st.dataframe(ddf_tm[d_cols], width="stretch", hide_index=True, height=min(300, 48 + 38 * len(ddf_tm)))


def _render_factor_lab_tab() -> None:
    """Tab 4：因子统一 X 光体检、衰减周期、相关性去重与生命周期管理实验室."""
    st.subheader("📊 因子统一 X 光体检 & 共线性去重实验室（纯主板 10cm · 严格截面 Rank IC）")
    st.caption("把全部核心 Alpha 因子放在同一把尺子上，用 2023–2024 样本内 vs 2025–2026 样本外真实数据做优胜劣汰与冗余合并。")

    fc1, fc2, fc3, fc4 = st.columns([1.2, 1.2, 1.2, 1.4])
    start_dt = fc1.selectbox("样本起始日", ["2022-01-01", "2023-01-01", "2024-01-01"], index=1, key="fl_start")
    split_dt = fc2.selectbox("样本外切分日", ["2024-07-01", "2025-01-01", "2025-07-01"], index=1, key="fl_split")
    min_amt = fc3.number_input("20日均额下限(亿)", min_value=0.5, max_value=10.0, value=1.5, step=0.5, key="fl_amt")
    fc4.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if fc4.button("🔬 一键跑全因子 X 光体检", type="primary", use_container_width=True, key="fl_run_btn"):
        with st.spinner("DuckDB 正在计算全主板 10cm 每日截面 Rank IC、ICIR、多周期衰减与相关性矩阵..."):
            st.session_state["factor_xray_res"] = run_factor_xray_audit(
                start_date=start_dt,
                split_oos_date=split_dt,
                min_amt20_yi=float(min_amt),
            )

    res = st.session_state.get("factor_xray_res")
    if res and res.get("ok"):
        st.success(
            f"体检完成（耗时 `{res['elapsed_sec']}s`）| 样本内 `{res['is_days']}` 交易日 · 样本外 `{res['oos_days']}` 交易日 "
            f"| 有效纯主板样本 `{res['total_rows']:,}` 条"
        )
        st.markdown("#### 1) 核心 Alpha 因子体检总榜（按样本外 5 日截面 Rank IC 降序）")
        st.dataframe(res["summary_df"], use_container_width=True, hide_index=True)

        st.markdown("#### 2) 高度共线冗余因子对（`|相关系数| ≥ 0.70`，建议合并/只留 ICIR 更高者）")
        rdf = res.get("redundant_df")
        if rdf is not None and not rdf.empty:
            st.dataframe(rdf, use_container_width=True, hide_index=True)
        else:
            st.info("当前因子间未发现 |corr| ≥ 0.70 的高度共线对。")

        with st.expander("📐 展开 11×11 因子完整 Spearman 相关性矩阵", expanded=False):
            st.dataframe(res["corr_df"], use_container_width=True)
    elif res and not res.get("ok"):
        st.error(res.get("error"))

    st.divider()
    st.markdown("#### 3) 因子注册表与生命周期治理（`quant/factor_catalog.json`）")
    cat = load_factor_catalog()
    factors = cat.get("factors") or []
    if factors:
        cat_rows = [
            {
                "因子ID": f.get("factor_id", ""),
                "名称": f.get("name", ""),
                "类别": f.get("category", ""),
                "状态": f.get("status", "active"),
                "方向": f.get("direction", ""),
                "公式/逻辑": str(f.get("formula", ""))[:80],
                "实证/备注": str(f.get("empirical_findings") or f.get("notes") or "")[:90],
            }
            for f in factors
        ]
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True, height=min(520, 48 + 35 * len(cat_rows)))

        g1, g2, g3, g4 = st.columns([2.0, 1.2, 2.0, 1.0])
        pick_fid = g1.selectbox("选择要调整状态的因子", options=[f["factor_id"] for f in factors], key="fl_gov_fid")
        new_st = g2.selectbox("目标状态", options=["active", "watch", "tested", "candidate", "deprecated"], key="fl_gov_st")
        gov_note = g3.text_input("治理备注（可选）", placeholder="如：与Stretch_Z共线0.92，降权归档", key="fl_gov_note")
        g4.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if g4.button("💾 保存状态", use_container_width=True, key="fl_gov_save"):
            if update_factor_status(pick_fid, new_st, gov_note):
                st.success(f"已更新 `{pick_fid}` 状态为 `{new_st}`！")
                st.rerun()


def render_research_hub() -> None:
    st.title("🔬 量化研究工作区")
    st.caption("基于本地 10 年全 A 股前复权数据湖（DuckDB 引擎，1,088 万条日 K）做零未来函数选股复盘与参数回测，验证通过后一键发布到「实战选股中心」。")

    tab_tm, tab_bt, tab_fl, tab_reg = st.tabs([
        "⏪ 历史时点回测选股（时光机）",
        "🧪 10 年全市场参数回测",
        "📊 因子体检 & 去重实验室",
        "📦 已发布策略库（已联动选股器）",
    ])

    with tab_tm:
        _render_time_machine_tab()

    with tab_fl:
        _render_factor_lab_tab()

    with tab_bt:
        st.subheader("冰点高胜率超跌策略 · 参数实验室（真实 A 股 T+1 + 扣 0.25% 费率）")
        c1, c2, c3, c4 = st.columns(4)
        start_year = c1.selectbox("回测起始年份", [2016, 2018, 2020, 2022, 2024, 2025], index=2)
        temp_max = c2.slider("大盘情绪温度上限 (0-100)", 10, 100, 25, step=5)
        rsi6_max = c3.slider("个股 RSI(6) 上限", 8, 30, 15, step=1)
        min_amt_yi = c4.number_input("5日均成交额下限(亿)", min_value=0.5, max_value=20.0, value=2.0, step=0.5)

        c5, c6, c7 = st.columns(3)
        vol_min = c5.slider("20日年化波动率下限(%)", 0, 40, 24, step=2, help="设 24% 可有效过滤死水大银行")
        vol_max = c6.slider("20日年化波动率上限(%)", 35, 90, 52, step=2, help="过滤极端妖股防隔夜核按钮")
        top_k = c7.slider("每日最多精选只数", 1, 8, 4, step=1)

        if st.button("🚀 运行 10 年全 A 股极速回测", type="primary"):
            with st.spinner("DuckDB 正在扫描本地 10 年前复权数据湖..."):
                res = run_10yr_fast_backtest(
                    start_year=start_year,
                    temp_max=float(temp_max),
                    rsi6_max=float(rsi6_max),
                    vol_min=float(vol_min),
                    vol_max=float(vol_max),
                    min_amt_yi=float(min_amt_yi),
                    top_k=int(top_k),
                )
            st.session_state["last_bt_res"] = res
            st.session_state["last_bt_params"] = {
                "min_amt_yi": float(min_amt_yi),
                "vol_min": float(vol_min),
                "vol_max": float(vol_max),
                "rsi6_max": float(rsi6_max),
                "vs_boll_max": 1.0,
                "pct_min": -4.8,
                "pct_max": 1.5,
                "temp_max": float(temp_max),
            }

        res = st.session_state.get("last_bt_res")
        if res:
            if not res.get("ok"):
                st.error(res.get("error"))
            elif res.get("total_trades", 0) == 0:
                st.warning("当前参数组合触发 0 笔交易，请适当放宽条件。")
            else:
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("触发天数 / 总笔数", f"{res['total_days']}天 / {res['total_trades']}笔")
                m2.metric("T+1 日内收红率", f"{res['t1_red_wr']:.1f}%")
                m3.metric("T+2 冲高≥1.5%率", f"{res['t2_hi15_wr']:.1f}%")
                m4.metric("T+2 扣费笔均净收益", f"{res['t2_net_avg']:+.2f}%")
                m5.metric("T+3 扣费笔均净收益", f"{res['t3_net_avg']:+.2f}%")

                ydf = res["yearly_df"]
                if not ydf.empty:
                    fig = px.bar(
                        ydf, x="year", y="T2笔均净收益",
                        color="T2净胜率", text="T2笔均净收益",
                        title="逐年 T+2 扣费笔均净收益(%) 与胜率分布",
                    )
                    st.plotly_chart(fig, width="stretch")
                    st.dataframe(ydf, width="stretch", hide_index=True)

                st.divider()
                st.markdown("#### 📤 一键发布该策略到「实战选股中心」")
                pcol1, pcol2 = st.columns([2, 3])
                pub_id = pcol1.text_input("策略 ID（英文唯一标识）", value="icepoint_oversold_custom")
                pub_name = pcol2.text_input("策略显示名称", value=f"冰点超跌自定义 (温度≤{temp_max}/RSI<{rsi6_max})")
                if st.button("✅ 发布 / 更新到实盘选股器"):
                    publish_strategy(
                        strategy_id=pub_id,
                        name=pub_name,
                        family="oversold",
                        params=st.session_state["last_bt_params"],
                        description=f"由量化研究实验室发布：{res['summary']}",
                        backtest_summary=res["summary"],
                    )
                    st.success(f"策略「{pub_name}」已成功导入实盘选股中心！切换到右侧【实战盯盘与复盘 → 策略选股】即可直接使用。")

    with tab_reg:
        st.subheader("已发布到实盘选股中心的策略")
        strategies = list_published_strategies()
        for s in strategies:
            with st.container(border=True):
                st.markdown(f"**{s['name']}** (`{s['strategy_id']}` · 类型：`{s['family']}`)")
                st.caption(f"说明：{s['description']}")
                st.caption(f"回测摘要：{s['backtest_summary']} | 更新时间：{s['updated_at']}")
                st.code(s["params"], language="json")

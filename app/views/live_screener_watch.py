"""工作区二（A）：📡 策略选股（自动排雷盾） ↔ AI 动态决策盯盘雷达."""

from __future__ import annotations

import json
import platform
import time
import duckdb
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from ai.sentiment_anchor_engine import (
    NEWS_BRIEF_BASE_URL,
    add_to_catalyst_pool,
    evaluate_anchors_and_sentiment_live,
    extract_news_bullish_themes,
    fetch_catalyst_pool_live,
    fetch_daily_news_brief,
    load_premarket_plan,
    parse_premarket_strategy,
    remove_from_catalyst_pool,
)
from ai.stock_analyzer import analyze_single_stock_with_ai
from config import BASE_DIR
from data_provider.supplement_fetcher import fetch_tencent_realtime_snapshots

from monitor.intraday_anomaly_radar import scan_mainboard_anomalies
from monitor.sector_clock import (
    compute_dynamic_sector_clock,
    overlay_live_market_clock,
    run_three_scenarios_scanner,
)
from monitor.watchlist_bus import (
    POSITION_STATUS_OPTIONS,
    WATCH_MODE_OPTIONS,
    autofill_watch_stock_info,
    clear_watch_radar,
    list_watch_radar_live,
    load_a_share_search_catalog,
    push_to_watch_radar,
    record_reverse_t_sell,
    remove_from_watch_radar,
    remove_many_from_watch_radar,
    run_ai_dynamic_watch_cycle,
    send_test_desktop_notification,
    toggle_watch_ambush_flag,
    update_watch_prices,
)
from app.views.unified_screener_panels import (
    render_auction_top20_panel,
    render_layer1_global_header,
    render_mode1_unified_panel,
    render_mode2_intraday_attack_panel,
)
from quant.left_icepoint_scanner import scan_dual_left_icepoints
from quant.strategy_registry import list_published_strategies, run_published_strategy_screener


def _scroll_to_anchor(anchor_id: str) -> None:
    """平滑滚动父页面到指定锚点（点击列表行后自动跳转至下方本地K线图）."""
    components.html(
        f"""
        <script>
        setTimeout(() => {{
            const el = window.parent.document.getElementById('{anchor_id}');
            if (el) {{ el.scrollIntoView({{ behavior: 'smooth', block: 'start' }}); }}
        }}, 80);
        </script>
        """,
        height=0,
    )


def _render_local_daily_kline(
    symbol: str,
    name: str = "",
    buy_price: float = 0.0,
    defense_price: float = 0.0,
    target_price: float = 0.0,
    days: int = 120,
) -> None:
    """参考 vibe-astock 的 ECharts 日 K 线渲染：红涨绿跌、MA5/10/20/60、联动十字光标、对齐中文浮层、底部缩放滑条与买卖防守锚线."""
    lake = BASE_DIR / "data" / "cnequity-all" / "staging" / "daily_bars"
    if not lake.exists():
        st.warning("本地数据湖未就绪，无法绘制日K线。")
        return
    sym = str(symbol).strip().upper()
    bars_glob = (lake / "**/*.parquet").as_posix()
    fetch_limit = max(260, int(days) + 80)
    try:
        con = duckdb.connect()
        df = con.execute(
            f"""
            SELECT CAST(trade_date AS VARCHAR) AS dt,
                   CAST(open AS DOUBLE) AS open,
                   CAST(high AS DOUBLE) AS high,
                   CAST(low AS DOUBLE) AS low,
                   CAST(close AS DOUBLE) AS close,
                   CAST(amount AS DOUBLE) / 1e8 AS amt_yi
            FROM read_parquet('{bars_glob}', hive_partitioning=true)
            WHERE symbol = '{sym}' AND close > 0
            QUALIFY row_number() OVER (PARTITION BY trade_date ORDER BY amount DESC) = 1
            ORDER BY trade_date DESC
            LIMIT {fetch_limit}
            """
        ).df()
    except Exception as exc:
        st.error(f"读取本地日K失败：{exc}")
        return

    if df.empty:
        st.info(f"本地数据湖暂无 {sym} 的日K数据。")
        return

    df = df.sort_values("dt").reset_index(drop=True)
    # 若腾讯免费快照有更新的当日盘口，自动补上最新 1 根 K 线
    try:
        snap = fetch_tencent_realtime_snapshots([sym]).get(sym, {})
        now_p = float(snap.get("Now", 0) or 0)
        opn_p = float(snap.get("Open", 0) or now_p)
        hi_p = float(snap.get("Max", 0) or now_p)
        lo_p = float(snap.get("Min", 0) or now_p)
        amt_yi = float(snap.get("Amount", 0) or 0) / 1e4
        if now_p > 0 and hi_p >= lo_p > 0:
            last_lake_c = float(df["close"].iloc[-1])
            if abs(now_p - last_lake_c) / max(0.01, last_lake_c) > 0.0005:
                df = pd.concat(
                    [df, pd.DataFrame([{"dt": "最新盘口", "open": opn_p, "high": hi_p, "low": lo_p, "close": now_p, "amt_yi": amt_yi}])],
                    ignore_index=True,
                )
    except Exception:
        pass

    df["chg"] = df["close"].pct_change()
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()

    def _clean(series: pd.Series, nd: int = 3) -> list:
        return [None if pd.isna(v) else round(float(v), nd) for v in series.tolist()]

    n_total = len(df)
    start_idx = max(0, n_total - int(days))
    payload = {
        "title": f"{name} ({sym})",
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
        "startValue": start_idx,
        "endValue": n_total - 1,
        "anchors": {
            "buy": round(float(buy_price), 2) if buy_price and buy_price > 0 else None,
            "defense": round(float(defense_price), 2) if defense_price and defense_price > 0 else None,
            "target": round(float(target_price), 2) if target_price and target_price > 0 else None,
        },
    }
    chart_id = f"kline_{sym.replace('.', '_')}_{int(time.time() * 1000) % 100000}"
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
        .hdr .hint {{ font-size: 11px; color: #94a3b8; }}
        #{chart_id} {{ width: 100%; height: 470px; }}
      </style>
    </head>
    <body>
      <div class="hdr">
        <div><b>{name} ({sym})</b> · 日K（本地数据湖 + 实时盘口）</div>
        <div class="hint">拖拽底部滑条缩放 · 按住 Ctrl + 滚轮缩放（普通滚轮不卡页面）</div>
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
          if (d.anchors.buy) markLines.push({{ yAxis: d.anchors.buy, name: "买点", lineStyle: {{ color: "#2563eb", type: "dashed", width: 1.2 }}, label: {{ formatter: "买点 " + fmtP(d.anchors.buy), color: "#2563eb", fontSize: 11, position: "insideEndTop" }} }});
          if (d.anchors.defense) markLines.push({{ yAxis: d.anchors.defense, name: "防守", lineStyle: {{ color: "#16a34a", type: "dashed", width: 1.2 }}, label: {{ formatter: "防守 " + fmtP(d.anchors.defense), color: "#16a34a", fontSize: 11, position: "insideEndBottom" }} }});
          if (d.anchors.target) markLines.push({{ yAxis: d.anchors.target, name: "止盈", lineStyle: {{ color: "#d97706", type: "dashed", width: 1.2 }}, label: {{ formatter: "止盈 " + fmtP(d.anchors.target), color: "#d97706", fontSize: 11, position: "insideEndTop" }} }});

          const series = [
            {{
              name: "K 线", type: "candlestick", data: candles, barMaxWidth: 14,
              itemStyle: {{ color: rise, color0: fall, borderColor: rise, borderColor0: fall }},
              markLine: markLines.length ? {{ symbol: ["none", "none"], silent: true, data: markLines }} : undefined,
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
                return [
                  '<div style="font-weight:600;margin-bottom:4px;border-bottom:1px solid #e2e8f0;padding-bottom:3px">' + d.dates[i] + '</div>',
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
              {{ type: "inside", xAxisIndex: [0, 1], startValue: d.startValue, endValue: d.endValue, zoomOnMouseWheel: "ctrl", moveOnMouseWheel: false }},
              {{ type: "slider", xAxisIndex: [0, 1], startValue: d.startValue, endValue: d.endValue, height: 18, bottom: 6, borderColor: "#cbd5e1", textStyle: {{ color: "#64748b" }} }},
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


def _render_ai_stock_diagnosis_panel(
    symbol: str,
    name: str,
    row_context: dict | None = None,
    market_context: dict | None = None,
    key_prefix: str = "s3",
    trigger_now: bool = False,
) -> None:
    """单股一键 AI 诊断展示区（支持按股票缓存，切回秒看，随时重新分析）."""
    cache: dict = st.session_state.setdefault("ai_stock_reports", {})
    sym = str(symbol).strip().upper()
    existing = cache.get(sym)

    if trigger_now:
        with st.spinner(f"🤖 正在调用 AI 结合近60日K线、活跃基因与当前大盘基调深度诊断 {name} ({sym})..."):
            res = analyze_single_stock_with_ai(
                symbol=sym,
                name=name,
                row_context=row_context,
                market_context=market_context,
            )
        cache[sym] = res
        existing = res

    if not existing:
        return

    with st.container(border=True):
        h1, h2 = st.columns([3.8, 1.0])
        if existing.get("ok"):
            h1.markdown(
                f"#### 🤖 AI 个股深度诊断：{existing.get('name', name)} ({sym})  "
                f"`{existing.get('provider', '')}` · 耗时 `{existing.get('elapsed_sec', 0)}s` · `{existing.get('as_of', '')}`"
            )
            if h2.button("🔄 重新分析", key=f"{key_prefix}_ai_re_{sym}", use_container_width=True):
                with st.spinner(f"🤖 正在重新诊断 {name} ({sym})..."):
                    cache[sym] = analyze_single_stock_with_ai(
                        symbol=sym,
                        name=name,
                        row_context=row_context,
                        market_context=market_context,
                    )
                st.rerun()
            st.markdown(existing.get("report") or "")
        else:
            h1.error(f"AI 诊断失败（{existing.get('provider', '')}）：{existing.get('error')}")
            if h2.button("🔄 重试", key=f"{key_prefix}_ai_retry_{sym}", use_container_width=True):
                cache.pop(sym, None)
                st.rerun()


def _render_live_radar_panel(
    desktop_notify: bool,
    quote_source: str,
    ai_auto_enabled: bool,
    ai_interval_sec: int,
    auto_apply_anchors: bool,
) -> None:
    """双频局部刷新面板：
    - 快频（3~30秒）：0积分拉最新盘口，校验 AI 最新动态锚点触发买卖提醒；
    - 慢频（如每 3/5/10 分钟）：自动把大盘+板块+个股实时数据丢给 AI，动态判定买/卖/观望并自动更新防守与止盈锚点！
    """
    # 若开启了 AI 定时动态研判且到达间隔，先跑一轮 AI 调锚
    if ai_auto_enabled and ai_interval_sec > 0:
        last_ai_ts = float(st.session_state.get("last_ai_watch_ts", 0.0))
        if (time.time() - last_ai_ts) >= ai_interval_sec:
            st.session_state["last_ai_watch_ts"] = time.time()
            with st.spinner("🤖 AI 正在结合实时大盘与板块走势，动态研判买卖点并调整锚点..."):
                ai_cycle = run_ai_dynamic_watch_cycle(
                    quote_source=quote_source,
                    desktop_notify=desktop_notify,
                    auto_apply_anchors=auto_apply_anchors,
                )
            st.session_state["watch_ai_cycle"] = ai_cycle

    live_df, alerts = list_watch_radar_live(desktop_notify=desktop_notify, quote_source=quote_source)

    # 两阶段防接飞刀自动触发：当有标的刚跌入买区（BUY_ZONE_PENDING_AI）且冷却期(120秒)已过，自动介入 AI 基于分时曲线二次确认！
    pending_ai_alerts = [al for al in alerts if al.get("type") == "BUY_ZONE_PENDING_AI"]
    if pending_ai_alerts and ai_auto_enabled:
        confirm_cd: dict = st.session_state.setdefault("buy_zone_ai_confirm_ts", {})
        now_t = time.time()
        need_confirm = [al for al in pending_ai_alerts if (now_t - float(confirm_cd.get(al["symbol"], 0.0))) >= 120.0]
        if need_confirm:
            for al in need_confirm:
                confirm_cd[al["symbol"]] = now_t
            names_str = "、".join(al["name"] for al in need_confirm[:3])
            with st.spinner(f"🤖 {names_str} 进入买区，正在自动调用 AI 基于近12分钟分时曲线二次确认（防破位接飞刀）..."):
                ai_cycle = run_ai_dynamic_watch_cycle(
                    quote_source=quote_source,
                    desktop_notify=desktop_notify,
                    auto_apply_anchors=auto_apply_anchors,
                )
            st.session_state["watch_ai_cycle"] = ai_cycle
            st.session_state["last_ai_watch_ts"] = now_t
            # 重新读取最新盘口与 AI 二次确认结果
            live_df, alerts = list_watch_radar_live(desktop_notify=desktop_notify, quote_source=quote_source)

    st.session_state["latest_watch_df"] = live_df

    # 展示 AI 刚刚触发的买卖信号 + 盘口触价告警
    ai_cycle = st.session_state.get("watch_ai_cycle")
    if ai_cycle and ai_cycle.get("ok"):
        for al in ai_cycle.get("ai_alerts") or []:
            if al["type"] == "SELL_STOP":
                st.error(f"🤖🚨 {al['message']}")
            elif al["type"] in ("SELL_PROFIT", "SELL_PARTIAL", "REVERSE_T_SELL"):
                st.warning(f"🤖💰 {al['message']}")
            else:
                st.success(f"🤖🔔 {al['message']}")

    if alerts:
        for al in alerts:
            if al["type"] in ("SELL_STOP", "SECTOR_MELTDOWN"):
                st.error(f"🚨 {al['message']}")
            elif al["type"] in ("SELL_PROFIT", "SELL_PARTIAL", "REVERSE_T_SELL"):
                st.warning(f"💰 {al['message']}")
            elif al["type"] == "BUY_ZONE_PENDING_AI":
                st.info(f"👀 {al['message']}")
            else:
                st.success(f"🔔 {al['message']}")

    _render_watch_table_and_actions(live_df, key_suffix="live")


def _render_watch_table_and_actions(live_df: pd.DataFrame, key_suffix: str = "live") -> None:
    """统一盯盘表格 + 勾选即删单只/多只 + 一键切换笃定埋伏 + 选中即编辑持仓/锚点 + 点击展开日K与AI诊断."""
    if live_df is None or live_df.empty:
        st.info("盯盘队列为空。请在上方 **🔍 搜索股票自动载入导入**，或在「策略选股」页勾选推送。")
        return

    show_live = live_df.copy()
    ev = st.dataframe(
        show_live,
        use_container_width=True,
        hide_index=True,
        height=min(560, 46 + 36 * len(show_live)),
        on_select="rerun",
        selection_mode="multi-row",
        key=f"live_watch_df_sel_{key_suffix}",
    )
    sel_rows = (ev.get("selection") or {}).get("rows") or []
    prev_watch_sel = st.session_state.get("watch_prev_sel_rows", [])
    st.session_state["watch_prev_sel_rows"] = list(sel_rows)

    sel_syms = [str(show_live.iloc[i]["代码"]) for i in sel_rows if 0 <= i < len(show_live) and "代码" in show_live.columns]
    sel_names = [str(show_live.iloc[i].get("名称", "")) for i in sel_rows if 0 <= i < len(show_live)]

    # 快捷操作条：支持直接删除单只/多只、切换笃定埋伏特权（不用再翻到底下拉下拉框！）
    ac1, ac2, ac3, ac4 = st.columns([1.35, 1.35, 1.25, 2.2])
    if ac1.button(
        f"🗑️ 删除选中 ({len(sel_syms)}只)" if sel_syms else "🗑️ 勾选行后可一键删除",
        disabled=len(sel_syms) == 0,
        use_container_width=True,
        key=f"watch_del_sel_{key_suffix}",
    ):
        cnt_del = remove_many_from_watch_radar(sel_syms)
        st.session_state.pop("latest_watch_df", None)
        st.toast(f"🗑️ 已从盯盘列表移出 {cnt_del} 只标的：{'、'.join(sel_names)}")
        st.rerun()
    if ac2.button(
        f"⭐ 设为笃定埋伏 ({len(sel_syms)}只)",
        disabled=len(sel_syms) == 0,
        use_container_width=True,
        key=f"watch_ambush_on_{key_suffix}",
        help="设为「⭐笃定埋伏·免板块考核」，AI 盯盘台不会因为当天板块偏弱而劝退买点",
    ):
        toggle_watch_ambush_flag(sel_syms, enable=True)
        st.session_state.pop("latest_watch_df", None)
        st.toast(f"⭐ 已设为笃定埋伏(免板块考核)：{'、'.join(sel_names)}")
        st.rerun()
    if ac3.button(
        "📡 恢复常规考核",
        disabled=len(sel_syms) == 0,
        use_container_width=True,
        key=f"watch_ambush_off_{key_suffix}",
    ):
        toggle_watch_ambush_flag(sel_syms, enable=False)
        st.session_state.pop("latest_watch_df", None)
        st.toast(f"📡 已恢复常规板块参考：{'、'.join(sel_names)}")
        st.rerun()
    ac4.caption("💡 勾选任意行：可直接 **删除单只/多只**、**编辑持仓与点位**，并自动展开下方 **日K线 & AI 深度诊断**。")

    if sel_rows and "代码" in show_live.columns:
        rr = show_live.iloc[sel_rows[-1]]
        cur_sym = str(rr["代码"])
        cur_name = str(rr.get("名称", cur_sym))
        cur_pos = str(rr.get("持仓状态", "空仓观察"))
        cur_mode = str(rr.get("决策模式", "盘中实时盯盘"))
        cur_cost = float(pd.to_numeric(rr.get("参考成本", 0), errors="coerce") or 0.0)
        cur_buy = float(pd.to_numeric(rr.get("AI动态买点", 0), errors="coerce") or 0.0)
        cur_def = float(pd.to_numeric(rr.get("AI动态防守", 0), errors="coerce") or 0.0)
        cur_tp = float(pd.to_numeric(rr.get("AI动态止盈", 0), errors="coerce") or 0.0)
        cur_rt = float(pd.to_numeric(rr.get("今日反T高抛价", 0), errors="coerce") or 0.0)

        with st.expander(f"⚙️ 快捷修改当前选中：{cur_name} ({cur_sym}) 的持仓状态 / 成本 / 买卖锚点 / 反T", expanded=False):
            e1, e2, e3, e4, e5, e6 = st.columns([1.25, 1.35, 1.0, 1.0, 1.0, 1.0])
            pos_idx = POSITION_STATUS_OPTIONS.index(cur_pos) if cur_pos in POSITION_STATUS_OPTIONS else 0
            mode_idx = WATCH_MODE_OPTIONS.index(cur_mode) if cur_mode in WATCH_MODE_OPTIONS else 0
            new_pos = e1.selectbox("持仓状态", options=POSITION_STATUS_OPTIONS, index=pos_idx, key=f"ed_pos_{cur_sym}_{key_suffix}")
            new_mode = e2.selectbox("交易模式", options=WATCH_MODE_OPTIONS, index=mode_idx, key=f"ed_mode_{cur_sym}_{key_suffix}")
            new_cost = e3.number_input("参考成本", min_value=0.0, value=cur_cost, step=0.05, key=f"ed_cost_{cur_sym}_{key_suffix}")
            new_buy = e4.number_input("买点/低吸", min_value=0.0, value=cur_buy, step=0.05, key=f"ed_buy_{cur_sym}_{key_suffix}")
            new_def = e5.number_input("防守止损", min_value=0.0, value=cur_def, step=0.05, key=f"ed_def_{cur_sym}_{key_suffix}")
            new_tp = e6.number_input("目标止盈", min_value=0.0, value=cur_tp, step=0.05, key=f"ed_tp_{cur_sym}_{key_suffix}")
            eb1, eb2, eb3, eb4 = st.columns([1.2, 1.1, 1.1, 1.2])
            if eb1.button("💾 保存点位与状态", type="primary", use_container_width=True, key=f"ed_save_{cur_sym}_{key_suffix}"):
                update_watch_prices(cur_sym, new_buy, new_def, new_tp, position_status=new_pos, cost_price=new_cost, watch_mode=new_mode)
                st.session_state.pop("latest_watch_df", None)
                st.toast(f"✅ 已更新 {cur_name}({cur_sym}) 状态与锚点")
                st.rerun()
            new_rt = eb2.number_input("反T高抛价", min_value=0.0, value=cur_rt, step=0.05, label_visibility="collapsed", key=f"ed_rt_{cur_sym}_{key_suffix}")
            if eb3.button("⚡ 保存/清反T", use_container_width=True, key=f"ed_rt_btn_{cur_sym}_{key_suffix}", help="输入>0记录今日高抛价，输入0清除反T记录"):
                record_reverse_t_sell(cur_sym, new_rt)
                st.session_state.pop("latest_watch_df", None)
                st.toast(f"⚡ 已更新 {cur_name} 反T记录为 {new_rt:.2f}")
                st.rerun()
            if eb4.button(f"🗑️ 移出 {cur_name}", use_container_width=True, key=f"ed_rm_{cur_sym}_{key_suffix}"):
                remove_from_watch_radar(cur_sym)
                st.session_state.pop("latest_watch_df", None)
                st.toast(f"🗑️ 已移出 {cur_name}({cur_sym})")
                st.rerun()

        st.markdown("<div id='watch-kline-anchor'></div>", unsafe_allow_html=True)
        with st.expander(f"📈 本地日K线 & 🤖 AI 诊断：{cur_name} ({cur_sym})", expanded=True):
            wa1, wa2, wa3 = st.columns([2.3, 0.9, 1.3])
            wa1.caption(f"当前选中：**{cur_name} ({cur_sym})** · 现价 `{rr.get('现价', '-')}` · 买 `{cur_buy:.2f}` / 防 `{cur_def:.2f}` / 盈 `{cur_tp:.2f}`")
            w_days = wa2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key=f"watch_kdays_{key_suffix}")
            run_ai_watch = wa3.button(
                f"🤖 AI 深度诊断 {cur_name}",
                type="primary",
                use_container_width=True,
                key=f"watch_ai_btn_{cur_sym}_{key_suffix}",
            )
            _render_ai_stock_diagnosis_panel(
                symbol=cur_sym,
                name=cur_name,
                row_context=rr.to_dict(),
                market_context=st.session_state.get("sector_clock_res"),
                key_prefix="watch",
                trigger_now=run_ai_watch,
            )
            _render_local_daily_kline(
                symbol=cur_sym,
                name=cur_name,
                buy_price=cur_buy,
                defense_price=cur_def,
                target_price=cur_tp,
                days=int(w_days),
            )
        if sel_rows != prev_watch_sel:
            _scroll_to_anchor("watch-kline-anchor")


def _render_quick_search_import_bar(quote_source: str = "tencent") -> None:
    """顶部常驻：🔍 搜股（支持代码/名称模糊检索）→ 自动载入实时价/板块/均线/建议点位 → 一键导入盯盘列表."""
    with st.container(border=True):
        catalog = load_a_share_search_catalog()
        opt_labels = [""] + [x["label"] for x in catalog]
        label_to_sym = {x["label"]: x["symbol"] for x in catalog}

        s1, s2 = st.columns([2.6, 1.4])
        picked_lbl = s1.selectbox(
            "🔍 搜索股票并自动载入（支持输入代码或中文简称，如 002520 / 日发 / 人民网）",
            options=opt_labels,
            index=0,
            placeholder="输入 6 位代码或股票简称快速搜索...",
            key="watch_search_pick",
        )
        raw_code_fb = s2.text_input(
            "或直接输代码回车",
            placeholder="如 603000",
            key="watch_search_raw_code",
        )

        target_sym = label_to_sym.get(picked_lbl, "")
        if not target_sym and raw_code_fb.strip():
            rc = raw_code_fb.strip().upper()
            if "." not in rc and len(rc) == 6 and rc.isdigit():
                target_sym = f"{rc}.SH" if rc.startswith(("6", "5")) else f"{rc}.SZ"
            elif "." in rc:
                target_sym = rc

        if not target_sym:
            return

        cache_info = st.session_state.get("watch_autofill_info") or {}
        if cache_info.get("symbol") != target_sym:
            with st.spinner(f"正在自动载入 {target_sym} 实时行情、所属板块与技术支撑位..."):
                cache_info = autofill_watch_stock_info(target_sym, quote_source=quote_source)
            st.session_state["watch_autofill_info"] = cache_info

        if not cache_info.get("ok"):
            st.warning(cache_info.get("error") or f"未能载入 {target_sym} 信息")
            return

        cap_txt = f" · 市值 `{cache_info['total_cap_yi']:.0f}亿`" if cache_info.get("total_cap_yi", 0) > 0 else ""
        st.caption(
            f"✅ 已自动载入：**{cache_info['name']} ({cache_info['symbol']})** ｜ 板块 `{cache_info['industry']}`{cap_txt} ｜ "
            f"现价 **`{cache_info['now_price']:.2f}`** (`{cache_info['pct']:+.2f}%`) · 均价 `{cache_info['avg_price']:.2f}` ｜ "
            f"MA5 `{cache_info['ma5']:.2f}` / MA10 `{cache_info['ma10']:.2f}` / MA20 `{cache_info['ma20']:.2f}`"
        )

        # 按当前选中股票 key 动态隔离，换一只股票自动重置为新股票的智能预填点位！
        sk = cache_info["symbol"]
        f1, f2, f3, f4, f5, f6 = st.columns([1.2, 1.25, 0.95, 0.95, 0.95, 0.95])
        imp_pos = f1.selectbox("持仓状态", options=POSITION_STATUS_OPTIONS, index=0, key=f"imp_pos_{sk}")
        imp_mode = f2.selectbox("交易模式", options=WATCH_MODE_OPTIONS, index=0, key=f"imp_mode_{sk}")
        imp_cost = f3.number_input("参考成本", min_value=0.0, value=0.0 if imp_pos == "空仓观察" else float(cache_info["now_price"]), step=0.05, key=f"imp_cost_{sk}")
        imp_buy = f4.number_input("买点/低吸", min_value=0.0, value=float(cache_info["buy_price"]), step=0.05, key=f"imp_buy_{sk}")
        imp_def = f5.number_input("防守止损", min_value=0.0, value=float(cache_info["defense_price"]), step=0.05, key=f"imp_def_{sk}")
        imp_tp = f6.number_input("第一止盈", min_value=0.0, value=float(cache_info["target_price"]), step=0.05, key=f"imp_tp_{sk}")

        g1, g2, g3 = st.columns([1.5, 1.4, 1.8])
        is_ambush_imp = g1.checkbox("⭐ 设为笃定埋伏（免板块考核）", value=False, key=f"imp_amb_{sk}")
        if g2.button(f"➕ 一键导入 {cache_info['name']} 到盯盘列表", type="primary", use_container_width=True, key=f"imp_add_btn_{sk}"):
            src_lbl = "⭐笃定埋伏(免板块考核) | 搜索自选导入" if is_ambush_imp else "搜索自选导入"
            push_to_watch_radar([{
                "symbol": cache_info["symbol"],
                "name": cache_info["name"],
                "source_strategy": src_lbl,
                "position_status": imp_pos,
                "watch_mode": imp_mode,
                "cost_price": float(imp_cost),
                "buy_price": float(imp_buy),
                "defense_price": float(imp_def),
                "target_price": float(imp_tp),
                "risk_summary": f"自动载入导入({cache_info['industry']} · MA10={cache_info['ma10']:.2f}/MA20={cache_info['ma20']:.2f})",
            }])
            st.session_state.pop("latest_watch_df", None)
            st.toast(f"✅ 已将 {cache_info['name']} ({cache_info['symbol']}) 导入盯盘列表！")
            st.rerun()
        if g3.button("🔄 刷新该股实时价", use_container_width=True, key=f"imp_ref_{sk}"):
            st.session_state.pop("watch_autofill_info", None)
            st.rerun()


def _render_three_scenarios_tab() -> None:
    """Tab 1：极简三步选股台（1行大盘结论 + 8列精选表直接勾选推送，细节全部折叠）."""
    from datetime import datetime as _dt

    if "sector_clock_res" not in st.session_state:
        with st.spinner("正在计算第一层大盘基调并拉取 0 积分实时盘面校准..."):
            st.session_state["sector_clock_res"] = overlay_live_market_clock(compute_dynamic_sector_clock())

    clk = st.session_state.get("sector_clock_res") or {}
    if not clk.get("ok"):
        st.error(clk.get("error") or "无法计算板块时钟")
        return

    clk_df: pd.DataFrame = clk["clock_df"]
    live_ov = clk.get("live_overlay") or {}
    if live_ov:
        gate_short = live_ov["live_gate"]
        gate_sub = f"{live_ov['phase_tag']} · {live_ov['captured_at']}"
        style_short = live_ov["live_style"]
        style_sub = f"双创vs300 {live_ov['sc_vs_300']:+.2f}% | 双创 {live_ov['sc_pct']:+.2f}%"
        top3_list = live_ov.get("live_top_inds") or (clk_df[clk_df["_is_active"]]["主线板块"].head(3).tolist() if not clk_df.empty else [])
        top3_str = " · ".join(top3_list) if top3_list else "暂无活跃主线"
        top3_sub = f"🔥 实时领涨封板（涨停{live_ov['zt_live']}/跌停{live_ov['dt_live']}）"
        caption_line = f"📌 **{live_ov['detail']}**（仅选沪深主板 10cm，自动屏蔽双创/北交所）"
    else:
        top3_themes = clk_df[clk_df["_is_active"]]["主线板块"].head(3).tolist() if not clk_df.empty else []
        top3_str = " · ".join(top3_themes) if top3_themes else "暂无活跃主线"
        mkt_score = float(clk.get("mkt_score", 50.0) or 50.0)
        allowed_slots = int(clk.get("allowed_slots", 4))
        gate_short = (
            f"⚡ {mkt_score:.0f}分·弱市修复(限T+2)" if (clk.get("weak_rebound") and mkt_score < 60.0)
            else (
                f"🟠 {mkt_score:.0f}分·冰点蓄势" if (allowed_slots == 0 and clk.get("bottom_ready"))
                else (f"🔴 {mkt_score:.0f}分·0仓关闸" if allowed_slots == 0 else (f"🟡 {mkt_score:.0f}分·限2仓" if allowed_slots <= 2 else f"🟢 {mkt_score:.0f}分·满4仓"))
            )
        )
        gate_sub = f"历史湖 {clk.get('as_of_date', '-')}"
        style_short = str(clk.get("style_compass") or "🔄 均衡轮动").split("（")[0]
        style_sub = f"超额 {float(clk.get('sc_excess_5d', 0.0) or 0.0):+.2f}%"
        top3_sub = "🔥 今日真主线 Top 3"
        caption_line = f"📌 **今日纪律**：{clk.get('gate_reason', '')}（仅选沪深主板 10cm）"

    # === 第 1 步：1 行实时动态大盘结论卡片 + 1 个主按钮（每次点选股或刷新都会用 0 积分盘口实时更新） ===
    c1, c2, c3, c4 = st.columns([1.45, 1.45, 1.9, 1.1])
    with c1.container(border=True):
        st.caption(f"🚦 {gate_sub}")
        st.markdown(f"**{gate_short}**")
    with c2.container(border=True):
        st.caption(f"🧭 {style_sub}")
        st.markdown(f"**{style_short}**")
    with c3.container(border=True):
        st.caption(top3_sub)
        st.markdown(f"**{top3_str}**")
    with c4:
        run_scan = st.button("🚀 一键选股", type="primary", use_container_width=True, key="s3_run_btn")
        auto_scan_s3 = st.toggle(
            "🟢 1分钟自动选股",
            value=False,
            key="s3_auto_refresh",
            help="开启后每 60 秒按此刻实时盘面自动重算资金进攻方向与选股结果，不限死时间节点；关闭时点「🚀 一键选股」按当时盘面选一次",
        )
        if st.button("🔄 刷新实时盘面", use_container_width=True, key="s3_refresh_live_top"):
            st.session_state["sector_clock_res"] = overlay_live_market_clock(compute_dynamic_sector_clock(force_refresh=False))
            st.rerun()

    st.caption(caption_line)

    # 折叠抽屉：完整 16 大主线板块时钟 & 参数设置（平时不占屏）
    with st.expander("📊 展开完整 16 大主线板块时钟 & 参数设置", expanded=False):
        p1, p2, p3, p4, p5 = st.columns([1.3, 1.0, 1.3, 1.0, 1.1])
        src_s = p1.selectbox("实时行情源", ["腾讯免费(0积分)", "通达信 tdxAIDATA"], index=0, key="s3_quote_src")
        quote_src = "tencent" if "腾讯" in src_s else "tdx"
        max_per = p2.number_input("每池条数", min_value=2, max_value=12, value=6, step=2, key="s3_max_per")
        max_stretch_z = p3.slider(
            "控高上限 (Stretch_Z)",
            min_value=1.0, max_value=2.6, value=1.8, step=0.1, key="s3_max_z",
            help="个股自适应拉伸度上限（0.45*ATR乖离 + 0.30*布林Z + 0.25*5日动量Z），越低越严控追高，默认 1.8",
        )
        only_active_clk = p4.checkbox("仅看活跃主线", value=True, key="s3_only_active")
        if p5.button("🔄 刷新板块时钟", key="btn_refresh_clock", use_container_width=True):
            st.session_state["sector_clock_res"] = compute_dynamic_sector_clock(force_refresh=True)
            st.rerun()

        ms = clk.get("market_summary") or {}
        st.caption(
            f"全A涨停/跌停：**{ms.get('mkt_zt', 0)} / {ms.get('mkt_dt', 0)}** | 3日跌停：**{ms.get('mkt_dt_3d', 0)}家** | "
            f"成交额：**{ms.get('total_amt_yi', 0):.0f}亿**（量比20日 `{ms.get('amt_ratio_20', 1.0)}x`）| 上涨占比：**{ms.get('up_ratio', 0)}%**"
        )
        show_cols = [
            "主线板块", "活跃", "高弹性活跃", "阶段判定", "10日涨停", "涨停密度(%)", "今日涨停", "炸板率(%)",
            "今日涨跌(%)", "回调天数", "自高点回撤(%)", "4维命中", "策略动作建议",
        ]
        show_cols = [c for c in show_cols if c in clk_df.columns]
        view_clk = clk_df[clk_df["_is_active"]] if only_active_clk else clk_df
        st.dataframe(view_clk[show_cols], use_container_width=True, hide_index=True)

    # 读取参数（即使抽屉未展开也确保有默认值）
    quote_src = "tencent" if "腾讯" in str(st.session_state.get("s3_quote_src", "腾讯")) else "tdx"
    max_per = int(st.session_state.get("s3_max_per", 6))
    max_stretch_z = float(st.session_state.get("s3_max_z", 1.8))

    def _render_s3_scan_body(force_run: bool = False, is_auto: bool = False) -> None:
        now_ts = time.time()
        last_ts = float(st.session_state.get("s3_last_scan_ts") or 0.0)
        need_run = force_run or (is_auto and ("s3_scan_res" not in st.session_state or (now_ts - last_ts) >= 55.0))
        if need_run:
            with st.spinner("正在按此刻实时盘面扫描资金进攻方向 & 沪深主板 10cm 优质标的..."):
                scan_res_new = run_three_scenarios_scanner(
                    quote_source=quote_src,
                    max_per_scene=max_per,
                    max_stretch_z=max_stretch_z,
                )
            st.session_state["s3_scan_res"] = scan_res_new
            st.session_state["s3_last_scan_ts"] = time.time()
            st.session_state["s3_last_scan_str"] = _dt.now().strftime("%H:%M:%S")
            if scan_res_new.get("ok") and scan_res_new.get("clock"):
                st.session_state["sector_clock_res"] = overlay_live_market_clock(scan_res_new["clock"])

        # === 第 2 步：极简 8 列选股表（零横向滚屏，直接勾选推送） ===
        scan_res = st.session_state.get("s3_scan_res")
        last_scan_str = st.session_state.get("s3_last_scan_str") or "-"
        if is_auto:
            st.caption(f"🟢 **1 分钟自动动态选股运行中** · 最近刷新 `{last_scan_str}`（每 60 秒按此刻盘面自动更新，表格勾选看图期间不中断）")
        elif scan_res:
            st.caption(f"📡 **当前选股快照时间**：`{last_scan_str}`（盘中随时点「🚀 一键选股」按此刻盘面重算，或打开右上角「🟢 1分钟自动选股」）")

        if not scan_res:
            st.info("点击右上角 **「🚀 一键选股」** 按此刻盘面扫描纯主板 10cm 候选股，或开启 **「🟢 1分钟自动选股」**。")
        elif not scan_res.get("ok"):
            st.error(scan_res.get("error"))
        else:
            atk_dirs = scan_res.get("attack_directions") or []
            if atk_dirs:
                atk_str = " ｜ ".join(
                    f"**{d['mode']} · {d['theme']}**（进攻分 `{d['score']}` / 封板 `{d['zt_cnt']}` / 均涨 `{d['avg_pct']:+.1f}%` / 站均价 `{d['vwap_ratio']:.0f}%` / 低点拉升 `+{d['rebound_avg']:.1f}%`）"
                    for d in atk_dirs
                )
                st.success(f"🧭 **此刻盘面资金主攻方向**：{atk_str}")
            else:
                st.caption("⚪ **盘中动态资金探测**：此刻盘面暂无高共识资金主攻方向（热板动态池宁缺毋滥，可关注下方活跃/策略池或空仓观察）。")
            sdf: pd.DataFrame = scan_res["df"]
            if sdf.empty:
                st.warning("当前盘口下暂无通过全部排雷与纪律的标的（宁缺毋滥，可空仓观望或等盘面出现资金主攻方向后再扫）。")
            else:
                # 按三层分池筛选（全部三池 / 早盘热板优先 / 活跃基因池 / 策略形态池）
                f1, f2 = st.columns([3.4, 1.2])
                tier_opt = f1.radio(
                    "分池筛选",
                    options=["📋 全部三池", "⚡ 早盘热板优先", "🔥 活跃基因池", "📐 策略形态池"],
                    index=0,
                    horizontal=True,
                    label_visibility="collapsed",
                    key="s3_tier_radio",
                )
                only_healthy = f2.checkbox("✅ 仅看形态健康", value=True, key="s3_only_healthy")

                view_sdf = sdf.copy()
                if "早盘热板" in tier_opt and "选股分层" in view_sdf.columns:
                    view_sdf = view_sdf[view_sdf["选股分层"].astype(str).str.contains("早盘热板", na=False)]
                elif "活跃基因" in tier_opt and "选股分层" in view_sdf.columns:
                    view_sdf = view_sdf[view_sdf["选股分层"].astype(str).str.contains("活跃基因", na=False)]
                elif "策略形态" in tier_opt and "选股分层" in view_sdf.columns:
                    view_sdf = view_sdf[view_sdf["选股分层"].astype(str).str.contains("策略形态", na=False)]
                if only_healthy and "形态风险" in view_sdf.columns:
                    view_sdf = view_sdf[view_sdf["形态风险"].astype(str).str.contains("形态健康", na=False)]

                if view_sdf.empty:
                    st.info("当前分池条件下暂无标的，可切到「📋 全部三池」或取消勾选「✅ 仅看形态健康」查看。")
                else:
                    # 组装极简 8 列（一屏完全看完，点击任意行自动跳到下方 ECharts 本地日K图，同时可多选推送到AI盯盘）
                    compact_rows = []
                    k_opt_labels = []
                    k_opts = {}
                    for r in view_sdf.to_dict(orient="records"):
                        buy_px = r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"]
                        tier_s = str(r.get("选股分层", "")).replace("⚡早盘热板·活跃优先", "⚡热板优先").replace("🔥活跃基因池(涨停/放量)", "🔥活跃池").replace("📐策略形态池(趋势/低吸)", "📐策略池")
                        gene_s = str(r.get("活跃基因", "📐 稳健形态"))
                        sc_short = str(r.get("买入场景", "")).split("·")[0]
                        risk_s = str(r.get("形态风险", "✅健康")).replace("✅形态健康", "✅")
                        lbl = f"{r['name']} ({r['symbol']}) · {r['主线板块']}"
                        k_opt_labels.append(lbl)
                        k_opts[lbl] = r
                        compact_rows.append({
                            "分层": tier_s,
                            "名称(代码)": f"{r['name']} ({r['symbol'][:6]})",
                            "主线板块": r["主线板块"],
                            "活跃基因 / 场景": f"{gene_s} · {sc_short}",
                            "现价 / 涨跌": f"{r['现价']:.2f} ({r['涨跌(%)']:+.2f}%)",
                            "量比 / 拉伸Z": f"{r['预估量比']:.2f}x / Z={float(r.get('拉伸Z', 0.0)):.2f}",
                            "买 / 防守 / 止盈": f"{buy_px:.2f} / {r['建议防守位']:.2f} / {r['第一止盈位']:.2f}",
                            "风险 & 理由": f"{risk_s} {str(r.get('选股理由', ''))}",
                            "_symbol": r["symbol"],
                        })
                    compact_df = pd.DataFrame(compact_rows)
                    st.caption("💡 **点击列表任意股票行**即可自动跳到下方看日K线；勾选多只后可一键推送至 AI 盯盘雷达。")
                    ev_main = st.dataframe(
                        compact_df.drop(columns=["_symbol"]),
                        use_container_width=True,
                        hide_index=True,
                        height=min(720, 48 + 36 * len(compact_df)),
                        on_select="rerun",
                        selection_mode="multi-row",
                        column_config={
                            "风险 & 理由": st.column_config.TextColumn("风险 & 理由", width="large"),
                        },
                        key="s3_compact_df",
                    )
                    sel_indices = (ev_main.get("selection") or {}).get("rows") or []
                    prev_indices = st.session_state.get("s3_prev_sel_rows", [])
                    added_indices = [i for i in sel_indices if i not in prev_indices]
                    st.session_state["s3_prev_sel_rows"] = list(sel_indices)

                    should_scroll_kline = False
                    if added_indices:
                        clicked_idx = added_indices[-1]
                        if 0 <= clicked_idx < len(k_opt_labels):
                            st.session_state["s3_kline_pick"] = k_opt_labels[clicked_idx]
                            should_scroll_kline = True
                    elif st.session_state.get("s3_kline_pick") not in k_opts and k_opt_labels:
                        st.session_state["s3_kline_pick"] = k_opt_labels[0]

                    sel_syms = [compact_rows[i]["_symbol"] for i in sel_indices if 0 <= i < len(compact_rows)]

                    b_push, b_tip = st.columns([1.6, 3.4])
                    if b_push.button(f"📲 推送已选 ({len(sel_syms)}只) 到 AI 盯盘雷达", type="primary", use_container_width=True, key="s3_push_btn"):
                        if not sel_syms:
                            st.warning("请先点击勾选列表中至少 1 只标的。")
                        else:
                            sub = view_sdf[view_sdf["symbol"].isin(sel_syms)]
                            payload = []
                            for r in sub.to_dict(orient="records"):
                                sc_name = str(r.get("买入场景") or "")
                                wm = "尾盘确认模式(14:45)" if ("场景3" in sc_name) else "盘中实时盯盘"
                                payload.append({
                                    "symbol": r["symbol"],
                                    "name": r["name"],
                                    "source_strategy": f"{sc_name} | {r['建议仓位']}",
                                    "buy_price": r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"],
                                    "defense_price": r["建议防守位"],
                                    "target_price": r["第一止盈位"],
                                    "watch_mode": wm,
                                    "risk_summary": r.get("选股理由", ""),
                                })
                            cnt = push_to_watch_radar(payload)
                            st.session_state.pop("latest_watch_df", None)
                            st.success(f"已推送 {cnt} 只标的至【🤖 实时 AI 盯盘雷达】！")
                    b_tip.caption("💡 纪律上限：总持仓 ≤ 4 只（其中 🚀 弹性最多 1 只），单板块 ≤ 2 只。")

                    # === 本地数据湖交互式日K看图区 + 一键 AI 深度诊断（点上方任意行自动跳到这里） ===
                    st.markdown("<div id='s3-kline-anchor'></div>", unsafe_allow_html=True)
                    with st.expander("📈 本地日 K 线看图 & 🤖 一键 AI 个股诊断（含 MA5/10/20/60 + 买点/防守/止盈锚线）", expanded=True):
                        k1, k2, k3 = st.columns([2.2, 0.9, 1.3])
                        k_pick = k1.selectbox("当前查看标的（点上方列表行自动切换）", options=k_opt_labels, key="s3_kline_pick")
                        k_days = k2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="s3_kline_days")
                        kr = k_opts[k_pick]
                        k3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                        run_ai_s3 = k3.button(
                            f"🤖 AI 分析 {kr['name']}",
                            type="primary",
                            use_container_width=True,
                            key=f"s3_ai_btn_{kr['symbol']}",
                        )
                        _render_ai_stock_diagnosis_panel(
                            symbol=kr["symbol"],
                            name=kr["name"],
                            row_context=kr,
                            market_context=st.session_state.get("sector_clock_res") or clk,
                            key_prefix="s3",
                            trigger_now=run_ai_s3,
                        )
                        _render_local_daily_kline(
                            symbol=kr["symbol"],
                            name=kr["name"],
                            buy_price=float(kr.get("分时均价") or kr.get("现价") or 0),
                            defense_price=float(kr.get("建议防守位") or 0),
                            target_price=float(kr.get("第一止盈位") or 0),
                            days=int(k_days),
                        )
                    if should_scroll_kline:
                        _scroll_to_anchor("s3-kline-anchor")

    if auto_scan_s3:
        if run_scan:
            st.session_state["s3_last_scan_ts"] = 0.0

        @st.fragment(run_every=60)
        def _auto_s3_scan_fragment() -> None:
            _render_s3_scan_body(force_run=False, is_auto=True)

        _auto_s3_scan_fragment()
    else:
        _render_s3_scan_body(force_run=run_scan, is_auto=False)

    # === 独立子池：🧊 个股左侧双冰点（急杀错杀型 + 跌久波动窒息型，不依赖板块 4/4，带全市场批量共振闸门） ===
    with st.expander("🧊 个股左侧双冰点（⚡急杀错杀3~5日 + 🧊跌久波动窒息5~10日 · 带批量共振防雷闸门）", expanded=False):
        ic1, ic2, ic3 = st.columns([1.4, 1.8, 1.8])
        if ic1.button("🧊 扫描全主板双冰点", type="primary", use_container_width=True, key="btn_scan_left_ice"):
            with st.spinner("正在 0 积分扫描全主板 3,050+ 只个股左侧双冰点 + 共振闸门 + 排雷盾..."):
                st.session_state["left_ice_res"] = scan_dual_left_icepoints(max_per_type=8, min_amt20_yi=1.5)
        lres = st.session_state.get("left_ice_res")
        if lres and lres.get("ok"):
            ice_ok = bool(lres.get("ice_resonance"))
            comp_ok = bool(lres.get("comp_resonance"))
            ic2.info(
                f"{'🟢' if ice_ok else '⏸️'} **⚡急杀错杀型共振**：`{lres.get('ice20_cnt', 0)}/10` 家"
                f"（≥2.5分 `{lres.get('ice25_cnt', 0)}/3` 家）· {'已开闸可轻仓博3~5日反抽' if ice_ok else '未达共振·防个股独雷勿盲抄'}"
            )
            ic3.info(
                f"{'🟢' if comp_ok else '⏸️'} **🧊波动窒息型共振**：`{lres.get('comp_cnt', 0)}/15` 家"
                f" · {'已开闸可博5~10日波段' if comp_ok else '磨底蓄势中·等共振+5日不创新低'}"
            )
            ldf: pd.DataFrame = lres.get("df")
            if ldf is not None and not ldf.empty:
                l_cols = [
                    "冰点类型", "共振状态", "symbol", "name", "所属板块", "核心得分", "现价",
                    "涨跌(%)", "5日(%)", "20日(%)", "半年位(%)", "波幅比", "量比", "基本面", "选股理由",
                ]
                l_cols = [c for c in l_cols if c in ldf.columns]
                ev_ice = st.dataframe(
                    ldf[l_cols],
                    use_container_width=True,
                    hide_index=True,
                    height=min(520, 48 + 36 * len(ldf)),
                    on_select="rerun",
                    selection_mode="multi-row",
                    column_config={"选股理由": st.column_config.TextColumn("选股理由", width="large")},
                    key="left_ice_df_sel",
                )
                sel_ice = (ev_ice.get("selection") or {}).get("rows") or []
                if sel_ice:
                    if st.button(f"📲 推送已选 ({len(sel_ice)}只) 到 AI 盯盘雷达", key="left_ice_push_btn"):
                        sub_i = ldf.iloc[sel_ice]
                        payload_i = [
                            {
                                "symbol": r["symbol"],
                                "name": r["name"],
                                "source_strategy": f"{r.get('冰点类型', '')} | {r.get('共振状态', '')}",
                                "buy_price": float(r.get("分时均价") or r.get("现价") or 0),
                                "defense_price": float(r.get("建议防守位") or 0),
                                "target_price": float(r.get("第一止盈位") or 0),
                                "watch_mode": "尾盘确认模式(14:45)",
                                "risk_summary": str(r.get("选股理由") or ""),
                            }
                            for r in sub_i.to_dict(orient="records")
                        ]
                        cnt_i = push_to_watch_radar(payload_i)
                        st.session_state.pop("latest_watch_df", None)
                        st.success(f"已推送 {cnt_i} 只左侧冰点股至【🤖 实时 AI 盯盘雷达】！")
                    ri = ldf.iloc[sel_ice[-1]]
                    ia1, ia2 = st.columns([3.2, 1.4])
                    ia1.caption(f"当前查看左侧冰点股：**{ri.get('name', '')} ({ri['symbol']})**")
                    run_ai_ice = ia2.button(f"🤖 AI 分析 {ri.get('name', '')}", type="primary", use_container_width=True, key=f"ice_ai_btn_{ri['symbol']}")
                    _render_ai_stock_diagnosis_panel(
                        symbol=str(ri["symbol"]),
                        name=str(ri.get("name", "")),
                        row_context=ri.to_dict(),
                        market_context=clk,
                        key_prefix="ice",
                        trigger_now=run_ai_ice,
                    )
                    _render_local_daily_kline(
                        symbol=str(ri["symbol"]),
                        name=str(ri.get("name", "")),
                        buy_price=float(ri.get("分时均价") or ri.get("现价") or 0),
                        defense_price=float(ri.get("建议防守位") or 0),
                        target_price=float(ri.get("第一止盈位") or 0),
                        days=120,
                    )
        else:
            st.caption("💡 点击【🧊 扫描全主板双冰点】，实时监测全主板「⚡急杀错杀（T+5胜率79%）」与「🧊跌久波动窒息（T+10胜率73%）」两套独立左侧模型，未达批量共振时自动拦截防个股独雷。")

    # === 次级折叠：单策略精筛（平时不干扰主流程） ===
    with st.expander("🧪 高级：单策略精筛（研究实验室已发布策略）", expanded=False):
        strategies = list_published_strategies(only_enabled=True)
        if not strategies:
            st.caption("暂无已发布策略。")
        else:
            name_to_id = {f"{s['name']} ({s['strategy_id']})": s["strategy_id"] for s in strategies}
            sc1, sc2, sc3 = st.columns([2.8, 1.0, 1.4])
            picked_label = sc1.selectbox("选择已发布策略", list(name_to_id.keys()), key="adv_st_pick")
            top_n = sc2.number_input("条数", min_value=4, max_value=20, value=8, step=2, key="adv_st_topn")
            if sc3.button("🔍 运行单策略选股", key="adv_st_run", use_container_width=True):
                with st.spinner("正在扫描纯主板 10cm + 自动排雷..."):
                    st.session_state["screener_res"] = run_published_strategy_screener(
                        strategy_id=name_to_id[picked_label],
                        top_n=int(top_n),
                        apply_risk_shield=True,
                        hide_danger=True,
                        check_earnings_online=False,
                    )
            s_res = st.session_state.get("screener_res")
            if s_res and s_res.get("ok") and not s_res["df"].empty:
                sdf_adv = s_res["df"].copy()
                ev_adv = st.dataframe(
                    sdf_adv,
                    use_container_width=True,
                    hide_index=True,
                    height=min(620, 48 + 36 * len(sdf_adv)),
                    on_select="rerun",
                    selection_mode="single-row",
                    key="adv_st_df_sel",
                )
                sel_adv = (ev_adv.get("selection") or {}).get("rows") or []
                prev_adv_sel = st.session_state.get("adv_prev_sel_rows", [])
                st.session_state["adv_prev_sel_rows"] = list(sel_adv)
                if sel_adv and "symbol" in sdf_adv.columns:
                    ra = sdf_adv.iloc[sel_adv[0]]
                    st.markdown("<div id='adv-kline-anchor'></div>", unsafe_allow_html=True)
                    aa1, aa2 = st.columns([3.2, 1.4])
                    aa1.caption(f"当前选中：**{ra.get('name', '')} ({ra['symbol']})**")
                    run_ai_adv = aa2.button(
                        f"🤖 AI 分析 {ra.get('name', '')}",
                        type="primary",
                        use_container_width=True,
                        key=f"adv_ai_btn_{ra['symbol']}",
                    )
                    _render_ai_stock_diagnosis_panel(
                        symbol=str(ra["symbol"]),
                        name=str(ra.get("name", "")),
                        row_context=ra.to_dict(),
                        market_context=clk,
                        key_prefix="adv",
                        trigger_now=run_ai_adv,
                    )
                    _render_local_daily_kline(
                        symbol=str(ra["symbol"]),
                        name=str(ra.get("name", "")),
                        buy_price=float(pd.to_numeric(ra.get("现价", 0), errors="coerce") or 0),
                        defense_price=float(pd.to_numeric(ra.get("建议防守位", 0), errors="coerce") or 0),
                        target_price=float(pd.to_numeric(ra.get("建议止盈位", 0), errors="coerce") or 0),
                        days=120,
                    )
                    if sel_adv != prev_adv_sel:
                        _scroll_to_anchor("adv-kline-anchor")
                else:
                    st.caption("💡 点击上方表格任意一行，自动跳转到下方查看该股本地日K线。")

    # 底部留白，确保页面能顺畅滚到底部查看完整表格
    st.markdown("<div style='height: 60px;'></div>", unsafe_allow_html=True)


def _render_sentiment_anchor_tab() -> None:
    """Tab 2：AI 情绪因子（每日新闻早报 + 大神盘前锚定早盘实时核验）驱动 V2.6 精选 12 支."""
    from datetime import datetime as _dt

    st.caption(
        f"📡 **工作原理**：① 读取 [每日要闻早报]({NEWS_BRIEF_BASE_URL}) 提炼利好主线；"
        "② 拆解大神盘前策略为早盘可量化锚定条件；③ 盘中任意时刻点击即按此刻盘面实时核验锚定并动态选股（支持开启 1 分钟自动刷新）；"
        "④ 叠加同一套定稿版 **V2.6 选股策略**（硬排雷 + Stretch_Z控高 + 动态资金进攻方向 + 活跃/形态优中选优），精选输出 **最多 12 支** 标的。"
    )

    # 初始化本地持久化盘前计划与新闻缓存
    if "sent_premarket_plan" not in st.session_state:
        st.session_state["sent_premarket_plan"] = load_premarket_plan()
    if "sent_news_raw" not in st.session_state:
        with st.spinner("正在拉取每日要闻早报（daily-news-brief）..."):
            raw_n = fetch_daily_news_brief()
            st.session_state["sent_news_raw"] = raw_n
            st.session_state["sent_news_ana"] = extract_news_bullish_themes(raw_n, use_ai=False) if raw_n.get("ok") else {}

    plan = st.session_state["sent_premarket_plan"]
    news_raw = st.session_state.get("sent_news_raw") or {}
    news_ana = st.session_state.get("sent_news_ana") or {}

    # === 第一区：左右双卡（新闻早报利好 + 大神盘前策略输入与拆解） ===
    col_news, col_plan = st.columns([1.05, 1.15])

    with col_news.container(border=True):
        st.markdown("#### 📰 1. 每日新闻早报 · 利好板块提炼")
        avail_dates = news_raw.get("available_dates") or []
        nc1, nc2, nc3 = st.columns([1.2, 1.0, 1.2])
        sel_news_dt = nc1.selectbox(
            "早报日期",
            options=avail_dates if avail_dates else [news_raw.get("date") or "最新"],
            index=0,
            key="sent_news_date_sel",
        )
        use_ai_news = nc2.checkbox("🤖 启用AI提炼", value=True, key="sent_use_ai_news", help="已配置本机AI/API时调用大模型深度提炼，未配置自动用高精度产业词典兜底")
        if nc3.button("🔄 拉取并提炼", use_container_width=True, key="sent_btn_refresh_news"):
            with st.spinner("正在拉取最新新闻早报并提炼利好板块..."):
                dt_arg = sel_news_dt if sel_news_dt in avail_dates else None
                nr = fetch_daily_news_brief(target_date=dt_arg, force_refresh=True)
                st.session_state["sent_news_raw"] = nr
                st.session_state["sent_news_ana"] = extract_news_bullish_themes(nr, use_ai=use_ai_news) if nr.get("ok") else {}
                st.session_state.pop("sent_live_eval", None)
                st.rerun()

        if not news_raw.get("ok"):
            st.error(news_raw.get("error") or "新闻早报拉取失败")
        else:
            st.caption(
                f"📅 **{news_raw.get('date')}**（更新：{news_raw.get('updated_at','-')}） | "
                f"引擎：`{news_ana.get('engine', '本地规则')}` | 宏观定调：**{news_ana.get('macro_tone', '-')}**"
            )
            if news_raw.get("editor_note"):
                st.info(news_raw["editor_note"])
            b_list = news_ana.get("bullish_themes") or []
            if b_list:
                bdf = pd.DataFrame([
                    {
                        "利好主线": x["theme"],
                        "新闻加分": f"+{float(x.get('score', 0)):.1f}",
                        "催化关键词": " / ".join(x.get("catalysts") or [])[:28],
                        "核心逻辑": x.get("reason", ""),
                    }
                    for x in b_list
                ])
                st.dataframe(bdf, use_container_width=True, hide_index=True, height=min(245, 42 + 35 * len(bdf)))
            risks = news_ana.get("risk_alerts") or []
            if risks:
                st.caption("⚠️ **新闻风险提醒**：" + "；".join(risks[:2]))

    with col_plan.container(border=True):
        st.markdown("#### 📜 2. 大神盘前策略 · 早盘锚定拆解")
        st.caption(
            f"当前存档更新时间：`{plan.get('updated_at', '-')}` | 解析引擎：`{plan.get('engine', '-')}` | "
            f"已拆解 **{len(plan.get('sector_anchors') or [])}** 个板块、**{len(plan.get('all_named_stocks') or [])}** 只点名股"
        )
        with st.expander("✏️ 粘贴 / 更新明日大神盘前策略原文", expanded=False):
            raw_in = st.text_area(
                "直接粘贴盘前策略全文（自动去水帖、自动识别股票代码与 15/20/30 分钟锚定条件）",
                value=str(plan.get("raw_text") or ""),
                height=220,
                key="sent_premarket_textarea",
            )
            pc1, pc2 = st.columns([1.2, 1.2])
            use_ai_plan = pc1.checkbox("🤖 优先AI结构化拆解", value=True, key="sent_use_ai_plan")
            if pc2.button("💾 重新解析并保存锚定", type="primary", use_container_width=True, key="sent_btn_parse_plan"):
                if len(raw_in.strip()) < 20:
                    st.warning("请先粘贴完整的盘前策略文本。")
                else:
                    with st.spinner("正在去水并结构化拆解盘前板块锚定条件..."):
                        new_plan = parse_premarket_strategy(raw_in, use_ai=use_ai_plan, save=True)
                        st.session_state["sent_premarket_plan"] = new_plan
                        st.session_state.pop("sent_live_eval", None)
                        st.rerun()

        m_notes = plan.get("market_notes") or []
        d_notes = plan.get("discipline_notes") or []
        if m_notes:
            st.markdown("**🧭 大盘与仓位要点**：")
            for mn in m_notes[:3]:
                st.caption(f"• {mn}")
        if d_notes:
            with st.expander("📌 展开跨年/选股核心纪律摘录", expanded=False):
                for dn in d_notes:
                    st.caption(f"• {dn}")

    # === 第二区：早盘实时锚定核验 & 情绪驱动 12 支精选选股 ===
    st.markdown("#### 🎯 3. 盘中实时锚定核验 & 情绪加分动态选股（总计精选 12 支）")
    k1, k2, k3, k4, k5, k6 = st.columns([1.25, 1.05, 0.9, 1.15, 1.35, 1.15])
    focus_boosted = k1.checkbox(
        "🎯 仅聚焦情绪加分板块",
        value=True,
        key="sent_focus_boosted",
        help="勾选后只在新闻利好或早盘锚定达标/加分的板块内用 V2.6 策略精选 12 支；取消则全市场主线叠加情绪分排序",
    )
    sim_prev = k2.checkbox(
        "🧪 盘前模拟演练",
        value=False,
        key="sent_sim_prev",
        help="非交易时段/盘前未开盘时，勾选可用上一交易日盘口模拟核验锚定并试跑 12 支选股；09:25 后自动走实时盘口",
    )
    total_cap = k3.number_input("精选总数", min_value=6, max_value=18, value=12, step=2, key="sent_total_cap")
    max_z_sent = k4.slider("控高上限 (Z)", min_value=1.0, max_value=2.6, value=1.8, step=0.1, key="sent_max_z")
    run_sent_btn = k5.button("🚀 核验锚定并精选12支", type="primary", use_container_width=True, key="sent_btn_run_all")
    auto_sent_refresh = k6.toggle(
        "🟢 1分钟自动选股",
        value=False,
        key="sent_auto_refresh",
        help="开启后每 60 秒自动核验锚定并按此刻盘面重选 12 支；关闭时点一次按当时盘面选一次",
    )

    def _render_sent_live_and_pick(force_run: bool = False, is_auto: bool = False) -> None:
        now_ts = time.time()
        last_ts = float(st.session_state.get("sent_last_scan_ts") or 0.0)
        due_auto = is_auto and ("sent_scan_res" not in st.session_state or (now_ts - last_ts) >= 55.0)
        need_eval = ("sent_live_eval" not in st.session_state) or force_run or due_auto
        need_scan = force_run or due_auto

        if need_eval:
            with st.spinner("正在拉取 0 积分实时盘口，核验盘前核心锚定股与 ETF 兑现情况..."):
                ev_new = evaluate_anchors_and_sentiment_live(
                    plan=plan,
                    news_analysis=news_ana,
                    simulate_prev_close=sim_prev,
                )
                st.session_state["sent_live_eval"] = ev_new

        ev_res = st.session_state.get("sent_live_eval") or {}
        if ev_res:
            auto_badge = (
                f" · 🟢 1分钟自动动态选股已开启（上次重选 `{st.session_state.get('sent_last_scan_str', '-')}`）"
                if is_auto
                else ""
            )
            st.caption(f"{ev_res.get('session_note', '')} · 盘口刷新 `{ev_res.get('captured_at', '-')}`{auto_badge}")
            # 大盘破位 & 全市场情绪先锋实时监控 3 卡片
            ma = ev_res.get("market_anchor_eval") or {}
            if ma:
                m1, m2, m3 = st.columns([1.65, 1.25, 1.1])
                sup_txt = " / ".join(f"{x:.0f}" for x in (ma.get("supports") or [])) or "—"
                res_txt = " / ".join(f"{x:.0f}" for x in (ma.get("resistances") or [])) or "—"
                idx_pct_s = f" ({ma['index_pct']:+.2f}%)" if ma.get("index_pct") is not None else ""
                with m1.container(border=True):
                    st.caption(f"🧭 {ma.get('index_name', '上证指数')} 实时破位监测 · 支撑 `{sup_txt}` | 压力 `{res_txt}`")
                    st.markdown(f"**{ma.get('index_status', '-')}**{idx_pct_s}")
                    st.caption(ma.get("index_action", ""))
                pio = ma.get("pioneer") or {}
                with m2.container(border=True):
                    st.caption(f"🔥 全市场情绪先锋 · {pio.get('name', '未配置')} ({pio.get('symbol', '')[:6]})")
                    st.markdown(f"**{pio.get('status', '待配置')}**")
                    if pio.get("now"):
                        st.caption(f"现价 `{pio['now']:.2f}` · 先锋封板带情绪，深水警惕核按")
                temp_v = ma.get("premarket_temp")
                with m3.container(border=True):
                    st.caption("🌡️ 盘前全市场情绪温度")
                    if temp_v is not None:
                        t_tag = "❄️ 极度冰点(防踩踏·博强修复)" if temp_v <= 20 else ("🔥 情绪高潮(防分歧)" if temp_v >= 80 else "🟡 震荡中性")
                        st.markdown(f"**{temp_v:.0f} 度 · {t_tag}**")
                    else:
                        st.markdown("**未标注**")
                    st.caption(f"盘中跌破支撑 `{sup_txt}` 优先控仓防守")

                lvl = ma.get("index_level")
                if lvl == "severe_break":
                    st.error(f"🚨 **大盘严重破位警报**：{ma.get('index_status')} —— {ma.get('index_action')}")
                elif lvl == "support_break":
                    st.warning(f"⚠️ **大盘破位预警**：{ma.get('index_status')} —— {ma.get('index_action')}")

            sec_df: pd.DataFrame = ev_res.get("sector_eval_df", pd.DataFrame())
            if not sec_df.empty:
                st.dataframe(sec_df, use_container_width=True, hide_index=True, height=min(340, 44 + 35 * len(sec_df)))
            rule_df: pd.DataFrame = ev_res.get("rule_detail_df", pd.DataFrame())
            if not rule_df.empty:
                with st.expander(f"🔍 展开逐条锚定标的实时盘口核验明细（共 {len(rule_df)} 条规则）", expanded=False):
                    st.dataframe(rule_df, use_container_width=True, hide_index=True, height=min(480, 44 + 35 * len(rule_df)))

        if need_scan:
            quote_src = "tencent" if "腾讯" in str(st.session_state.get("s3_quote_src", "腾讯")) else "tdx"
            with st.spinner(f"正在叠加「新闻利好 + 盘前锚定」情绪分，按此刻盘面精选最多 {int(total_cap)} 支主板 10cm 候选股..."):
                sent_scan_new = run_three_scenarios_scanner(
                    quote_source=quote_src,
                    max_stretch_z=float(max_z_sent),
                    theme_bonus_map=ev_res.get("theme_bonus_map") or {},
                    theme_bonus_reasons=ev_res.get("theme_bonus_reasons") or {},
                    anchor_boost_symbols=ev_res.get("anchor_boost_symbols") or {},
                    focus_boosted_themes_only=bool(focus_boosted),
                    total_limit=int(total_cap),
                )
                st.session_state["sent_scan_res"] = sent_scan_new
                st.session_state["sent_last_scan_ts"] = time.time()
                st.session_state["sent_last_scan_str"] = _dt.now().strftime("%H:%M:%S")

        sent_scan = st.session_state.get("sent_scan_res")
        if not sent_scan:
            st.info("点击上方 **「🚀 核验锚定并精选12支」** 或开启 **「🟢 1分钟自动选股」**，按此刻实时盘面输出精选 12 支候选股。")
        elif not sent_scan.get("ok"):
            st.error(sent_scan.get("error") or "选股失败")
        else:
            atk_dirs_s = sent_scan.get("attack_directions") or []
            if atk_dirs_s:
                atk_s_str = " ｜ ".join(
                    f"**{d['mode']} · {d['theme']}**（进攻分 `{d['score']}` / 封板 `{d['zt_cnt']}` / 均涨 `{d['avg_pct']:+.1f}%`）"
                    for d in atk_dirs_s
                )
                st.caption(f"🧭 **此刻盘面资金主攻方向**：{atk_s_str}")
            sdf_s: pd.DataFrame = sent_scan.get("df", pd.DataFrame())
            sc_cnt = sent_scan.get("scene_counts") or {}
            if sdf_s.empty:
                st.warning("当前情绪加分板块下暂无同时满足严选形态与排雷规则的标的（可取消勾选「仅聚焦情绪加分板块」扩大视野，或开启 1 分钟自动刷新等待盘面放量）。")
            else:
                st.success(
                    f"✅ 本轮情绪驱动精选共输出 **{len(sdf_s)} 支** 主板 10cm 标的（刷新于 `{st.session_state.get('sent_last_scan_str', '-')}`）"
                    f"（⚡热板优先 {sc_cnt.get('⚡早盘热板·活跃优先', 0)} · 🔥活跃池 {sc_cnt.get('🔥活跃基因池(涨停/放量)', 0)} · 📐策略池 {sc_cnt.get('📐策略形态池(趋势/低吸)', 0)}）"
                )
                compact_rows = []
                k_labels = []
                k_map = {}
                for r in sdf_s.to_dict(orient="records"):
                    buy_px = r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"]
                    tier_s = str(r.get("选股分层", "")).replace("⚡早盘热板·活跃优先", "⚡热板优先").replace("🔥活跃基因池(涨停/放量)", "🔥活跃池").replace("📐策略形态池(趋势/低吸)", "📐策略池")
                    sc_short = str(r.get("买入场景", "")).split("·")[0]
                    risk_s = str(r.get("形态风险", "✅")).replace("✅形态健康", "✅")
                    lbl = f"{r['name']} ({r['symbol']}) · {r['主线板块']}"
                    k_labels.append(lbl)
                    k_map[lbl] = r
                    compact_rows.append({
                        "分层": tier_s,
                        "名称(代码)": f"{r['name']} ({r['symbol'][:6]})",
                        "主线板块": r["主线板块"],
                        "情绪分": f"{float(r.get('情绪加分', 0.0)):+.1f}",
                        "场景 / 基因": f"{sc_short} · {r.get('活跃基因', '')}",
                        "现价 / 涨跌": f"{r['现价']:.2f} ({r['涨跌(%)']:+.2f}%)",
                        "量比 / 拉伸Z": f"{r['预估量比']:.2f}x / Z={float(r.get('拉伸Z', 0.0)):.2f}",
                        "买 / 防守 / 止盈": f"{buy_px:.2f} / {r['建议防守位']:.2f} / {r['第一止盈位']:.2f}",
                        "情绪催化 & 选股理由": f"{risk_s} {str(r.get('选股理由', ''))}",
                    })
                cdf_s = pd.DataFrame(compact_rows)
                ev_sent_tbl = st.dataframe(
                    cdf_s,
                    use_container_width=True,
                    hide_index=True,
                    height=min(560, 48 + 36 * len(cdf_s)),
                    on_select="rerun",
                    selection_mode="multi-row",
                    column_config={"情绪催化 & 选股理由": st.column_config.TextColumn("情绪催化 & 选股理由", width="large")},
                    key="sent_12_df",
                )
                sel_idx = (ev_sent_tbl.get("selection") or {}).get("rows") or []
                p1, p2, p3 = st.columns([2.0, 1.3, 1.3])
                p1.caption("💡 勾选左侧行可一键推送到 AI 盯盘雷达或下方特殊利好重点监控池。")
                if p2.button(
                    f"🌟 加入特殊利好池 ({len(sel_idx)}只)",
                    disabled=len(sel_idx) == 0,
                    use_container_width=True,
                    key="sent_push_catalyst_btn",
                ):
                    cat_items = []
                    for idx_i in sel_idx:
                        if 0 <= idx_i < len(k_labels):
                            rr = k_map[k_labels[idx_i]]
                            cat_items.append({
                                "symbol": rr["symbol"],
                                "name": rr["name"],
                                "catalyst": f"{rr['主线板块']}利好",
                                "tier": "2️⃣ 重点实战",
                                "z": float(rr.get("拉伸Z", 0.0)),
                                "overhead": 0.0,
                                "avg5_yi": float(rr.get("5日均额(亿)", 0.0)),
                                "note": str(rr.get("选股理由", ""))[:65],
                            })
                    if cat_items:
                        add_to_catalyst_pool(cat_items)
                        st.toast(f"🌟 已加入 {len(cat_items)} 只标的至下方特殊利好重点监控池！")
                        st.rerun()
                if p3.button(
                    f"🚀 推送至AI盯盘 ({len(sel_idx)}只)",
                    type="primary",
                    disabled=len(sel_idx) == 0,
                    use_container_width=True,
                    key="sent_push_watch_btn",
                ):
                    payload = []
                    for idx_i in sel_idx:
                        if 0 <= idx_i < len(k_labels):
                            rr = k_map[k_labels[idx_i]]
                            buy_px = rr["分时均价"] if rr.get("分时均价", 0) > 0 else rr["现价"]
                            payload.append({
                                "symbol": rr["symbol"],
                                "name": rr["name"],
                                "source_strategy": f"情绪锚定12支·{rr.get('买入场景','')}",
                                "position_status": "空仓观察(待买)",
                                "watch_mode": "波段趋势(吃主升)",
                                "buy_price": buy_px,
                                "defense_price": rr["建议防守位"],
                                "target_price": rr["第一止盈位"],
                                "risk_summary": rr.get("选股理由", "")[:80],
                            })
                    if payload:
                        push_to_watch_radar(payload)
                        st.session_state.pop("latest_watch_df", None)
                        st.toast(f"✅ 已推送 {len(payload)} 只情绪精选标的至 AI 盯盘雷达！")

                if sel_idx:
                    rr = k_map[k_labels[sel_idx[-1]]]
                    with st.expander(f"📈 日K线 & 🤖 AI 深度诊断：{rr['name']} ({rr['symbol']})", expanded=True):
                        da1, da2 = st.columns([3.2, 1.4])
                        da1.caption(f"主线：**{rr['主线板块']}** | 情绪分：**{float(rr.get('情绪加分', 0.0)):+.1f}** | 场景：**{rr['买入场景']}**")
                        run_ai_s = da2.button(
                            f"🤖 AI 深度诊断 {rr['name']}",
                            type="primary",
                            use_container_width=True,
                            key=f"sent_ai_btn_{rr['symbol']}",
                        )
                        _render_ai_stock_diagnosis_panel(
                            symbol=str(rr["symbol"]),
                            name=str(rr["name"]),
                            row_context=rr,
                            market_context=sent_scan.get("clock"),
                            key_prefix="sent12",
                            trigger_now=run_ai_s,
                        )
                        buy_px = rr["分时均价"] if rr.get("分时均价", 0) > 0 else rr["现价"]
                        _render_local_daily_kline(
                            symbol=str(rr["symbol"]),
                            name=str(rr["name"]),
                            buy_price=buy_px,
                            defense_price=float(rr["建议防守位"]),
                            target_price=float(rr["第一止盈位"]),
                            days=120,
                        )

    if auto_sent_refresh:
        if run_sent_btn:
            st.session_state["sent_last_scan_ts"] = 0.0

        @st.fragment(run_every=60)
        def _auto_sent_scan_fragment() -> None:
            _render_sent_live_and_pick(force_run=False, is_auto=True)

        _auto_sent_scan_fragment()
    else:
        _render_sent_live_and_pick(force_run=run_sent_btn, is_auto=False)

    # === 第四区：独立「🌟 特殊利好重点监控池」（专表记录特殊利好催化标的，支持 5 秒自动盯盘刷新） ===
    st.divider()
    st.markdown("#### 🌟 4. 特殊利好重点监控池（专表追踪 · 如网安/量子科技催化）")
    cp1, cp2, cp3 = st.columns([1.8, 1.2, 2.2])
    cat_auto_refresh = cp1.toggle(
        "🟢 开启 5 秒自动刷新盘口",
        value=False,
        key="cat_pool_auto_toggle",
        help="早盘盯盘时打开，每 5 秒 0 积分自动刷新本表全部特殊利好标的的实时涨跌、封板与均价承接状态",
    )
    manual_cat_ref = cp2.button("🔄 立即刷新监控池", use_container_width=True, key="cat_pool_ref_btn")
    cp3.caption("💡 独立专表持久化在本地，点击任意行查看日K，勾选后可一键推送至 AI 盯盘雷达或移出。")

    def _render_catalyst_table_body() -> None:
        cdf_live = fetch_catalyst_pool_live()
        if cdf_live.empty:
            st.info("特殊利好监控池为空，可在下方手工添加或从上方精选表勾选加入。")
            return
        show_cols = [c for c in cdf_live.columns if not c.startswith("_")]
        ev_cat = st.dataframe(
            cdf_live[show_cols],
            use_container_width=True,
            hide_index=True,
            height=min(560, 46 + 36 * len(cdf_live)),
            on_select="rerun",
            selection_mode="multi-row",
            column_config={"重点监控要点": st.column_config.TextColumn("重点监控要点", width="large")},
            key="cat_pool_live_df",
        )
        cat_sel = (ev_cat.get("selection") or {}).get("rows") or []
        cb1, cb2, cb3 = st.columns([2.2, 1.3, 1.1])
        cb1.caption(f"当前共重点监控 **{len(cdf_live)}** 只特殊利好标的（刷新于 `{pd.Timestamp.now().strftime('%H:%M:%S')}`）")
        if cb2.button(
            f"🚀 推送选中 ({len(cat_sel)}只) 至 AI 盯盘",
            type="primary",
            disabled=len(cat_sel) == 0,
            use_container_width=True,
            key="cat_to_radar_btn",
        ):
            payload = []
            for idx_i in cat_sel:
                rr = cdf_live.iloc[idx_i]
                px = float(rr["现价"] or 0)
                payload.append({
                    "symbol": str(rr["_symbol"]),
                    "name": str(rr["_name"]),
                    "source_strategy": f"特殊利好池·{rr['利好主题']}",
                    "position_status": "空仓观察(待买)",
                    "watch_mode": "波段趋势(吃主升)",
                    "buy_price": px,
                    "defense_price": round(px * 0.96, 2) if px > 0 else 0.0,
                    "target_price": round(px * 1.07, 2) if px > 0 else 0.0,
                    "risk_summary": str(rr["重点监控要点"])[:80],
                })
            if payload:
                push_to_watch_radar(payload)
                st.session_state.pop("latest_watch_df", None)
                st.toast(f"✅ 已推送 {len(payload)} 只特殊利好标的至 AI 盯盘雷达！")
        if cb3.button(
            f"🗑️ 移出选中 ({len(cat_sel)}只)",
            disabled=len(cat_sel) == 0,
            use_container_width=True,
            key="cat_del_sel_btn",
        ):
            rm_syms = [str(cdf_live.iloc[i]["_symbol"]) for i in cat_sel]
            remove_from_catalyst_pool(rm_syms)
            st.rerun()

        if cat_sel:
            rr = cdf_live.iloc[cat_sel[-1]]
            px = float(rr["现价"] or 0)
            with st.expander(f"📈 特殊利好池日K：{rr['_name']} ({rr['_symbol']})", expanded=True):
                _render_local_daily_kline(
                    symbol=str(rr["_symbol"]),
                    name=str(rr["_name"]),
                    buy_price=px,
                    defense_price=round(px * 0.96, 2) if px > 0 else 0.0,
                    target_price=round(px * 1.07, 2) if px > 0 else 0.0,
                    days=120,
                )

    if cat_auto_refresh:
        @st.fragment(run_every=5)
        def _auto_cat_pool() -> None:
            _render_catalyst_table_body()

        _auto_cat_pool()
    else:
        _ = manual_cat_ref
        _render_catalyst_table_body()

    with st.expander("➕ 手工添加特殊利好监控标的", expanded=False):
        ca1, ca2, ca3, ca4, ca5 = st.columns([1.0, 1.1, 1.1, 1.8, 0.9])
        c_sym = ca1.text_input("代码/简称", placeholder="如 003040", key="cat_add_sym")
        c_cat = ca2.text_input("利好主题", value="网安/量子利好", key="cat_add_topic")
        c_tier = ca3.selectbox("梯队定位", ["1️⃣ 情绪先锋", "1️⃣ 连板风向", "2️⃣ 重点实战", "3️⃣ 压制待破", "⚠️ 观察风向"], index=2, key="cat_add_tier")
        c_note = ca4.text_input("监控要点", placeholder="如 分歧低吸 / 放量突破", key="cat_add_note")
        if ca5.button("加入专表", type="primary", use_container_width=True, key="cat_add_btn"):
            if c_sym.strip():
                add_to_catalyst_pool([{"symbol": c_sym.strip(), "catalyst": c_cat.strip(), "tier": c_tier, "note": c_note.strip()}])
                st.toast(f"🌟 已加入特殊利好监控池：{c_sym.strip()}")
                st.rerun()

    st.markdown("<div style='height: 60px;'></div>", unsafe_allow_html=True)


def _render_anomaly_body(min_amt_yi: float, min_speed_pct: float, auto_scan: bool, auto_push_ign: bool) -> None:
    """全主板异动扫描核心区域（支持手动一键扫描或局部定时巡航）."""
    if auto_scan or ("anomaly_scan_res" not in st.session_state and st.session_state.get("anomaly_manual_trigger")):
        st.session_state["anomaly_manual_trigger"] = False
        with st.spinner("🚀 正在 0 积分并发扫描全沪深主板 3,100+ 只非 ST 标的..."):
            st.session_state["anomaly_scan_res"] = scan_mainboard_anomalies(
                min_amt_yi=min_amt_yi,
                min_speed_pct=min_speed_pct,
                exclude_limit_up=True,
                max_per_type=12,
                auto_push_ignition=auto_push_ign,
            )

    res = st.session_state.get("anomaly_scan_res")
    if not res:
        st.info("点击上方 **「🚀 立即扫全主板」** 或打开 **「🟢 开启自动巡航」**，约 2 秒即可捕获全主板 10cm 盘中异动（首波瞬时点火自动进入 AI 盯盘监控，回踩经 AI 分时二次确认后弹买入信号）。")
        return
    if not res.get("ok"):
        st.error(res.get("error") or "异动扫描失败")
        return

    if res.get("auto_pushed"):
        st.session_state.pop("latest_watch_df", None)
        st.success(
            "⚡ **首波瞬时点火已自动进入 AI 盯盘监控（等回踩二次确认后弹买入信号）**："
            + " 、 ".join(res["auto_pushed"])
        )

    counts = res.get("counts") or {}
    speed_hint = (
        f" · 涨速对比间隔 `{res.get('prev_gap_sec', 0)}秒`"
        if res.get("has_prev_frame")
        else " · 💡 再点一次扫描或开启自动巡航，即可激活【⚡瞬时火箭点火】前后帧涨速捕捉"
    )
    st.caption(
        f"📡 **{res.get('captured_at')}** | 已扫全主板 **{res.get('scanned_count', 0)} 只**（耗时 `{res.get('elapsed_sec', 0)}s`）"
        f" | ⚡火箭 `{counts.get('⚡瞬时火箭点火', 0)}` · 🌊V反 `{counts.get('🌊深水V反/反核', 0)}` "
        f"· 🔥放量 `{counts.get('🔥放量抢筹突破', 0)}` · 🛡️抗跌 `{counts.get('🛡️逆势抗跌走强', 0)}`{speed_hint}"
    )

    adf: pd.DataFrame = res.get("df")
    if adf is None or adf.empty:
        st.warning("当前盘口下暂无满足阈值的异动标的，可适当调低最低成交额或稍后再扫。")
        return

    cat_opt = st.radio(
        "异动类型筛选",
        options=["📋 全部异动", "⚡瞬时火箭点火", "🌊深水V反/反核", "🔥放量抢筹突破", "🛡️逆势抗跌走强"],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="anom_cat_radio",
    )
    view_df = adf.copy()
    if cat_opt != "📋 全部异动":
        view_df = view_df[view_df["异动类型"] == cat_opt].reset_index(drop=True)

    if view_df.empty:
        st.info(f"当前暂无【{cat_opt}】标的，可切换到「📋 全部异动」查看。")
        return

    show_cols = [
        "异动类型", "symbol", "name", "所属板块", "20日板", "现价", "涨跌(%)",
        "短线涨速(%)", "距低拉起(%)", "回踩买点", "建议防守位", "量比", "外盘(%)", "成交额(亿)", "异动摘要",
    ]
    show_cols = [c for c in show_cols if c in view_df.columns]
    st.caption("💡 **点击任意异动股行**：自动跳到下方看本地 ECharts 日K线并支持一键 AI 诊断；勾选多只后可一键推送至 AI 盯盘雷达。")
    ev = st.dataframe(
        view_df[show_cols],
        use_container_width=True,
        hide_index=True,
        height=min(620, 48 + 36 * len(view_df)),
        on_select="rerun",
        selection_mode="multi-row",
        column_config={"异动摘要": st.column_config.TextColumn("异动摘要", width="large")},
        key="anom_df_sel",
    )
    sel_rows = (ev.get("selection") or {}).get("rows") or []
    prev_sel = st.session_state.get("anom_prev_sel", [])
    added = [i for i in sel_rows if i not in prev_sel]
    st.session_state["anom_prev_sel"] = list(sel_rows)

    sel_syms = [str(view_df.iloc[i]["symbol"]) for i in sel_rows if 0 <= i < len(view_df)]
    p1, p2 = st.columns([1.8, 3.2])
    if p1.button(f"📲 推送已选 ({len(sel_syms)}只) 到 AI 盯盘雷达", type="primary", use_container_width=True, key="anom_push_btn"):
        if not sel_syms:
            st.warning("请先点击勾选至少 1 只异动标的。")
        else:
            sub = view_df[view_df["symbol"].isin(sel_syms)]
            payload = []
            for r in sub.to_dict(orient="records"):
                payload.append({
                    "symbol": r["symbol"],
                    "name": r["name"],
                    "source_strategy": f"全主板异动 | {r.get('异动类型', '')}",
                    "buy_price": float(r.get("回踩买点") or r.get("分时均价") or r.get("现价") or 0),
                    "defense_price": float(r.get("建议防守位") or 0),
                    "target_price": float(r.get("第一止盈位") or 0),
                    "watch_mode": "盘中实时盯盘",
                    "risk_summary": str(r.get("异动摘要") or ""),
                })
            cnt = push_to_watch_radar(payload)
            st.session_state.pop("latest_watch_df", None)
            st.success(f"已推送 {cnt} 只异动股至【🤖 实时 AI 盯盘雷达】（均已开启防接飞刀 AI 分时二次确认）！")
    p2.caption("⚠️ 异动追涨风险高：建议先推送到盯盘雷达，等回踩分时均价并经 AI 分时二次确认后再考虑低吸。")

    # 本地 ECharts 日K + 一键 AI 分析
    opts = {f"{r['name']} ({r['symbol']}) · {r['异动类型']}": r for r in view_df.to_dict(orient="records")}
    opt_labels = list(opts.keys())
    should_scroll = False
    if added and 0 <= added[-1] < len(opt_labels):
        st.session_state["anom_kline_pick"] = opt_labels[added[-1]]
        should_scroll = True
    elif st.session_state.get("anom_kline_pick") not in opts and opt_labels:
        st.session_state["anom_kline_pick"] = opt_labels[0]

    st.markdown("<div id='anom-kline-anchor'></div>", unsafe_allow_html=True)
    with st.expander("📈 异动股本地日 K 线 & 🤖 一键 AI 深度诊断", expanded=True):
        k1, k2, k3 = st.columns([2.2, 0.9, 1.3])
        k_pick = k1.selectbox("当前查看异动标的", options=opt_labels, key="anom_kline_pick")
        k_days = k2.selectbox("周期", options=[60, 90, 120, 250], index=2, format_func=lambda x: f"近 {x} 日", key="anom_kline_days")
        kr = opts[k_pick]
        k3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        run_ai_anom = k3.button(
            f"🤖 AI 分析 {kr['name']}",
            type="primary",
            use_container_width=True,
            key=f"anom_ai_btn_{kr['symbol']}",
        )
        _render_ai_stock_diagnosis_panel(
            symbol=str(kr["symbol"]),
            name=str(kr["name"]),
            row_context=kr,
            market_context=st.session_state.get("sector_clock_res"),
            key_prefix="anom",
            trigger_now=run_ai_anom,
        )
        _render_local_daily_kline(
            symbol=str(kr["symbol"]),
            name=str(kr["name"]),
            buy_price=float(kr.get("分时均价") or kr.get("现价") or 0),
            defense_price=float(kr.get("建议防守位") or 0),
            target_price=float(kr.get("第一止盈位") or 0),
            days=int(k_days),
        )
    if should_scroll:
        _scroll_to_anchor("anom-kline-anchor")


def _render_intraday_anomaly_tab() -> None:
    """Tab 4：全沪深主板 10cm 实时盘中异动捕获雷达（0 积分、约 2 秒扫全市场，自动排除 ST/双创/北交所）."""
    st.subheader("🚨 全沪深主板 10cm 实时异动雷达（3分钟首波点火 → 自动入监控 → 回踩AI二次确认弹买点）")
    c1, c2, c3, c4, c5, c6 = st.columns([1.3, 1.3, 1.5, 1.0, 0.9, 0.9])
    if c1.button("🚀 立即扫全主板", type="primary", use_container_width=True, key="anom_scan_now"):
        st.session_state.pop("anomaly_scan_res", None)
        st.session_state["anomaly_manual_trigger"] = True
    auto_cruise = c2.toggle("🟢 自动巡航", value=False, key="anom_auto_cruise")
    auto_push_ign = c3.toggle("⚡ 点火自动入监控", value=True, key="anom_auto_push_ign", help="首波瞬时点火一旦触发，自动按起爆腰部/均价设好回踩买点推入AI盯盘雷达")
    interval_opt = c4.selectbox("巡航频率", ["每 15 秒", "每 20 秒", "每 30 秒"], index=0, disabled=not auto_cruise, key="anom_interval")
    min_amt = c5.number_input("最小额(亿)", min_value=0.3, max_value=20.0, value=0.8, step=0.2, key="anom_min_amt")
    min_spd = c6.number_input("点火涨速%", min_value=0.8, max_value=5.0, value=1.2, step=0.2, key="anom_min_spd")

    run_every = {"每 15 秒": 15, "每 20 秒": 20, "每 30 秒": 30}[interval_opt] if auto_cruise else None
    if run_every:
        @st.fragment(run_every=run_every)
        def _auto_anom_fragment():
            _render_anomaly_body(float(min_amt), float(min_spd), auto_scan=True, auto_push_ign=auto_push_ign)
        _auto_anom_fragment()
    else:
        _render_anomaly_body(float(min_amt), float(min_spd), auto_scan=False, auto_push_ign=auto_push_ign)


def render_screener_and_watch() -> None:
    st.title("🎯 实战选股 & 🤖 AI 盯盘工作台")

    # 第一层（全局固定）：大盘周期仓位总闸 + 上证支撑破位监测 + 全市场情绪先锋与温度
    clk, plan, news_ana, ev_res = render_layer1_global_header()

    tab_pick, tab_watch = st.tabs([
        "🎯 极简实战选股（模式一 · 日K精选 / 模式二 · 盘中进攻）",
        "🤖 唯一 AI 盯盘台（移动止盈止损 + 特殊利好分组）",
    ])

    with tab_pick:
        mode_choice = st.radio(
            "选择实战模式",
            options=[
                "🌟 模式一：日K优质股精选池（盘中验真 Top 8 + 🐉妖股弱转强）",
                "⚡ 模式二：盘中进攻（动态资金方向 + 板块锚定 + 主板异动点火）",
            ],
            index=0,
            horizontal=True,
            label_visibility="collapsed",
            key="main_screener_mode_radio",
        )
        if "模式一" in mode_choice:
            render_mode1_unified_panel(
                clk=clk,
                render_kline_fn=_render_local_daily_kline,
                render_ai_diag_fn=_render_ai_stock_diagnosis_panel,
                scroll_anchor_fn=_scroll_to_anchor,
            )
        else:
            render_mode2_intraday_attack_panel(
                clk=clk,
                plan=plan,
                news_ana=news_ana,
                ev_res=ev_res,
                render_kline_fn=_render_local_daily_kline,
                render_ai_diag_fn=_render_ai_stock_diagnosis_panel,
            )

        with st.expander("🧪 高级工具：实验室单策略精筛（按需展开）", expanded=False):
            strategies = list_published_strategies(only_enabled=True)
            if not strategies:
                st.caption("暂无已发布策略。")
            else:
                name_to_id = {f"{s['name']} ({s['strategy_id']})": s["strategy_id"] for s in strategies}
                sc1, sc2, sc3 = st.columns([2.8, 1.0, 1.4])
                picked_label = sc1.selectbox("选择已发布策略", list(name_to_id.keys()), key="adv_st_pick")
                top_n_adv = sc2.number_input("条数", min_value=4, max_value=20, value=8, step=2, key="adv_st_topn")
                if sc3.button("🔍 运行单策略选股", key="adv_st_run", use_container_width=True):
                    with st.spinner("正在扫描纯主板 10cm + 自动排雷..."):
                        st.session_state["screener_res"] = run_published_strategy_screener(
                            strategy_id=name_to_id[picked_label],
                            top_n=int(top_n_adv),
                            apply_risk_shield=True,
                            hide_danger=True,
                            check_earnings_online=False,
                        )
                s_res = st.session_state.get("screener_res")
                if s_res and s_res.get("ok") and not s_res["df"].empty:
                    st.dataframe(s_res["df"], use_container_width=True, hide_index=True, height=min(480, 48 + 36 * len(s_res["df"])))
        st.markdown("<div style='height: 40px;'></div>", unsafe_allow_html=True)

    with tab_watch:
        st.subheader("AI 动态决策盯盘雷达（分批止盈50% + 保本抬升 + 移动止损 + 防飞刀二次确认）")

        # 总开关（默认关闭，早上想盯时再开）
        t1, t2 = st.columns([2.2, 3.8])
        watch_enabled = t1.toggle(
            "🟢 开启实时盯盘（关了就停刷新、停 AI、不弹窗）",
            value=False,
            key="live_watch_master_toggle",
        )
        if watch_enabled:
            t2.caption("📡 **运行中**：快频 0 积分刷新盘口 + 慢频 AI 结合大盘/板块动态研判并自动调整买点/防守/止盈锚点。")
        else:
            t2.caption("⏸️ **已暂停**（不轮询、不调 AI、不弹窗）。早上盯盘打开总开关即可；现在也可点下方按钮手动跑一次 AI 研判。")

        # 双频控制栏：快频行情 + 慢频 AI 动态决策 + 自动改锚开关
        r1, r2, r3, r4, r5 = st.columns([1.2, 1.5, 1.5, 1.4, 1.2])
        refresh_opt = r1.selectbox(
            "⏱️ 盘口刷新",
            options=["每 3 秒", "每 5 秒", "每 10 秒", "每 30 秒"],
            index=1,
            disabled=not watch_enabled,
        )
        run_every = {"每 3 秒": 3, "每 5 秒": 5, "每 10 秒": 10, "每 30 秒": 30}[refresh_opt] if watch_enabled else None

        ai_freq_opt = r2.selectbox(
            "🧠 AI 动态调锚频率",
            options=["仅手动触发", "每 3 分钟自动", "每 5 分钟自动（推荐）", "每 10 分钟自动"],
            index=2,
            disabled=not watch_enabled,
        )
        ai_interval_sec = {"仅手动触发": 0, "每 3 分钟自动": 180, "每 5 分钟自动（推荐）": 300, "每 10 分钟自动": 600}[ai_freq_opt]
        ai_auto_enabled = watch_enabled and ai_interval_sec > 0

        src_opt = r3.selectbox(
            "📡 实时盘口源",
            options=["腾讯免费 3 秒（0 积分）", "通达信 tdxAIDATA"],
            index=0,
        )
        quote_source = "tencent" if "腾讯" in src_opt else "tdx"

        auto_apply_anchors = r4.checkbox(
            "🎯 允许 AI 自动更新买/止损/止盈位",
            value=True,
            help="开启后，AI 结合大盘与板块给出的最新买点、防守位、止盈位会自动写回盯盘表并立即用于告警触发",
        )
        desktop_notify = r5.checkbox(
            "🔔 弹桌面通知",
            value=True,
            disabled=not watch_enabled,
        )

        b1, b2, b3, b4 = st.columns([1.8, 1.1, 1.1, 1.8])
        if b1.button("🤖 立即跑一次 AI 动态研判 & 调锚", type="primary"):
            st.session_state["last_ai_watch_ts"] = time.time()
            with st.spinner("正在采集五维盘面（大盘 + 板块涨停梯队 + 日内分时形态 + 均线压力支撑 + 持仓状态），交由 AI 动态研判..."):
                ai_cycle = run_ai_dynamic_watch_cycle(
                    quote_source=quote_source,
                    desktop_notify=desktop_notify and watch_enabled,
                    auto_apply_anchors=auto_apply_anchors,
                )
            st.session_state["watch_ai_cycle"] = ai_cycle
            st.rerun()
        manual_refresh = b2.button("🔄 单次刷新盘口")
        if b3.button("🔔 测试桌面弹窗"):
            ok_pop = send_test_desktop_notification()
            if ok_pop:
                sys_name = platform.system()
                if sys_name == "Windows":
                    st.toast("🔔 已发送 Windows 桌面气泡通知！如未看到请检查右下角系统通知/勿扰模式。")
                else:
                    st.toast("🔔 已发送 macOS 测试弹窗！如未看到请检查系统通知→脚本编辑器权限。")
            else:
                st.warning("当前系统暂不支持原生桌面弹窗，仅支持页面内横幅告警。")
        if b4.button("🧹 清空盯盘队列"):
            clear_watch_radar()
            st.session_state.pop("latest_watch_df", None)
            st.session_state.pop("watch_ai_cycle", None)
            st.rerun()

        # 顶部常驻：🔍 搜股自动载入（代码/简称模糊检索 → 自动带出实时现价/均价/均线/默认三锚点 → 一键导入盯盘列表）
        _render_quick_search_import_bar(quote_source=quote_source)

        # 实时盯盘区（实时刷新 / 单次刷新 / 缓存态统一共用可多选删除、改锚点、点开K线的交互表格）
        if watch_enabled and run_every is not None:
            @st.fragment(run_every=run_every)
            def _auto_radar() -> None:
                _render_live_radar_panel(
                    desktop_notify=desktop_notify,
                    quote_source=quote_source,
                    ai_auto_enabled=ai_auto_enabled,
                    ai_interval_sec=ai_interval_sec,
                    auto_apply_anchors=auto_apply_anchors,
                )

            _auto_radar()
        elif manual_refresh or "latest_watch_df" not in st.session_state:
            _render_live_radar_panel(
                desktop_notify=False,
                quote_source=quote_source,
                ai_auto_enabled=False,
                ai_interval_sec=0,
                auto_apply_anchors=auto_apply_anchors,
            )
        else:
            cached_df = st.session_state.get("latest_watch_df")
            _render_watch_table_and_actions(cached_df, key_suffix="cached")

        # 展示最近一次 AI 结合大盘与板块的动态研判结论 + 锚点变动日志
        ai_cycle = st.session_state.get("watch_ai_cycle")
        if ai_cycle:
            st.divider()
            if not ai_cycle.get("ok"):
                st.error(ai_cycle.get("error"))
            else:
                st.markdown(f"#### 🧠 AI 最新盘面定调（{ai_cycle.get('captured_at')}）")
                st.info(ai_cycle.get("market_summary") or "已完成本轮动态研判")
                if ai_cycle.get("anchor_changes"):
                    st.markdown("**🔄 AI 本轮动态调整的买卖锚点**：")
                    for ch in ai_cycle["anchor_changes"]:
                        st.markdown(f"- {ch}")
                zt_anchors = (ai_cycle.get("market_context") or {}).get("sector_zt_anchors") or []
                if zt_anchors:
                    with st.expander("🔥 本轮 AI 锚定的实时板块涨停梯队 & 炸板监控（Top 10）", expanded=True):
                        zdf = pd.DataFrame(zt_anchors).rename(
                            columns={
                                "sector": "板块",
                                "zt_cnt": "涨停",
                                "zb_cnt": "炸板",
                                "zb_rate": "炸板率(%)",
                                "max_lbc": "最高连板",
                                "early_zt_cnt": "10:30前封",
                                "stage": "锚定阶段",
                                "leaders": "领涨封板龙头",
                                "broken": "炸板股",
                            }
                        )
                        st.dataframe(zdf, use_container_width=True, hide_index=True)
                aud = ai_cycle.get("audit") or {}
                st.caption(
                    f"🛡️ 防幻觉数字核对：核查 {aud.get('total_checked', 0)} 处，命中实时数据包 {aud.get('matched', 0)} 处"
                    f"（通过率 {aud.get('pass_rate', 100)}%）| 仅作量化纪律参考，不构成投资建议。"
                )

        st.divider()
        render_auction_top20_panel(
            render_kline_fn=_render_local_daily_kline,
            render_ai_diag_fn=_render_ai_stock_diagnosis_panel,
        )

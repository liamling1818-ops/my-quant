"""工作区二（A）：📡 策略选股（自动排雷盾） ↔ AI 动态决策盯盘雷达."""

from __future__ import annotations

import platform
import time
import pandas as pd
import streamlit as st

from monitor.sector_clock import (
    compute_dynamic_sector_clock,
    run_three_scenarios_scanner,
)
from monitor.watchlist_bus import (
    POSITION_STATUS_OPTIONS,
    WATCH_MODE_OPTIONS,
    clear_watch_radar,
    list_watch_radar_live,
    push_to_watch_radar,
    record_reverse_t_sell,
    remove_from_watch_radar,
    run_ai_dynamic_watch_cycle,
    send_test_desktop_notification,
    update_watch_prices,
)
from quant.strategy_registry import list_published_strategies, run_published_strategy_screener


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
            else:
                st.success(f"🔔 {al['message']}")

    if live_df.empty:
        st.info("盯盘队列为空。请在「策略选股」页跑出候选股后点击【一键推送到盯盘雷达】，或在下方手工添加。")
    else:
        st.dataframe(live_df, use_container_width=True, hide_index=True)


def _render_three_scenarios_tab() -> None:
    """Tab 1：16大主线动态板块时钟 + 三大买入场景一站式实战选股."""
    st.subheader("🧭 16大活跃主线动态板块时钟 & 三大买入场景选股")
    st.caption(
        "动态时钟(活跃主线 + 历史T50/D50×阶段系数 + 跌停潮深空间锁 + 跷跷板拥挤度) → "
        "7项排雷双轨分流 → 三大买入场景(1A妖股/1B早盘绿盘/2板块共振控高/3A左侧4维加仓/3B双放量三浪绿盘低吸)。"
    )

    c_top1, c_top2, c_top3, c_top4 = st.columns([1.4, 1.3, 1.3, 1.6])
    src_s = c_top1.selectbox("实时行情源", ["腾讯免费(0积分)", "通达信 tdxAIDATA"], index=0, key="s3_quote_src")
    quote_src = "tencent" if "腾讯" in src_s else "tdx"
    max_per = c_top2.number_input("每场景展示(双榜各半)", min_value=2, max_value=12, value=6, step=2, key="s3_max_per")
    only_active_clk = c_top3.checkbox("时钟仅看活跃主线", value=True, key="s3_only_active")
    run_scan = c_top4.button("🚀 一键扫描三大买入场景", type="primary", use_container_width=True)

    if st.button("🔄 刷新动态板块时钟", key="btn_refresh_clock"):
        st.session_state["sector_clock_res"] = compute_dynamic_sector_clock(force_refresh=True)

    if "sector_clock_res" not in st.session_state:
        with st.spinner("正在计算 16 大主线动态板块时钟（本地数据湖 DuckDB 聚合）..."):
            st.session_state["sector_clock_res"] = compute_dynamic_sector_clock()

    clk = st.session_state.get("sector_clock_res") or {}
    if not clk.get("ok"):
        st.error(clk.get("error") or "无法计算板块时钟")
        return

    ms = clk.get("market_summary") or {}
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("数据日期", clk.get("as_of_date", "-"))
    m2.metric("市场阶段 / 周期系数", f"{clk.get('market_regime')} (×{clk.get('regime_mult')})")
    m3.metric("全A涨停 / 跌停", f"{ms.get('mkt_zt', 0)} / {ms.get('mkt_dt', 0)}")
    m4.metric("3日累计跌停", f"{ms.get('mkt_dt_3d', 0)} 家")
    m5.metric("成交额 / 上涨占比", f"{ms.get('total_amt_yi', 0):.0f}亿 / {ms.get('up_ratio', 0)}%")

    if clk.get("crash_wave_lock"):
        st.error("🔒 **系统性跌停潮深空间锁已触发**（3日跌停≥90且当日≥25）：自动拦截浅回调抄底，仅放行深跌企稳（回撤≥14%且≥7天）！")
    else:
        st.success("✅ **跌停潮深空间锁未触发**：正常按各主线动态标尺（T50/D50）判定 4 维左侧共振与右侧回踩。")

    clk_df: pd.DataFrame = clk["clock_df"]
    show_cols = [
        "主线板块", "活跃", "阶段判定", "10日涨停", "今日涨停", "炸板率(%)",
        "今日涨跌(%)", "回调天数", "自高点回撤(%)", "量能比峰值",
        "动态标尺(天/幅)", "4维命中", "跷跷板属性", "拥挤分位(%)", "策略动作建议",
    ]
    view_clk = clk_df[clk_df["_is_active"]] if only_active_clk else clk_df
    st.dataframe(view_clk[show_cols], use_container_width=True, hide_index=True)

    st.divider()
    if run_scan:
        with st.spinner("正在执行 7 项排雷盾 + 活跃主线过滤 + 历史同涨停搭档匹配 + 三大买入场景扫描..."):
            scan_res = run_three_scenarios_scanner(quote_source=quote_src, max_per_scene=int(max_per))
        st.session_state["s3_scan_res"] = scan_res
        if scan_res.get("ok") and scan_res.get("clock"):
            st.session_state["sector_clock_res"] = scan_res["clock"]

    scan_res = st.session_state.get("s3_scan_res")
    if scan_res:
        if not scan_res.get("ok"):
            st.error(scan_res.get("error"))
        else:
            sdf: pd.DataFrame = scan_res["df"]
            sc_cnt = scan_res.get("scene_counts") or {}
            if sc_cnt:
                st.caption("各场景命中数：" + " | ".join(f"{k}: **{v}只**" for k, v in sc_cnt.items()))
            if sdf.empty:
                st.warning("当前盘口下暂无同时通过 7 项排雷盾与三大场景纪律的标的（宁缺毋滥，可空仓观望或等 14:45 尾盘再扫）。")
            else:
                scenes_avail = sdf["买入场景"].unique().tolist()
                picked_scenes = st.multiselect("按买入场景筛选", options=scenes_avail, default=scenes_avail, key="s3_scene_filter")
                view_sdf = sdf[sdf["买入场景"].isin(picked_scenes)].copy()
                st.dataframe(view_sdf, use_container_width=True, hide_index=True)

                st.markdown("#### 🔗 一键推送到「AI 动态盯盘雷达」（自动匹配盘中/尾盘模式）")
                p1, p2 = st.columns([3, 1.2])
                sel_syms = p1.multiselect(
                    "勾选要加入盯盘雷达的标的（硬上限：同时持仓不超过 4 只，单板块不超过 2 只）",
                    options=view_sdf["symbol"].tolist(),
                    default=view_sdf["symbol"].tolist()[:4],
                    key="s3_push_syms",
                )
                if p2.button("📲 推送选中标的到盯盘雷达", type="primary", key="s3_push_btn"):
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
                    st.success(f"已推送 {cnt} 只标的至【实时 AI 动态盯盘雷达】（场景3标的已自动设为 14:45 尾盘确认模式）！")


def render_screener_and_watch() -> None:
    st.title("📡 实战选股（动态板块时钟 + 三大场景）与 AI 动态盯盘雷达")
    st.caption("16大主线动态时钟 → 7项排雷双轨分流 → 三大买入场景 → V2.2 阶梯移动防守 & 高偏离反T实时盯盘。")

    tab_s3, tab_scr, tab_watch = st.tabs([
        "🧭 三大场景实战选股 & 动态板块时钟",
        "🎯 单策略精筛 & 自动排雷盾",
        "🤖 实时 AI 动态盯盘雷达",
    ])

    with tab_s3:
        _render_three_scenarios_tab()

    with tab_scr:
        strategies = list_published_strategies(only_enabled=True)
        if not strategies:
            st.warning("暂无已发布策略，请先在「量化研究工作区」发布策略。")
            return

        name_to_id = {f"{s['name']} ({s['strategy_id']})": s["strategy_id"] for s in strategies}
        c1, c2, c3, c4 = st.columns([3, 1, 1.3, 1.3])
        picked_label = c1.selectbox("选择已发布的量化策略", list(name_to_id.keys()))
        picked_id = name_to_id[picked_label]
        top_n = c2.number_input("候选数量", min_value=4, max_value=30, value=12, step=2)
        hide_danger = c3.checkbox("自动剔除高危雷股", value=True, help="剔除 ST/退市 及 近期大额减持高危股")
        check_earn = c4.checkbox("联网查最新业绩预告", value=False, help="开启后会逐只查询东财业绩预告，略增 2~4 秒耗时")

        st_obj = next(s for s in strategies if s["strategy_id"] == picked_id)
        st.info(f"**策略说明**：{st_obj['description']}  \n**回测摘要**：{st_obj['backtest_summary']}")

        if st.button("🔍 运行实时选股 + 5项自动排雷", type="primary"):
            with st.spinner("正在扫描本地数据湖 + 拉取 tdxAIDATA 实时盘口 + 执行 5 项自动排雷..."):
                res = run_published_strategy_screener(
                    strategy_id=picked_id,
                    top_n=int(top_n),
                    apply_risk_shield=True,
                    hide_danger=hide_danger,
                    check_earnings_online=check_earn,
                )
            st.session_state["screener_res"] = res

        res = st.session_state.get("screener_res")
        if res:
            if not res.get("ok"):
                st.error(res.get("error"))
            else:
                df = res["df"]
                if df.empty:
                    st.warning("当前盘口条件下暂无满足该策略全部纪律的标的（符合宁缺毋滥原则，可空仓观察）。")
                else:
                    st.success(f"共筛出 {len(df)} 只通过排雷的候选标的（来源：{res['strategy']['name']}）")
                    st.dataframe(df, use_container_width=True, hide_index=True)

                    st.markdown("#### 🔗 联动推送到「AI 动态盯盘雷达」")
                    p1, p2 = st.columns([3, 1])
                    picked_syms = p1.multiselect(
                        "选择要推送到盯盘雷达的标的（默认全选前 4 只）",
                        options=df["symbol"].tolist(),
                        default=df["symbol"].tolist()[:4],
                    )
                    if p2.button("📲 一键推送到盯盘雷达", type="primary"):
                        sub = df[df["symbol"].isin(picked_syms)]
                        payload = [
                            {
                                "symbol": r["symbol"],
                                "name": r["name"],
                                "source_strategy": res["strategy"]["name"],
                                "buy_price": r["分时均价"] if r.get("分时均价", 0) > 0 else r["现价"],
                                "defense_price": r["建议防守位"],
                                "target_price": r["建议止盈位"],
                                "risk_summary": r.get("排雷明细", ""),
                            }
                            for r in sub.to_dict(orient="records")
                        ]
                        cnt = push_to_watch_radar(payload)
                        st.success(f"已将 {cnt} 只标的推送至【AI 动态盯盘雷达】！")

    with tab_watch:
        st.subheader("AI 动态决策盯盘雷达（大盘 + 板块涨停梯队 + 日内分时形态 + 均线压力支撑）")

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

        # 实时盯盘区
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
            if cached_df is None or cached_df.empty:
                st.info("盯盘队列为空。请在「策略选股」页跑出候选股后点击【一键推送到盯盘雷达】，或在下方手工添加。")
            else:
                st.dataframe(cached_df, use_container_width=True, hide_index=True)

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
        with st.expander("⚙️ 手工添加盯盘标的 / 设置持仓状态、决策模式与参考成本"):
            m1, m2, m3, m4, m4b = st.columns([1.0, 1.0, 1.2, 1.3, 1.0])
            m_sym = m1.text_input("代码 (如 002222)", key="manual_watch_sym")
            m_name = m2.text_input("名称", key="manual_watch_name")
            m_pos = m3.selectbox("持仓状态（不传手数）", options=POSITION_STATUS_OPTIONS, index=0, key="manual_watch_pos")
            m_mode = m4.selectbox("交易决策模式", options=WATCH_MODE_OPTIONS, index=0, key="manual_watch_mode")
            m_cost = m4b.number_input("参考成本价", min_value=0.0, value=0.0, step=0.1, key="manual_watch_cost")

            m5, m6, m7, m8 = st.columns([1.2, 1.2, 1.2, 1.3])
            m_buy = m5.number_input("初始买点/低吸位", min_value=0.0, value=0.0, step=0.1, key="manual_watch_buy")
            m_def = m6.number_input("初始防守位", min_value=0.0, value=0.0, step=0.1, key="manual_watch_def")
            m_tp = m7.number_input("初始止盈位", min_value=0.0, value=0.0, step=0.1, key="manual_watch_tp")
            if m8.button("保存/加入"):
                if m_sym.strip():
                    push_to_watch_radar([{
                        "symbol": m_sym.strip(),
                        "name": m_name.strip() or m_sym.strip(),
                        "source_strategy": "手工持仓/自选",
                        "position_status": m_pos,
                        "watch_mode": m_mode,
                        "cost_price": m_cost,
                        "buy_price": m_buy,
                        "defense_price": m_def,
                        "target_price": m_tp,
                        "risk_summary": "手工加入",
                    }])
                    st.session_state.pop("latest_watch_df", None)
                    st.rerun()

            cur_df = st.session_state.get("latest_watch_df")
            if cur_df is not None and not cur_df.empty:
                st.markdown("**修改已有标的的持仓状态 / 决策模式 / 锚点**：")
                u1, u2, u2b, u3 = st.columns([1.2, 1.3, 1.4, 1.1])
                u_sym = u1.selectbox("选择标的", [""] + cur_df["代码"].tolist())
                u_pos = u2.selectbox("持仓状态", options=POSITION_STATUS_OPTIONS, index=0, key="upd_pos")
                u_mode = u2b.selectbox("交易决策模式", options=WATCH_MODE_OPTIONS, index=0, key="upd_mode")
                u_cost = u3.number_input("参考成本价", min_value=0.0, value=0.0, step=0.1, key="upd_cost")
                u4, u5, u6, u7 = st.columns([1.2, 1.2, 1.2, 1.2])
                u_buy = u4.number_input("新买点/低吸", min_value=0.0, value=0.0, step=0.1, key="upd_buy")
                u_def = u5.number_input("新防守位", min_value=0.0, value=0.0, step=0.1, key="upd_def")
                u_tp = u6.number_input("新止盈位", min_value=0.0, value=0.0, step=0.1, key="upd_tp")
                if u_sym and u7.button("更新状态与点位"):
                    update_watch_prices(u_sym, u_buy, u_def, u_tp, position_status=u_pos, cost_price=u_cost, watch_mode=u_mode)
                    st.session_state.pop("latest_watch_df", None)
                    st.rerun()

                st.markdown("**⚡ 记录/清除今日高偏离反T高抛价**（记录后，现价较该价回落 ≥2.0% 且守住防守位时自动触发接回提醒）：")
                rt1, rt2, rt3, rt4 = st.columns([1.4, 1.2, 1.2, 1.2])
                rt_sym = rt1.selectbox("选择反T标的", [""] + cur_df["代码"].tolist(), key="rt_sym_sel")
                rt_px = rt2.number_input("今日高抛成交价", min_value=0.0, value=0.0, step=0.05, key="rt_sell_px")
                if rt_sym and rt3.button("记录反T高抛价", key="btn_set_rt"):
                    record_reverse_t_sell(rt_sym, rt_px)
                    st.session_state.pop("latest_watch_df", None)
                    st.rerun()
                if rt_sym and rt4.button("清除反T记录", key="btn_clr_rt"):
                    record_reverse_t_sell(rt_sym, 0.0)
                    st.session_state.pop("latest_watch_df", None)
                    st.rerun()

                del_sym = st.selectbox("移出单只标的", [""] + cur_df["代码"].tolist())
                if del_sym and st.button("移出选中标的"):
                    remove_from_watch_radar(del_sym)
                    st.session_state.pop("latest_watch_df", None)
                    st.rerun()

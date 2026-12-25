"""工作区二（B）：📊 6时点情绪归档 / AI复盘与明日验证 / 情绪关联交易日志."""

from __future__ import annotations

from datetime import date, datetime
import json

import plotly.express as px
import streamlit as st

from ai.provider_runtime import call_ai, load_ai_settings, verify_numeric_fidelity
from monitor.emotion_archive import (
    INTRADAY_SLOTS,
    archive_daily_emotion,
    capture_intraday_slot,
    get_emotion_history,
    get_emotion_on_date,
    get_intraday_path,
)
from monitor.trade_journal_v2 import (
    BOARD_TAGS,
    PLAYBOOK_TAGS,
    delete_journal_trade,
    get_journal_analytics,
    list_journal_trades,
    record_closed_trade,
)
from monitor.verify_engine import (
    METRIC_LABELS,
    OP_LABELS,
    add_verification,
    delete_verification,
    get_verification_scorecard,
    is_locked_for_target,
    list_verifications,
    next_trading_day,
    settle_verifications,
)


def render_emotion_review_journal() -> None:
    st.title("📊 情绪路径 · AI复盘与明日验证 · 交易日志")

    tab_emo, tab_rev, tab_jrn = st.tabs([
        "🌡️ 6时点情绪路径 & 每日归档",
        "🧠 AI 复盘 & 明日验证（09:15锁定对账）",
        "📓 情绪关联交易日志（纯本机·绝不发AI）",
    ])

    # ================= TAB 1: 6时点情绪路径 & 每日归档 =================
    with tab_emo:
        st.subheader("盘中 6 时点情绪路径（09:25 / 09:35 / 10:00 / 11:30 / 14:00 / 15:00）")
        st.caption("后台定时线程已在看板运行期间自动按时点抓拍；也可随时手动补拍当前时点或执行 15:35 收盘定稿归档。")

        c1, c2, c3, c4 = st.columns([1.5, 1.5, 1.5, 2])
        q_date = c1.date_input("查看日期", value=date.today()).strftime("%Y-%m-%d")
        pick_slot = c2.selectbox("手动抓拍时点", list(INTRADAY_SLOTS), index=5)
        if c3.button("📸 立即抓拍该时点"):
            res = capture_intraday_slot(slot=pick_slot, trade_date=q_date)
            if res.get("ok"):
                st.success(f"已存入 {res['trade_date']} {res['slot']} 快照：情绪温度 {res['mkt_temp']} ({res['regime']})，涨停 {res['zt_cnt']} / 跌停 {res['dt_cnt']}")
            else:
                st.error(res.get("error"))
        if c4.button("💾 15:35 收盘定稿归档（写入长期情绪库）", type="primary"):
            res = archive_daily_emotion(trade_date=q_date)
            if res.get("ok"):
                st.success(f"已归档 {res['trade_date']}：情绪温度 {res['mkt_temp']} ({res['emotion_regime']})，封板率 {res['seal_rate']}%")
            else:
                st.error(res.get("error"))

        path_df = get_intraday_path(q_date)
        st.dataframe(path_df, use_container_width=True, hide_index=True)

        valid_path = path_df.dropna(subset=["mkt_temp"])
        if len(valid_path) >= 2:
            fig_p = px.line(valid_path, x="slot", y="mkt_temp", markers=True, title=f"{q_date} 日内情绪温度演变路径")
            st.plotly_chart(fig_p, use_container_width=True)

        st.divider()
        st.subheader("📅 每日收盘情绪归档历史（本地 SQLite 永久留存）")
        hist_df = get_emotion_history(limit=60)
        if hist_df.empty:
            st.info("暂无历史归档记录，请先点击上方【15:35 收盘定稿归档】存入今日数据。")
        else:
            show_cols = ["trade_date", "mkt_temp", "emotion_regime", "zt_cnt", "zb_cnt", "dt_cnt", "seal_rate", "max_streak", "promo_1to2", "archived_at"]
            st.dataframe(hist_df[show_cols].iloc[::-1], use_container_width=True, hide_index=True)

    # ================= TAB 2: AI 复盘 & 明日验证 =================
    with tab_rev:
        st.subheader("🧠 AI 盘后结构化复盘（严格防幻觉数字核对）")
        ai_cfg = load_ai_settings()
        st.caption(f"当前 AI 大脑：`{ai_cfg.get('provider')}`（可在左侧【🤖 接入 AI】切换 Antigravity / Claude / DeepSeek 等；个人持仓与交易日志绝不发送给 AI）")

        rev_date = st.date_input("复盘日期", value=date.today(), key="rev_date").strftime("%Y-%m-%d")
        emo_fact = get_emotion_on_date(rev_date)
        if not emo_fact:
            st.warning(f"{rev_date} 尚未归档收盘情绪数据，请先在「6时点情绪路径」页点击【收盘定稿归档】。")
        else:
            if st.button("✨ 用当前 AI 生成五段式客观复盘", type="primary"):
                with st.spinner("正在调用 AI 解读当日归档数据包，并执行数字防幻觉核对..."):
                    facts_packet = {
                        "trade_date": emo_fact["trade_date"],
                        "mkt_temp": emo_fact["mkt_temp"],
                        "emotion_regime": emo_fact["emotion_regime"],
                        "zt_cnt": emo_fact["zt_cnt"],
                        "zb_cnt": emo_fact["zb_cnt"],
                        "dt_cnt": emo_fact["dt_cnt"],
                        "seal_rate": emo_fact["seal_rate"],
                        "max_streak": emo_fact["max_streak"],
                        "promo_1to2": emo_fact["promo_1to2"],
                        "top_industries": json.loads(emo_fact.get("top_industries_json") or "[]"),
                    }
                    sys_prompt = (
                        "你是严谨的 A 股短线量化复盘助手。规则："
                        "1. 只能引用用户提供的 JSON 数据包中的真实数字，严禁编造任何未给出的涨跌幅、金额或个股；"
                        "2. 分 4 段简洁输出：① 情绪温度定性 ② 封板质量与亏钱效应 ③ 涨停行业主线 ④ 明天需要观察的 2~3 条客观验证条件（只写验证条件，不荐股、不给买卖指令）。"
                    )
                    try:
                        text = call_ai(sys_prompt, f"当日情绪数据包：\n{json.dumps(facts_packet, ensure_ascii=False, indent=2)}")
                        audit = verify_numeric_fidelity(text, facts_packet)
                        st.session_state["ai_review_text"] = text
                        st.session_state["ai_review_audit"] = audit
                    except Exception as exc:
                        st.error(f"AI 复盘生成失败：{exc}")

            if st.session_state.get("ai_review_text"):
                audit = st.session_state.get("ai_review_audit", {})
                st.markdown(st.session_state["ai_review_text"])
                st.caption(
                    f"🛡️ 防幻觉数字核对：共核查 {audit.get('total_checked', 0)} 处数值，"
                    f"命中原始数据包 {audit.get('matched', 0)} 处（通过率 {audit.get('pass_rate', 100)}%）；"
                    f"未匹配项：{audit.get('unmatched') or '无'}"
                )

        st.divider()
        st.subheader("🎯 明日验证（次日 09:15 锁定 · 收盘自动对账）")
        sc = get_verification_scorecard(days=60)
        s1, s2, s3 = st.columns(3)
        s1.metric("近 60 日正式验证总条数", f"{sc['total']} 条")
        s2.metric("命中 / 失误", f"{sc['hits']} / {sc['misses']}")
        s3.metric("累计预判准确率", f"{sc['hit_rate']:.1f}%")

        with st.form("add_verify_form"):
            v1, v2, v3, v4 = st.columns([1.4, 1.4, 1.4, 1.2])
            t_date = v1.text_input("目标交易日 (YYYY-MM-DD)", value=next_trading_day())
            metric = v2.selectbox("验证指标", list(METRIC_LABELS.keys()), format_func=lambda k: METRIC_LABELS[k])
            op = v3.selectbox("方向/条件", list(OP_LABELS.keys()), format_func=lambda k: OP_LABELS[k])
            t_val = v4.number_input("目标阈值(选>=或<=时填)", value=35.0, step=1.0)
            desc = st.text_input("一句话验证说明", value="下个交易日情绪企稳修复，涨停家数至少达到目标值")
            if st.form_submit_button("➕ 登记验证条件"):
                r = add_verification(
                    target_date=t_date.strip(),
                    metric=metric,
                    op=op,
                    description=desc,
                    target_value=t_val if op in (">=", "<=") else None,
                )
                if r.get("is_after_open"):
                    st.warning(r["note"])
                else:
                    st.success(r["note"])

        sc1, sc2 = st.columns([2, 1])
        settle_d = sc1.text_input("选择要自动对账的已收盘日期", value=date.today().strftime("%Y-%m-%d"))
        if sc2.button("⚖️ 自动对账结算"):
            sr = settle_verifications(settle_d.strip())
            if sr.get("ok"):
                st.success(f"已完成 {sr['target_date']} 对账，共结算 {sr['settled_count']} 条验证条件！")
            else:
                st.warning(sr.get("error"))

        vdf = list_verifications(limit=50)
        if not vdf.empty:
            show_v = vdf[["id", "target_date", "metric", "op", "target_value", "actual_value", "status", "is_after_open", "description"]].copy()
            show_v["is_after_open"] = show_v["is_after_open"].map({0: "盘前正式", 1: "事后(不计分)"})
            st.dataframe(show_v, use_container_width=True, hide_index=True)
            del_id = st.number_input("删除验证条件 ID（09:15 锁定后正式条件不可删）", min_value=0, value=0, step=1)
            if del_id > 0 and st.button("🗑️ 删除指定 ID"):
                dr = delete_verification(int(del_id))
                if dr.get("ok"):
                    st.success("已删除")
                    st.rerun()
                else:
                    st.error(dr.get("error"))

    # ================= TAB 3: 情绪关联交易日志 =================
    with tab_jrn:
        st.subheader("📓 交易日志 & 情绪胜率体检")
        st.info("🔒 **隐私硬边界**：交易日志仅存储在你电脑本地 `data/my_quant.db`，**绝不会发给任何 AI 模型**。")

        with st.form("record_trade_form"):
            st.markdown("##### 录入一笔已平仓交易（自动扣 A 股税费 + 自动关联入场日情绪温度）")
            r1, r2, r3, r4 = st.columns(4)
            j_sym = r1.text_input("代码 (如 002222.SZ)")
            j_name = r2.text_input("名称 (如 福晶科技)")
            j_in_d = r3.date_input("买入日期", value=date.today()).strftime("%Y-%m-%d")
            j_out_d = r4.date_input("卖出日期", value=date.today()).strftime("%Y-%m-%d")

            r5, r6, r7, r8 = st.columns(4)
            j_shares = r5.number_input("股数", min_value=100, value=100, step=100)
            j_in_p = r6.number_input("买入价", min_value=0.01, value=10.0, step=0.1)
            j_out_p = r7.number_input("卖出价", min_value=0.01, value=10.3, step=0.1)
            j_play = r8.selectbox("打法标签", list(PLAYBOOK_TAGS))

            r9, r10, r11 = st.columns([1.2, 1.2, 3])
            j_board = r9.selectbox("入场时板位", list(BOARD_TAGS))
            j_plan = r10.checkbox("是否按计划执行", value=True)
            j_note = r11.text_input("复盘备注（买对/卖错原因）")

            if st.form_submit_button("💾 记入交易日志"):
                if j_sym.strip() and j_name.strip():
                    tr = record_closed_trade(
                        symbol=j_sym, name=j_name, entry_date=j_in_d, exit_date=j_out_d,
                        shares=int(j_shares), entry_price=float(j_in_p), exit_price=float(j_out_p),
                        playbook=j_play, board_pos=j_board, followed_plan=j_plan, note=j_note,
                    )
                    st.success(
                        f"已记账！净盈亏：{tr['net_pnl']:+.2f} 元 ({tr['net_pnl_pct']:+.2f}%，税费 {tr['fee_total']:.2f} 元) | "
                        f"自动匹配入场日情绪：{tr['entry_regime']} ({tr['entry_temp']})"
                    )
                else:
                    st.warning("请填写代码和名称")

        an = get_journal_analytics()
        if an["total_trades"] == 0:
            st.caption("还没有平仓交易记录，录入第一笔后即可自动生成多维胜率与纪律体检报告。")
        else:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("累计平仓笔数", f"{an['total_trades']} 笔")
            k2.metric("真实胜率", f"{an['win_rate']:.1f}%")
            k3.metric("笔均净收益", f"{an['avg_pnl_pct']:+.2f}%")
            k4.metric("累计净盈亏(扣费)", f"{an['total_net_pnl']:+.2f} 元")

            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**按入场日情绪档位分组胜率**")
                st.dataframe(an["by_regime"], use_container_width=True, hide_index=True)
                st.markdown("**按是否按计划执行对比**")
                st.dataframe(an["by_plan"], use_container_width=True, hide_index=True)
            with g2:
                st.markdown("**按打法标签分组胜率**")
                st.dataframe(an["by_playbook"], use_container_width=True, hide_index=True)
                st.markdown("**按入场板位分组胜率**")
                st.dataframe(an["by_board"], use_container_width=True, hide_index=True)

            if an["violations"]:
                st.warning("⚠️ **纪律违规提示**：\n" + "\n".join(f"- {v}" for v in an["violations"]))

            st.markdown("##### 全部平仓流水")
            jdf = list_journal_trades(limit=100)
            st.dataframe(
                jdf[["id", "exit_date", "symbol", "name", "entry_regime", "playbook", "board_pos", "net_pnl", "net_pnl_pct", "followed_plan", "note"]],
                use_container_width=True, hide_index=True,
            )
            del_tid = st.number_input("删除交易记录 ID", min_value=0, value=0, step=1)
            if del_tid > 0 and st.button("🗑️ 删除该笔记录"):
                delete_journal_trade(int(del_tid))
                st.rerun()

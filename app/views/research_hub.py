"""工作区一：🔬 量化研究板块（10年数据湖极速回测 + 一键发布策略到选股中心）."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from quant.strategy_registry import (
    list_published_strategies,
    publish_strategy,
    run_10yr_fast_backtest,
)


def render_research_hub() -> None:
    st.title("🔬 量化研究工作区")
    st.caption("基于本地 10 年全 A 股前复权数据湖（DuckDB 引擎，1,088 万条日 K）做零未来函数回测，验证通过后一键发布到「实战选股中心」。")

    tab_bt, tab_reg = st.tabs(["🧪 10 年全市场回测实验室", "📦 已发布策略库（已联动选股器）"])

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
                    st.plotly_chart(fig, use_container_width=True)
                    st.dataframe(ydf, use_container_width=True, hide_index=True)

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

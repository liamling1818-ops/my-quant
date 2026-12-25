"""系统设置：🤖 统一接入 AI（本机订阅 CLI + 模型 API 双模式）."""

from __future__ import annotations

import streamlit as st

from ai.provider_runtime import (
    API_TEMPLATES,
    CLI_PROVIDERS,
    detect_local_agents,
    load_ai_settings,
    probe_ai_connection,
    save_ai_settings,
)


def render_ai_settings() -> None:
    st.title("🤖 接入 AI（本地订阅 CLI + 模型 API）")
    st.caption("测试通过后全站共用（用于 AI 盘后复盘与定性分析）；个人持仓金额与交易日志默认隔离，不发给 AI。")

    cur = load_ai_settings()
    st.info(
        f"当前生效大脑：**`{cur.get('provider')}`** | 模型：`{cur.get('model') or '由订阅登录决定'}` | "
        f"实测验证：{'✅ 已通过 (' + str(cur.get('verified_at')) + ')' if cur.get('verified') else '⚠️ 未测试'}"
    )

    tab_cli, tab_api = st.tabs(["💻 本机订阅 CLI（免 API Key）", "🔑 模型 API（Chat Completions 兼容）"])

    with tab_cli:
        st.subheader("本机已安装的订阅 Agent CLI 实时检测")
        if st.button("🔄 重新检测本机 CLI"):
            st.rerun()

        agents = detect_local_agents()
        for ag in agents:
            badge = "🟢 已就绪" if ag.status == "ready" else ("🟡 未登录" if ag.status == "not_authenticated" else "⚪ 未安装")
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"**{ag.name}** (`{ag.provider}`) — {badge} {f'v{ag.version}' if ag.version else ''}")
                c1.caption(ag.detail)
                if c2.button("测试并启用", key=f"btn_{ag.provider}", disabled=not ag.available):
                    with st.spinner(f"正在向 {ag.name} 发送真实测试对话..."):
                        probe = probe_ai_connection({"provider": ag.provider, "model": ag.provider})
                    if probe["ok"]:
                        save_ai_settings(provider=ag.provider, model=ag.provider, verified=True)
                        st.success(f"✅ {ag.name} 真实对话测试通过（耗时 {probe['duration_ms']}ms，回复：{probe['reply']}），已保存为全站大脑！")
                    else:
                        st.error(f"❌ 测试未通过：{probe['error']}")

    with tab_api:
        st.subheader("模型 API 配置（API Key 仅用于本次会话测试，建议写入 .env）")
        api_provider = st.selectbox(
            "选择服务商模板",
            list(API_TEMPLATES.keys()),
            format_func=lambda k: f"{API_TEMPLATES[k]['name']} ({k})",
        )
        tpl = API_TEMPLATES[api_provider]
        base_url = st.text_input("Base URL", value=tpl["base_url"])
        model_name = st.text_input("模型名称 (model)", value=tpl["default_model"])
        api_key = st.text_input(
            f"API Key（留空则自动读取 .env 中的 {tpl['env_key']}）",
            type="password",
        )
        if st.button("🧪 测试对话并保存 API 配置", type="primary"):
            cfg = {"provider": api_provider, "model": model_name, "base_url": base_url}
            with st.spinner("正在发送真实 Chat Completions 探针..."):
                probe = probe_ai_connection(cfg, api_key=api_key)
            if probe["ok"]:
                save_ai_settings(provider=api_provider, model=model_name, base_url=base_url, verified=True)
                st.success(f"✅ API 连接测试通过（耗时 {probe['duration_ms']}ms，回复：{probe['reply']}）！非敏感配置已保存，请确保 Key 已写入 .env 以便重启后自动生效。")
            else:
                st.error(f"❌ 测试失败：{probe['error']}")

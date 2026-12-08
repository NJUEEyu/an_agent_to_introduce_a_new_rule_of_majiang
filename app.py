import asyncio
import uuid

import streamlit as st

from agent.parent_graph import build_parent_graph
from agent.memory import render_dialog


@st.cache_resource
def get_runtime():
    """缓存常驻事件循环 + 图。

    AsyncSqliteSaver 在构造时绑定当前 loop，所以 loop 必须和 graph 一起缓存，
    否则 Streamlit 每次 rerun 都会触发 "Event loop is closed"。
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    graph = loop.run_until_complete(build_parent_graph())
    return loop, graph


def main():
    st.title("智能客服")
    st.divider()

    loop, graph = get_runtime()

    # 唯一真相：sqlite 里的 checkpoint；前端只存 thread_id
    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = f"sess-{uuid.uuid4().hex[:8]}"

    cfg = {"configurable": {"thread_id": st.session_state["thread_id"]}}

    # 每次 rerun 都从图里读完整历史 —— 刷新页面也能恢复
    snapshot = loop.run_until_complete(graph.aget_state(cfg))
    history = snapshot.values.get("messages", [])
    for m in history:
        if getattr(m, "type", "") == "human":
            st.chat_message("user").write(m.content)
        elif getattr(m, "type", "") == "ai" and str(m.content).strip():
            st.chat_message("assistant").write(m.content)

    prompt = st.chat_input("请输入您的问题")
    if not prompt:
        return

    with st.spinner("思考中…"):
        result = loop.run_until_complete(
            graph.ainvoke({"messages": [("user", prompt)]}, cfg)
        )

    # 立刻重新渲染，把新回答显示出来
    st.rerun()


main()
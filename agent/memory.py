"""历史管理：对话过长时压缩早期消息，防止上下文无限膨胀。

只操作 state["messages"]，不涉及数据库连接（那是 parent_graph 的职责）。
"""
from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from agent.state import ParentState
from model.factory import get_chat_model
from utils.config_handler import agent_config
from utils.logger_handle import logger
from utils.prompt_loader import load_memory_summraize_prompts

MAX_MESSAGES = agent_config["memory"]["max_messages"]   # 超过这个条数才触发摘要
KEEP_RECENT = agent_config["memory"]["keep_recent"]     # 最近多少条原样保留

_ROLE = {"human": "用户", "ai": "助手", "system": "系统", "tool": "工具"}

def render_dialog(messages, n: int | None = None, max_chars: int | None = 100) -> str:
    """把消息渲染成对话文本。

    :param n: 只取最近 n 条；None 表示全部
    :param max_chars: 单条内容截断长度；None 表示不截断（摘要场景需要完整内容）
    """
    if n is not None:
        messages = messages[-n:]
    lines = []
    for m in messages:
        role = _ROLE.get(getattr(m, "type", ""))
        text = str(m.content).strip()
        if not role or not text:
            continue
        lines.append(f"{role}：{text[:max_chars] if max_chars else text}")
    return "\n".join(lines)


def _find_split(messages: list, keep_recent: int) -> int:
    """从尾部保留 keep_recent 条，切分点必须落在 HumanMessage 上。

    不能把 AIMessage(tool_calls) 和它的 ToolMessage 拆开，
    否则 OpenAI/DeepSeek 会报 400：tool 消息必须响应前面的 tool_calls。
    """
    split = max(0, len(messages) - keep_recent)
    while split > 0 and not isinstance(messages[split], HumanMessage):
        split -= 1
    return split


async def prune_messages(state: ParentState) -> dict:
    """超阈值才摘要，否则返回 {}（零成本，不调模型）。"""
    msgs = state["messages"]
    if len(msgs) <= MAX_MESSAGES:
        return {}

    split = _find_split(msgs, KEEP_RECENT)
    if split <= 0:
        logger.warning(f"历史裁剪放弃：找不到安全切分点（共 {len(msgs)} 条）")
        return {}

    old, recent = msgs[:split], msgs[split:]
    dialog = render_dialog(old,max_chars=None)
    if not dialog.strip():
        return {}

    # 用 replace 而不是 format：对话内容里的花括号不会引发 KeyError
    prompt = load_memory_summraize_prompts().replace("{content}", dialog)
    try:
        summary = await get_chat_model().ainvoke(prompt)
    except Exception as e:
        # 摘要失败不能中断对话，本轮原样保留，下一轮再试
        logger.error(f"历史摘要失败，本轮跳过：{e}")
        return {}

    text = (summary.text or "").strip()
    if not text:
        logger.warning("历史摘要为空，本轮跳过")
        return {}

    logger.info(f"历史摘要完成：{len(old)} 条 → 摘要 1 条，保留最近 {len(recent)} 条")
    # 用 REMOVE_ALL_MESSAGES 清空后按 [摘要, recent...] 重建：
    # 只删 old 的话，add_messages 会把新摘要求加到末尾，顺序就错了。
    return {
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)]
        + [SystemMessage(content=f"[此前对话摘要]\n{text}")]
        + list(recent)
    }
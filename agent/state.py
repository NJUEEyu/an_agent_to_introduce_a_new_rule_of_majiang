from langgraph.graph import MessagesState
from typing import Any,Literal

# total=False语义是“本类所有新增键都可选”
class ParentState(MessagesState, total=False):
    route: Literal["weather", "rag", "direct"] # 用于路由
    structured_response: Any | None   # 只有除了聊天节点外的其它节点会返回
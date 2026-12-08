import os

import aiosqlite
from langgraph.constants import START,END
from langgraph.graph import StateGraph
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langchain_core.messages import AIMessage, RemoveMessage, ToolMessage
from agent.state import ParentState
from agent.memory import prune_messages
from agent.subgraphs.weather_agent import build_weather_graph
from agent.subgraphs.rag_agent import run_rag_with_context
from model.factory import get_chat_model
from utils.config_handler import agent_config
from utils.logger_handle import logger
from utils.path_tool import get_abs_path
from agent.memory import render_dialog

# 路由合法取值，与条件边的映射表保持一致
VALID_ROUTES = {"weather", "rag", "direct"}
# 结构化输出用的“假工具”：它们的 ToolMessage 只是答案载体，不该留在历史里
OUTPUT_TOOL_NAMES = {"WeatherReply"}

async def supervisor(state: ParentState):
    message = (
        "你是一个路由程序，只返回一个词，不要解释。\n"
        "weather —— 询问天气：温度、下雨、冷热、风力等\n"
        "rag —— 询问知识、规则、流程、事实、文档里的内容\n"
        "direct —— 打招呼、闲聊、寒暄、情绪表达，或与知识无关的对话\n"
        "注意：用户的短消息（如「北京」）可能是在补充上一轮助手追问的信息，"
        "此时应沿用上一轮的意图。\n"
        f"最近对话：\n{render_dialog(state['messages'],n=6)}\n"
        f"用户请求：{state['messages'][-1].content}"
    )
    res = await get_chat_model().ainvoke(message)
    route = res.text.strip().lower()
    if route not in VALID_ROUTES:
        logger.warning(f"supervisor 返回非法路由 {route!r}，降级 direct")
        route = "direct"
    return {"route": route}

async def direct_node(state:ParentState):
    '''
    聊天分支
    '''
    res = await get_chat_model().ainvoke(state["messages"])
    # state 只在节点 return 时被合并一次
    return finish("direct",{"messages":[res]}) # {"messages":res} messages必须被更新

async def rag_node(state: ParentState):
    '''
    RAG 分支：一次检索问答，不追问。
    messages 传空：answer 由 finish() 统一补成 AIMessage，避免重复追加两条。
    '''
    sr = await run_rag_with_context(state["messages"])
    return finish("rag", {"messages": [], "structured_response": sr})

def _strip_output_tool_calls(messages: list) -> list:
    """把结构化输出工具产生的 (AIMessage(tool_calls) + ToolMessage) **成对**删掉。

    为什么要成对：只删 ToolMessage 会留下一条“有待响应工具调用”的 AIMessage，
    OpenAI/DeepSeek 接口会直接报 400（tool 消息必须响应前面的 tool_calls）。

    真实的工具调用（如 get_weather）不在白名单里，不受影响，会作为上下文保留。
    """
    drop_ids: set[str] = set()
    for msg in messages:
        if not (isinstance(msg, ToolMessage) and msg.name in OUTPUT_TOOL_NAMES):
            continue
        drop_ids.add(msg.id)
        for prev in messages:
            # any(iterable) 会遍历可迭代对象，只要遇到第一个真值就立即返回 True
            if isinstance(prev, AIMessage) and any(
                tc["id"] == msg.tool_call_id for tc in (prev.tool_calls or [])
            ):
                drop_ids.add(prev.id)
    return [RemoveMessage(id=i) for i in drop_ids if i]


def finish(sub_name: str, out: dict) -> dict:
    """子图统一出口：决定本轮结束后是否要占住下一轮的路由。"""
    sr = out.get("structured_response")
    # Pydantic 对象无法直接进 checkpoint（反序列化需要白名单注册），转纯 dict
    if sr is not None and hasattr(sr, "model_dump"):
        sr = sr.model_dump()

    msgs = list(out["messages"])
    # updates 不是"要保存什么"，而是"要依次执行哪些操作"
    # updates = msgs + _strip_output_tool_calls(msgs) + [干净回答]
    #           ①              ②                        ③
    # add_messages 拿到这个列表后，从左到右一条条处理：
    # 步骤	内容	动作
    # ①	msgs（子图返回的完整历史）	按 id 去重合并：已有的覆盖不变，新的追加
    # ②	RemoveMessage(ai2) RemoveMessage(t2)	从当前列表里删掉这两个 id
    # ③	AIMessage(干净回答)	追加
    updates = msgs + _strip_output_tool_calls(msgs)
    # 用一条干净 AIMessage 取代被删掉的“结构化返回”，让历史保持正常对话形状
    answer = sr.get("answer") if sr else None
    if answer:
        updates.append(AIMessage(content=answer))

    return {
        "messages": updates,
        "structured_response": sr,
    }

_graph = None
_conn: aiosqlite.Connection | None = None


async def close_parent_graph() -> None:
    """关闭 sqlite 连接。进程退出前调用，否则会留下未释放的文件句柄。"""
    global _graph, _conn
    if _conn is not None:
        await _conn.close()
        logger.info("已关闭 checkpoint 数据库连接")
    _conn = None
    _graph = None


async def build_parent_graph():
    """构建父图（只构建一次并缓存），与 build_weather_graph 保持同一风格。"""
    global _graph, _conn
    if _graph is not None:
        return _graph

    weather_sub = await build_weather_graph()

    async def weather_node(state: ParentState):
        """包装层：把子图输出翻译成父图的 state 更新。"""
        # out 是一个字典，两个键的值类型不同，有"messages"键和"structured_response"键
        out = await weather_sub.ainvoke({"messages": state["messages"]})
        return finish("weather", out)       # 设置pending_route

    g = StateGraph(ParentState)
    g.add_node("prune", prune_messages)      # 先整理历史，再路由
    g.add_node("supervisor", supervisor)
    g.add_node("weather", weather_node)
    g.add_node("rag", rag_node)
    g.add_node("direct", direct_node)

    g.add_edge(START, "prune")
    g.add_edge("prune", "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s.get("route","direct"),
                            {"weather": "weather", "rag": "rag", "direct": "direct"})
    g.add_edge("weather", END)
    g.add_edge("rag", END)
    g.add_edge("direct", END)

    # checkpointer 只在这里传一次，子图不要再传
    db_path = get_abs_path(agent_config["checkpoint"]["path"])
    # 目录不存在时 sqlite 直接报 unable to open database file，所以先建目录
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    # 不能用 AsyncSqliteSaver.from_conn_string()：它是 async contextmanager，
    # 退出 with 块就关连接，无法长期持有。因此手动管理 aiosqlite 连接。
    _conn = await aiosqlite.connect(db_path)
    # 建表与 PRAGMA journal_mode=WAL 由 saver 首次使用时自动完成，无需手动 setup
    _graph = g.compile(checkpointer=AsyncSqliteSaver(_conn))
    logger.info(f"父图已就绪，checkpoint 数据库：{db_path}")
    return _graph
"""RAG 子图：检索 → 生成。流程固定，用节点而非 ReAct agent。"""
import asyncio

from rag.rag_service import RagSummarizeService
from utils.logger_handle import logger
from model.factory import get_chat_model
from agent.memory import render_dialog

_service = None

def get_rag_service() -> RagSummarizeService:
    """懒加载单例：避免每次调用都重建 LCEL 链和 Milvus 连接。"""
    global _service
    if _service is None:
        _service = RagSummarizeService()
    return _service

async def run_rag(question: str,
    k: int | None = None,
    mode: str | None = None,
    expr: str | None = None,
    rerank: bool | None = None,
    ) -> dict:
    '''
    执行rag
    '''
    svc = get_rag_service()
    try:
        ans = await asyncio.to_thread(
            svc.answer, question, k=k, mode=mode, expr=expr, rerank=rerank
        )
    except Exception as e:                      # Milvus 挂了 / 网络断 / 配置错
        logger.error(f"RAG 检索失败 question={question!r}: {e}")
        # 必须在这里返回：否则 ans 未定义，会把原始异常换成更难懂的 UnboundLocalError
        return {
            "answer": "资料检索服务暂时不可用，请稍后再试。",
            "sources": [],
            "mode": "",
            "used_rerank": False,
        }
    return {
        "answer": ans.answer,
        "sources": [d.metadata.get("source", "") for d in ans.documents],
        "mode": ans.mode,
        "used_rerank": ans.used_rerank,
    }

async def run_rag_with_context(messages: list) -> dict:
    """RAG 完整流程：改写 query → 检索 → 返回 structured_response。"""
    question = await _rewrite_query(messages)
    return await run_rag(question)


async def _rewrite_query(messages: list, keep: int = 4) -> str:
    """把「那/它/这个」这类指代改写成可独立检索的问题。首轮零成本跳过。"""
    last = messages[-1].content
    if len(messages) <= 1:
        return last
    recent = render_dialog(messages, n=keep)
    prompt = (
        "把用户最后一句改写成可以独立检索的问题，不要依赖上下文。\n"
        "只输出改写后的问题，不要解释。如果最后一句已经完整，原样返回。\n\n"
        f"最近对话：\n{recent}\n"
        f"最后一句：{last}"
        )
    try:
        r = await get_chat_model().ainvoke(prompt)
        new_q = (r.text or "").strip()
        if new_q and new_q != last:
            logger.info(f"query 改写：{last!r} → {new_q!r}")
            return new_q
    except Exception as e:
        logger.warning(f"query 改写失败，用原句：{e}")
    return last
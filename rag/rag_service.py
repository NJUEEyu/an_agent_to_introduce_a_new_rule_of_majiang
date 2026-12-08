from dataclasses import dataclass
from langchain_core.documents import Document
from utils.config_handler import rag_config
from rag.milvus_rag import Rag_Milvus,get_rag_store
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from utils.prompt_loader import load_rag_prompts
from model.factory import get_chat_model
from utils.logger_handle import logger
'''
检索层返回 Document，服务层返回"答案 + 依据"。 
只返回 Document 等于把 RAG 的编排责任推给每个调用方；
只返回字符串等于丢掉溯源与可评测性。
二者以"结构体"的形式合并在服务层输出，才是既好用又不丢信息的做法。
'''
@dataclass
class RagAnswer:
    answer: str
    documents: list[Document]        # 依据原文 + 元数据（source/h2/h3/score）
    mode: str = "hybrid"             # 本次使用的检索模式
    used_rerank: bool = False

class RagSummarizeService():
    def __init__(self, retriever: Rag_Milvus = None, llm=None, prompt_text: str = None):
        self.retriever = retriever # 可以注入其它的retriever用来测试
        self.prompt = PromptTemplate.from_template(prompt_text or load_rag_prompts())
        self.llm = llm                                  # 允许注入假模型
        self._chain = None                              # 懒组合
        self.top_k = rag_config["top_k"]
        self.max_context_chars = rag_config["max_context_chars"] # 回答的最大字符数
        self.no_answer_text = rag_config["no_answer_text"]
        self.default_mode = rag_config["default_mode"]
        self.use_rerank = rag_config["use_rerank"]

    def _ensure_chain(self):
        '''
        懒构造并缓存 LCEL 链 prompt | llm | StrOutputParser
        '''
        if self._chain is None:
            llm = self.llm or get_chat_model()          # 延迟到这一刻才需要密钥
            self._chain = self.prompt | llm | StrOutputParser()
        return self._chain

    def _format_context(self,docs:list[Document])->str:
        '''
        把检索结果拼成模型能读、且可溯源的上下文文本。
        输入：docs — 检索得到的 Document 列表
        （page_content + metadata 含 source/h2/h3/score）
        输出：str — 
        每段以 【片段i】来源：xxx｜
        章节：h2 > h3 开头，段间用两个换行分隔；docs 为空时返回 ""
        '''
        blocks = []
        for i, doc in enumerate(docs, start=1):
            head = " > ".join(x for x in (doc.metadata.get("h2"), doc.metadata.get("h3")) if x)
            block = f"【片段{i}】来源：{doc.metadata.get('source', '未知')}"
            if head:
                block += f"｜章节：{head}"
            blocks.append(f"{block}\n{doc.page_content}")
        return "\n\n".join(blocks)

    def _truncate_docs(self, docs: list[Document]) -> list[Document]:
        '''
        作用：按累计字符数裁剪，防止超上下文窗口。
        '''
        max_chars = self.max_context_chars
        total = 0
        kept = []
        for doc in docs:
            size = len(doc.page_content)
            if (size+total) > max_chars:
                break
            total += size
            kept.append(doc)

        return kept

    def _resolve(self, k, mode, rerank):
        '''统一解析三个可选参数，返回 (k, mode, used_rerank)'''
        return (
            k or self.top_k,
            mode or self.default_mode,
            self.use_rerank if rerank is None else bool(rerank),
        )

    def retrieve_context(self, question, k=None, mode=None, expr=None, rerank=None) -> list[Document]:
        '''
        作用：唯一的检索出口，把"用哪种检索、要不要精排"的决策集中在一处。
            返回给LangGraph 节点 / 评测脚本 / 需要自己拼上下文的调用方
        输入
        question: str — 用户问题
        k: int | None — 返回条数；None → rag_config["top_k"]
        mode: str | None — dense|sparse|hybrid；None → rag_config["default_mode"]
        expr: str | None — Milvus 过滤表达式，如 source == "x.md"；None 表示不过滤
        rerank: bool | None — 是否两阶段检索；None → rag_config["use_rerank"]
        输出：list[Document]（已按分数排序）
        '''
        k,mode,rerank = self._resolve(k,mode,rerank)
        rag_store = self.retriever or get_rag_store()
        if not rerank:
            return rag_store.retrieve(question,mode=mode,k=k,expr=expr)
        else:
            return rag_store.retrieve_with_rerank(question,mode=mode,k=k,recall=None,expr=expr)


    def _no_answer(self, mode: str, used_rerank: bool,
        docs: list[Document] | None = None) -> RagAnswer:
        '''统一构造"没有答案"的返回，避免三处重复写关键参数'''
        return RagAnswer(
            answer=self.no_answer_text,
            documents=docs or [],
            mode=mode,
            used_rerank=used_rerank,
        )
    
    def answer(self, question, k=None, mode=None, expr=None, rerank=None) -> RagAnswer:
        '''
        作用：主入口，串起"检索 → 兜底 → 截断 → 拼上下文 → 生成"。
            返回给CLI / Web / 简单调用方
        输入：同 retrieve_context（全部透传）
        输出：RagAnswer
        answer: str — 模型回答，或 no_answer_text
        documents: list[Document] — 实际喂给模型的那些片段（空列表表示未命中）
        mode: str — 本次实际使用的检索模式
        used_rerank: bool — 本次是否走了精排
        '''
        k, mode, rerank = self._resolve(k, mode, rerank)
        # _resolve 幂等：此处再解析一次，是为了拿到 mode/used_rerank 写入 RagAnswer
        docs = self.retrieve_context(question,k=k,mode=mode,expr=expr,rerank=rerank)
        
        if not docs:
            logger.info(f"问题[{question}]未检索到相关内容")
            return self._no_answer(mode=mode,used_rerank=rerank,docs=docs)
        
        docs = self._truncate_docs(docs)
        if not docs:
            logger.info(f"问题[{question}]检索到的片段过长，已删除")
            return self._no_answer(mode=mode,used_rerank=rerank,docs=docs)
        
        context = self._format_context(docs)
        text = self._ensure_chain().invoke({"content": context, "input": question})
        if not text or not text.strip():
            logger.info(f"问题[{question}]LLM没有进行回答")
            return self._no_answer(mode=mode,used_rerank=rerank,docs=docs)
        
        logger.info(f"检索{len(docs)}条 | 模式={mode} | rerank={rerank} | 上下文{len(context)}字")
        return RagAnswer(answer=text,documents=docs,mode=mode,used_rerank=rerank) # 返回规定好的格式

    def answer_text(self, question, **kwargs) -> str:
        '''
        给不关心溯源的调用方(CLI、单测)一个薄封装。
        '''
        return self.answer(question, **kwargs).answer

    def close(self)->None:
        if self.retriever is not None:
            client = getattr(self.retriever, "client", None)
            if client is not None:
                client.close()

if __name__ == "__main__":
    svc = RagSummarizeService()
    r = svc.answer("麻将怎么胡牌")
    print(r.answer)
    print([(d.metadata["source"], round(d.metadata["score"], 3)) for d in r.documents])
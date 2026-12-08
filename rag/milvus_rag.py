from utils.config_handler import milvus_config
from utils.logger_handle import logger
from utils.path_tool import get_abs_path
from utils.file_handler import txt_loader,pdf_loader,markdown_loader,listdir_with_allowed_type,get_file_md5_hex
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import sys,os,hashlib
import dashscope
from pymilvus import MilvusClient,Function,FunctionType,DataType,AnnSearchRequest,WeightedRanker,RRFRanker
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

# 模块级单例，避免每次调用都新建线程池
_rerank_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="rerank")
def _call_with_timeout(fn, timeout: float):
    '''
    防止重排超时的函数
    '''
    future = _rerank_pool.submit(fn)
    try:
        return future.result(timeout=timeout)
    except FutureTimeout:
        future.cancel()
        raise TimeoutError(f"rerank 调用超时 {timeout}s")

class Rag_Milvus():
    ID_FIELD = "id"
    TEXT_FIELD = "content"
    H2_FIELD = "h2"
    H3_FIELD = "h3"
    DENSE_FIELD = "dense"
    SPARSE_FIELD = "sparse"
    BM25_FUNCTION_NAME = "bm25_embedding"
    EMBED_FUNCTION_NAME = "embedding"
    SOURCE_FIELD = "source" # 此条记录来自哪个文件，相对于根目录的路径
    CHUNK_INDEX_FIELD = "chunk_index" # 此条记录来自文件内的序号
    CHUNK_HASH_FIELD = "chunk_hash" # content的md5，用于记录级去重
    OUTPUT_FIELDS = [TEXT_FIELD, H2_FIELD, H3_FIELD, SOURCE_FIELD,
                 CHUNK_INDEX_FIELD, CHUNK_HASH_FIELD] # 检索时得到的各个entity中对应的字段

    def __init__(self,name):
        self.collection_name = name
        self.client = MilvusClient(url=milvus_config["milvus_uri"])
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=milvus_config["chunk_size"],
            chunk_overlap=milvus_config["chunk_overlap"],
            separators=milvus_config["separators"],
            length_function=len,
            )

    def _normalize_source(self, file_path: str) -> str:
        '''
        给出对应文件相对根目录的路径
        '''
        base = get_abs_path(milvus_config["data_path"])
        return os.path.relpath(file_path, base).replace("\\", "/")

    def create_collection(self):
        '''创建collection'''
        schema = self.client.create_schema(
            auto_id=True, #自动创建ID
            enable_dynamic_field=False #不允许动态字段
        )

        #加入field
        schema.add_field(field_name=self.ID_FIELD,datatype=DataType.INT64,is_primary=True)
        schema.add_field(field_name=self.H2_FIELD,datatype=DataType.VARCHAR,max_length=milvus_config["head_max_length"])
        schema.add_field(field_name=self.H3_FIELD,datatype=DataType.VARCHAR,max_length=milvus_config["head_max_length"])
        schema.add_field(field_name=self.DENSE_FIELD,datatype=DataType.FLOAT_VECTOR,dim=milvus_config["dim"]) #稠密向量
        schema.add_field(field_name=self.SPARSE_FIELD,datatype=DataType.SPARSE_FLOAT_VECTOR) #稀疏向量
        schema.add_field(field_name=self.SOURCE_FIELD,datatype=DataType.VARCHAR,max_length=512)
        schema.add_field(field_name=self.CHUNK_INDEX_FIELD,datatype=DataType.INT64)
        schema.add_field(field_name=self.CHUNK_HASH_FIELD,datatype=DataType.VARCHAR,max_length=32)

        #原始文档内容，需要被向量化
        schema.add_field(
            field_name=self.TEXT_FIELD,
            datatype=DataType.VARCHAR,
            max_length=milvus_config["max_length"],
            enable_analyzer=True, #允许对该字段分词，转为稀疏向量
            analyzer_params={"type":milvus_config["analyzer_type"]} #允许使用中文类型进行分词
        )

        bm25_function = Function(
            name=self.BM25_FUNCTION_NAME,
            function_type=FunctionType.BM25, #使用BM25函数进行稀疏向量的转化
            input_field_names=[self.TEXT_FIELD],
            output_field_names=[self.SPARSE_FIELD],
        )
        schema.add_function(bm25_function)

        embed_function = Function(
            name=self.EMBED_FUNCTION_NAME,
            function_type=FunctionType.TEXTEMBEDDING, #使用embed函数进行稠密向量的转化
            input_field_names=[self.TEXT_FIELD],
            output_field_names=[self.DENSE_FIELD],
            params={
                "provider":milvus_config["embedding"]["provider"],
                "model_name":milvus_config["embedding"]["model_name"],
                "dim":milvus_config["dim"],
            }
        )
        schema.add_function(embed_function)

        #索引
        index_params = self.client.prepare_index_params()
        #稠密向量索引
        index_params.add_index(
            field_name=self.DENSE_FIELD, #稠密向量域名
            index_type=milvus_config["dense"]["index_type"], #稠密向量索引方式
            metric_type=milvus_config["dense"]["metric_type"] #相似度计算方式
        )

        index_params.add_index(
            field_name=self.SPARSE_FIELD, #稀疏向量域名
            index_type=milvus_config["sparse"]["index_type"], #稀疏向量索引方式（使用了倒排索引）
            metric_type=milvus_config["sparse"]["metric_type"] #相似度计算方式
        )

        #两个普通字段和记录来源文件的索引
        index_params.add_index(field_name=self.H2_FIELD,index_type="INVERTED")
        index_params.add_index(field_name=self.H3_FIELD,index_type="INVERTED")
        index_params.add_index(field_name=self.SOURCE_FIELD, index_type="INVERTED")

        #创建collection
        self.client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
            index_params=index_params
            )

    def ensure_collection(self):
        """collection：存在则跳过，不存在则建"""
        if self.client.has_collection(self.collection_name):
            logger.info(f"集合{self.collection_name}已存在")
            return
        self.create_collection()
        logger.info(f"集合{self.collection_name}创建完成")

    def _load_md5_ledger(self) -> dict[str, str]:
        """返回 {source: 文件md5}；台账不存在时返回空字典"""
        ledger:dict[str,str] = {}
        path = get_abs_path(milvus_config["md5_hex_store"])

        # 不存在：直接返回空，不创建文件
        if not os.path.exists(path):
            logger.info(f"台账{path}不存在，按空台账处理")
            return ledger

        try:
            with open(path,"r",encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    md5_hex, sep, source = line.partition("\t")
                    if not sep or not source: # 防止出现空字符串
                        logger.warning(f"台账行格式不合法，已忽略：{line}")
                        continue
                    ledger[source] = md5_hex
                    if not line:
                        continue
        except Exception as e:
            logger.error(f"读取md5文件{path}失败,原因为{str(e)}",exc_info=True)

        return ledger
        
    def _save_md5_ledger(self, ledger: dict[str, str]) -> None:
        '''整轮同步结束后整体重写md5文件，格式为每行 "md5<TAB>source"'''
        path = get_abs_path(milvus_config["md5_hex_store"])
        try:
            with open(path,"w",encoding="utf-8") as f:
                for source,md5_hex in sorted(ledger.items()):
                    f.write(f"{md5_hex}\t{source}\n")
                logger.info(f"台账已更新，共{len(ledger)}个文件")
        except Exception as e:
            logger.error(f"写入台账{path}失败，原因为{str(e)}", exc_info=True)
            raise

    def _get_document(self,path)->list[Document]:
        '''
        从指定的文件路径中将可以读取的后缀的文件的路径返回
        '''
        if path.endswith("txt"):
            return txt_loader(path)
        if path.endswith("pdf"):
            return pdf_loader(path)
        if path.endswith(("markdown",".md")):
            return markdown_loader(path)

        logger.warning(f"{path}文件的类型目前不可读取，请增加处理函数")
        return []

    def _build_rows(self,chunks:list[Document], source:str)->list[dict]:
        '''
        进行组装Document → Milvus 行，补齐身份字段与长度约束
        '''
        datas = []
        head_max = milvus_config["head_max_length"]
        text_max = milvus_config["max_length"]
        for i,chunk in enumerate(chunks):
            content = chunk.page_content
            if not content:
                logger.warning(f"{source} 第{i}片内容为空，跳过")
                continue
            if len(content) > text_max:
                logger.error(f"{source} 第{i}片长度{len(content)}超过{text_max}，跳过")
                continue
            data = {
                    # 使用or是为了在元数据没有h2或h3时返回一个空字符串避免构造错误（h2,h3不允许有空字符串）
                    # [:milvus_config["head_max_length"]]是对长度进行限制,长度过长时进行截断
                    self.H2_FIELD:(chunk.metadata.get(self.H2_FIELD) or "")[:head_max],
                    self.H3_FIELD:(chunk.metadata.get(self.H3_FIELD) or "")[:head_max],
                    self.TEXT_FIELD:chunk.page_content,
                    self.SOURCE_FIELD:source,
                    self.CHUNK_INDEX_FIELD:i,
                    self.CHUNK_HASH_FIELD:hashlib.md5(chunk.page_content.encode("utf-8")).hexdigest(),
                    #"dense":dense_vector[i] 如果使用本地embeddings模型，那么要单独进行稠密向量的向量化后加进来
                }
            datas.append(data)
        return datas

    def delete_by_source(self, source: str) -> None:
        '''
        删除某个文件的全部旧记录；删不到不报错，天然幂等
        '''
        self.client.delete(self.collection_name, filter=f'source == "{source}"')

    def _prune_missing_sources(self,ledger:dict,current_sources:set[str])->None:
        '''
        删除磁盘中已经不存在的文件在库中的记录
        '''
        for source in set(ledger)-current_sources: # set(ledger)取ledger的所有键，转成集合
            self.delete_by_source(source)
            del ledger[source] # 删去对问的ledger中的行（对应文件的行）
            logger.info(f"{source} 已从磁盘移除，同步清理库内记录")

    def insert_chunks(self, rows: list[dict]) -> int:
        '''按 batch_size 分批 insert，返回实际写入条数'''
        if not rows:
            logger.warning("insert_chunks 收到空数据，跳过写入")
            return 0
        batch_size = milvus_config.get("insert_batch_size", 100)
        total_batches = (len(rows) + batch_size - 1) // batch_size
        inserted = 0
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            res = self.client.insert(self.collection_name, batch)
            count = res["insert_count"]
            inserted += count
            logger.info(
                f"插入批次{start // batch_size + 1}/{total_batches}，"
                f"本批{count}条，累计{inserted}条"
            )

        return inserted

    def load_document(self):
        '''
        从数据文件夹内找到文件并转为向量后存入向量库
        进行文件级别的更新只调用load_document函数即可
        '''
        #确保collection存在，不存在时进行创建
        self.ensure_collection()

        allow_type = tuple(milvus_config["allow_knowledge_type"])
        files_path = listdir_with_allowed_type(get_abs_path(milvus_config["data_path"]),allow_type)

        ledger = self._load_md5_ledger() # 读取md5文件作为一个字典
        current_source = set() # 记录目前还存在的文件，用于删除失效文件对应的记录
        for file in files_path:
            md5_hex = get_file_md5_hex(file)
            source = self._normalize_source(file)   # 相对 data/ 的 POSIX 路径
            current_source.add(source) # 此文件目前还存在

            if not md5_hex:
                logger.error(f"文件{file}的md5计算失败，跳过")
                continue

            # 一次字典查找
            if ledger.get(source) == md5_hex:
                logger.info(f"文件{source}已经在知识库内，跳过")
                continue

            try:
                documents:list[Document] = self._get_document(file)
                if not documents:
                    logger.info(f"未获取到文件内容{file}")
                    continue
                split_documents:list[Document] = self.splitter.split_documents(documents)
                if not split_documents:
                    logger.info(f"切片后未获取到文件内容{file}")
                    continue
                    #将docs中的文档转化格式后加入collection中
                
                datas = self._build_rows(split_documents,source)
                if not datas:
                    logger.info(f"{source} 没有可入库的切片，跳过")
                    continue

                #将数据加入collection，在之前先删除同文件的旧记录
                self.delete_by_source(source)
                res = self.insert_chunks(datas)
                logger.info(f"插入{res}条记录")
                ledger[source] = md5_hex # 成功后记入文件中

            except Exception as e:
                #exc_info=True表示加载详细堆栈
                logger.error(f"文件{file}加载知识库失败，原因为{str(e)}",exc_info=True)
                continue
        
        if files_path:
            self._prune_missing_sources(ledger,current_source)
        else:
            logger.warning(f"指定路径{milvus_config["data_path"]}下不存在符合要求的文件，请检查")
        self._save_md5_ledger(ledger)

    def rebuild_collection(self) -> None:
        """一次性重建：drop → create。开发期手动调用，不要在业务路径里调用
        调用时机1，schema 变了
        2，embedding 模型或 dim 变了
        3，chunk_size / separators 变了"""
        if self.client.has_collection(self.collection_name):
            logger.warning(f"删除已存在的集合{self.collection_name}")
            self.client.drop_collection(self.collection_name)

        self.create_collection()
        logger.info(f"集合{self.collection_name}已重建")
        md5_path = get_abs_path(milvus_config["md5_hex_store"])
        if os.path.exists(md5_path):
            os.remove(md5_path)
            logger.info("已清理 md5 台账，等待全量重新入库")

    def collection_stats(self) -> dict:
        '''
        返回集合统计，用于验证入库结果
        get_collection_stats 的 row_count 在删除后是滞后的（仍计入已删除行），
        所以这里用 count(*) 实时统计
        '''
        self.client.flush(self.collection_name)
        total = self.client.query(self.collection_name, filter="", output_fields=["count(*)"])
        return {"row_count": total[0]["count(*)"] if total else 0}

    def _dense_search(self,query:str,k:int=None,expr: str = None)->list[Document]:
        '''
        稠密向量搜索
        '''
        if k is None:
            num = milvus_config["dense"]["k"]
        else:
            num = k
        result = self.client.search(
            collection_name=self.collection_name,
            data=[query], #查询条件,本地模型时用的是query_vector
            anns_field=self.DENSE_FIELD, #稠密向量字段名
            limit=num, #最多查几个
            output_fields=self.OUTPUT_FIELDS,
            filter=expr or "",
        )

        return self._hits_to_documents(result,"dense")
    
    def _sparse_search(self,query:str,k:int=None,expr: str = None)->list[Document]:
        '''
        稀疏向量检索
        '''
        if k is None:
            num = milvus_config["sparse"]["k"]
        else:
            num = k
        result = self.client.search(
            collection_name=self.collection_name,
            data=[query],
            anns_field=self.SPARSE_FIELD, #稀疏向量字段名
            limit=num, #最多查几个
            output_fields=self.OUTPUT_FIELDS,
            filter=expr or "",
        )

        return self._hits_to_documents(result,"sparse")
    
    def _hybrid_search(self,query:str,ranker,k:int=None,expr: str = None)->list[Document]: #ranker为检索策略
        '''
        通用混合检索
        '''
        #创建稠密，稀疏请求
        final_k = k if k is not None else milvus_config["dense"]["k"] # 确认返回条数
        recall = final_k * milvus_config["hybrid"].get("recall_factor", 3) # 给定每个搜索的召回数

        dense_request = AnnSearchRequest(
            data=[query],
            anns_field=self.DENSE_FIELD,
            param=milvus_config["dense"].get("search_params", {}),
            limit=recall,
            expr=expr or None
        )
        sparse_request = AnnSearchRequest(
            data=[query],
            anns_field=self.SPARSE_FIELD,
            param={},
            limit=recall,
            expr=expr or None
        )
        #进行混合
        reqs = [dense_request,sparse_request]

        #设定融合策略，发送请求
        result = self.client.hybrid_search(
            collection_name=self.collection_name,
            reqs=reqs, #混合检索的请求
            ranker=ranker, #混合重排策略
            limit=final_k,
            output_fields=self.OUTPUT_FIELDS,
        )

        return self._hits_to_documents(result,"hybrid")


    def _hits_to_documents(self, hits, mode: str) -> list[Document]:
        '''把 Milvus 检索结果统一转成 Document，mode 用于标注检索策略'''
        documents = []
        for hits_batch in hits:
            for hit in hits_batch:
                documents.append(Document(
                    page_content=hit.entity[self.TEXT_FIELD],
                    metadata={
                        self.SOURCE_FIELD:      hit.entity[self.SOURCE_FIELD],
                        self.H2_FIELD:          hit.entity.get(self.H2_FIELD) or "",
                        self.H3_FIELD:          hit.entity.get(self.H3_FIELD) or "",
                        self.CHUNK_INDEX_FIELD: hit.entity[self.CHUNK_INDEX_FIELD],
                        self.CHUNK_HASH_FIELD:  hit.entity[self.CHUNK_HASH_FIELD],
                        "score":       hit["distance"],
                        "search_mode": mode,
                    },
                ))
        return documents

    def _build_ranker(self, query: str, ranker_mode: str | None = None):
        '''按配置（或显式指定的模式）构造融合策略，ranker_mode 只接受字符串'''
        cfg = milvus_config["hybrid"]
        mode = ranker_mode or cfg["mode"]

        if mode == "rrf":
            return RRFRanker(cfg["rrf_k"])
        if mode == "weighted":
            return WeightedRanker(cfg["dense_weight"], cfg["sparse_weight"])
        if mode == "rerank":                     # cross-encoder
            return Function(
                name="dashscope_reranker",
                input_field_names=[self.TEXT_FIELD],
                function_type=FunctionType.RERANK,
                params={
                    "reranker": "model", "provider": "ali",
                    "model_name": "gte-rerank-v2",
                    "queries": [query],          # ← 所以必须在内部构造
                    "max_client_batch_size": 5,
                },
            )
        raise ValueError(f"不支持的融合策略：{mode}")

    def retrieve_with_rerank(self, query: str, mode: str = "hybrid", k: int = 3,
                            recall: int = None, expr: str = None) -> list[Document]:
        '''两阶段检索：向量+BM25 粗排召回，cross-encoder 精排后取 top-k'''
        recall = recall or k * 2

        candidates = self.retrieve(query, mode=mode, k=recall, expr=expr)
        if not candidates:
            logger.info(f"查询[{query}]未召回任何文档")
            return []

        # ① 去重：同一 chunk 可能同时被两路召回
        seen, unique = set(), []
        for doc in candidates:
            h = doc.metadata.get(self.CHUNK_HASH_FIELD)
            if h in seen:
                continue
            seen.add(h)
            unique.append(doc)

        # ② 精排（dashscope 会读环境变量 DASHSCOPE_API_KEY）
        model = milvus_config.get("rerank", {}).get("model_name", "gte-rerank-v2")
        try:
            resp = _call_with_timeout(
                lambda:dashscope.TextReRank.call(
                    model=model,
                    query=query,
                    documents=[d.page_content for d in unique],
                    top_n=k,
                    return_documents=False,
                ),
                timeout=milvus_config["rerank"]["timeout"],
            )
        except Exception as e:
            # ③ 降级：rerank 失败不能拖垮整条链路，退回召回顺序
            logger.error(f"rerank 调用失败，降级为召回顺序，原因{str(e)}", exc_info=True)
            return unique[:k]

        # ④ 回填：用 rerank 分数覆盖原 score，并标注检索路径
        reranked = []
        for item in getattr(resp.output, "results", []) or []: 
            # getattr(obj, name, default=None) 用于根据字符串动态获取对象属性；若属性不存在且提供了 default，则返回默认值，否则抛出 AttributeError
            # object：目标对象
            # name：属性名（字符串）
            # default：可选；属性不存在时返回的默认值，否则抛异常
            doc = unique[item.index]
            doc.metadata["score"] = item.relevance_score
            doc.metadata["search_mode"] = f"{doc.metadata.get('search_mode')}+rerank"
            reranked.append(doc)

        if not reranked:
            logger.warning("rerank 返回空结果，降级为召回顺序")
            return unique[:k]
        return reranked

    def retrieve(self, query: str, mode: str = "hybrid",
             k: int = None, expr: str = None,ranker_mode: str | None = None) -> list[Document]:
        '''
        统一检索入口，可以使用mode来控制检索方法，有hybrid混合检索，
        sparse稀疏检索和dense稠密检索三种，k为返回的文档数量
        '''
        if mode == "dense":
            return self._dense_search(query,k,expr)
        elif mode == "sparse":
            return self._sparse_search(query,k,expr)
        elif mode == "hybrid":
            return self._hybrid_search(query, self._build_ranker(query, ranker_mode), k, expr)
        raise ValueError(f"不支持的检索模式：{mode}，可选 dense / sparse / hybrid")

_stores: dict[str, Rag_Milvus] = {}

def get_rag_store(collection_name: str | None = None) -> Rag_Milvus:
    '''按 collection 名缓存：同名复用连接，不同名各自独立'''
    name = collection_name or milvus_config["collection_name"]
    if name not in _stores:
        _stores[name] = Rag_Milvus(name)
        logger.info(f"已创建 Rag_Milvus 实例，collection={name}")
    return _stores[name]

if __name__ == "__main__":
    rag = Rag_Milvus(milvus_config["collection_name"])
    if "--rebuild" in sys.argv:
        rag.rebuild_collection()
    rag.load_document()
    logger.info(f"当前集合统计：{rag.collection_stats()}")
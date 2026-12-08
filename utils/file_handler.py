#处理文件，获得对应的可以放入rag的文档
import os,hashlib
from .logger_handle import logger
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_mineru import MinerULoader
from langchain_core.documents import Document
from dotenv import load_dotenv

MARKDOWN_HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]

def get_file_md5_hex(file_path):
    if not os.path.exists(file_path):
        logger.error(f"md5计算{file_path}文件路径不存在")
        return
    if not os.path.isfile(file_path):
        logger.error(f"md5计算{file_path}不是文件")
        return
    md5_obj = hashlib.md5()

    chunk_size = 4096 #4kB切片，防止爆内存
    try:
        #以二进制读取
        with open(file_path,'rb') as f:
            chunk = f.read(chunk_size)
            while chunk:
                md5_obj.update(chunk)
                chunk = f.read(chunk_size)
            MD5_hex = md5_obj.hexdigest()
            return MD5_hex
    except Exception as e:
        logger.error(f"{file_path}文件md5计算失败，{str(e)}")
        return None

#allowed_type: tuple[str]：参数名 + 冒号 + 类型注解，表示"这个参数应该是 tuple[str]
#获取文件夹内有效文件
def listdir_with_allowed_type(path,allowed_type:tuple[str]):
    files = []
    if not os.path.exists(path):
        logger.error(f"listdir_with_allowed_type中路径{path}不存在")
        return files
    if not os.path.isdir(path):
        logger.error(f"listdir_with_allowed_type中路径{path}不是路径")
        return files

    for f in os.listdir(path):
        if f.endswith(allowed_type):
            files.append(os.path.join(path,f)) #返回绝对路径

    return tuple(files)
    

def pdf_loader(file_path:str,splitter=None) -> list[Document]:
    # splitter 是可选的：不传时返回"按标题切分"的结果；传了就对每段再做一次长度切分。这符合两层切分的需要
    load_dotenv()              # 默认 find_dotenv()，向上查找，读取API_key
    #MinerU 输出的是 Markdown
    docs = MinerULoader(file_path,mode="precision",ocr=True).load()
    if not docs:
        logger.error(f"未获取到PDF内容{file_path}")
        return []
    
    header_docs = MarkdownHeaderTextSplitter(
        headers_to_split_on=MARKDOWN_HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    ).split_text(docs[0].page_content)
    for doc in header_docs:
        doc.metadata.setdefault("h1", "") # 若没有 h1 键，就设为 ""；已有则保持不变
        doc.metadata.setdefault("h2", "")
        doc.metadata.setdefault("h3", "")
    return splitter.split_documents(header_docs) if splitter else header_docs

def txt_loader(file_path:str,encoding="utf-8") -> list[Document]:
    return TextLoader(file_path,encoding=encoding).load()

def markdown_loader(file_path:str,encoding="utf-8") -> list[Document]:
    try:
        with open(file_path,"r",encoding=encoding) as f:
            content = f.read()
    except Exception as e:
        logger.error(f"读取markdown文件{file_path}失败，原因{str(e)}")
        return []
    
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=MARKDOWN_HEADERS_TO_SPLIT_ON,
        strip_headers=False
    )
    docs = markdown_splitter.split_text(content)

    for doc in docs:
        doc.metadata["source"] = file_path
        doc.metadata.setdefault("h1", "") # 若没有 h1 键，就设为 ""；已有则保持不变
        doc.metadata.setdefault("h2", "")
        doc.metadata.setdefault("h3", "")
    return docs
# AGENTS.md

RAG + LangChain/LangGraph 实验项目：文档入库 → Chroma 向量检索 → 提示词模板调用大模型总结回答。中文注释与中文日志是本项目既有风格，请保持。

## 环境与命令

使用 uv 管理环境（Python 3.12，`.venv/` 已存在）：

```bash
uv sync                     # 按 uv.lock 安装依赖
uv add <pkg>                # 新增依赖必须走 uv，不要直接 pip install
uv run python -m rag.vector_store     # 以模块方式运行，保证 `utils.*` / `model.*` 可导入
uv run python -m rag.rag_service
uv run python assets/gen_mahjong_figures.py   # 重新生成《麻将规则.md》的配图 SVG
```

不要用 `python rag/vector_store.py` 直接跑：项目根目录不在 `sys.path`，`from utils...` 会失败。

Milvus 栈（etcd + minio + standalone + Attu）：

```bash
docker compose up -d        # Milvus 19530 / 健康检查 9091 / Attu UI 8000
```

本项目目前**没有测试框架、lint 配置**。验证改动的方式是运行模块内的 `if __name__ == "__main__":` 冒烟代码。

## 目录职责

| 路径 | 说明 |
| --- | --- |
| `config/*.yaml` | 运行参数（`rag`/`chroma`/`agent`/`prompt`/`milvus_user`） |
| `utils/config_handler.py` | 读取 YAML，模块级导出 `rag_config`、`chroma_config` 等单例 |
| `utils/path_tool.py` | `get_abs_path()` 把相对路径解析到**项目根目录** |
| `utils/prompt_loader.py` | 按 `config/prompt.yaml` 的键读取 `prompts/*.txt` |
| `utils/logger_handle.py` | 全局 `logger`，同时输出控制台(INFO) 和 `logs/`(DEBUG) |
| `utils/file_handler.py` | md5 去重、目录扫描、txt/pdf Loader |
| `model/factory.py` | 工厂模式产出 `chat_model` / `embed_model` |
| `rag/vector_store.py` | Chroma 建库、切片、md5 去重入库、`get_retriever()` |
| `rag/rag_service.py` | LCEL 链：prompt \| model \| StrOutputParser |
| `src/rag_langgraph/` | 打包入口（`rag-langgraph` 脚本），业务代码不在其中 |
| `assets/` | 《麻将规则.md》的配图：`gen_mahjong_figures.py` 生成统一风格 SVG |
| `麻将游戏/` | 按《麻将规则.md》实现的纯前端单机麻将（`index.html` + `style.css` + `js/rules.js`/`ai.js`/`sfx.js`/`game.js`），AI 只进攻不防守；`sfx.js` 用 WebAudio 现场合成打牌/胡牌音效（无外部音频文件）；双击 `index.html` 即可玩，无构建步骤 |
| `麻将牌/` | 全部牌面位图（`一万.png`…`九万.png`、`一饼.png`…、`一条.png`…、`东风.png`…`白板.png`）；生成时降采样后以 base64 内嵌进 SVG，缺图则退回矢量绘制 |
| `configs/milvus/` | 挂载进 Milvus 容器的配置 |

## 约定

- **配置只走 YAML**：新增可调参数写到对应 `config/*.yaml`，不要硬编码；需要新配置文件时在 `config_handler.py` 增加 `load_xxx_config()` 并导出单例。
- **路径一律用 `get_abs_path()`**，写进 YAML 的路径都是相对项目根的（如 `data`、`chroma_db`、`prompts/xxx.txt`）。
- **提示词放 `prompts/*.txt`**，并在 `config/prompt.yaml` 中登记键名；`PromptTemplate` 占位符用 `{content}` `{input}` 形式。
- **日志用 `from utils.logger_handle import logger`**，不要用 `print`；错误信息写中文并带上下文。
- 保留各模块末尾的 `if __name__ == "__main__":` 冒烟块，改动后请保持其可运行。

## 已知坑

- `model/factory.py` 的 `ChatModelFactory.generator()` 目前调用 `init_chat_model(mo)`，`mo` 未定义；真实模型名在 `config/rag.yaml: chat_model_name`（当前 `qwen3.5:9b`，走 Ollama）。改这里时用 `rag_config["chat_model_name"]`。
- `rag/vector_store.py` 依赖 `langchain_chroma`，但它**不在** `pyproject.toml`/`uv.lock` 中，需 `uv add langchain-chroma`。
- `.env`（`DEEPSEEK_API_KEY` / `TAVILY_API_KEY` / `DASHSCOPE_*`）与 `config/milvus_user.yaml`（含 dashscope apikey）都是明文密钥，且 `.gitignore` **未包含**它们。初始化 Git 前先补上 `.gitignore`，不要把这些值写进代码、日志或提交。
- `config/agent.yaml`、`prompts/system_prompt.txt`、`prompts/report_prompt.txt` 仍为空占位；`RagSummarizeService` 只实现 RAG 总结链，Agent/报告链尚未落地。
- `chroma_db/`、`md5.txt`、`logs/` 是运行时产物，不要当作源码修改。

## 修改前需知

- 改嵌入模型或 `chunk_size` / `separators` 会使已有 `chroma_db` 向量失效，需删库重建并清理 `md5.txt`。
- `data/` 下文件按 md5 去重，重复入库不会报错但会被跳过。

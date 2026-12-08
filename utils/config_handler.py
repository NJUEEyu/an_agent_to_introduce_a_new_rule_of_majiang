import yaml
from .path_tool import get_abs_path
from dotenv import load_dotenv
load_dotenv() # 读取环境配置文件.env

def load_model_config(config_path=get_abs_path("config/model.yaml"),encoding="utf-8"):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)

def load_chroma_config(config_path=get_abs_path("config/chroma.yaml"),encoding="utf-8"):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)

def load_prompt_config(config_path=get_abs_path("config/prompt.yaml"),encoding="utf-8"):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)

def load_agent_config(config_path=get_abs_path("config/agent.yaml"),encoding="utf-8"):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)

def load_milvus_config(config_path=get_abs_path("config/milvus.yaml"),encoding="utf-8"):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)

def load_rag_config(config_path=get_abs_path("config/rag.yaml"),encoding="utf-8"):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)

def load_agent_config(config_path=get_abs_path("config/agent.yaml"),encoding="utf-8"):
    with open(config_path,'r',encoding=encoding) as f:
        return yaml.load(f,Loader=yaml.FullLoader)

model_config = load_model_config()
chroma_config = load_chroma_config()
agent_config = load_agent_config()
prompt_config = load_prompt_config()
milvus_config = load_milvus_config()
rag_config = load_rag_config()
agent_config = load_agent_config()

if __name__ == "__main__":
    print(model_config["chat_model_name"])
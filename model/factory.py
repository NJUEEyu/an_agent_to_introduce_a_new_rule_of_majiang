from abc import ABC,abstractmethod
import os
from typing import Optional
from langchain_core.embeddings import Embeddings
from langchain_community.chat_models.tongyi import BaseChatModel
from langchain.chat_models import init_chat_model
from utils.config_handler import model_config

# 模型名前缀 -> 需要的环境变量；未登记的不做预检，交给 init_chat_model 自己报错
_ENV_BY_PROVIDER = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
}


def _require_env(provider: str) -> None:
    '''缺少密钥时给出指向 .env 的明确提示'''
    env_name = _ENV_BY_PROVIDER.get(provider)
    if env_name and not os.getenv(env_name):
        raise RuntimeError(
            f"环境变量 {env_name} 未设置，请确认项目根目录的 .env 中存在 {env_name}=..."
        )


class BaseModelFactory(ABC):
    @abstractmethod
    def generator(self) -> Optional[BaseChatModel | Embeddings]:
        pass


class ChatModelFactory(BaseModelFactory):
    def generator(self):
        provider = model_config["chat_provider"]
        _require_env(provider)
        return init_chat_model(
            model=model_config["chat_model_name"],
            model_provider=model_config["chat_provider"],    # 显式指定
            extra_body={"thinking": {"type": "disabled"}},
        )


_chat_model = None


def get_chat_model():
    '''首次调用时才构造模型并缓存；模块导入阶段不产生任何外部副作用'''
    global _chat_model
    if _chat_model is None:
        _chat_model = ChatModelFactory().generator()
    return _chat_model


def __getattr__(name):
    '''兼容旧的 factory.chat_model 写法，同样按需构造'''
    if name == "chat_model":
        return get_chat_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    model = get_chat_model()
    print(type(model).__name__, model_config["chat_model_name"])
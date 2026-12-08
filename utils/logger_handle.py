import logging
from .path_tool import get_abs_path
import os
from datetime import datetime

#日志保存的根目录
LOG_ROOT = get_abs_path("logs")

#保证目录存在，不存在时创建
os.makedirs(LOG_ROOT,exist_ok=True)

#日志的配置格式error info debug
DEFAULT_LOG_FORMAT = logging.Formatter(
   "%(asctime)s - %(name)s - %(levelname)s -%(filename)s:%(lineno)d - %(message)s"
)

def get_logger(
        name:str = "agent",
        console_level:int = logging.INFO,
        file_level:int = logging.DEBUG,
        log_file = None
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    #避免重复添加Handler
    #单例缓存，同一个name多次调用返回同一个对象
    if logger.handlers:
        return logger

    #控制台Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(console_handler)

    #文件Handler
    if not log_file: #日志文件存放路径
        log_file = os.path.join(LOG_ROOT,f"{name}_{datetime.now().strftime('%Y%d%m')}.log")

    file_handler = logging.FileHandler(log_file,encoding="utf-8")
    file_handler.setLevel(file_level)
    file_handler.setFormatter(DEFAULT_LOG_FORMAT)

    logger.addHandler(file_handler)

    return logger

#快捷获取日志器
logger = get_logger()

if __name__ == "__main__":
    logger.info("信息日志")
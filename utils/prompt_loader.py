from .config_handler import prompt_config
from .path_tool import get_abs_path
from .logger_handle import logger

def load_system_prompts():
    try:
        system_prompt_path = get_abs_path(prompt_config["system_prompt_path"])
    except KeyError as e:
        logger.error(f"load_system_prompts失败{prompt_config["system_prompt_path"]}不存在")
        raise e

    try:
        with open(system_prompt_path,'r',encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"解析系统提示词出错，错误{str(e)}")

def load_rag_prompts():
    try:
        rag_prompt_path = get_abs_path(prompt_config["rag_prompt_path"])
    except KeyError as e:
        logger.error(f"load_rag_prompts失败{prompt_config["rag_prompt_path"]}不存在")
        raise e

    try:
        with open(rag_prompt_path,'r',encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"解析RAG提示词出错，错误{str(e)}")

def load_report_prompts():
    try:
        report_prompt_path = get_abs_path(prompt_config["report_prompt_path"])
    except KeyError as e:
        logger.error(f"load_report_prompts失败{prompt_config["report_prompt_path"]}不存在")
        raise e

    try:
        with open(report_prompt_path,'r',encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"解析报告提示词出错，错误{str(e)}")

def load_memory_summraize_prompts():
    try:
        report_prompt_path = get_abs_path(prompt_config["memory_summraize_prompt_path"])
    except KeyError as e:
        logger.error(f"load_memory_summraize_prompts失败{prompt_config["memory_summraize_prompt_path"]}不存在")
        raise e

    try:
        with open(report_prompt_path,'r',encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        logger.error(f"解析报告提示词出错，错误{str(e)}")

if __name__ == "__main__":
    print(load_system_prompts())
from utils.config_handler import agent_config
import sys
from langchain_mcp_adapters.client import MultiServerMCPClient
from model.factory import get_chat_model
from utils.logger_handle import logger
from langchain.agents import create_agent
from typing import Literal
from pydantic import BaseModel, Field
from langchain.agents.structured_output import ToolStrategy

weather_prompt = (
    "你是一位天气助手，用户查询天气时必须调用 get_weather 工具。\n"
    "回答简洁，给出温度、湿度即可。\n"
    "规则：\n"
    "1. 用户给出了城市（哪怕只是「北京」这种片段），直接调用工具，不要追问。\n"
    "2. 用户想做天气查询但没给城市：在 answer 里反问是哪个城市。\n"
    "3. 用户说的内容与天气无关：直接说明你只能查询天气。\n"
    "4. 工具返回 error 时如实告知用户。"
)

# 给定子图的结构化输出
class WeatherReply(BaseModel):
    """天气子图的最终输出"""
    # Field给模型字段挂配置的入口，把"字段叫什么、是什么类型"升级为"字段叫什么、是什么类型、默认值是多少、有什么校验规则、怎么序列化、怎么展示给外部"。
    answer: str = Field(description="给用户看的中文回复，直接回答或提出追问")

agent = None

async def build_weather_graph():
    '''
    构建天气子图（只构建一次并缓存）
    '''
    global agent
    if agent is not None:
        return agent
    
    client = MultiServerMCPClient({
    "weather":{
        "command":sys.executable, #解释器路径是运行时事实，不是可调参数，不该进配置
        "args":["-m", agent_config["mcp"]["weather"]["module"]],
        "transport":agent_config["mcp"]["weather"]["transport"],
        "env": {
            "WEATHER_HTTP_TIMEOUT": str(agent_config["mcp"]["weather"].get("http_timeout", 8)),
            "WEATHER_HTTP_RETRIES": str(agent_config["mcp"]["weather"].get("http_retries", 1)),
            "WEATHER_TOTAL_BUDGET": str(agent_config["mcp"]["weather"].get("total_budget", 15)),
            },
        }
    })
    model = get_chat_model()
    tools = await client.get_tools()    
    
    agent = create_agent(model=model,tools=tools,system_prompt=weather_prompt,
                         response_format=ToolStrategy(WeatherReply), )  # ← 不能直接传 WeatherReply，因为deepseek原生不支持json结构化输出
    return agent
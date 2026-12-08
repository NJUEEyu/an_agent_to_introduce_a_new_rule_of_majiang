import logging
import os
import time

import requests
from fastmcp import FastMCP

# 注意：MCP stdio 服务的 stdout 是协议通道，绝对不能 print；日志一律走 stderr
logger = logging.getLogger("weather")

mcp = FastMCP("weather")
LOC_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
CURRENT_FIELDS = "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m"
'''
temperature_2m	离地 2 米气温	°C
relative_humidity_2m	离地 2 米相对湿度	%
weather_code	WMO 天气现象代码	数字码（需本地映射）
wind_speed_10m	离地 10 米风速	km/h
'''
DAILY_FIELDS = "weather_code,temperature_2m_max,temperature_2m_min"
'''
weather_code	当天最严重的天气现象（不是平均）	数字码
temperature_2m_max	当天最高气温	°C
temperature_2m_min	当天最低气温	°C
'''
MIN_SLICE = 0.5      # 剩余预算不足 0.5s 时不再发请求，直接放弃


def _env_float(name: str, default: float) -> float:
    """配置写错不能让天气服务起不来：子进程崩溃只会表现为 MCP 'Connection closed'，极难排查"""
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return int(default)


HTTP_TIMEOUT = _env_float("WEATHER_HTTP_TIMEOUT", 8.0)    # 单次请求超时
HTTP_RETRIES = _env_int("WEATHER_HTTP_RETRIES", 1)        # 额外重试次数（0 = 不重试）
TOTAL_BUDGET = _env_float("WEATHER_TOTAL_BUDGET", 15.0)   # 整次工具调用的总时间预算


class BudgetExhausted(Exception):
    """总时间预算用完，无法再发请求（与“服务不可用”区分开）"""


def _get_json(url: str, params: dict, deadline: float, tag: str):
    """带重试 + 总预算的 GET。

    deadline 是 time.monotonic() 的绝对时间点；每次请求的 timeout 取
    min(HTTP_TIMEOUT, 剩余预算)，保证整体不会突破 TOTAL_BUDGET。
    """
    last_err = None
    for attempt in range(HTTP_RETRIES + 1):
        remaining = deadline - time.monotonic()
        if remaining <= MIN_SLICE:
            raise BudgetExhausted(f"{tag} 预算不足（剩余 {remaining:.1f}s）")
        try:
            resp = requests.get(url, params=params, timeout=min(HTTP_TIMEOUT, remaining))
            resp.raise_for_status()   # 参数错误会返回 400，不检查会把错误对象当数据
            return resp.json()
        except (requests.RequestException, ValueError) as e:
            last_err = e
            logger.warning("%s 第 %d/%d 次失败: %s", tag, attempt + 1, HTTP_RETRIES + 1, e)
            if attempt < HTTP_RETRIES:
                backoff = min(0.3 * (attempt + 1), max(0.0, deadline - time.monotonic() - MIN_SLICE))
                time.sleep(backoff)
    raise last_err


def _geocode(city: str, deadline: float) -> dict | None:
    """
    根据城市名称查询经纬度。

    :param city: 城市名称，如 "北京" 或 "Paris, France"
    :param deadline: time.monotonic() 的绝对截止时间，由调用方建立
    :return: 含 name/latitude/longitude/country/timezone 的字典；未找到返回 None
    :raises requests.RequestException: 网络或 HTTP 异常（由调用方兜底）
    :raises BudgetExhausted: 剩余预算不足以发请求
    """
    city = (city or "").strip()
    if city == "":
        return None

    # 构建查询参数（timeout 是 requests 的关键字参数，不能放进 params）
    params = {
        "name": city,
        "count": 1,
        "language": "zh",
        "format": "json",
    }
    data = _get_json(LOC_URL, params, deadline, tag=f"geocode({city})")

    # 检查结果是否为空
    results = data.get("results") or []
    if not results:
        return None

    # 提取关键信息
    r = results[0]
    lat, lon = r.get("latitude"), r.get("longitude")
    if lat is None or lon is None:
        logger.warning("地理编码结果缺少经纬度 city=%s", city)
        return None

    return {
        "name": r.get("name") or city,
        "latitude": lat,
        "longitude": lon,
        "country": r.get("country", ""),
        "admin1": r.get("admin1", ""),
        "timezone": r.get("timezone", "auto"),
    }

def _fetch_forecast(lat: float, lon: float, days: int, deadline: float) -> dict:
    '''按经纬度取原始预报数据（不做翻译、不做裁剪）'''
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": CURRENT_FIELDS, # 指明"当前这一刻"要返回哪些实况观测值
        "daily": DAILY_FIELDS, # 指明"每一天"要返回哪些聚合结果
        "timezone": "auto",        # 有 daily 时必填，auto 让"今天/明天"按当地时间算
        "forecast_days": days,     # 1~16，调用方负责夹紧
    }
    return _get_json(FORECAST_URL, params, deadline, tag="forecast")



WMO_CODES = {
    0: "晴", 1: "晴间多云", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "阵雨", 81: "强阵雨", 82: "暴雨", 85: "阵雪", 86: "强阵雪",
    95: "雷阵雨", 96: "雷阵雨伴冰雹", 97: "强雷暴", 99: "强雷暴伴冰雹",
}


def _translate(code) -> str:
    if not isinstance(code, int):
        return "未知"
    return WMO_CODES.get(code, "未知")

@mcp.tool()
def get_weather(city: str, days: int = 1) -> dict:
    """查询某个城市的当前天气和未来几天的预报。

    Args:
        city: 城市名，中英文均可，如 "北京"、"Paris"。一次只查一个城市。
        days: 预报天数，取值 1~7，默认 1（即只返回今天）。

    Returns:
        包含 city、country、current（当前温度/湿度/天气/风速）和
        daily（每天的最高温、最低温、天气）的字典；查询失败时返回 {"error": "..."}。

    Notes:
        用户没有给出城市时不要调用本工具，先反问用户想查哪个城市。
    """
    # ---------- 参数校验 ----------
    city = (city or "").strip()
    if not city:
        return {"error": "请提供城市名"}

    try:
        days = int(days)
    except (TypeError, ValueError):
        return {"error": "days 必须是 1~7 之间的整数"}
    if not 1 <= days <= 7:
        return {"error": "days 必须是 1~7 之间的整数"}

    # ---------- 地理编码（同时建立本次调用的总时间预算）----------
    deadline = time.monotonic() + TOTAL_BUDGET

    try:
        loc = _geocode(city, deadline)
    except BudgetExhausted as e:
        logger.warning("地理编码超出预算 city=%s: %s", city, e)
        return {"error": "天气服务响应超时，请稍后再试"}
    except (requests.RequestException, ValueError) as e:
        logger.warning("地理编码请求失败 city=%s: %s", city, e)
        return {"error": "天气服务暂时不可用，请稍后再试"}

    if loc is None:
        return {"error": f"未找到城市：{city}"}

    # ---------- 取预报 ----------
    try:
        raw = _fetch_forecast(loc["latitude"], loc["longitude"], days, deadline)
    except BudgetExhausted as e:
        logger.warning("预报超出预算 city=%s: %s", city, e)
        return {"error": "天气服务响应超时，请稍后再试"}
    except (requests.RequestException, ValueError) as e:
        logger.warning("预报请求失败 city=%s: %s", city, e)
        return {"error": "天气服务暂时不可用，请稍后再试"}

    cur = raw.get("current", {})
    daily = raw.get("daily", {})

    return {
        "city": loc["name"],
        "country": loc.get("country", ""),
        "current": {
            "temperature_c": cur.get("temperature_2m"),
            "humidity": cur.get("relative_humidity_2m"),
            "weather": _translate(cur.get("weather_code")),
            "wind_kmh": cur.get("wind_speed_10m"),
            "observed_at": cur.get("time"),
        },
        "daily": [
            {"date": d, "weather": _translate(code), "max_c": hi, "min_c": lo}
            for d, code, hi, lo in zip(
                daily.get("time", []),
                daily.get("weather_code", []),
                daily.get("temperature_2m_max", []),
                daily.get("temperature_2m_min", []),
            )
        ],
    }

if __name__ == "__main__":
    # 日志只写 stderr（默认输出流），stdout 必须完全留给 MCP 协议
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # show_banner=False：避免每次启动子进程都往 stderr 刷一大块 banner
    mcp.run(show_banner=False)
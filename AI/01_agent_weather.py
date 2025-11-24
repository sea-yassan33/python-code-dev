from typing import Annotated, Sequence, TypedDict, List
from langchain_core.messages import BaseMessage, AIMessage
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from geopy.geocoders import Nominatim
from pydantic import BaseModel, Field
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END
from langchain_core.messages import ToolMessage, AIMessage
import requests
import os
import json
import pandas as pd
from dotenv import load_dotenv
##########################################################
# 1. 初期設定
##########################################################
load_dotenv()
api_key=os.environ['GOOGLE_AI_ST_API']
##########################################################
# 2. agent状態管理（LangGraph）
##########################################################
class AgentState(TypedDict):
  messages: Annotated[Sequence[BaseMessage], add_messages]
  number_of_steps: int
##########################################################
# 3. Pydantic 出力モデル（最終 JSON の形式）
##########################################################
class WeatherItem(BaseModel):
  date: str = Field(description="日時（YYYY-MM-DDTHH:MM）")
  temperature: str = Field(description="気温（℃）")
  weather: str = Field(description="天気")
  advice: str = Field(description="天候に応じたアドバイス")
class WeatherAnswer(BaseModel):
  answer: List[WeatherItem]
##########################################################
# 4. 天気コードマップ
##########################################################
WEATHER_CODE_MAP = {
  0: "快晴", 1: "晴れ", 2: "薄曇り", 3: "曇り",
  45: "霧", 48: "霧氷",
  51: "霧雨", 53: "霧雨", 55: "霧雨",
  61: "小雨", 63: "雨", 65: "強い雨",
  71: "小雪", 73: "雪", 75: "強い雪",
  80: "にわか雨", 81: "雨", 82: "激しいにわか雨",
  85: "にわか雪", 86: "大雪",
}
##########################################################
# 5. 天気ツール
##########################################################
geolocator = Nominatim(user_agent="weather-app")
class SearchInput(BaseModel):
  location: str = Field(description="都道府県（例：東京）")
  date: str = Field(description="日付（yyyy-mm-dd）")
@tool("get_weather_forecast", args_schema=SearchInput, return_direct=True)
def get_weather_forecast(location: str, date: str):
    """Open-Meteo から天気予報を取得するツール"""
    loc = geolocator.geocode(location)
    if loc is None:
        return {"error": "Location not found"}
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": loc.latitude,
            "longitude": loc.longitude,
            "hourly": "temperature_2m,weathercode",
            "start_date": date,
            "end_date": date,
        }
    )
    data = response.json()
    times = data["hourly"]["time"]
    temps = data["hourly"]["temperature_2m"]
    codes = data["hourly"]["weathercode"]
    result = {}
    for t, temp, code in zip(times, temps, codes):
        result[t] = {
            "temperature": temp,
            "weather": WEATHER_CODE_MAP.get(code, f"不明({code})"),
        }
    return result
tools = [get_weather_forecast]
tools_by_name = {tool.name: tool for tool in tools}
##########################################################
# 6. Gemini モデルの定義
##########################################################
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.8,
)
# ツールをモデルに関連付ける
model = llm.bind_tools(tools)
# 構造化出力用のモデル（ツール呼び出し後用）
structured_model = llm.with_structured_output(WeatherAnswer)
# モデルがツールに紐づいているかテスト
today_str = datetime.now().strftime("%Y-%m-%d %H") + ":00"
res=model.invoke(f"{today_str}の沖縄県の天気はどうですか?")
fc = res.additional_kwargs["function_call"]
# arguments を JSON としてパース
args = json.loads(fc["arguments"])
print("Function name:", fc["name"])
print("Arguments:", args)
##########################################################
# 7. ツール結果 → JSON の最終形式に変換
##########################################################
def convert_to_weather_answer(result: dict) -> WeatherAnswer:
  items = []
  for t, data in result.items():
    items.append(
      WeatherItem(
        date=t,
        temperature=f"{data['temperature']}℃",
        weather=data["weather"],
        advice="天候に応じてアドバイスをしてください",
      )
    )
  return WeatherAnswer(answer=items)
##########################################################
# 8. Graph ノード定義
##########################################################
def call_tool(state: AgentState):
  last = state["messages"][-1]
  outputs = []
  for tc in last.tool_calls:
    tool_result = tools_by_name[tc["name"]].invoke(tc["args"])
    outputs.append(
      ToolMessage(
        content=tool_result,
        name=tc["name"],
        tool_call_id=tc["id"]
      )
    )
  return {
      "messages": outputs,
      "number_of_steps": state["number_of_steps"] + 1
  }
def call_model(state: AgentState, config: RunnableConfig):
  messages = state["messages"]
  # ▼ツール呼び出し（function_call）を含む → Gemini に渡す
  if any(hasattr(m, "tool_calls") and m.tool_calls for m in messages):
    response = model.invoke(messages, config)
    return {
      "messages": [response],
      "number_of_steps": state["number_of_steps"] + 1
    }
  # ▼ToolMessage（ツールの結果）→ ここが最終出力
  tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
  if tool_messages:
    tool_content = tool_messages[-1].content
    answer = convert_to_weather_answer(tool_content)
    return {
      "messages": [AIMessage(content=json.dumps(answer.model_dump(), ensure_ascii=False))],
      "number_of_steps": state["number_of_steps"] + 1
    }
  # ▼初回（通常 LLM）
  response = model.invoke(messages, config)
  return {
    "messages": [response],
    "number_of_steps": state["number_of_steps"] + 1
  }
##########################################################
# 9. グラフ遷移条件
##########################################################
def should_continue(state: AgentState):
  last = state["messages"][-1]
  if hasattr(last, "tool_calls") and last.tool_calls:
    return "continue"
  return "end"
##########################################################
# 10. LangGraph 構築
##########################################################
workflow = StateGraph(AgentState)
workflow.add_node("llm", call_model)
workflow.add_node("tools", call_tool)
workflow.set_entry_point("llm")
workflow.add_conditional_edges(
  "llm",
  should_continue,
  {"continue": "tools", "end": END},
)
workflow.add_edge("tools", "llm")
graph = workflow.compile()
# Graphを可視化(mermaid)
img_bytes = graph.get_graph().draw_mermaid_png()
with open("./out/graph_tools2.png", "wb") as f:
  f.write(img_bytes)
##########################################################
# 11. 実行
##########################################################
today = datetime.now().strftime("%Y-%m-%d")
user_msg = ("user", f"{today} の 青森県 の天気は？")
result = graph.invoke({
  "messages": [user_msg],
  "number_of_steps": 0
})
# result は LangGraph の結果
messages = result["messages"]
ai_message = result["messages"][-1]
###########################################################
# 12． ToolMessage（天気データ）を抽出
###########################################################
tool_msg = next(m for m in messages if isinstance(m, ToolMessage))
# content が文字列（シングルクォート）なので eval で dict に変換
weather_raw = tool_msg.content
if isinstance(weather_raw, str):
  weather_raw = eval(weather_raw)
# weather_raw の例：
# {'2025-11-23T00:00': {'temperature': 20.8, 'weather': '快晴'}, ... }
###########################################################
# 13． pandas DataFrame に変換
###########################################################
df = pd.DataFrame([
  {
    "datetime": dt,
    "temperature": data["temperature"],
    "weather": data["weather"]
  }
  for dt, data in weather_raw.items()
])
###########################################################
# 14. 最頻値（天気）・気温の平均・日付を取得
###########################################################
most_common_weather = df["weather"].mode()[0]
avg_temp = round(df["temperature"].mean(), 1)
date_str = df["datetime"].iloc[0].split("T")[0]
###########################################################
# 15．AIMessage のアドバイスを抽出
###########################################################
def extract_text_from_message(msg):
  content = msg.content
  # string の場合はそのまま
  if isinstance(content, str):
    return content
  # dict の場合
  if isinstance(content, dict):
    return content.get("text", json.dumps(content, ensure_ascii=False))
  # list の場合
  if isinstance(content, list):
    texts = []
    for c in content:
      if isinstance(c, dict):
        if "text" in c:
          texts.append(c["text"])
    return "\n".join(texts)
  return str(content)
advice_text = extract_text_from_message(ai_message)
###########################################################
# 16 最終 JSON を整形
###########################################################
final_json = {
    "answer": {
        "date": date_str,
        "weather": most_common_weather,
        "temperature": f"{avg_temp}℃",
        "advice": advice_text
    }
}
with open("./out/res_wether2.json", "w", encoding="utf-8") as f:
    json.dump(final_json, f, ensure_ascii=False, indent=2)
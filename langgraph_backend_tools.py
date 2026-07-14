from http import client
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_community.tools import DuckDuckGoSearchRun, tool
from langchain_openai import ChatOpenAI, OpenAI
from langgraph.graph import START, StateGraph, add_messages
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.prebuilt import ToolNode, tools_condition
import requests
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os

load_dotenv()

llm = ChatOpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
    model="Qwen/Qwen2.5-7B-Instruct",
    temperature=0,
)

search_tool = DuckDuckGoSearchRun(region="us_en")


@tool
def calculator(first_number: float, second_number: float, operation: str) -> float:
    """Performs basic arithmetic operations (addition, subtraction, multiplication, division) on two numbers."""
    if operation == "add":
        return first_number + second_number
    elif operation == "subtract":
        return first_number - second_number
    elif operation == "multiply":
        return first_number * second_number
    elif operation == "divide":
        if second_number == 0:
            raise ValueError("Cannot divide by zero.")
        return first_number / second_number
    else:
        raise ValueError(
            "Invalid operation. Supported operations are: add, subtract, multiply, divide."
        )


@tool
def get_stock_price(symbol: str) -> float:
    """Fetches the current stock price for the given ticker symbol using the Alpha Vantage API."""
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()


tools = [calculator, get_stock_price, search_tool]
llm_with_tools = llm.bind_tools(tools)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")
graph.add_conditional_edges("chat_node", tools_condition)
graph.add_edge("tools", "chat_node")

chatbot = graph.compile(checkpointer=checkpointer)


def retrive_all_threads():
    all_treads = set()
    for checkpoint in checkpointer.list(None):
        all_treads.add(checkpoint.config["configurable"]["thread_id"])

    return list(all_treads)

print("02_1_tools!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage

from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# print("02_1_tools: Without Web Search!")

# agent = create_agent(
#     model=model
# )
# question = HumanMessage(content="How up to date is your training knowledge?")

# response = agent.invoke(
#     {"messages": [question]}
# )
# print(response['messages'][-1].content)

# print("02_1_tools: With Web Search!")

tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    return tavily_client.search(query)

web_search.invoke("Who is the current mayor of San Francisco?")

agent = create_agent(
    model=model,
    tools=[web_search]
)

question = HumanMessage(content="Who is the current mayor of San Francisco?")

response = agent.invoke(
    {"messages": [question]}
)

pprint(response['messages'])

print("05_personal_chef_1!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage

from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    return tavily_client.search(query)

system_prompt = """

You are a personal chef. The user will give you a list of ingredients they have left over in their house.

Using the web search tool, search the web for recipes that can be made with the ingredients they have.

Return recipe suggestions and eventually the recipe instructions to the user, if requested.

"""

agent = create_agent(
    model=model,
    tools=[web_search],
    system_prompt=system_prompt,
    checkpointer=InMemorySaver()
)

config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [HumanMessage(content="I have some leftover chicken and rice. What can I make?")]},
    config
)

print(response['messages'][-1].content)

pprint(response)
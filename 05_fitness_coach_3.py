print("05_personal_chef_2_agent!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage

from langchain.tools import tool
from typing import Dict, Any
from tavily import TavilyClient

from langchain.agents import create_agent


load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

tavily_client = TavilyClient()

@tool
def web_search(query: str) -> Dict[str, Any]:

    """Search the web for information"""

    return tavily_client.search(query)

system_prompt = """

You are a personal fitness coach. The user will give you the fitness equipment they have available and their workout goals or time limit.

Using the web search tool, search the web for effective workouts and exercises that can be done with the equipment they have.

Return workout suggestions and eventually the step-by-step exercise instructions to the user, if requested.

"""

coach_agent = create_agent(
    model=model,
    tools=[web_search],
    system_prompt=system_prompt
)
print("09_wedding_planner!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage, ToolMessage

from langchain.agents import create_agent
from langchain.tools import tool

from typing import Dict, Any
from tavily import TavilyClient
from langchain.tools import ToolRuntime
from langchain.agents import AgentState
from langgraph.types import Command
from langchain_community.utilities import SQLDatabase



import asyncio

from langchain.mcp import MCPAdapter
from langchain_core.tools import StructuredTool

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

tavily_client = TavilyClient()

class WeddingState(AgentState):
    origin: str
    destination: str
    guest_count: str
    genre: str

@tool
def web_search(query: str, search_number: int, max_search_number: int) -> Dict[str, Any]:
    """Search the web for information. You must track your search count by providing
    search_number (starting at 1) and max_search_number on every call.
    Queries must use only plain text characters. Do not use accented or special characters     
      (e.g., use 'capacite' instead of 'capacité').
    """
    if search_number > max_search_number:
        return {"message": "Search limit reached. Please summarize your findings and provide your final answer."}
    try:
        return tavily_client.search(query)
    except Exception as e:
        return {"error": str(e)}

# Venue agent
venue_agent = create_agent(
    model=model,
    tools=[web_search],
    system_prompt="""
    You are a venue specialist. Search for venues in the desired location, and with the desired capacity.
    You are not allowed to ask any more follow up questions, you must find the best venue options based on the following criteria:
    - Price (lowest)
    - Capacity (exact match)
    - Reviews (highest)
    You may need to make multiple searches to iteratively find the best options. 
    You have a suggested limit of 12 web searches. Count every web_search call you make.
    After 12 searches, you should stop searching and summarize the best options you have
    found so far.
    """
)

@tool
def search_venues(runtime: ToolRuntime) -> str:
    """Venue agent chooses the best venue for the given location and capacity."""
    destination = runtime.state["destination"]
    capacity = runtime.state["guest_count"]
    query = f"Find wedding venues in {destination} for {capacity} guests"
    response = venue_agent.invoke({"messages": [HumanMessage(content=query)]})
    return response['messages'][-1].content

db = SQLDatabase.from_uri("sqlite:///resources/Chinook.db")

@tool
def query_playlist_db(query: str) -> str:

    """Query the database for playlist information"""

    try:
        return db.run(query)
    except Exception as e:
        return f"Error querying database: {e}"

@tool
def update_state(origin: str, destination: str, guest_count: str, genre: str, runtime: ToolRuntime) -> str:
    """Update the state when you know all of the values: origin, destination, guest_count, genre. 
    This tool must be called alone, without any other tool calls. It must complete and return to make,
    the information available to other tools."""
    return Command(update={
        "origin": origin, 
        "destination": destination, 
        "guest_count": guest_count, 
        "genre": genre, 
        "messages": [ToolMessage("Successfully updated state", tool_call_id=runtime.tool_call_id)]}
        )

# Playlist agent
playlist_agent = create_agent(
    model=model,
    tools=[query_playlist_db],
    system_prompt="""
    You are a playlist specialist. Query the sql database and curate the perfect playlist for a wedding given a genre.
    Once you have your playlist, calculate the total duration and cost of the playlist, each song has an associated price.
    If you run into errors when querying the database, try to fix them by making changes to the query.
    Do not come back empty handed, keep trying to query the db until you find a list of songs.

    This is a SQLite database. Before writing any data queries, first discover the schema.
    """
)

@tool
def suggest_playlist(runtime: ToolRuntime) -> str:
    """Playlist agent curates the perfect playlist for the given genre."""
    genre = runtime.state["genre"]
    query = f"Find {genre} tracks for wedding playlist"
    response = playlist_agent.invoke({"messages": [HumanMessage(content=query)]})
    return response['messages'][-1].content

def wrap_as_search_flights(tool, max_retries: int = 3):
    """Wrap an async MCP tool to retry transient failures and return errors gracefully."""
    original_coroutine = tool.coroutine

    async def retrying_coroutine(*args, **kwargs):
        last_error = None
        for attempt in range(max_retries):
            try:
                return await original_coroutine(*args, **kwargs)
            except Exception as exc:
                last_error = exc
                print(
                    f"[MCP retry] {type(exc).__name__} on {tool.name} "
                    f"(attempt {attempt + 1}/{max_retries}): {exc}"
                )
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)

        print(f"[MCP retry] all {max_retries} retries exhausted for {tool.name}")
        return f"Tool call failed after {max_retries} attempts: {last_error}"

    return StructuredTool(
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema,
        coroutine=retrying_coroutine,
    )


mcp_config = {
    "mcpServers": {
        "travel_server": {
            "url": "https://mcp.kiwi.com",
        }
    }
}


async def main():
   async with MCPAdapter(mcp_config) as adapter:
        # 1. Load & wrap the MCP flight search tool
        raw_tools = await adapter.list_tools()
        flight_mcp_tool = next(
                (t for t in raw_tools if "flight" in t.name.lower()),
                raw_tools[0],
            )
        search_flights = wrap_as_search_flights(flight_mcp_tool)

        # 2. Create subagent_1 (travel specialist)
        travel_agent = create_agent(
            model=model,
            tools=[search_flights],
            state_schema=WeddingState,
            system_prompt="""
            You are a travel agent. Search for flights to the desired destination wedding location.
            You are not allowed to ask any more follow up questions, you must find the best flight options based on the following criteria:
            - Price (lowest, economy class)
            - Duration (shortest)
            - Date (time of year which you believe is best for a wedding at this location)
            To make things easy, only look for one ticket, one way.
            You may need to make multiple searches to iteratively find the best options.
            You will be given no extra information, only the origin and destination. It is your job to think critically about the best options.
            If the MCP tool fails, returns malformed output, or does not give you usable flight results, try the tool again.
            Once you have found the best options, let the user know your shortlist of options.
            """,
        )

        # 3. Wrap subagent_1 as an async @tool for the orchestrator
        @tool
        async def search_flights(runtime: ToolRuntime) -> str:
            """Travel agent searches for flights to the desired destination wedding location."""
            origin = runtime.state["origin"]
            destination = runtime.state["destination"]
            request = f"Search for flights from {origin} to {destination}"
            response = await travel_agent.ainvoke({"messages": [HumanMessage(content=request)]})
            return response["messages"][-1].content

        # main_agent = create_agent(
        #     model=model,
        #     tools=[search_flights],
        #     system_prompt="""
        #     You are a destination wedding planner orchestrator.
        #     Break down the user's wedding planning request and delegate specialized tasks to your subagent tools.
        #     Combine their findings into a helpful, well-organized wedding plan.
        #     """
        # )
        # # 3. Invoke asynchronously with ainvoke()
        # task1 = HumanMessage(content="I'm from London and I'd like to plan and attend a wedding in Paris.")
        # response = await main_agent.ainvoke({"messages": [task1]})

        # print("\n--- Final Answer ---")
        # print(response["messages"][-1].content)

        coordinator = create_agent(
            model=model,
            tools=[search_flights, search_venues, suggest_playlist, update_state],
            state_schema=WeddingState,
            system_prompt="""
            You are a wedding coordinator. 
            First find all the information you need to update the state. When you have the information, update the state.
            Once that has completed and returned, you can delegate the tasks 
            to your specialists for flights, venues, and playlists.
            Once you have received their answers, coordinate the perfect wedding for me.
            """
        )

        response = await coordinator.ainvoke(
            {
                "messages": [HumanMessage(content="I'm from London and I'd like a wedding in Paris for 100 guests, jazz-genre")],
            },
            config={"tags": ["WP"], "recursion_limit": 40},  #tag traces to make them easy to find in Langsmith. Increase number of steps the agent can take to 40.
        )
        pprint(response)


if __name__ == "__main__":
    asyncio.run(main())
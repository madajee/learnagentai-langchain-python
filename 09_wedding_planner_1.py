print("09_wedding_planner_1!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage

from langchain.agents import create_agent
from langchain.tools import tool

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

@tool
def book_flight(city: str) -> str:
    """Book a flight for the guest"""
    return f"Flight booked for {city}!"

@tool
def book_venue(venue: str) -> str:
    """Book a venue for the event"""
    return f"Venue booked for {venue}!"

@tool
def create_playlist(music_style: str) -> str:
    """Create a playlist for the event"""
    return f"Playlist created with {music_style} music!"

# create subagents

subagent_1 = create_agent(
    model=model,
    tools=[book_flight]
)

subagent_2 = create_agent(
    model=model,
    tools=[book_venue]
)

subagent_3 = create_agent(
    model=model,
    tools=[create_playlist]
)

@tool
def call_subagent_1(city: str) -> str:
    """Call subagent 1 in order to book a flight for the guest"""
    response = subagent_1.invoke({"messages": [HumanMessage(content=f"Book a flight for the guest")]})
    return response["messages"][-1].content

@tool
def call_subagent_2(venue: str) -> str:
    """Call subagent 2 in order to book a venue for the event"""
    response = subagent_2.invoke({"messages": [HumanMessage(content=f"Book a venue for the event")]})
    return response["messages"][-1].content

@tool
def call_subagent_3(music_style: str) -> str:
    """Call subagent 3 in order to create a playlist for the event"""
    response = subagent_3.invoke({"messages": [HumanMessage(content=f"Create a playlist for the event")]})
    return response["messages"][-1].content

## Creating the main agent

main_agent = create_agent(
    model=model,
    tools=[call_subagent_1, call_subagent_2, call_subagent_3],
    system_prompt="You are a wedding planner who can call subagents to plan various aspects of the wedding.")

task = "John has to attend the wedding at Rosemont Convention Center and likes pop music?"

response = main_agent.invoke({"messages": [HumanMessage(content=task)]})

pprint(response)
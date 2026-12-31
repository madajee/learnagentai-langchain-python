print("07_runtime state 2!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import AgentState
from langgraph.types import Command

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

class CustomState(AgentState):
    favourite_colour: str


# print("Write to State!")

@tool
def update_favourite_colour(favourite_colour: str, runtime: ToolRuntime) -> Command:
    """Update the favourite colour of the user in the state once they've revealed it."""
    return Command(update={
        "favourite_colour": favourite_colour, 
        "messages": [ToolMessage("Successfully updated favourite colour", tool_call_id=runtime.tool_call_id)]}
        )

# agent = create_agent(
#    model=model,
#     tools=[update_favourite_colour],
#     checkpointer=InMemorySaver(),
#     state_schema=CustomState
# )

# response = agent.invoke(
#     { "messages": [HumanMessage(content="My favourite colour is green")]},
#     {"configurable": {"thread_id": "1"}}
# )

# pprint(response)

# response = agent.invoke(
#     { 
#         "messages": [HumanMessage(content="Hello, how are you?")],
#         "favourite_colour": "green"
#     },
#     {"configurable": {"thread_id": "10"}}
# )

# pprint(response)

print("Read the State!")

@tool
def read_favourite_colour(runtime: ToolRuntime) -> str:
    """Read the favourite colour of the user from the state."""
    try:
        return runtime.state["favourite_colour"]
    except KeyError:
        return "No favourite colour found in state"

agent = create_agent(
    model=model,
    tools=[update_favourite_colour, read_favourite_colour],
    checkpointer=InMemorySaver(),
    state_schema=CustomState
)

response = agent.invoke(
    { "messages": [HumanMessage(content="My favourite colour is green")]},
    {"configurable": {"thread_id": "1"}}
)

pprint(response)

response = agent.invoke(
    { "messages": [HumanMessage(content="What's my favourite colour?")]},
    {"configurable": {"thread_id": "1"}}
)

pprint(response)


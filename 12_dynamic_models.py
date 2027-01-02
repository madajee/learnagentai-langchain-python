print("12_dynamic_models_middleware!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.messages import AIMessage

from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse
from typing import Callable

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
standard_model= ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

large_model = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")

@wrap_model_call
def state_based_model(request: ModelRequest, 
handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    """Select model based on State conversation length."""
    # request.messages is a shortcut for request.state["messages"]
    message_count = len(request.messages)  

    if message_count > 10:
        # Long conversation - use model with larger context window
        model = large_model
    else:
        # Short conversation - use efficient model
        model = standard_model

    request = request.override(model=model)  

    return handler(request)

agent = create_agent(
    model=model,
    middleware=[state_based_model],
    system_prompt="You are roleplaying a real life helpful office intern."
)

response = agent.invoke(
    {"messages": [
        HumanMessage(content="Did you water the office plant today?")
        ]}
)

pprint('*****************Start***************************')
print(response["messages"][-1].content)
pprint('*****************End***************************')

pprint('*****************Start***************************')
print(response["messages"][-1].response_metadata["model_name"])
pprint('*****************End***************************')

response = agent.invoke(
    {"messages": [
        HumanMessage(content="Did you water the office plant today?"),
        AIMessage(content="Yes, I gave it a light watering this morning."),
        HumanMessage(content="Has it grown much this week?"),
        AIMessage(content="It's sprouted two new leaves since Monday."),
        HumanMessage(content="Are the leaves still turning yellow on the edges?"),
        AIMessage(content="A little, but it's looking healthier overall."),
        HumanMessage(content="Did you remember to rotate the pot toward the window?"),
        AIMessage(content="I rotated it a quarter turn so it gets more even light."),
        HumanMessage(content="How often should we be fertilizing this plant?"),
        AIMessage(content="About once every two weeks with a diluted liquid fertilizer."),
        HumanMessage(content="When should we expect to have to replace the pot?")
        ]}
)

pprint('*****************Start***************************')
print(response["messages"][-1].content)
pprint('*****************End***************************')

pprint('*****************Start***************************')
print(response["messages"][-1].response_metadata["model_name"])
pprint('*****************End***************************')
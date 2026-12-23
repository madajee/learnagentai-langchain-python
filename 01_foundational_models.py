print("01_Foundational_Models!")
from dotenv import load_dotenv
from pprint import pprint
from langchain.chat_models import init_chat_model
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.messages import AIMessage

load_dotenv()

# gemini-3.5-flash, gemini-4-hydrogen", gemini-3.1-flash-lite

# Initialising and invoking a model

# model = init_chat_model(model="gemini-3.5-flash", model_provider="google_genai")

# Customising your Model
#model = init_chat_model(model="gemini-3.1-flash-lite", model_provider="google_genai", temperature=1.0)

# Model Providers

#model = init_chat_model(model="claude-sonnet-4-6")
# model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
# response = model.invoke("What's the capital of the Moon?")
# print(response.text)
# pprint(response.response_metadata)

# Initialising and invoking an agent
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
agent = create_agent(model=model)

# Human Message
# response = agent.invoke(
#     {"messages": [HumanMessage(content="What's the capital of the Moon?")]}
# )
# response = agent.invoke(
#     {"messages": [HumanMessage(content="What's the capital of the Moon?"),
#     AIMessage(content="The capital of the Moon is Luna City."),
#     HumanMessage(content="Interesting, tell me more about Luna City")]}
# )

# pprint(response)
# print(response['messages'][-1].content)

# Streaming Output
for token, metadata in agent.stream(
    {"messages": [HumanMessage(content="Tell me all about Luna City, the capital of the Moon")]},
    stream_mode="messages"
):

    # token is a message chunk with token content
    # metadata contains which node produced the token
    
    if token.content:  # Check if there's actual content
        print(token.content, end="", flush=True)  # Print token

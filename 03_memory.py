print("03_memory!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver  

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

# print("03_memory - No Memory!")

# agent = create_agent(
#     model=model
# )

# question = HumanMessage(content="Hello my name is Seán and my favourite colour is green")

# response = agent.invoke(
#     {"messages": [question]} 
# )

# pprint(response)

# question = HumanMessage(content="What's my favourite colour?")

# response = agent.invoke(
#     {"messages": [question]} 
# )

# pprint(response)

print("03_memory - With Memory!")

agent = create_agent(
    model=model,
    checkpointer=InMemorySaver(),  
)

question = HumanMessage(content="Hello my name is Seán and my favourite colour is green")
config = {"configurable": {"thread_id": "1"}}

response = agent.invoke(
    {"messages": [question]},
    config,  
)

pprint(response)
question = HumanMessage(content="What's my favourite colour?")

response = agent.invoke(
    {"messages": [question]},
    config,  
)

pprint(response)
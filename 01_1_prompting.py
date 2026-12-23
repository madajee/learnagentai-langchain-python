print("01_1_Prompting!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from pydantic import BaseModel

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")
# agent = create_agent(model=model)
question = HumanMessage(content="What's the capital of the moon?")

# response = agent.invoke(
#     {"messages": [question]}
# )

# Basic prompting
# system_prompt = "You are a science fiction writer, create a capital city at the users request."

# Few-shot examples
# system_prompt = """

# You are a science fiction writer, create a space capital city at the users request.

# User: What is the capital of mars?
# Scifi Writer: Marsialis

# User: What is the capital of Venus?
# Scifi Writer: Venusovia

# """

# Structured prompts
# system_prompt = """

# You are a science fiction writer, create a space capital city at the users request.

# Please keep to the below structure.

# Name: The name of the capital city

# Location: Where it is based

# Vibe: 2-3 words to describe its vibe

# Economy: Main industries

# """


# print(response['messages'][1].content)

# Structured output
class CapitalInfo(BaseModel):
    name: str
    location: str
    vibe: str
    economy: str


scifi_agent = create_agent(
    model=model,
    system_prompt="You are a science fiction writer, create a capital city at the users request.",
    response_format=CapitalInfo
)

response = scifi_agent.invoke(
    {"messages": [question]}
)

print(response["structured_response"])
print(response["structured_response"].name)

capital_info = response["structured_response"]

capital_name = capital_info.name
capital_location = capital_info.location

print(f"{capital_name} is a city located at {capital_location}")


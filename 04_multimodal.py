print("04_multimodal!")
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI
import base64
from langchain.agents import create_agent
from langchain.messages import HumanMessage

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")


# agent = create_agent(
#     model=model,
#     system_prompt="You are a science fiction writer, create a capital city at the users request.",
# )

# question = HumanMessage(content=[
#     {"type": "text", "text": "What is the capital of The Moon?"}
# ])

# response = agent.invoke(
#     {"messages": [question]}
# )

# print(response['messages'][-1].content)

# 2. Terminal file input (replaces FileUpload & display)
# Tip: You can drag and drop your .png file directly into the terminal window
file_path = input("\nEnter or drag-and-drop the path to your .png file: ").strip(
    "\"'"
)

with open(file_path, "rb") as image_file:
  img_b64 = base64.b64encode(image_file.read()).decode("utf-8")


multimodal_question = HumanMessage(content=[
    {"type": "text", "text": "Tell me about this image in 100 words."},
    {"type": "image", "base64": img_b64, "mime_type": "image/jpg"}
])

# multimodal_question = HumanMessage(content=[
#     {"type": "text", "text": "Tell me about this audio file"},
#     {"type": "image", "base64": img_b64, "mime_type": "video/quicktime"}
# ])

agent = create_agent(
    model=model,
)

response = agent.invoke(
    {"messages": [multimodal_question]}
)

print(response['messages'][-1].content)
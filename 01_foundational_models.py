print("01_Foundational_Models!")
from dotenv import load_dotenv
from pprint import pprint
from langchain.chat_models import init_chat_model

load_dotenv()

# Initialising and invoking a model
model = init_chat_model(model="gemini-4-hydrogen", model_provider="google_genai")
response = model.invoke("What's the capital of the Moon?")
print(response.text)
pprint(response.response_metadata)
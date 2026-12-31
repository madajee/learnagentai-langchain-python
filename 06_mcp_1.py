print("06_mcp_1!")
import asyncio
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI
import sys
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.mcp import MCPAdapter

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

mcp_config = {
    "mcpServers": {
        "time": {
            "command": sys.executable,
            "args": [
                "-m",
                "mcp_server_time",
                "--local-timezone=America/New_York",
            ],
        },
    }
}

async def main():
    async with MCPAdapter(mcp_config) as adapter:
        tools = await adapter.list_tools()
        print("Loaded tools:", [t.name for t in tools])

        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt="You are a helpful assistant with access to current time tools.",
        )

        question = HumanMessage(content="What time is it?")
        response = await agent.ainvoke({"messages": [question]})
        pprint(response)

if __name__ == "__main__":
    asyncio.run(main())
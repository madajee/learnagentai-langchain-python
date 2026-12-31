print("06_mcp_travel_agent!")
import asyncio
from pprint import pprint
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.mcp import MCPAdapter
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

mcp_config = {
    "mcpServers": {
        "travel_server": {
            "url": "https://mcp.kiwi.com"
        }
    }
}

async def main():
    async with MCPAdapter(mcp_config) as adapter:
        tools = await adapter.list_tools()

        agent = create_agent(
            model=model,
            tools=tools,
            checkpointer=InMemorySaver(),
            system_prompt="You are a travel agent. No follow up questions."
        )

        config = {"configurable": {"thread_id": "1"}}

        response = await agent.ainvoke(
            {"messages": [HumanMessage(content="Get me a direct flight from San Francisco to Tokyo on March 31st")]},
            config
        )
        pprint(response)
        print(response["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())

print("06_mcp!")
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from pprint import pprint
from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.mcp import MCPAdapter
from langchain.agents import create_agent
from langchain.messages import HumanMessage

load_dotenv()
model = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite")

async def main():
    async with MCPAdapter(Path("resources/2.1_mcp_server.py")) as adapter:
        # 1. Get MCP tools as LangChain tools
        tools = await adapter.list_tools()

        # 2. Fetch the prompt & resource via the underlying MCP client
        prompt_result = await adapter.client.get_prompt("prompt")
        system_prompt = prompt_result.messages[0].content.text

        resource_result = await adapter.client.read_resource(
            "github://langchain-ai/langchain-mcp-adapters/main/README.md"
        )
        readme_text = resource_result[0].text

        # Combine the system prompt with the fetched resource context
        full_system_prompt = f"{system_prompt}\n\nReference README:\n{readme_text}"

        # 3. Create and invoke the agent INSIDE the async with block
        agent = create_agent(
            model=model,
            tools=tools,
            system_prompt=full_system_prompt,
        )

        response = await agent.ainvoke(
            {"messages": [HumanMessage(content="Tell me about the langchain-mcp-adapters library")]}
        )
        pprint(response)

if __name__ == "__main__":
    asyncio.run(main())
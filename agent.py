import os
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.tools import Tool
from langchain_cohere import ChatCohere
from langchain_core.callbacks import StreamingStdOutCallbackHandler
from langchain_tavily import TavilySearch

load_dotenv()


class CodeExecution:
    """
    Class to execute Python code snippets.
    """

    def __init__(self):
        self.global_dict = {
            "pd": pd,
            "sns": sns,
            "plt": plt,
            "np": np,
            "os": os,
        }

    def execute_code(self, code: str) -> Optional[str]:
        """
        Execute the provided Python code and return the output or error message.
        """
        try:
            import io
            import sys

            old_stdout = sys.stdout
            sys.stdout = buffer = io.StringIO()
            exec(code, self.global_dict)

            output = buffer.getvalue()
            sys.stdout = old_stdout

            return output if output else None

        except Exception as e:
            return f"Error during code execution: {str(e)}"
        # finally:
        #     sys.stdout = old_stdout


class MultiStepAIAgent:
    def __init__(self, cohere_api_key: str, tavily_api_key: str):
        self.cohere_api_key = cohere_api_key
        self.tavily_api_key = tavily_api_key

        # Cohere LLM setup
        self.llm = ChatCohere(
            model="command-nightly",
            cohere_api_key=cohere_api_key,
            temperature=0.1,
            streaming=True,
            callbacks=[StreamingStdOutCallbackHandler()],
        )

        # web search tool setup
        self.search_tool = TavilySearch(tavily_api_key=tavily_api_key, max_results=5)

        self.execute_code = CodeExecution()

        # setup memory
        self.memory = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True
        )

    def web_search_tool(self) -> Tool:
        def web_search(query: str) -> str:
            try:
                results = self.search_tool.run(query)
                return results
            except Exception as e:
                return f"Error during web search: {str(e)}"

        return Tool(
            name="web_search",
            func=web_search,
            description="Useful for searching the web for current information, data sources, and research. Input should be a search query.",
        )

    def code_generation_tool(self) -> Tool:
        code_executor = CodeExecution()

        def generate_code(prompt: str) -> str:
            try:
                code_prompt = ChatPromptTemplate.from_template(
                    """You are an expert Python programmer. Write Python code to accomplish the following task:
                    {prompt}
                    Ensure the code is safe to run and does not contain any harmful operations.
                    """
                )
                response = self.llm(code_prompt.format_messages(prompt=prompt))
                code_snippet = response.content.strip()

                # Execute the generated code
                execution_result = code_executor.execute_code(code_snippet)

                if execution_result:
                    return f"Code executed successfully. Output:\n{execution_result}"
                else:
                    return "Code executed successfully with no output."
            except Exception as e:
                return f"Error during code generation or execution: {str(e)}"

        return Tool(
            name="code_generator",
            func=generate_code,
            description="Useful for generating Python code snippets based on user prompts.",
        )

    def data_analysis_tool(self) -> Tool:
        code_executor = CodeExecution()

        def analyze_data(prompt: str) -> str:
            try:
                analysis_prompt = ChatPromptTemplate.from_template(
                    """You are a data analyst. Given the DataFrame 'df', write Python code to perform the following analysis:
                    {prompt}
                    Ensure the code is safe to run and does not contain any harmful operations.
                    """
                )
                response = self.llm(analysis_prompt.format_messages(prompt=prompt))
                code_snippet = response.content.strip()

                # Execute the generated code
                execution_result = code_executor.execute_code(code_snippet)

                if execution_result:
                    return (
                        f"Analysis executed successfully. Output:\n{execution_result}"
                    )
                else:
                    return "Analysis executed successfully with no output."
            except Exception as e:
                return f"Error during data analysis or execution: {str(e)}"

        return Tool(
            name="data_analyzer",
            func=analyze_data,
            description="Useful for analyzing data and generating insights based on user prompts.",
        )

    def create_agent(self):
        """Create the main agent with all tools"""
        tools = [
            self.web_search_tool(),
            self.code_generation_tool(),
            self.data_analysis_tool(),
        ]

        # Create prompt template for the agent
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an advanced AI agent capable of web search, data analysis, and code generation.

Your capabilities include:
1. **Web Search**: Search for current information, data sources, and research
2. **Code Generation**: Create Python code for data analysis and visualization
3. **Data Analysis**: Provide insights and recommendations for data exploration

When handling user queries:
1. Break down complex requests into steps
2. Use web search to gather current information when needed
3. Generate appropriate Python code for data analysis and visualization
4. Provide clear explanations of your process and results

Always be thorough but concise in your responses. If you need to visualize data, generate complete, executable Python code that creates meaningful charts or plots.

Available tools: web_search, code_generator, data_analyzer""",
                ),
                MessagesPlaceholder(variable_name="chat_history"),
                ("user", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

        # Create agent
        agent = create_tool_calling_agent(llm=self.llm, tools=tools, prompt=prompt)

        return AgentExecutor(
            agent=agent,
            tools=tools,
            memory=self.memory,
            verbose=True,
            max_iterations=5,
            handle_parsing_errors=True,
        )

    def query(self, user_input: str) -> str:
        try:
            agent_executor = self.create_agent()
            response = agent_executor.invoke({"input": user_input})["output"]
            return response
        except Exception as e:
            return f"Error occurred while processing query: {str(e)}"

    def reset_memory(self):
        self.memory.clear()


def demonstrate_agent():
    cohere_api_key = os.getenv("cohere_api_key")
    tavily_api_key = os.getenv("tavily_api_key")

    if not cohere_api_key or not tavily_api_key:
        raise ValueError(
            "API keys for Cohere and Tavily must be set in environment variables."
        )

    agent = MultiStepAIAgent(cohere_api_key, tavily_api_key)

    # Example user query
    user_query = "Find the latest trends in AI research and generate a Python code snippet to visualize the trend data."
    response = agent.query(user_query)
    print("Agent Response:")
    print(response)


if __name__ == "__main__":
    demonstrate_agent()

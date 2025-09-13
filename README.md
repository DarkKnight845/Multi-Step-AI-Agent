# Multi Step AI Agent with LangChain

A modular, multi-step AI agent framework designed to automate complex tasks by chaining together multiple reasoning and action steps.This project features a comprehensive, multi-step AI agent built using the LangChain framework. The agent is designed to intelligently perform complex tasks by breaking them down into smaller steps, utilizing a combination of web search, code generation, and data analysis capabilities.

## Features

- **Intelligent Reasoning**:The agent can understand complex, multi-faceted prompts and break them down into a logical sequence of actions.
- **Web Search**: Integrates with the Tavily API to perform real-time web searches for current information, data, and research.
- **Code Generation & Execution**:Dynamically writes and executes Python code for a wide range of tasks, including data manipulation and calculations.
- **Data Analysis & Visualization**:Analyzes datasets and generates visualizations (e.g., charts, plots) using popular libraries like `pandas`, `numpy`, `matplotlib`, and `seaborn`.
- **Memory and Context**: Uses a conversational memory to remember past interactions and maintain context throughout a conversation.
- **Streaming Output**:Provides a real-time, token-by-token output for a more responsive user experience.

## Getting Started

### Prerequisites

- Python 3.8+
- API keys for Cohere and Travily
- Required dependencies (see `requirements.txt`)

### Installation

1. **Clone the repository**:
    ```bash
    git clone https://github.com/yourusername/Multi_Step_AI_Agent.git
    cd Multi_Step_AI_Agent
    pip install -r requirements.txt
    ```
2. **Create and activate a virtual environment**:
    ```bash
    python -m venv .venv
    # On Windows:
    .venv\Scripts\activate
    # On macOS/Linux:
    source .venv/bin/activate
    ```
1. **Install the required packages**:
    ```bash
    pip install -r requirements.txt
    ```


## Configuration
Create a `.env` file in the root directory of the project and add your API keys. This file is crucial for securing your credentials and should not be committed to version control.

```bash
cohere_api_key="your_cohere_api_key_here"
tavily_api_key="your_tavily_api_key_here"
```

## Usage
You can run the agent from the command line. The `demonstrate_agent()` function provides an example of how to use the agent with a sample query.
```bash
python agent.py
```
The agent will then process the query and provide a detailed, step-by-step response.


## Project Structure

```
Multi_Step_AI_Agent/
├── agent/
├── main.py
├── requirements.txt
└── README.md
```

## Codebase Overview

- `CodeExecution` Class: A helper class responsible for safely executing Python code snippets. It captures standard output and returns the results.

- `MultiStepAgent` Class: The main class that orchestrates the entire process. It initializes the LLM, search tool, and memory, and defines the three core tools that the agent can use.

- Tools:  
  - `web_search`:A tool powered by the `TavilySearch` class that performs web queries to gather information.

  - `code_generator`:A tool that prompts the LLM to write a Python code snippet to solve a problem and then executes it using the `CodeExecution` class.
  - `data_analyzer`:Similar to the `code_generator`, this tool specifically focuses on generating and executing Python code for data analysis and visualization.

## Contributing

Contributions are welcome! Please open issues or submit pull requests.

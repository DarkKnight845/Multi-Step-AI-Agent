from agent import MultiStepAIAgent


def main():
    agent = MultiStepAIAgent()

    print("Welcome to the Multi-Step AI Agent. Type 'exit' to quit.")
    while True:
        user_input = input("Enter your request: ")
        if user_input.lower() == "exit":
            break
        response = agent.query(user_input)
        print(f"Agent Response:\n{response}\n")


if __name__ == "__main__":
    main()

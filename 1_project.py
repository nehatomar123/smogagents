from smolagents import CodeAgent, InferenceClientModel, DuckDuckGoSearchTool

# Initialize a model (using Hugging Face Inference API)
model = InferenceClientModel()  # Uses a default model

# Create an agent with no tools
agent = CodeAgent(tools=[DuckDuckGoSearchTool()], model=model)

# Run the agent with a task
result = agent.run("How long an elephant will take to travel unites states from florida to california")
print(result)
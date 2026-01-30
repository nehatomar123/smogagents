from smolagents import CodeAgent, VisitWebpageTool, InferenceClientModel
from dotenv import load_dotenv
load_dotenv()
agent = CodeAgent(
    tools=[VisitWebpageTool()],
    model= InferenceClientModel(),
    executor_type="e2b"
)

result = agent.run("What was Abraham Lincoln's preferred pet?")
print(result)
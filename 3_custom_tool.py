from smolagents import CodeAgent, InferenceClientModel
from smolagents import tool
from huggingface_hub import list_models

from dotenv import load_dotenv
load_dotenv()
@tool
def model_download_tool(task: str) -> str:
    """
    This is the tool that return the most downloaded model of a guven task on the huggin face hub
    It returns th ename of the checkpoint

    Args:
        task: The task for which to get the downloaded count;

    
        """
    
    most_downloaded_model = next(iter(list_models(filter=task, sort="downloads", direction =-1)))
    
    return most_downloaded_model

agent =CodeAgent(tools=[model_download_tool], model=InferenceClientModel())

agent.run("Given the moast downloaded model for text generation on the Hugging Face Hub. ")
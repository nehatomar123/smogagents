import os
from smolagents import (
    CodeAgent,
    LiteLLMModel,
    ToolCallingAgent,
)
from smolagents.tools import Tool
from huggingface_hub import InferenceClient

# -------------------------------
# ENV
# -------------------------------
os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN")  # make sure token exists

# -------------------------------
# TEXT MODEL (KEEP SMALL CONTEXT)
# -------------------------------
llm = LiteLLMModel(
    model_id="HuggingFaceH4/zephyr-7b-beta",
    temperature=0.4,
    max_tokens=512,               # 🔴 VERY IMPORTANT
)

# -------------------------------
# IMAGE TOOL
# -------------------------------
class ImageGenTool(Tool):
    name = "generate_image"
    description = "Generate an image from a short prompt using a HF image model."

    inputs = {
        "prompt": {
            "type": "string",
            "description": "Short image prompt (max 2–3 lines)"
        }
    }

    output_type = "string"

    def forward(self, prompt: str):
        client = InferenceClient(
            model="stabilityai/stable-diffusion-xl-base-1.0",
            token=os.environ["HF_TOKEN"]
        )

        image = client.text_to_image(prompt)
        path = "output.png"
        image.save(path)
        return f"Image saved to {path}"

# -------------------------------
# AGENT (NO MEMORY BLOAT)
# -------------------------------
agent = ToolCallingAgent(
    tools=[ImageGenTool()],
    model=llm,

    # 🔴 KEEP SYSTEM PROMPT SHORT
    system_prompt=(
        "You improve short prompts and generate images. "
        "Keep outputs concise. No explanations."
    ),

    # 🔴 CRITICAL: Disable history buildup
    max_steps=3,
)

# -------------------------------
# TASK (SHORT & SAFE)
# -------------------------------
task = (
    "Improve this image prompt in one sentence only, "
    "then generate the image.\n\n"
    "Prompt: A car wearing a hazmat suit in a contaminated area."
)

# -------------------------------
# RUN
# -------------------------------
agent.run(task)

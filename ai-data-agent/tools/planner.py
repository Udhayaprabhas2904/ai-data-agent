from pydantic import BaseModel, Field

from tools.base import ToolContext

NAME = "plan_tool"
DESCRIPTION = ("Record a short execution plan BEFORE doing a complex or multi-step analysis (3+ steps). "
               "It does not touch the data; it makes your reasoning visible to the user.")


class Args(BaseModel):
    goal: str = Field(..., description="What the user wants, in one sentence")
    steps: list[str] = Field(..., min_length=1, max_length=8, description="Ordered steps naming the tools to use")


def run(ctx: ToolContext, goal: str, steps: list[str]) -> dict:
    ctx.plan = list(steps)
    return {"goal": goal, "steps": steps, "message": "Plan recorded. Now execute it step by step."}

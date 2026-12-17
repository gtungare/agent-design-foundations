"""A production-style ReAct agent built with LangChain's create_agent.

What you get from create_agent:
- a compiled ReAct loop: model -> tool calls -> observations -> model -> ... -> stop
- structured output validated against a Pydantic schema
- middleware hooks for limits, retries, guardrails and human approval
- checkpointing, so a conversation can be resumed by thread_id

Runs offline with a scripted model. Set AGENT_MODEL to use a real one.
"""
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from common.models import real_model_or_none
from common.scripted_model import ScriptedChatModel

WEEKLY_UNITS = {"northwind": [3170, 2980, 3410, 2210], "contoso": [1200, 1180, 1250, 1240]}


@tool
def get_weekly_units(retailer: str) -> list[int]:
    """Return weekly units sold for a retailer, oldest week first."""
    return WEEKLY_UNITS.get(retailer.lower(), [])


class SalesSummary(BaseModel):
    """The agent's final answer, validated before it is returned."""
    retailer: str
    latest_week_units: int = Field(ge=0)
    change_vs_prior_avg_pct: float
    flag: bool = Field(description="True if the change is worse than -15%")
    explanation: str


def scripted_model() -> ScriptedChatModel:
    # Turn 1: the model decides to call the tool (Thought -> Action).
    # Turn 2: after the observation, it returns the structured answer.
    return ScriptedChatModel(responses=[
        AIMessage(content="", tool_calls=[{"name": "get_weekly_units",
                                           "args": {"retailer": "northwind"}, "id": "call_1"}]),
        AIMessage(content="", tool_calls=[{"name": "SalesSummary", "id": "call_2", "args": {
            "retailer": "northwind", "latest_week_units": 2210,
            "change_vs_prior_avg_pct": -30.6, "flag": True,
            "explanation": "Latest week is about 31% below the prior three-week average."}}]),
    ])


def build_agent(model=None):
    return create_agent(
        model=model or real_model_or_none() or scripted_model(),
        tools=[get_weekly_units],
        system_prompt=("You analyze retailer sales. Always fetch data with tools before answering. "
                       "Flag any week more than 15% below the prior three-week average."),
        response_format=ToolStrategy(SalesSummary),
        middleware=[
            ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),   # hard stop on runaway loops
            ToolCallLimitMiddleware(run_limit=5),                         # cap tool usage per run
        ],
        checkpointer=InMemorySaver(),                                   # resume by thread_id
    )


if __name__ == "__main__":
    agent = build_agent()
    config = {"configurable": {"thread_id": "weekly-review-northwind"}}
    result = agent.invoke({"messages": [{"role": "user",
                                         "content": "How did Northwind do last week?"}]}, config)
    summary: SalesSummary = result["structured_response"]
    print(summary.model_dump_json(indent=2))
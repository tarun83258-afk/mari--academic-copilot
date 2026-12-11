"""
Shared LangGraph state schema for coordinating all six specialized agents.
"""

import operator
from typing import Annotated, Any, Literal, TypedDict

TaskType = Literal[
    "discovery",
    "rag_qa",
    "literature_review",
    "comparison",
    "fact_check",
    "presentation",
    "viva",
    "full_research_pipeline",
]


class ResearchCopilotState(TypedDict):
    """Shared state passed across nodes in the LangGraph workflow."""

    # Request inputs
    project_name: str
    task_type: TaskType
    query: str
    selected_papers: list[str]
    top_k: int
    chat_history: list[dict[str, Any]]
    options: dict[str, Any]

    # Routing & runtime inspection
    indexed_chunks: int
    route_plan: list[str]
    current_step: int

    # Shared evidence & per-agent outputs
    retrieved_chunks: list[dict[str, Any]]
    discovery_output: dict[str, Any]
    rag_output: dict[str, Any]
    literature_output: dict[str, Any]
    comparison_output: dict[str, Any]
    fact_check_output: dict[str, Any]
    presentation_output: dict[str, Any]
    viva_output: dict[str, Any]

    # Append-only logs and errors across agent executions
    execution_log: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]

    # Final synthesized outcome
    final_summary: str
    status: str

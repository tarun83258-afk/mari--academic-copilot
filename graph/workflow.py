"""
LangGraph StateGraph definition with conditional routing across all six agents.
"""

from typing import Any, Callable

from langgraph.graph import END, StateGraph

from agents.research_agent import DiscoveredPaper
from config.settings import DEFAULT_RAG_TOP_K
from database.vector_store import ChromaVectorStore
from graph.nodes import build_nodes
from graph.state import ResearchCopilotState, TaskType

_VALID_AGENT_NODES = {
    "research_agent",
    "rag_agent",
    "literature_agent",
    "comparison_agent",
    "fact_checker_agent",
    "presentation_agent",
    "viva_agent",
}


def route_next_node(state: ResearchCopilotState) -> str:
    """Conditionally route to the next agent in route_plan or to synthesis."""
    plan = state.get("route_plan") or []
    step = int(state.get("current_step", 0))
    if step < len(plan):
        candidate = plan[step]
        if candidate in _VALID_AGENT_NODES:
            return candidate
    return "synthesize"


def build_research_graph(
    vector_store: ChromaVectorStore | None = None,
    llm_client: Any | None = None,
    search_fn: Callable[[str, int, str], list[DiscoveredPaper]] | None = None,
):
    """Build and compile the multi-agent LangGraph StateGraph."""
    store = vector_store or ChromaVectorStore()
    nodes = build_nodes(vector_store=store, llm_client=llm_client, search_fn=search_fn)

    builder = StateGraph(ResearchCopilotState)
    for node_name, node_fn in nodes.items():
        builder.add_node(node_name, node_fn)

    builder.set_entry_point("supervisor")

    routing_map = {name: name for name in _VALID_AGENT_NODES}
    routing_map["synthesize"] = "synthesize"

    builder.add_conditional_edges("supervisor", route_next_node, routing_map)
    for agent_node in _VALID_AGENT_NODES:
        builder.add_conditional_edges(agent_node, route_next_node, routing_map)

    builder.add_edge("synthesize", END)
    return builder.compile()


def run_research_workflow(
    project_name: str,
    task_type: TaskType,
    query: str = "",
    selected_papers: list[str] | None = None,
    top_k: int = DEFAULT_RAG_TOP_K,
    chat_history: list[dict[str, Any]] | None = None,
    options: dict[str, Any] | None = None,
    vector_store: ChromaVectorStore | None = None,
    llm_client: Any | None = None,
    search_fn: Callable[[str, int, str], list[DiscoveredPaper]] | None = None,
) -> ResearchCopilotState:
    """Execute the compiled LangGraph workflow and return the final shared state."""
    compiled = build_research_graph(
        vector_store=vector_store,
        llm_client=llm_client,
        search_fn=search_fn,
    )
    initial_state: ResearchCopilotState = {
        "project_name": project_name,
        "task_type": task_type,
        "query": query,
        "selected_papers": list(selected_papers or []),
        "top_k": top_k,
        "chat_history": list(chat_history or []),
        "options": dict(options or {}),
        "indexed_chunks": 0,
        "route_plan": [],
        "current_step": 0,
        "retrieved_chunks": [],
        "discovery_output": {},
        "rag_output": {},
        "literature_output": {},
        "comparison_output": {},
        "fact_check_output": {},
        "presentation_output": {},
        "viva_output": {},
        "execution_log": [],
        "errors": [],
        "final_summary": "",
        "status": "pending",
    }
    return compiled.invoke(initial_state)

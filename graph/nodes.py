"""
LangGraph node implementations wrapping all six specialized research agents,
plus supervisor routing and final synthesis with structured error logging.
"""

import time
from typing import Any, Callable

from agents.comparison_agent import ComparisonAgent
from agents.fact_checker_agent import FactCheckerAgent
from agents.literature_agent import LiteratureReviewAgent
from agents.presentation_agent import PresentationAgent
from agents.rag_agent import RAGDocumentAnalysisAgent
from agents.research_agent import DiscoveredPaper, ResearchDiscoveryAgent
from agents.viva_agent import VivaAgent
from database.vector_store import ChromaVectorStore
from graph.state import ResearchCopilotState

_TASK_ROUTES: dict[str, list[str]] = {
    "discovery": ["research_agent"],
    "rag_qa": ["rag_agent"],
    "literature_review": ["rag_agent", "literature_agent", "fact_checker_agent"],
    "comparison": ["rag_agent", "comparison_agent"],
    "fact_check": ["rag_agent", "fact_checker_agent"],
    "presentation": ["rag_agent", "literature_agent", "presentation_agent"],
    "viva": ["rag_agent", "viva_agent"],
    "full_research_pipeline": [
        "research_agent",
        "rag_agent",
        "literature_agent",
        "comparison_agent",
        "fact_checker_agent",
        "presentation_agent",
        "viva_agent",
    ],
}


def _make_log_entry(
    node: str,
    agent_name: str,
    status: str,
    started_at: float,
    summary: str,
) -> dict[str, Any]:
    """Create a structured execution-log record for UI/debugging visibility."""
    return {
        "node": node,
        "agent_name": agent_name,
        "status": status,
        "duration_ms": round((time.perf_counter() - started_at) * 1000, 1),
        "summary": summary,
    }


def _compose_shared_context(state: ResearchCopilotState) -> str:
    """Gather prior agent outputs from shared state for downstream agents."""
    parts: list[str] = []
    rag_ans = (state.get("rag_output") or {}).get("answer", "")
    if rag_ans:
        parts.append(f"RAG Findings:\n{rag_ans}")
    lit_rev = (state.get("literature_output") or {}).get("review_markdown", "")
    if lit_rev:
        parts.append(f"Literature Review:\n{lit_rev}")
    fc_rep = (state.get("fact_check_output") or {}).get("report_markdown", "")
    if fc_rep:
        parts.append(f"Peer Review & Fact-Check:\n{fc_rep}")
    cmp_sum = (state.get("comparison_output") or {}).get("summary_markdown", "")
    if cmp_sum:
        parts.append(f"Paper Comparison:\n{cmp_sum}")
    return "\n\n".join(parts)


def build_nodes(
    vector_store: ChromaVectorStore,
    llm_client: Any | None = None,
    search_fn: Callable[[str, int, str], list[DiscoveredPaper]] | None = None,
) -> dict[str, Callable[[ResearchCopilotState], dict[str, Any]]]:
    """Instantiate all LangGraph nodes bound to shared dependencies."""
    research_agent = ResearchDiscoveryAgent(search_fn=search_fn)
    rag_agent = RAGDocumentAnalysisAgent(vector_store=vector_store, client=llm_client)
    literature_agent = LiteratureReviewAgent(vector_store=vector_store, client=llm_client)
    comparison_agent = ComparisonAgent(vector_store=vector_store, client=llm_client)
    fact_checker_agent = FactCheckerAgent(vector_store=vector_store, client=llm_client)
    presentation_agent = PresentationAgent(vector_store=vector_store, client=llm_client)
    viva_agent = VivaAgent(vector_store=vector_store, client=llm_client)

    def supervisor_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        project_name = state["project_name"]
        task_type = state["task_type"]
        options = state.get("options") or {}
        indexed_chunks = vector_store.count_chunks(project_name)

        base_route = list(_TASK_ROUTES.get(task_type, ["rag_agent"]))

        if task_type == "rag_qa" and options.get("verify_claims"):
            base_route.append("fact_checker_agent")
        if task_type == "presentation" and options.get("skip_literature"):
            base_route = [step for step in base_route if step != "literature_agent"]
        if task_type == "literature_review" and options.get("skip_fact_check"):
            base_route = [step for step in base_route if step != "fact_checker_agent"]

        errors: list[str] = []
        if indexed_chunks == 0 and task_type != "discovery":
            if task_type == "full_research_pipeline" and state.get("query", "").strip():
                base_route = ["research_agent"]
                errors.append(
                    "No indexed PDFs found in project; running Research Discovery Agent only."
                )
            else:
                base_route = []
                errors.append(
                    "No indexed PDF chunks found in this project. Upload and process at least one text-readable PDF first."
                )

        summary = (
            f"Planned {len(base_route)} agent step(s): {' -> '.join(base_route)}"
            if base_route
            else "Stopped before agent execution due to missing indexed PDFs."
        )
        return {
            "indexed_chunks": indexed_chunks,
            "route_plan": base_route,
            "current_step": 0,
            "execution_log": [
                _make_log_entry(
                    node="supervisor",
                    agent_name="LangGraph Supervisor Router",
                    status="completed" if base_route else "error",
                    started_at=started,
                    summary=summary,
                )
            ],
            "errors": errors,
        }

    def research_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        step = state.get("current_step", 0) + 1
        options = state.get("options") or {}
        query = (state.get("query") or "").strip() or state["project_name"]
        try:
            result = research_agent.discover_papers(
                query=query,
                max_results=int(options.get("max_results", 8)),
                preferred_source=str(options.get("preferred_source", "OpenAlex API")),
            )
            payload = result.model_dump()
            if result.error:
                return {
                    "current_step": step,
                    "discovery_output": payload,
                    "errors": [f"Research Discovery Agent: {result.error}"],
                    "execution_log": [
                        _make_log_entry("research_agent", "Research Discovery Agent", "warning", started, result.error)
                    ],
                }
            return {
                "current_step": step,
                "discovery_output": payload,
                "execution_log": [
                    _make_log_entry(
                        "research_agent",
                        "Research Discovery Agent",
                        "completed",
                        started,
                        f"Fetched {len(result.papers)} paper(s) via {result.source_used}.",
                    )
                ],
            }
        except Exception as exc:
            msg = f"Research Discovery Agent failed: {exc}"
            return {
                "current_step": step,
                "errors": [msg],
                "execution_log": [_make_log_entry("research_agent", "Research Discovery Agent", "error", started, msg)],
            }

    def rag_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        step = state.get("current_step", 0) + 1
        task_type = state["task_type"]
        default_queries = {
            "literature_review": "research objectives methodology datasets results and limitations",
            "fact_check": "main quantitative results claims datasets and limitations",
            "presentation": "problem statement objectives methodology architecture results and conclusion",
            "viva": "key concepts methodology architecture results and limitations",
            "full_research_pipeline": "problem statement methodology datasets results and limitations",
        }
        query = (state.get("query") or "").strip() or default_queries.get(
            task_type, "Summarize the main findings of the uploaded papers."
        )
        filenames = state.get("selected_papers") or None

        try:
            result = rag_agent.answer_question(
                project_name=state["project_name"],
                question=query,
                top_k=int(state.get("top_k", 5)),
                filenames=filenames,
                chat_history=state.get("chat_history") or None,
            )
            payload = result.model_dump()
            chunks_dicts = [c.model_dump() for c in result.retrieved_chunks]
            errs = [f"RAG Document Analysis Agent: {result.error}"] if result.error else []
            status = "warning" if result.error else "completed"
            summary = (
                result.error
                if result.error
                else f"Retrieved {len(result.retrieved_chunks)} chunk(s) and synthesized cited RAG context."
            )
            return {
                "current_step": step,
                "rag_output": payload,
                "retrieved_chunks": chunks_dicts,
                "errors": errs,
                "execution_log": [
                    _make_log_entry("rag_agent", "RAG Document Analysis Agent", status, started, summary)
                ],
            }
        except Exception as exc:
            msg = f"RAG Document Analysis Agent failed: {exc}"
            return {
                "current_step": step,
                "errors": [msg],
                "execution_log": [_make_log_entry("rag_agent", "RAG Document Analysis Agent", "error", started, msg)],
            }

    def literature_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        step = state.get("current_step", 0) + 1
        options = state.get("options") or {}
        prior = (state.get("rag_output") or {}).get("answer", "")
        try:
            result = literature_agent.generate_review(
                project_name=state["project_name"],
                filenames=state.get("selected_papers") or None,
                sections=options.get("review_sections"),
                focus_query=state.get("query", ""),
                prior_context=prior,
            )
            payload = result.model_dump()
            errs = [f"Literature Review Agent: {result.error}"] if result.error else []
            status = "warning" if result.error else "completed"
            summary = (
                result.error
                if result.error
                else f"Synthesized literature review across {len(result.papers_analyzed)} paper(s)."
            )
            return {
                "current_step": step,
                "literature_output": payload,
                "errors": errs,
                "execution_log": [
                    _make_log_entry("literature_agent", "Literature Review Agent", status, started, summary)
                ],
            }
        except Exception as exc:
            msg = f"Literature Review Agent failed: {exc}"
            return {
                "current_step": step,
                "errors": [msg],
                "execution_log": [_make_log_entry("literature_agent", "Literature Review Agent", "error", started, msg)],
            }

    def comparison_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        step = state.get("current_step", 0) + 1
        options = state.get("options") or {}
        prior = (state.get("rag_output") or {}).get("answer", "")
        try:
            result = comparison_agent.compare_papers(
                project_name=state["project_name"],
                filenames=state.get("selected_papers") or None,
                dimensions=options.get("comparison_dimensions"),
                prior_context=prior,
            )
            payload = result.model_dump()
            errs = [f"Comparison Agent: {result.error}"] if result.error else []
            status = "warning" if result.error else "completed"
            summary = (
                result.error
                if result.error
                else f"Compared {len(result.papers)} paper(s) across {len(result.dimensions)} dimension(s)."
            )
            return {
                "current_step": step,
                "comparison_output": payload,
                "errors": errs,
                "execution_log": [
                    _make_log_entry("comparison_agent", "Research Comparison Agent", status, started, summary)
                ],
            }
        except Exception as exc:
            msg = f"Comparison Agent failed: {exc}"
            return {
                "current_step": step,
                "errors": [msg],
                "execution_log": [_make_log_entry("comparison_agent", "Research Comparison Agent", "error", started, msg)],
            }

    def fact_checker_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        step = state.get("current_step", 0) + 1
        options = state.get("options") or {}
        claims = list(options.get("claims") or [])
        if not claims and state["task_type"] == "fact_check" and (state.get("query") or "").strip():
            claims = [state["query"].strip()]

        prior = _compose_shared_context(state)
        try:
            result = fact_checker_agent.verify_claims(
                project_name=state["project_name"],
                claims=claims or None,
                filenames=state.get("selected_papers") or None,
                source_analysis=prior,
            )
            payload = result.model_dump()
            errs = [f"Fact-Checking Agent: {result.error}"] if result.error else []
            status = "warning" if result.error else "completed"
            summary = (
                result.error
                if result.error
                else f"Evaluated evidence across {len(result.citations)} source reference(s)."
            )
            return {
                "current_step": step,
                "fact_check_output": payload,
                "errors": errs,
                "execution_log": [
                    _make_log_entry("fact_checker_agent", "Fact-Checking & Peer Review Agent", status, started, summary)
                ],
            }
        except Exception as exc:
            msg = f"Fact-Checking Agent failed: {exc}"
            return {
                "current_step": step,
                "errors": [msg],
                "execution_log": [
                    _make_log_entry("fact_checker_agent", "Fact-Checking & Peer Review Agent", "error", started, msg)
                ],
            }

    def presentation_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        step = state.get("current_step", 0) + 1
        options = state.get("options") or {}
        shared_context = _compose_shared_context(state)
        try:
            result = presentation_agent.generate_outline(
                project_name=state["project_name"],
                title=str(options.get("ppt_title", state["project_name"])),
                presenter=str(options.get("presenter", "")),
                slide_count=int(options.get("slide_count", 12)),
                sections=options.get("ppt_sections"),
                shared_context=shared_context,
                filenames=state.get("selected_papers") or None,
            )
            payload = result.model_dump()
            errs = [f"Presentation Agent: {result.error}"] if result.error else []
            status = "warning" if result.error else "completed"
            summary = (
                result.error
                if result.error
                else f"Generated {result.slide_count}-slide academic presentation outline."
            )
            return {
                "current_step": step,
                "presentation_output": payload,
                "errors": errs,
                "execution_log": [
                    _make_log_entry("presentation_agent", "Presentation Generation Agent", status, started, summary)
                ],
            }
        except Exception as exc:
            msg = f"Presentation Agent failed: {exc}"
            return {
                "current_step": step,
                "errors": [msg],
                "execution_log": [
                    _make_log_entry("presentation_agent", "Presentation Generation Agent", "error", started, msg)
                ],
            }

    def viva_node(state: ResearchCopilotState) -> dict[str, Any]:
        started = time.perf_counter()
        step = state.get("current_step", 0) + 1
        options = state.get("options") or {}
        shared_context = _compose_shared_context(state)
        try:
            result = viva_agent.prepare_viva(
                project_name=state["project_name"],
                mode=str(options.get("viva_mode", "Structured Viva Questions & Answers")),
                difficulty=str(options.get("viva_difficulty", "Mixed (All Levels)")),
                num_questions=int(options.get("viva_num_questions", 8)),
                filenames=state.get("selected_papers") or None,
                shared_context=shared_context,
            )
            payload = result.model_dump()
            errs = [f"Viva Preparation Agent: {result.error}"] if result.error else []
            status = "warning" if result.error else "completed"
            summary = (
                result.error
                if result.error
                else f"Prepared {options.get('viva_num_questions', 8)} {result.difficulty} viva item(s)."
            )
            return {
                "current_step": step,
                "viva_output": payload,
                "errors": errs,
                "execution_log": [
                    _make_log_entry("viva_agent", "Viva Preparation Agent", status, started, summary)
                ],
            }
        except Exception as exc:
            msg = f"Viva Preparation Agent failed: {exc}"
            return {
                "current_step": step,
                "errors": [msg],
                "execution_log": [_make_log_entry("viva_agent", "Viva Preparation Agent", "error", started, msg)],
            }

    def synthesize_node(state: ResearchCopilotState) -> dict[str, Any]:
        errors = state.get("errors") or []
        logs = state.get("execution_log") or []
        completed_agents = [entry for entry in logs if entry["node"] != "supervisor" and entry["status"] == "completed"]

        sections: list[str] = []
        if (state.get("discovery_output") or {}).get("papers"):
            count = len(state["discovery_output"]["papers"])
            sections.append(f"**Paper Discovery:** Found {count} verified paper(s).")
        rag_out = state.get("rag_output") or {}
        if rag_out.get("answer") and not rag_out.get("error"):
            sections.append(f"### RAG Findings\n{rag_out['answer']}")
        if (state.get("literature_output") or {}).get("review_markdown"):
            sections.append(f"### Literature Review\n{state['literature_output']['review_markdown']}")
        cmp_out = state.get("comparison_output") or {}
        if cmp_out.get("summary_markdown"):
            sections.append(f"### Paper Comparison\n{cmp_out['summary_markdown']}")
        if (state.get("fact_check_output") or {}).get("report_markdown"):
            sections.append(f"### Fact-Checking & Peer Review\n{state['fact_check_output']['report_markdown']}")
        if (state.get("presentation_output") or {}).get("outline_markdown"):
            sections.append(f"### Presentation Outline\n{state['presentation_output']['outline_markdown']}")
        if (state.get("viva_output") or {}).get("content_markdown"):
            sections.append(f"### Viva Preparation\n{state['viva_output']['content_markdown']}")

        if not completed_agents:
            final_summary = "Workflow did not complete any agent step:\n- " + "\n- ".join(errors or ["No agent steps succeeded."])
            status = "failed"
        elif errors:
            final_summary = "\n\n---\n\n".join(sections) if sections else "Completed with warnings."
            status = "completed_with_warnings"
        else:
            final_summary = "\n\n---\n\n".join(sections)
            status = "completed"

        return {
            "final_summary": final_summary,
            "status": status,
        }

    return {
        "supervisor": supervisor_node,
        "research_agent": research_node,
        "rag_agent": rag_node,
        "literature_agent": literature_node,
        "comparison_agent": comparison_node,
        "fact_checker_agent": fact_checker_node,
        "presentation_agent": presentation_node,
        "viva_agent": viva_node,
        "synthesize": synthesize_node,
    }

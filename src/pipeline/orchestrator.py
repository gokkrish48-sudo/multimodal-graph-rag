"""
LangGraph orchestrator for the Multimodal Agentic Graph RAG pipeline.
Manages stateful multi-agent execution with conditional routing.
"""

from typing import TypedDict, List, Dict, Any, Optional, Annotated
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import operator
import logging

logger = logging.getLogger(__name__)


# ── State definition ──────────────────────────────────────────────────────────

class PipelineState(TypedDict):
    query: str
    query_type: str                          # "text" | "visual" | "tabular" | "multi"
    retrieved_chunks: List[Dict[str, Any]]
    retrieved_images: List[Dict[str, Any]]
    retrieved_tables: List[Dict[str, Any]]
    graph_context: List[Dict[str, Any]]
    fused_context: List[Dict[str, Any]]
    response: str
    model_used: str
    latency_ms: float
    messages: Annotated[List[str], operator.add]


# ── Agent nodes ───────────────────────────────────────────────────────────────

def classify_query(state: PipelineState) -> PipelineState:
    """Classify query type to route to appropriate retrieval strategy."""
    query = state["query"].lower()
    visual_keywords = {"image", "figure", "chart", "diagram", "photo", "picture", "show me"}
    tabular_keywords = {"table", "numbers", "statistics", "data", "comparison", "percentage"}

    has_visual = any(kw in query for kw in visual_keywords)
    has_tabular = any(kw in query for kw in tabular_keywords)

    if has_visual and has_tabular:
        query_type = "multi"
    elif has_visual:
        query_type = "visual"
    elif has_tabular:
        query_type = "tabular"
    else:
        query_type = "text"

    logger.info(f"Query classified as: {query_type}")
    return {**state, "query_type": query_type, "messages": [f"Classified query as: {query_type}"]}


def retrieve_text(state: PipelineState) -> PipelineState:
    """Dense + sparse hybrid retrieval for text chunks."""
    # In production: call retrieval_agent with BM25 + dense fusion
    # Placeholder returns structure for illustration
    chunks = []  # retrieval_agent.retrieve(state["query"], modality="text")
    return {**state, "retrieved_chunks": chunks, "messages": ["Text retrieval complete"]}


def retrieve_visual(state: PipelineState) -> PipelineState:
    """CLIP-based image retrieval for visual queries."""
    images = []  # clip_encoder.retrieve(state["query"], top_k=5)
    return {**state, "retrieved_images": images, "messages": ["Visual retrieval complete"]}


def retrieve_graph(state: PipelineState) -> PipelineState:
    """Multi-hop graph traversal for entity-linked context."""
    graph_ctx = []  # graph_agent.multi_hop_retrieve(state["query"])
    return {**state, "graph_context": graph_ctx, "messages": ["Graph retrieval complete"]}


def fuse_context(state: PipelineState) -> PipelineState:
    """
    Fuse retrieved chunks, images, and graph context.
    Applies reciprocal rank fusion (RRF) for cross-modal ranking.
    """
    all_results = []

    # RRF scoring: score = sum(1 / (k + rank)) for each source
    k = 60
    for rank, chunk in enumerate(state.get("retrieved_chunks", [])):
        chunk["rrf_score"] = chunk.get("rrf_score", 0) + 1 / (k + rank + 1)
        chunk["modality"] = "text"
        all_results.append(chunk)

    for rank, image in enumerate(state.get("retrieved_images", [])):
        image["rrf_score"] = image.get("rrf_score", 0) + 1 / (k + rank + 1)
        image["modality"] = "image"
        all_results.append(image)

    for rank, node in enumerate(state.get("graph_context", [])):
        node["rrf_score"] = node.get("rrf_score", 0) + 1 / (k + rank + 1)
        node["modality"] = "graph"
        all_results.append(node)

    fused = sorted(all_results, key=lambda x: x.get("rrf_score", 0), reverse=True)[:10]
    return {**state, "fused_context": fused, "messages": ["Context fusion complete"]}


def route_to_model(state: PipelineState) -> str:
    """Conditional routing: select LLM based on query type and context."""
    has_images = len(state.get("retrieved_images", [])) > 0
    query_type = state.get("query_type", "text")

    if query_type in ("visual", "multi") and has_images:
        return "generate_gpt4v"
    elif query_type == "tabular":
        return "generate_claude"
    else:
        return "generate_claude"


def generate_gpt4v(state: PipelineState) -> PipelineState:
    """Generate response using GPT-4V for vision-heavy queries."""
    # In production: call OpenAI GPT-4V API with image + text context
    response = ""  # openai_client.generate(state["fused_context"], state["query"])
    return {**state, "response": response, "model_used": "gpt-4v", "messages": ["Generated with GPT-4V"]}


def generate_claude(state: PipelineState) -> PipelineState:
    """Generate response using Claude 3 for text/reasoning queries."""
    # In production: call Anthropic Claude API
    response = ""  # anthropic_client.generate(state["fused_context"], state["query"])
    return {**state, "response": response, "model_used": "claude-3-sonnet", "messages": ["Generated with Claude"]}


# ── Graph construction ────────────────────────────────────────────────────────

def build_pipeline() -> StateGraph:
    graph = StateGraph(PipelineState)

    # Add nodes
    graph.add_node("classify", classify_query)
    graph.add_node("retrieve_text", retrieve_text)
    graph.add_node("retrieve_visual", retrieve_visual)
    graph.add_node("retrieve_graph", retrieve_graph)
    graph.add_node("fuse", fuse_context)
    graph.add_node("generate_gpt4v", generate_gpt4v)
    graph.add_node("generate_claude", generate_claude)

    # Entry
    graph.set_entry_point("classify")

    # Always retrieve all modalities in parallel (LangGraph fans out)
    graph.add_edge("classify", "retrieve_text")
    graph.add_edge("classify", "retrieve_visual")
    graph.add_edge("classify", "retrieve_graph")

    # Converge at fusion
    graph.add_edge("retrieve_text", "fuse")
    graph.add_edge("retrieve_visual", "fuse")
    graph.add_edge("retrieve_graph", "fuse")

    # Conditional model routing
    graph.add_conditional_edges("fuse", route_to_model, {
        "generate_gpt4v": "generate_gpt4v",
        "generate_claude": "generate_claude",
    })

    graph.add_edge("generate_gpt4v", END)
    graph.add_edge("generate_claude", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


pipeline = build_pipeline()

import os
from typing import TypedDict, Annotated, List, Dict, Any, Union
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

# Define the global state for the Multimodal Agent
class AgentState(TypedDict):
    query: str
    modality_type: str  # 'text', 'image', or 'multimodal'
    extracted_data: List[Dict[str, Any]]
    neo4j_entities: List[str]
    linked_context: Dict[str, Any]
    final_response: str
    routing_log: List[str]

# --- Nodes ---

def routing_agent(state: AgentState):
    """Decides based on query which LLM to use."""
    query = state['query'].lower()
    if any(k in query for k in ['chart', 'table', 'image', 'process flow']):
        return {"modality_type": "multimodal", "routing_log": ["Routed to Gemini 1.5 Pro"]}
    return {"modality_type": "text", "routing_log": ["Routed to GPT-4V"]}

def multimodal_parser(state: AgentState):
    """Simulates parsing PDF/Images using vision models."""
    print(f"--- Parsing with mode: {state['modality_type']} ---")
    # In practice, this calls Unstructured.io or Vision LLMs
    return {"extracted_data": [{"content": "Revenue graph (2023)", "type": "image_snippet"}]}

def cross_modal_linker(state: AgentState):
    """Links vision snippets to Neo4j Graph Entities."""
    print("--- Linking Vision Snippets to Neo4j ---")
    # Simulation of CLIP embedding + Neo4j Cypher query
    # MATCH (e:Entity) WHERE e.embedding <-> $clip_embedding < 0.2 RETURN e
    return {"neo4j_entities": ["Revenue_Node_2023", "Fiscal_Year_Entity"]}

def synthesis_agent(state: AgentState):
    """Synthesizes final answer from graph context and parsed data."""
    context = f"Entities: {state['neo4j_entities']}, Data: {state['extracted_data']}"
    return {"final_response": f"Based on the analysis: The revenue for 2023 shows a 15% increase. [Context: {context}]"}

# --- Graph Workflow ---

def create_multimodal_rag_graph():
    workflow = StateGraph(AgentState)

    # Add Nodes
    workflow.add_node("router", routing_agent)
    workflow.add_node("parser", multimodal_parser)
    workflow.add_node("linker", cross_modal_linker)
    workflow.add_node("generator", synthesis_agent)

    # Add Edges
    workflow.set_entry_point("router")
    workflow.add_edge("router", "parser")
    workflow.add_edge("parser", "linker")
    workflow.add_edge("linker", "generator")
    workflow.add_edge("generator", END)

    return workflow.compile()

if __name__ == "__main__":
    app = create_multimodal_rag_graph()
    initial_state = {
        "query": "Show me the growth trends in the revenue charts",
        "routing_log": []
    }
    
    for output in app.stream(initial_state):
        for key, value in output.items():
            print(f"Node '{key}': {value}")

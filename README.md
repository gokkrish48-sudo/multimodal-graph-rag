# Multimodal Agentic Graph RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Neo4j](https://img.shields.io/badge/Neo4j-4.4+-008CC1.svg)](https://neo4j.com/)

An enterprise-grade, LangGraph-orchestrated multi-agent system designed for complex document intelligence. This system combines vision-language retrieval (CLIP), structured knowledge graphs (Neo4j), and agentic reasoning to parse, link, and query multimodal data (PDFs, charts, tables).

## 🚀 Key Features

- **LangGraph Orchestration**: State-machine based multi-agent workflow for robust task execution.
- **Vision-Language Retrieval (CLIP)**: Integration of CLIP embeddings for semantic search across text and images.
- **Neo4j Knowledge Graph**: Persistent store for entities and relationships, enabling multi-hop relational reasoning.
- **Cross-Modal Entity Linking**: Real-time linking of visual components (charts, tables) to textual entities in the KG.
- **Dynamic LLM Routing**: Intelligent switching between **GPT-4V** and **Gemini 1.5 Pro** based on visual complexity.

## 🏗️ Architecture

```mermaid
graph TD
    UserQuery[User Query] --> Router[Dynamic LLM Router]
    Router -- Multimodal --> Gemini[Gemini 1.5 Pro]
    Router -- Text-Heavy --> GPT4[GPT-4V]
    
    Gemini/GPT4 --> Parser[Multi-Agent Parser]
    Parser --> VisionEncoder[CLIP Vision Encoder]
    Parser --> TextProcessor[Text Processor]
    
    VisionEncoder --> EntityLinker[Cross-Modal Entity Linker]
    TextProcessor --> EntityLinker
    
    EntityLinker --> Neo4j[(Neo4j Knowledge Graph)]
    Neo4j --> RAGContext[Enhanced Context]
    RAGContext --> FinalResponseBuilder[Response Synthesis]
    FinalResponseBuilder --> Output[Actionable Insights]
```

## 🛠️ Implementation Details

### 1. LangGraph Orchestration
The system uses `LangGraph` to manage the state of the RAG pipeline, allowing for cycles, conditional routing, and persistent agent memory. Nodes represent specific processing steps (parsing, retrieval, synthesis), while edges define the flow based on node outputs.

### 2. Cross-Modal Entity Linking
We use CLIP to embed visual snippets from documents (e.g., a specific bar in a revenue chart) and match them against entity descriptions stored in Neo4j. This allows the agent to "see" that a specific data point in an image corresponds to the "2023 Q3 Revenue" node in the knowledge graph.

### 3. Dynamic Routing
An initial classification agent analyzes the incoming query and document metadata. If the task requires deep visual reasoning (e.g., comparing two complex charts), it routes the workload to Gemini 1.5 Pro; otherwise, GPT-4V handles standard multimodal extraction.

## 📂 Project Structure

```text
├── src/
│   ├── agents/          # LangGraph nodes and workflows
│   ├── vision/          # CLIP encoder and multimodal processing
│   ├── graph/           # Neo4j drivers and Cypher query generators
│   └── core/            # Configuration and orchestration
├── main.py              # Entry point for the RAG system
├── requirements.txt      # Dependencies
└── .env.example         # Environment variables
```

## 🚦 Getting Started

1. **Clone the repository**:
   ```bash
   git clone https://github.com/gokkrish48-sudo/multimodal-graph-rag
   cd multimodal-graph-rag
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Neo4j**:
   Ensure you have a running Neo4j instance and update the `.env` file with credentials.

4. **Run the system**:
   ```bash
   python main.py --query "Extract the revenue trends from the Q4 financial report"
   ```

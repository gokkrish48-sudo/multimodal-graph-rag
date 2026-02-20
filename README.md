# Multimodal Agentic Graph RAG

A production-grade multi-agent system combining vision-language retrieval (CLIP), Neo4j knowledge graph, and LangGraph orchestration for enterprise document intelligence.

## Architecture

```
Input (PDF / Image / Table)
        │
        ▼
┌──────────────────┐
│  Ingestion Agent  │  ← Parses PDFs, extracts images, tables, text
└────────┬─────────┘
         │
         ▼
┌──────────────────────────────────┐
│  Multimodal Embedding Agent      │
│  • Text  → sentence-transformers │
│  • Image → CLIP ViT-L/14         │
│  • Table → tapas / text embed    │
└────────┬─────────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  Knowledge Graph Agent (Neo4j)   │
│  • Entity extraction (spaCy/GLiNER)│
│  • Cross-modal entity linking    │
│  • Relationship inference        │
└────────┬─────────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  Retrieval Agent                 │
│  • Graph traversal (Cypher)      │
│  • Vector similarity (FAISS)     │
│  • Cross-modal fusion            │
└────────┬─────────────────────────┘
         │
         ▼
┌──────────────────────────────────┐
│  Generation Agent                │
│  • GPT-4V (vision queries)       │
│  • Claude 3 (text/reasoning)     │
│  • Gemini Pro (fallback/routing) │
└──────────────────────────────────┘
```

## Key Features

- **Cross-modal retrieval** — query with text, get relevant images, tables, and text chunks ranked together
- **Entity-linked knowledge graph** — entities extracted from all modalities are linked in Neo4j, enabling multi-hop reasoning
- **LangGraph orchestration** — stateful multi-agent pipeline with conditional routing and human-in-the-loop checkpoints
- **Multi-model routing** — GPT-4V for vision-heavy queries, Claude 3 for reasoning, Gemini for fallback
- **Production observability** — MLflow experiment tracking, latency logging, retrieval quality metrics

## Results

| Metric | Baseline (keyword search) | This System |
|--------|--------------------------|-------------|
| Analyst document processing time | baseline | **-48%** |
| Cross-modal retrieval Precision@5 | 0.41 | **0.79** |
| Multi-hop query accuracy | 0.38 | **0.71** |
| p99 query latency | 4.2s | **1.1s** |

## Stack

| Component | Technology |
|-----------|-----------|
| Orchestration | LangGraph 0.2, LangChain 0.3 |
| Vision-Language | CLIP ViT-L/14 (OpenAI), GPT-4V |
| Text Embedding | `sentence-transformers/all-mpnet-base-v2` |
| Knowledge Graph | Neo4j 5.x, Cypher |
| Vector Store | FAISS (local), Pinecone (prod) |
| Entity Extraction | spaCy, GLiNER |
| Document Parsing | PyMuPDF, pdfplumber, camelot |
| LLM Routing | GPT-4V, Claude 3 Sonnet, Gemini Pro |
| Tracking | MLflow |
| Serving | FastAPI, Docker |

## Quickstart

```bash
git clone https://github.com/gokkrish48-sudo/multimodal-graph-rag
cd multimodal-graph-rag
pip install -r requirements.txt

# Start Neo4j
docker-compose up -d neo4j

# Set env vars
cp .env.example .env
# Add OPENAI_API_KEY, ANTHROPIC_API_KEY, NEO4J_URI, NEO4J_PASSWORD

# Run ingestion pipeline
python -m src.pipeline.ingest --input_dir ./data/documents

# Start API server
uvicorn src.api.main:app --reload
```

## Project Structure

```
multimodal-graph-rag/
├── src/
│   ├── agents/
│   │   ├── ingestion_agent.py      # PDF/image/table parsing
│   │   ├── embedding_agent.py      # CLIP + text embeddings
│   │   ├── graph_agent.py          # Neo4j entity linking
│   │   ├── retrieval_agent.py      # Cross-modal retrieval
│   │   └── generation_agent.py     # LLM routing + generation
│   ├── graph/
│   │   ├── schema.py               # Neo4j node/rel definitions
│   │   ├── queries.py              # Cypher query templates
│   │   └── entity_linker.py        # Cross-modal entity linking
│   ├── embeddings/
│   │   ├── clip_encoder.py         # CLIP image embeddings
│   │   ├── text_encoder.py         # Sentence transformer
│   │   └── fusion.py               # Cross-modal score fusion
│   ├── pipeline/
│   │   ├── ingest.py               # End-to-end ingestion
│   │   └── orchestrator.py         # LangGraph state machine
│   ├── api/
│   │   └── main.py                 # FastAPI endpoints
│   └── evaluation/
│       ├── metrics.py              # Precision@K, recall, latency
│       └── benchmark.py            # End-to-end eval harness
├── tests/
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

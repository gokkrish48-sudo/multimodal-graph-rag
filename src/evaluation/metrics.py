"""
Evaluation harness for Multimodal Agentic Graph RAG.
Computes Precision@K, Recall@K, MRR, and cross-modal retrieval metrics.
"""

import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field
import json
import time
import logging

logger = logging.getLogger(__name__)


@dataclass
class RetrievalMetrics:
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    cross_modal_precision: float = 0.0
    avg_latency_ms: float = 0.0
    num_queries: int = 0


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of top-k retrieved that are relevant."""
    if not retrieved or k == 0:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & set(relevant)) / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """Fraction of relevant items found in top-k."""
    if not relevant:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & set(relevant)) / len(relevant)


def mean_reciprocal_rank(retrieved: List[str], relevant: List[str]) -> float:
    """MRR: reciprocal of the rank of the first relevant result."""
    relevant_set = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant_set:
            return 1.0 / rank
    return 0.0


def evaluate_pipeline(
    pipeline,
    test_queries: List[Dict[str, Any]],
    k_values: List[int] = [1, 3, 5, 10],
) -> RetrievalMetrics:
    """
    Run evaluation over a test set.

    Args:
        pipeline: Compiled LangGraph pipeline
        test_queries: List of {"query": str, "relevant_ids": List[str], "query_type": str}
        k_values: K values for Precision@K and Recall@K

    Returns:
        RetrievalMetrics aggregated over all queries
    """
    metrics = RetrievalMetrics(num_queries=len(test_queries))
    p_at_k = {k: [] for k in k_values}
    r_at_k = {k: [] for k in k_values}
    mrr_scores = []
    latencies = []

    for query_data in test_queries:
        query = query_data["query"]
        relevant_ids = query_data["relevant_ids"]

        start = time.perf_counter()
        result = pipeline.invoke({"query": query, "messages": []})
        latency_ms = (time.perf_counter() - start) * 1000
        latencies.append(latency_ms)

        retrieved_ids = [r.get("id", "") for r in result.get("fused_context", [])]

        for k in k_values:
            p_at_k[k].append(precision_at_k(retrieved_ids, relevant_ids, k))
            r_at_k[k].append(recall_at_k(retrieved_ids, relevant_ids, k))

        mrr_scores.append(mean_reciprocal_rank(retrieved_ids, relevant_ids))

    metrics.precision_at_k = {k: float(np.mean(v)) for k, v in p_at_k.items()}
    metrics.recall_at_k = {k: float(np.mean(v)) for k, v in r_at_k.items()}
    metrics.mrr = float(np.mean(mrr_scores))
    metrics.avg_latency_ms = float(np.mean(latencies))

    logger.info(f"Evaluation complete over {len(test_queries)} queries")
    logger.info(f"Precision@5: {metrics.precision_at_k.get(5, 0):.3f}")
    logger.info(f"Recall@5:    {metrics.recall_at_k.get(5, 0):.3f}")
    logger.info(f"MRR:         {metrics.mrr:.3f}")
    logger.info(f"Avg latency: {metrics.avg_latency_ms:.1f}ms")

    return metrics


def save_metrics(metrics: RetrievalMetrics, path: str):
    with open(path, "w") as f:
        json.dump({
            "precision_at_k": metrics.precision_at_k,
            "recall_at_k": metrics.recall_at_k,
            "mrr": metrics.mrr,
            "avg_latency_ms": metrics.avg_latency_ms,
            "num_queries": metrics.num_queries,
        }, f, indent=2)

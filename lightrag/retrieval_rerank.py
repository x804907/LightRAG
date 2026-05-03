from __future__ import annotations

import re
import time
import hashlib
from typing import Any, Optional, List, Dict, Tuple, Callable
from collections import defaultdict

from .utils import logger, compute_mdhash_id
from .types import (
    QueryType,
    EvidenceSource,
    DiscardReason,
    EvidenceItem,
    EvidenceTrace,
    RetrievalRerankConfig,
)
from .constants import (
    DEFAULT_ENABLE_ADAPTIVE_WEIGHTS,
    DEFAULT_ENABLE_CONTENT_DEDUP,
    DEFAULT_ENABLE_EVIDENCE_TRACING,
    DEFAULT_VECTOR_WEIGHT,
    DEFAULT_ENTITY_WEIGHT,
    DEFAULT_RELATION_WEIGHT,
    DEFAULT_FACTOID_ENTITY_WEIGHT,
    DEFAULT_FACTOID_RELATION_WEIGHT,
    DEFAULT_FACTOID_VECTOR_WEIGHT,
    DEFAULT_ANALYTICAL_ENTITY_WEIGHT,
    DEFAULT_ANALYTICAL_RELATION_WEIGHT,
    DEFAULT_ANALYTICAL_VECTOR_WEIGHT,
    DEFAULT_SEMANTIC_VECTOR_WEIGHT,
    DEFAULT_SEMANTIC_ENTITY_WEIGHT,
    DEFAULT_SEMANTIC_RELATION_WEIGHT,
    DEFAULT_MIN_SCORE_THRESHOLD,
    DEFAULT_CONTENT_SIMILARITY_THRESHOLD,
    DEFAULT_MAX_RETRIEVED_ITEMS,
    DEFAULT_MAX_FINAL_ITEMS,
    DEFAULT_ENABLE_SOURCE_DIVERSITY,
    DEFAULT_DIVERSITY_PENALTY,
    FACTOID_KEYWORDS,
    ANALYTICAL_KEYWORDS,
    SEMANTIC_KEYWORDS,
    COMPARATIVE_KEYWORDS,
    OPEN_ENDED_KEYWORDS,
    ENTITY_TYPE_PRIORITY,
)


def classify_query_type(
    query: str,
    hl_keywords: Optional[List[str]] = None,
    ll_keywords: Optional[List[str]] = None,
) -> Tuple[QueryType, float]:
    """
    Classify the query type based on its content and keywords.

    Args:
        query: The raw query string
        hl_keywords: High-level keywords extracted from query
        ll_keywords: Low-level keywords extracted from query

    Returns:
        Tuple of (QueryType, confidence_score)
    """
    query_lower = query.lower().strip()
    query_words = set(re.findall(r"\b\w+\b", query_lower))

    if not query_words:
        return QueryType.SEMANTIC, 0.3

    factoid_match = 0
    analytical_match = 0
    semantic_match = 0
    comparative_match = 0
    open_ended_match = 0

    for word in query_words:
        if word in FACTOID_KEYWORDS:
            factoid_match += 1
        if word in ANALYTICAL_KEYWORDS:
            analytical_match += 1
        if word in SEMANTIC_KEYWORDS:
            semantic_match += 1
        if word in COMPARATIVE_KEYWORDS:
            comparative_match += 1
        if word in OPEN_ENDED_KEYWORDS:
            open_ended_match += 1

    for pattern in FACTOID_KEYWORDS:
        if " " in pattern and pattern in query_lower:
            factoid_match += 1
    for pattern in ANALYTICAL_KEYWORDS:
        if " " in pattern and pattern in query_lower:
            analytical_match += 1
    for pattern in SEMANTIC_KEYWORDS:
        if " " in pattern and pattern in query_lower:
            semantic_match += 1

    ll_keyword_count = len(ll_keywords) if ll_keywords else 0
    hl_keyword_count = len(hl_keywords) if hl_keywords else 0

    if ll_keyword_count > 0 and ll_keywords:
        for kw in ll_keywords:
            kw_lower = kw.lower()
            for word in re.findall(r"\b\w+\b", kw_lower):
                if word in FACTOID_KEYWORDS:
                    factoid_match += 0.5
                if word in ANALYTICAL_KEYWORDS:
                    analytical_match += 0.5

    scores = {
        QueryType.FACTOID: factoid_match,
        QueryType.ANALYTICAL: analytical_match,
        QueryType.SEMANTIC: semantic_match,
        QueryType.COMPARATIVE: comparative_match,
        QueryType.OPEN_ENDED: open_ended_match,
    }

    max_score = max(scores.values())

    if max_score == 0:
        if ll_keyword_count > hl_keyword_count and ll_keyword_count > 2:
            return QueryType.KEYWORD_BASED, 0.6
        elif query_lower.startswith("tell me") or query_lower.startswith("what is"):
            return QueryType.SEMANTIC, 0.5
        else:
            return QueryType.KEYWORD_BASED, 0.4

    total_score = sum(scores.values())
    for qt in scores:
        scores[qt] = scores[qt] / total_score if total_score > 0 else 0

    best_type = max(scores, key=scores.get)
    confidence = scores[best_type]

    if confidence < 0.3:
        if ll_keyword_count > 2:
            return QueryType.KEYWORD_BASED, 0.5
        return QueryType.SEMANTIC, 0.4

    return best_type, min(confidence + 0.2, 0.95)


def compute_retrieval_weights(
    query_type: QueryType,
    config: Optional[RetrievalRerankConfig] = None,
) -> Dict[str, float]:
    """
    Compute adaptive retrieval weights based on query type.

    Args:
        query_type: The classified query type
        config: Optional retrieval rerank configuration

    Returns:
        Dictionary containing weights for vector, entity, and relation
    """
    if config is None:
        config = RetrievalRerankConfig()

    if not config.enable_adaptive_weights:
        return {
            "vector": config.vector_weight,
            "entity": config.entity_weight,
            "relation": config.relation_weight,
        }

    weights = {
        QueryType.FACTOID: {
            "vector": config.factoid_vector_weight,
            "entity": config.factoid_entity_weight,
            "relation": config.factoid_relation_weight,
        },
        QueryType.KEYWORD_BASED: {
            "vector": config.factoid_vector_weight,
            "entity": config.factoid_entity_weight,
            "relation": config.factoid_relation_weight,
        },
        QueryType.ANALYTICAL: {
            "vector": config.analytical_vector_weight,
            "entity": config.analytical_entity_weight,
            "relation": config.analytical_relation_weight,
        },
        QueryType.COMPARATIVE: {
            "vector": config.analytical_vector_weight,
            "entity": config.analytical_entity_weight,
            "relation": config.analytical_relation_weight,
        },
        QueryType.SEMANTIC: {
            "vector": config.semantic_vector_weight,
            "entity": config.semantic_entity_weight,
            "relation": config.semantic_relation_weight,
        },
        QueryType.OPEN_ENDED: {
            "vector": config.semantic_vector_weight,
            "entity": config.semantic_entity_weight,
            "relation": config.semantic_relation_weight,
        },
    }

    result = weights.get(query_type, {
        "vector": config.vector_weight,
        "entity": config.entity_weight,
        "relation": config.relation_weight,
    })

    logger.debug(
        f"Query type: {query_type.value}, retrieval weights: {result}"
    )
    return result


def create_evidence_id(content: str, source_type: EvidenceSource) -> str:
    """Create a unique evidence ID based on content and source."""
    content_hash = hashlib.md5(content.encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"evi-{source_type.value}-{content_hash}"


def score_entity(
    entity: Dict[str, Any],
    retrieval_score: float,
    query_type: QueryType,
    weights: Dict[str, float],
    rank: int = 0,
) -> Tuple[float, str]:
    """
    Score an entity based on its properties and query type.

    Args:
        entity: Entity data dictionary
        retrieval_score: Raw retrieval score (cosine similarity)
        query_type: Classified query type
        weights: Retrieval weights
        rank: Rank position in retrieval results

    Returns:
        Tuple of (final_score, hit_reason)
    """
    score = retrieval_score if retrieval_score is not None else 0.5

    entity_type = entity.get("entity_type", "other").lower()
    type_priority = ENTITY_TYPE_PRIORITY.get(entity_type, 0.7)
    score *= type_priority

    if "rank" in entity:
        graph_rank = entity["rank"]
        if graph_rank > 0:
            rank_factor = min(1.0 + graph_rank * 0.01, 1.5)
            score *= rank_factor

    if rank > 0:
        recency_factor = 1.0 / (1.0 + rank * 0.05)
        score *= recency_factor

    entity_weight = weights.get("entity", DEFAULT_ENTITY_WEIGHT)
    final_score = score * entity_weight

    hit_reason_parts = [
        f"entity type: {entity_type}",
        f"retrieval score: {retrieval_score:.4f}",
        f"type priority: {type_priority:.2f}",
        f"entity weight applied: {entity_weight:.2f}",
    ]

    return final_score, "; ".join(hit_reason_parts)


def score_relation(
    relation: Dict[str, Any],
    retrieval_score: float,
    query_type: QueryType,
    weights: Dict[str, float],
    rank: int = 0,
) -> Tuple[float, str]:
    """
    Score a relation based on its properties and query type.

    Args:
        relation: Relation data dictionary
        retrieval_score: Raw retrieval score
        query_type: Classified query type
        weights: Retrieval weights
        rank: Rank position

    Returns:
        Tuple of (final_score, hit_reason)
    """
    score = retrieval_score if retrieval_score is not None else 0.5

    weight = relation.get("weight", 1.0)
    if weight > 0:
        weight_factor = min(1.0 + weight * 0.05, 1.5)
        score *= weight_factor

    if "rank" in relation:
        graph_rank = relation["rank"]
        if graph_rank > 0:
            rank_factor = min(1.0 + graph_rank * 0.01, 1.5)
            score *= rank_factor

    if rank > 0:
        recency_factor = 1.0 / (1.0 + rank * 0.05)
        score *= recency_factor

    relation_weight = weights.get("relation", DEFAULT_RELATION_WEIGHT)
    final_score = score * relation_weight

    hit_reason_parts = [
        f"relation weight: {weight}",
        f"retrieval score: {retrieval_score:.4f}",
        f"relation weight applied: {relation_weight:.2f}",
    ]

    return final_score, "; ".join(hit_reason_parts)


def score_chunk(
    chunk: Dict[str, Any],
    retrieval_score: Optional[float],
    query_type: QueryType,
    weights: Dict[str, float],
    source_type: EvidenceSource,
    rank: int = 0,
) -> Tuple[float, str]:
    """
    Score a chunk based on its source and properties.

    Args:
        chunk: Chunk data dictionary
        retrieval_score: Raw retrieval score if from vector search
        query_type: Classified query type
        weights: Retrieval weights
        source_type: Source type (vector/entity/relation)
        rank: Rank position

    Returns:
        Tuple of (final_score, hit_reason)
    """
    if source_type == EvidenceSource.VECTOR:
        base_score = retrieval_score if retrieval_score is not None else 0.5
        source_weight = weights.get("vector", DEFAULT_VECTOR_WEIGHT)
    elif source_type == EvidenceSource.ENTITY:
        base_score = retrieval_score if retrieval_score is not None else 0.4
        source_weight = weights.get("entity", DEFAULT_ENTITY_WEIGHT) * 0.8
    elif source_type == EvidenceSource.RELATION:
        base_score = retrieval_score if retrieval_score is not None else 0.4
        source_weight = weights.get("relation", DEFAULT_RELATION_WEIGHT) * 0.8
    else:
        base_score = retrieval_score if retrieval_score is not None else 0.3
        source_weight = 0.5

    if "rerank_score" in chunk:
        rerank_score = chunk["rerank_score"]
        if rerank_score > 0:
            rerank_factor = 0.5 + rerank_score * 0.5
            base_score *= rerank_factor

    if rank > 0:
        recency_factor = 1.0 / (1.0 + rank * 0.03)
        base_score *= recency_factor

    final_score = base_score * source_weight

    hit_reason_parts = [
        f"source: {source_type.value}",
        f"base score: {base_score:.4f}",
        f"source weight applied: {source_weight:.2f}",
    ]

    if "rerank_score" in chunk:
        hit_reason_parts.append(f"rerank score: {chunk['rerank_score']:.4f}")

    return final_score, "; ".join(hit_reason_parts)


def compute_content_similarity(text1: str, text2: str) -> float:
    """
    Compute content similarity using n-gram overlap and hash-based comparison.

    Args:
        text1: First text
        text2: Second text

    Returns:
        Similarity score between 0 and 1
    """
    if not text1 or not text2:
        return 0.0

    if text1 == text2:
        return 1.0

    def get_ngrams(text: str, n: int = 3) -> set:
        text_lower = text.lower()
        words = re.findall(r"\b\w+\b", text_lower)
        if len(words) < n:
            return set(words)
        return set(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))

    ngrams1 = get_ngrams(text1)
    ngrams2 = get_ngrams(text2)

    if not ngrams1 or not ngrams2:
        return 0.0

    intersection = ngrams1 & ngrams2
    union = ngrams1 | ngrams2

    if not union:
        return 0.0

    return len(intersection) / len(union)


def deduplicate_evidence(
    evidence_list: List[EvidenceItem],
    config: Optional[RetrievalRerankConfig] = None,
    evidence_trace: Optional[EvidenceTrace] = None,
) -> List[EvidenceItem]:
    """
    Deduplicate evidence items based on content similarity and source.

    Args:
        evidence_list: List of evidence items to deduplicate
        config: Configuration for deduplication
        evidence_trace: Optional trace to record discarded items

    Returns:
        List of deduplicated evidence items
    """
    if config is None:
        config = RetrievalRerankConfig()

    if not config.enable_content_deduplication:
        return evidence_list

    if len(evidence_list) < 2:
        return evidence_list

    similarity_threshold = config.content_similarity_threshold

    kept: List[EvidenceItem] = []
    seen_content_hashes: Dict[str, EvidenceItem] = {}
    group_scores: Dict[str, List[EvidenceItem]] = defaultdict(list)

    for item in evidence_list:
        content_hash = hashlib.md5(
            item.content.encode("utf-8", errors="ignore")
        ).hexdigest()

        if content_hash in seen_content_hashes:
            existing = seen_content_hashes[content_hash]
            if item.score > existing.score:
                group_scores[content_hash].append(existing)
                seen_content_hashes[content_hash] = item
            else:
                group_scores[content_hash].append(item)
            continue

        is_duplicate = False
        duplicate_of = None

        for existing_hash, existing in seen_content_hashes.items():
            similarity = compute_content_similarity(item.content, existing.content)
            if similarity >= similarity_threshold:
                is_duplicate = True
                if item.score > existing.score:
                    group_scores[existing_hash].append(existing)
                    seen_content_hashes[existing_hash] = item
                else:
                    group_scores[existing_hash].append(item)
                duplicate_of = existing
                break

        if not is_duplicate:
            seen_content_hashes[content_hash] = item
            group_scores[content_hash] = []

    kept = list(seen_content_hashes.values())
    kept.sort(key=lambda x: x.score, reverse=True)

    if evidence_trace is not None:
        for dup_list in group_scores.values():
            for dup_item in dup_list:
                dup_item.is_discarded = True
                dup_item.discard_reason = DiscardReason.DUPLICATE
                dup_item.discard_detail = (
                    f"Duplicate of evidence with score {dup_item.score:.4f}, "
                    f"similarity >= {similarity_threshold}"
                )
                evidence_trace.mark_discarded(
                    dup_item,
                    DiscardReason.DUPLICATE,
                    dup_item.discard_detail
                )

        logger.info(
            f"Deduplication: {len(evidence_list)} -> {len(kept)} items, "
            f"discarded {len(evidence_list) - len(kept)} duplicates"
        )

    return kept


def apply_source_diversity(
    evidence_list: List[EvidenceItem],
    config: Optional[RetrievalRerankConfig] = None,
) -> List[EvidenceItem]:
    """
    Apply source diversity penalty to ensure balanced representation from different sources.

    Args:
        evidence_list: List of evidence items
        config: Configuration

    Returns:
        Re-ranked list with diversity consideration
    """
    if config is None:
        config = RetrievalRerankConfig()

    if not config.enable_source_diversity:
        return evidence_list

    source_counts: Dict[EvidenceSource, int] = defaultdict(int)
    reranked: List[EvidenceItem] = []
    remaining = sorted(evidence_list, key=lambda x: x.score, reverse=True)

    while remaining:
        scored_remaining = []
        for item in remaining:
            penalty = source_counts.get(item.source_type, 0) * config.diversity_penalty
            adjusted_score = item.score * (1.0 - penalty)
            scored_remaining.append((item, adjusted_score))

        scored_remaining.sort(key=lambda x: x[1], reverse=True)
        selected = scored_remaining[0][0]

        reranked.append(selected)
        source_counts[selected.source_type] += 1
        remaining = [r for r in remaining if r != selected]

    return reranked


def rerank_evidence(
    evidence_list: List[EvidenceItem],
    query_type: QueryType,
    config: Optional[RetrievalRerankConfig] = None,
    evidence_trace: Optional[EvidenceTrace] = None,
) -> List[EvidenceItem]:
    """
    Final reranking of evidence items with threshold filtering.

    Args:
        evidence_list: List of evidence items
        query_type: Classified query type
        config: Configuration
        evidence_trace: Optional trace

    Returns:
        Filtered and reranked list
    """
    if config is None:
        config = RetrievalRerankConfig()

    if not evidence_list:
        return []

    reranked = apply_source_diversity(evidence_list, config)

    filtered: List[EvidenceItem] = []
    for item in reranked:
        if item.score >= config.min_score_threshold:
            filtered.append(item)
        elif evidence_trace is not None:
            evidence_trace.mark_discarded(
                item,
                DiscardReason.THRESHOLD,
                f"Score {item.score:.4f} below threshold {config.min_score_threshold}"
            )

    if config.max_final_items > 0 and len(filtered) > config.max_final_items:
        truncated = filtered[:config.max_final_items]
        if evidence_trace is not None:
            for item in filtered[config.max_final_items:]:
                evidence_trace.mark_discarded(
                    item,
                    DiscardReason.TOKEN_LIMIT,
                    f"Beyond max_final_items limit {config.max_final_items}"
                )
        filtered = truncated

    if evidence_trace is not None:
        for item in filtered:
            evidence_trace.mark_kept(item)

    logger.info(
        f"Rerank complete: {len(evidence_list)} -> {len(filtered)} items "
        f"(threshold: {config.min_score_threshold}, max: {config.max_final_items})"
    )

    return filtered


def build_evidence_item_from_entity(
    entity: Dict[str, Any],
    retrieval_score: float,
    query_type: QueryType,
    weights: Dict[str, float],
    rank: int = 0,
) -> EvidenceItem:
    """Build EvidenceItem from an entity."""
    entity_name = entity.get("entity_name", "unknown")
    description = entity.get("description", "")
    content = f"Entity: {entity_name}\nType: {entity.get('entity_type', 'unknown')}\nDescription: {description}"

    final_score, hit_reason = score_entity(
        entity, retrieval_score, query_type, weights, rank
    )

    return EvidenceItem(
        evidence_id=create_evidence_id(content, EvidenceSource.ENTITY),
        source_type=EvidenceSource.ENTITY,
        content=content,
        score=final_score,
        retrieval_score=retrieval_score,
        source_entity=entity_name,
        chunk_id=None,
        file_path=entity.get("file_path"),
        hit_reason=hit_reason,
        query_type_contribution={qt.value: w for qt, w in weights.items()},
        metadata={
            "entity_type": entity.get("entity_type"),
            "graph_rank": entity.get("rank"),
            "source_ids": entity.get("source_id"),
        },
    )


def build_evidence_item_from_relation(
    relation: Dict[str, Any],
    retrieval_score: float,
    query_type: QueryType,
    weights: Dict[str, float],
    rank: int = 0,
) -> EvidenceItem:
    """Build EvidenceItem from a relation."""
    src_id = relation.get("src_id") or (relation.get("src_tgt")[0] if relation.get("src_tgt") else "unknown")
    tgt_id = relation.get("tgt_id") or (relation.get("src_tgt")[1] if relation.get("src_tgt") else "unknown")
    description = relation.get("description", "")
    keywords = relation.get("keywords", "")

    content = (
        f"Relation: {src_id} -> {tgt_id}\n"
        f"Keywords: {keywords}\n"
        f"Description: {description}"
    )

    final_score, hit_reason = score_relation(
        relation, retrieval_score, query_type, weights, rank
    )

    return EvidenceItem(
        evidence_id=create_evidence_id(content, EvidenceSource.RELATION),
        source_type=EvidenceSource.RELATION,
        content=content,
        score=final_score,
        retrieval_score=retrieval_score,
        source_relation=[src_id, tgt_id],
        chunk_id=None,
        file_path=relation.get("file_path"),
        hit_reason=hit_reason,
        query_type_contribution={qt.value: w for qt, w in weights.items()},
        metadata={
            "relation_weight": relation.get("weight"),
            "graph_rank": relation.get("rank"),
            "source_ids": relation.get("source_id"),
        },
    )


def build_evidence_item_from_chunk(
    chunk: Dict[str, Any],
    retrieval_score: Optional[float],
    query_type: QueryType,
    weights: Dict[str, float],
    source_type: EvidenceSource,
    rank: int = 0,
    source_entity: Optional[str] = None,
    source_relation: Optional[List[str]] = None,
) -> EvidenceItem:
    """Build EvidenceItem from a text chunk."""
    content = chunk.get("content", "")

    final_score, hit_reason = score_chunk(
        chunk, retrieval_score, query_type, weights, source_type, rank
    )

    return EvidenceItem(
        evidence_id=create_evidence_id(content, source_type),
        source_type=source_type,
        content=content,
        score=final_score,
        retrieval_score=retrieval_score,
        rerank_score=chunk.get("rerank_score"),
        source_entity=source_entity,
        source_relation=source_relation,
        chunk_id=chunk.get("chunk_id") or chunk.get("id"),
        file_path=chunk.get("file_path"),
        hit_reason=hit_reason,
        query_type_contribution={qt.value: w for qt, w in weights.items()},
        metadata={
            "original_rank": rank,
            "tokens": chunk.get("tokens"),
            "full_doc_id": chunk.get("full_doc_id"),
        },
    )


class AdaptiveRetrievalReranker:
    """
    Main class for adaptive retrieval reranking with evidence tracing.

    This class orchestrates:
    1. Query type classification
    2. Adaptive weight computation
    3. Evidence item creation and scoring
    4. Intelligent deduplication
    5. Source diversity reranking
    6. Evidence trace recording
    """

    def __init__(self, config: Optional[RetrievalRerankConfig] = None):
        self.config = config or RetrievalRerankConfig()
        self.start_time: float = 0.0

    def start(self) -> None:
        """Start timing the rerank operation."""
        self.start_time = time.perf_counter()

    def classify_query(
        self,
        query: str,
        hl_keywords: Optional[List[str]] = None,
        ll_keywords: Optional[List[str]] = None,
    ) -> Tuple[QueryType, float, Dict[str, float]]:
        """
        Classify query and compute retrieval weights.

        Returns:
            Tuple of (query_type, confidence, weights_dict)
        """
        query_type, confidence = classify_query_type(query, hl_keywords, ll_keywords)
        weights = compute_retrieval_weights(query_type, self.config)

        logger.info(
            f"Query classified: {query_type.value} (confidence: {confidence:.2f}), "
            f"weights: {weights}"
        )

        return query_type, confidence, weights

    def create_evidence_trace(
        self,
        query_type: QueryType,
        confidence: float,
        weights: Dict[str, float],
    ) -> EvidenceTrace:
        """Create an evidence trace object."""
        return EvidenceTrace(
            query_type=query_type,
            query_type_confidence=confidence,
            retrieval_weights_used={
                "vector": weights.get("vector", DEFAULT_VECTOR_WEIGHT),
                "entity": weights.get("entity", DEFAULT_ENTITY_WEIGHT),
                "relation": weights.get("relation", DEFAULT_RELATION_WEIGHT),
            },
        )

    def process_entities(
        self,
        entities: List[Dict[str, Any]],
        query_type: QueryType,
        weights: Dict[str, float],
        evidence_trace: Optional[EvidenceTrace] = None,
    ) -> List[EvidenceItem]:
        """Process entities into evidence items."""
        items = []
        for i, entity in enumerate(entities):
            retrieval_score = entity.get("_score", 0.5 + (len(entities) - i) * 0.01)
            item = build_evidence_item_from_entity(
                entity, retrieval_score, query_type, weights, rank=i + 1
            )
            items.append(item)
            if evidence_trace:
                evidence_trace.add_evidence(item)

        logger.info(f"Processed {len(items)} entities into evidence items")
        return items

    def process_relations(
        self,
        relations: List[Dict[str, Any]],
        query_type: QueryType,
        weights: Dict[str, float],
        evidence_trace: Optional[EvidenceTrace] = None,
    ) -> List[EvidenceItem]:
        """Process relations into evidence items."""
        items = []
        for i, relation in enumerate(relations):
            retrieval_score = relation.get("_score", 0.5 + (len(relations) - i) * 0.01)
            item = build_evidence_item_from_relation(
                relation, retrieval_score, query_type, weights, rank=i + 1
            )
            items.append(item)
            if evidence_trace:
                evidence_trace.add_evidence(item)

        logger.info(f"Processed {len(items)} relations into evidence items")
        return items

    def process_chunks(
        self,
        chunks: List[Dict[str, Any]],
        query_type: QueryType,
        weights: Dict[str, float],
        source_type: EvidenceSource,
        evidence_trace: Optional[EvidenceTrace] = None,
        source_entity: Optional[str] = None,
        source_relation: Optional[List[str]] = None,
    ) -> List[EvidenceItem]:
        """Process chunks into evidence items."""
        items = []
        for i, chunk in enumerate(chunks):
            retrieval_score = chunk.get("_score", chunk.get("rerank_score"))
            item = build_evidence_item_from_chunk(
                chunk,
                retrieval_score,
                query_type,
                weights,
                source_type,
                rank=i + 1,
                source_entity=source_entity,
                source_relation=source_relation,
            )
            items.append(item)
            if evidence_trace:
                evidence_trace.add_evidence(item)

        logger.info(f"Processed {len(items)} chunks from {source_type.value} into evidence items")
        return items

    def rerank_and_filter(
        self,
        all_evidence: List[EvidenceItem],
        query_type: QueryType,
        evidence_trace: Optional[EvidenceTrace] = None,
    ) -> List[EvidenceItem]:
        """
        Full reranking pipeline: deduplicate -> diversify -> filter.

        Args:
            all_evidence: All collected evidence items
            query_type: Classified query type
            evidence_trace: Optional trace for recording

        Returns:
            Final reranked and filtered list
        """
        if not all_evidence:
            return []

        deduplicated = deduplicate_evidence(
            all_evidence, self.config, evidence_trace
        )

        final = rerank_evidence(
            deduplicated, query_type, self.config, evidence_trace
        )

        if evidence_trace:
            elapsed = (time.perf_counter() - self.start_time) * 1000
            evidence_trace.total_time_ms = elapsed
            logger.info(
                f"Rerank pipeline complete in {elapsed:.2f}ms: "
                f"{len(all_evidence)} -> {len(deduplicated)} -> {len(final)} items"
            )

        return final

    def finalize_trace(
        self,
        evidence_trace: EvidenceTrace,
        final_evidence: List[EvidenceItem],
    ) -> None:
        """Finalize the evidence trace with final ordering."""
        evidence_trace.final_context_order = [
            item.evidence_id for item in final_evidence
        ]

        if self.config.enable_evidence_tracing:
            logger.info(
                f"Evidence trace finalized: {evidence_trace.get_summary()}"
            )


def evidence_to_dict(item: EvidenceItem) -> Dict[str, Any]:
    """Convert EvidenceItem to a serializable dictionary."""
    return {
        "evidence_id": item.evidence_id,
        "source_type": item.source_type.value if item.source_type else None,
        "content": item.content,
        "score": item.score,
        "retrieval_score": item.retrieval_score,
        "rerank_score": item.rerank_score,
        "weight_score": item.weight_score,
        "source_entity": item.source_entity,
        "source_relation": item.source_relation,
        "chunk_id": item.chunk_id,
        "file_path": item.file_path,
        "hit_reason": item.hit_reason,
        "query_type_contribution": item.query_type_contribution,
        "is_discarded": item.is_discarded,
        "discard_reason": item.discard_reason.value if item.discard_reason else None,
        "discard_detail": item.discard_detail,
        "created_at": item.created_at.isoformat() if item.created_at else None,
        "metadata": item.metadata,
    }


def trace_to_dict(trace: EvidenceTrace) -> Dict[str, Any]:
    """Convert EvidenceTrace to a serializable dictionary."""
    return {
        "query_type": trace.query_type.value if trace.query_type else None,
        "query_type_confidence": trace.query_type_confidence,
        "retrieval_weights_used": trace.retrieval_weights_used,
        "summary": trace.get_summary(),
        "all_evidence": [evidence_to_dict(item) for item in trace.all_evidence],
        "kept_evidence": [evidence_to_dict(item) for item in trace.kept_evidence],
        "discarded_evidence": [evidence_to_dict(item) for item in trace.discarded_evidence],
        "final_context_order": trace.final_context_order,
        "source_distribution": trace.source_distribution,
        "discard_statistics": trace.discard_statistics,
        "created_at": trace.created_at.isoformat() if trace.created_at else None,
        "total_time_ms": trace.total_time_ms,
    }

"""
Unit tests for adaptive retrieval reranking and evidence tracing functionality.

Tests the new retrieval_rerank.py module and integration with query functions.
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional


from lightrag.types import (
    QueryType,
    EvidenceSource,
    DiscardReason,
    EvidenceItem,
    EvidenceTrace,
    RetrievalRerankConfig,
)
from lightrag.retrieval_rerank import (
    AdaptiveRetrievalReranker,
    classify_query_type,
    compute_retrieval_weights,
    create_evidence_id,
    score_entity,
    score_relation,
    score_chunk,
    compute_content_similarity,
    deduplicate_evidence,
    rerank_evidence,
    build_evidence_item_from_entity,
    build_evidence_item_from_relation,
    build_evidence_item_from_chunk,
    evidence_to_dict,
    trace_to_dict,
)


class TestQueryTypeClassification:
    """Test suite for query type classification"""

    def test_factoid_query_classification(self):
        """Test factoid queries (who, what, when, where)"""
        factoid_queries = [
            "Who is the CEO of Apple?",
            "What is the capital of France?",
            "When was Python created?",
            "Where is the Eiffel Tower located?",
            "Which company developed the iPhone?",
        ]

        for query in factoid_queries:
            query_type, confidence = classify_query_type(query, [], [])
            assert query_type in [QueryType.FACTOID, QueryType.KEYWORD_BASED], \
                f"Query '{query}' should be factoid/keyword, got {query_type}"
            assert confidence > 0.0

    def test_analytical_query_classification(self):
        """Test analytical queries (why, how, explain)"""
        analytical_queries = [
            "Why did the company fail?",
            "How does machine learning work?",
            "Explain the concept of RAG systems",
            "Analyze the impact of climate change",
            "What are the causes of inflation?",
        ]

        for query in analytical_queries:
            query_type, confidence = classify_query_type(query, [], [])
            assert query_type in [QueryType.ANALYTICAL, QueryType.FACTOID], \
                f"Query '{query}' should be analytical/factoid, got {query_type}"
            assert confidence > 0.0

    def test_semantic_query_classification(self):
        """Test semantic queries (tell me about, similar to)"""
        semantic_queries = [
            "Tell me about artificial intelligence",
            "What is machine learning similar to?",
            "Information on climate change",
            "Explain the concept of neural networks",
        ]

        for query in semantic_queries:
            query_type, confidence = classify_query_type(query, [], [])
            assert confidence > 0.0

    def test_comparative_query_classification(self):
        """Test comparative queries (compare, difference, better)"""
        comparative_queries = [
            "Compare Python vs JavaScript",
            "What is the difference between RAG and fine-tuning?",
            "Which is better: vector search or keyword search?",
            "More efficient approaches",
        ]

        for query in comparative_queries:
            query_type, confidence = classify_query_type(query, [], [])
            assert confidence > 0.0

    def test_query_with_keywords(self):
        """Test classification with extracted keywords"""
        query = "What is the relationship between machine learning and AI?"
        hl_keywords = ["relationship", "artificial intelligence"]
        ll_keywords = ["machine learning", "AI"]

        query_type, confidence = classify_query_type(query, hl_keywords, ll_keywords)
        assert confidence > 0.0

    def test_empty_query(self):
        """Test empty query handling"""
        query_type, confidence = classify_query_type("", [], [])
        assert query_type == QueryType.SEMANTIC
        assert confidence <= 0.5


class TestAdaptiveRetrievalWeights:
    """Test suite for adaptive retrieval weight calculation"""

    def test_default_weights(self):
        """Test default weight configuration"""
        config = RetrievalRerankConfig()
        weights = compute_retrieval_weights(QueryType.SEMANTIC, config)

        assert "vector" in weights
        assert "entity" in weights
        assert "relation" in weights
        assert weights["vector"] + weights["entity"] + weights["relation"] > 0.9

    def test_factoid_query_weights(self):
        """Test factoid queries should favor entity/relation"""
        config = RetrievalRerankConfig()
        weights = compute_retrieval_weights(QueryType.FACTOID, config)

        assert weights["entity"] >= weights["vector"]
        assert weights["relation"] >= weights["vector"]

    def test_analytical_query_weights(self):
        """Test analytical queries should favor relations"""
        config = RetrievalRerankConfig()
        weights = compute_retrieval_weights(QueryType.ANALYTICAL, config)

        assert weights["relation"] >= weights["entity"]
        assert weights["relation"] >= weights["vector"] * 0.5

    def test_semantic_query_weights(self):
        """Test semantic queries should favor vector"""
        config = RetrievalRerankConfig()
        weights = compute_retrieval_weights(QueryType.SEMANTIC, config)

        assert weights["vector"] >= weights["entity"]
        assert weights["vector"] >= weights["relation"]

    def test_disabled_adaptive_weights(self):
        """Test when adaptive weights are disabled"""
        config = RetrievalRerankConfig(enable_adaptive_weights=False)
        weights_factoid = compute_retrieval_weights(QueryType.FACTOID, config)
        weights_semantic = compute_retrieval_weights(QueryType.SEMANTIC, config)

        assert weights_factoid == weights_semantic


class TestEvidenceScoring:
    """Test suite for evidence item scoring"""

    def test_entity_scoring(self):
        """Test entity scoring logic"""
        entity = {
            "entity_name": "Apple Inc.",
            "entity_type": "organization",
            "description": "A technology company",
            "rank": 5,
        }
        retrieval_score = 0.85
        query_type = QueryType.FACTOID
        weights = {"vector": 0.2, "entity": 0.5, "relation": 0.3}

        score, reason = score_entity(
            entity=entity,
            retrieval_score=retrieval_score,
            query_type=query_type,
            weights=weights,
            rank=1,
        )

        assert score > 0
        assert "retrieval score" in reason
        assert "type priority" in reason

    def test_entity_type_priority(self):
        """Test that person/organization get higher priority"""
        person_entity = {
            "entity_name": "Steve Jobs",
            "entity_type": "person",
            "description": "Co-founder of Apple",
        }
        other_entity = {
            "entity_name": "Random Concept",
            "entity_type": "other",
            "description": "Something",
        }

        weights = {"vector": 0.2, "entity": 0.5, "relation": 0.3}

        person_score, _ = score_entity(person_entity, 0.7, QueryType.FACTOID, weights)
        other_score, _ = score_entity(other_entity, 0.7, QueryType.FACTOID, weights)

        assert person_score > other_score

    def test_relation_scoring(self):
        """Test relation scoring logic"""
        relation = {
            "src_id": "Apple Inc.",
            "tgt_id": "iPhone",
            "weight": 3.0,
            "description": "Apple Inc. manufactures iPhone",
            "keywords": "manufactures, produces",
            "rank": 10,
        }
        retrieval_score = 0.75
        query_type = QueryType.ANALYTICAL
        weights = {"vector": 0.2, "entity": 0.3, "relation": 0.5}

        score, reason = score_relation(
            relation=relation,
            retrieval_score=retrieval_score,
            query_type=query_type,
            weights=weights,
            rank=1,
        )

        assert score > 0
        assert "relation weight" in reason

    def test_chunk_scoring_vector(self):
        """Test chunk scoring from vector source"""
        chunk = {
            "content": "Apple Inc. was founded by Steve Jobs and Steve Wozniak.",
            "file_path": "/docs/apple.txt",
            "chunk_id": "chunk_123",
            "rerank_score": 0.9,
        }
        query_type = QueryType.FACTOID
        weights = {"vector": 0.4, "entity": 0.35, "relation": 0.25}

        score, reason = score_chunk(
            chunk=chunk,
            retrieval_score=0.8,
            query_type=query_type,
            weights=weights,
            source_type=EvidenceSource.VECTOR,
        )

        assert score > 0
        assert "source: vector" in reason

    def test_chunk_scoring_with_rerank(self):
        """Test that rerank score improves chunk score"""
        chunk_with_rerank = {
            "content": "Test content",
            "rerank_score": 0.95,
        }
        chunk_without_rerank = {
            "content": "Test content",
        }
        weights = {"vector": 0.4, "entity": 0.35, "relation": 0.25}

        score_with, _ = score_chunk(
            chunk_with_rerank, 0.7, QueryType.FACTOID, weights, EvidenceSource.VECTOR
        )
        score_without, _ = score_chunk(
            chunk_without_rerank, 0.7, QueryType.FACTOID, weights, EvidenceSource.VECTOR
        )

        assert score_with > score_without


class TestEvidenceItemCreation:
    """Test suite for evidence item creation"""

    def test_create_evidence_id(self):
        """Test evidence ID generation"""
        content = "This is a test content"
        id1 = create_evidence_id(content, EvidenceSource.VECTOR)
        id2 = create_evidence_id(content, EvidenceSource.VECTOR)
        id3 = create_evidence_id("Different content", EvidenceSource.VECTOR)

        assert id1 == id2
        assert id1 != id3
        assert id1.startswith("evi-vector-")

    def test_build_evidence_item_from_entity(self):
        """Test building evidence item from entity"""
        entity = {
            "entity_name": "Steve Jobs",
            "entity_type": "person",
            "description": "Co-founder of Apple Inc.",
            "rank": 15,
            "file_path": "/docs/biography.txt",
            "source_id": ["src_1", "src_2"],
        }
        weights = {"vector": 0.2, "entity": 0.5, "relation": 0.3}

        item = build_evidence_item_from_entity(
            entity=entity,
            retrieval_score=0.85,
            query_type=QueryType.FACTOID,
            weights=weights,
            rank=1,
        )

        assert item.source_type == EvidenceSource.ENTITY
        assert item.source_entity == "Steve Jobs"
        assert item.file_path == "/docs/biography.txt"
        assert item.score > 0
        assert "entity" in item.hit_reason

    def test_build_evidence_item_from_relation(self):
        """Test building evidence item from relation"""
        relation = {
            "src_tgt": ("Apple Inc.", "iPhone"),
            "src_id": "Apple Inc.",
            "tgt_id": "iPhone",
            "description": "Apple Inc. manufactures the iPhone",
            "keywords": "manufactures, produces",
            "weight": 5.0,
            "rank": 20,
        }
        weights = {"vector": 0.2, "entity": 0.3, "relation": 0.5}

        item = build_evidence_item_from_relation(
            relation=relation,
            retrieval_score=0.75,
            query_type=QueryType.ANALYTICAL,
            weights=weights,
            rank=1,
        )

        assert item.source_type == EvidenceSource.RELATION
        assert item.source_relation == ["Apple Inc.", "iPhone"]
        assert "relation" in item.hit_reason

    def test_build_evidence_item_from_chunk(self):
        """Test building evidence item from chunk"""
        chunk = {
            "content": "Steve Jobs co-founded Apple Inc. in 1976.",
            "chunk_id": "chunk_001",
            "file_path": "/docs/apple_history.txt",
            "tokens": 15,
            "rerank_score": 0.92,
        }
        weights = {"vector": 0.4, "entity": 0.35, "relation": 0.25}

        item = build_evidence_item_from_chunk(
            chunk=chunk,
            retrieval_score=0.82,
            query_type=QueryType.FACTOID,
            weights=weights,
            source_type=EvidenceSource.VECTOR,
            rank=3,
        )

        assert item.source_type == EvidenceSource.VECTOR
        assert item.chunk_id == "chunk_001"
        assert item.file_path == "/docs/apple_history.txt"
        assert item.rerank_score == 0.92
        assert item.retrieval_score == 0.82


class TestContentSimilarity:
    """Test suite for content similarity calculation"""

    def test_identical_content(self):
        """Test identical content has similarity 1.0"""
        text1 = "Apple Inc. was founded by Steve Jobs."
        text2 = "Apple Inc. was founded by Steve Jobs."

        similarity = compute_content_similarity(text1, text2)
        assert similarity == 1.0

    def test_similar_content(self):
        """Test similar content has high similarity"""
        text1 = "Apple Inc. was founded by Steve Jobs in 1976."
        text2 = "Apple Inc. was founded by Steve Jobs and Wozniak in 1976."

        similarity = compute_content_similarity(text1, text2)
        assert similarity > 0.5

    def test_different_content(self):
        """Test different content has low similarity"""
        text1 = "Apple Inc. was founded by Steve Jobs."
        text2 = "The weather is sunny today."

        similarity = compute_content_similarity(text1, text2)
        assert similarity < 0.5

    def test_empty_content(self):
        """Test empty content handling"""
        similarity = compute_content_similarity("", "test")
        assert similarity == 0.0

        similarity = compute_content_similarity("test", "")
        assert similarity == 0.0


class TestDeduplication:
    """Test suite for evidence deduplication"""

    def test_duplicate_detection(self):
        """Test that duplicate evidence items are detected"""
        config = RetrievalRerankConfig(
            enable_content_deduplication=True,
            content_similarity_threshold=0.8,
        )

        duplicate_content = "This is duplicate content that should be detected."

        item1 = EvidenceItem(
            evidence_id="evi-vector-1",
            source_type=EvidenceSource.VECTOR,
            content=duplicate_content,
            score=0.8,
            retrieval_score=0.8,
        )

        item2 = EvidenceItem(
            evidence_id="evi-entity-2",
            source_type=EvidenceSource.ENTITY,
            content=duplicate_content,
            score=0.7,
            retrieval_score=0.7,
        )

        evidence_trace = EvidenceTrace()
        evidence_trace.add_evidence(item1)
        evidence_trace.add_evidence(item2)

        deduplicated = deduplicate_evidence(
            evidence_list=[item1, item2],
            config=config,
            evidence_trace=evidence_trace,
        )

        assert len(deduplicated) == 1
        assert deduplicated[0].score == 0.8

    def test_deduplication_disabled(self):
        """Test when deduplication is disabled"""
        config = RetrievalRerankConfig(enable_content_deduplication=False)

        item1 = EvidenceItem(
            evidence_id="evi-1",
            source_type=EvidenceSource.VECTOR,
            content="Same content",
            score=0.8,
        )
        item2 = EvidenceItem(
            evidence_id="evi-2",
            source_type=EvidenceSource.ENTITY,
            content="Same content",
            score=0.7,
        )

        deduplicated = deduplicate_evidence(
            evidence_list=[item1, item2],
            config=config,
            evidence_trace=None,
        )

        assert len(deduplicated) == 2


class TestReranking:
    """Test suite for evidence reranking"""

    def test_score_based_reranking(self):
        """Test that items are reranked by score"""
        config = RetrievalRerankConfig(
            enable_source_diversity=False,
            min_score_threshold=0.0,
            max_final_items=10,
        )

        low_score = EvidenceItem(
            evidence_id="evi-low",
            source_type=EvidenceSource.VECTOR,
            content="Low score",
            score=0.3,
        )
        mid_score = EvidenceItem(
            evidence_id="evi-mid",
            source_type=EvidenceSource.VECTOR,
            content="Mid score",
            score=0.6,
        )
        high_score = EvidenceItem(
            evidence_id="evi-high",
            source_type=EvidenceSource.VECTOR,
            content="High score",
            score=0.9,
        )

        reranked = rerank_evidence(
            evidence_list=[low_score, mid_score, high_score],
            query_type=QueryType.FACTOID,
            config=config,
            evidence_trace=None,
        )

        assert reranked[0].score == 0.9
        assert reranked[1].score == 0.6
        assert reranked[2].score == 0.3

    def test_threshold_filtering(self):
        """Test that items below threshold are filtered"""
        config = RetrievalRerankConfig(
            enable_source_diversity=False,
            min_score_threshold=0.5,
            max_final_items=10,
        )

        evidence_items = [
            EvidenceItem(evidence_id="evi-1", source_type=EvidenceSource.VECTOR, content="1", score=0.9),
            EvidenceItem(evidence_id="evi-2", source_type=EvidenceSource.VECTOR, content="2", score=0.6),
            EvidenceItem(evidence_id="evi-3", source_type=EvidenceSource.VECTOR, content="3", score=0.4),
            EvidenceItem(evidence_id="evi-4", source_type=EvidenceSource.VECTOR, content="4", score=0.3),
        ]

        reranked = rerank_evidence(
            evidence_list=evidence_items,
            query_type=QueryType.FACTOID,
            config=config,
            evidence_trace=None,
        )

        assert len(reranked) == 2
        assert all(item.score >= 0.5 for item in reranked)

    def test_max_final_items_limit(self):
        """Test that max_final_items limits the results"""
        config = RetrievalRerankConfig(
            enable_source_diversity=False,
            min_score_threshold=0.0,
            max_final_items=3,
        )

        evidence_items = [
            EvidenceItem(evidence_id=f"evi-{i}", source_type=EvidenceSource.VECTOR, content=f"{i}", score=1.0 - i * 0.1)
            for i in range(10)
        ]

        reranked = rerank_evidence(
            evidence_list=evidence_items,
            query_type=QueryType.FACTOID,
            config=config,
            evidence_trace=None,
        )

        assert len(reranked) == 3

    def test_source_diversity(self):
        """Test source diversity encourages different sources"""
        config = RetrievalRerankConfig(
            enable_source_diversity=True,
            diversity_penalty=0.3,
            min_score_threshold=0.0,
            max_final_items=5,
        )

        evidence_items = []
        for i in range(5):
            evidence_items.append(EvidenceItem(
                evidence_id=f"evi-vec-{i}",
                source_type=EvidenceSource.VECTOR,
                content=f"vector-{i}",
                score=0.9 - i * 0.02,
            ))
        for i in range(5):
            evidence_items.append(EvidenceItem(
                evidence_id=f"evi-ent-{i}",
                source_type=EvidenceSource.ENTITY,
                content=f"entity-{i}",
                score=0.8 - i * 0.02,
            ))

        reranked = rerank_evidence(
            evidence_list=evidence_items,
            query_type=QueryType.FACTOID,
            config=config,
            evidence_trace=None,
        )

        sources = [item.source_type for item in reranked]
        assert EvidenceSource.VECTOR in sources
        assert EvidenceSource.ENTITY in sources


class TestEvidenceTracing:
    """Test suite for evidence tracing"""

    def test_evidence_trace_creation(self):
        """Test creating and populating evidence trace"""
        trace = EvidenceTrace(
            query_type=QueryType.FACTOID,
            query_type_confidence=0.85,
            retrieval_weights_used={"vector": 0.2, "entity": 0.5, "relation": 0.3},
        )

        item1 = EvidenceItem(
            evidence_id="evi-1",
            source_type=EvidenceSource.VECTOR,
            content="Test content 1",
            score=0.9,
        )
        item2 = EvidenceItem(
            evidence_id="evi-2",
            source_type=EvidenceSource.ENTITY,
            content="Test content 2",
            score=0.8,
        )

        trace.add_evidence(item1)
        trace.add_evidence(item2)

        assert len(trace.all_evidence) == 2
        assert trace.source_distribution["vector"] == 1
        assert trace.source_distribution["entity"] == 1

    def test_mark_kept_and_discarded(self):
        """Test marking items as kept or discarded"""
        trace = EvidenceTrace()

        item1 = EvidenceItem(evidence_id="evi-1", source_type=EvidenceSource.VECTOR, content="1", score=0.9)
        item2 = EvidenceItem(evidence_id="evi-2", source_type=EvidenceSource.VECTOR, content="2", score=0.4)

        trace.add_evidence(item1)
        trace.add_evidence(item2)

        trace.mark_kept(item1)
        trace.mark_discarded(item2, DiscardReason.LOW_SCORE, "Score too low")

        assert len(trace.kept_evidence) == 1
        assert len(trace.discarded_evidence) == 1
        assert trace.discard_statistics["low_score"] == 1
        assert item2.discard_reason == DiscardReason.LOW_SCORE

    def test_get_summary(self):
        """Test getting trace summary"""
        trace = EvidenceTrace(
            query_type=QueryType.SEMANTIC,
            query_type_confidence=0.75,
            retrieval_weights_used={"vector": 0.6, "entity": 0.25, "relation": 0.15},
        )

        summary = trace.get_summary()

        assert summary["query_type"] == "semantic"
        assert summary["query_type_confidence"] == 0.75
        assert "retrieval_weights_used" in summary
        assert "total_evidence_count" in summary


class TestSerialization:
    """Test suite for evidence serialization"""

    def test_evidence_to_dict(self):
        """Test converting EvidenceItem to dictionary"""
        item = EvidenceItem(
            evidence_id="evi-test-123",
            source_type=EvidenceSource.VECTOR,
            content="Test content for serialization",
            score=0.85,
            retrieval_score=0.8,
            rerank_score=0.9,
            chunk_id="chunk_001",
            file_path="/docs/test.txt",
            hit_reason="Vector similarity match",
            is_discarded=False,
        )

        item_dict = evidence_to_dict(item)

        assert item_dict["evidence_id"] == "evi-test-123"
        assert item_dict["source_type"] == "vector"
        assert item_dict["score"] == 0.85
        assert item_dict["chunk_id"] == "chunk_001"
        assert item_dict["is_discarded"] is False

    def test_trace_to_dict(self):
        """Test converting EvidenceTrace to dictionary"""
        trace = EvidenceTrace(
            query_type=QueryType.FACTOID,
            query_type_confidence=0.9,
            retrieval_weights_used={"vector": 0.15, "entity": 0.5, "relation": 0.35},
        )

        item1 = EvidenceItem(
            evidence_id="evi-1",
            source_type=EvidenceSource.ENTITY,
            content="Test 1",
            score=0.9,
        )
        item2 = EvidenceItem(
            evidence_id="evi-2",
            source_type=EvidenceSource.VECTOR,
            content="Test 2",
            score=0.8,
            is_discarded=True,
            discard_reason=DiscardReason.DUPLICATE,
        )

        trace.add_evidence(item1)
        trace.add_evidence(item2)
        trace.mark_kept(item1)
        trace.mark_discarded(item2, DiscardReason.DUPLICATE, "Duplicate")

        trace_dict = trace_to_dict(trace)

        assert trace_dict["query_type"] == "factoid"
        assert trace_dict["query_type_confidence"] == 0.9
        assert len(trace_dict["all_evidence"]) == 2
        assert len(trace_dict["kept_evidence"]) == 1
        assert len(trace_dict["discarded_evidence"]) == 1
        assert "summary" in trace_dict


class TestAdaptiveRetrievalReranker:
    """Test suite for the main AdaptiveRetrievalReranker class"""

    def test_reranker_initialization(self):
        """Test reranker initialization with default config"""
        reranker = AdaptiveRetrievalReranker()

        assert reranker.config is not None
        assert reranker.config.enable_adaptive_weights is True
        assert reranker.config.enable_content_deduplication is True

    def test_reranker_custom_config(self):
        """Test reranker with custom configuration"""
        config = RetrievalRerankConfig(
            enable_adaptive_weights=False,
            min_score_threshold=0.3,
            max_final_items=25,
        )
        reranker = AdaptiveRetrievalReranker(config)

        assert reranker.config.enable_adaptive_weights is False
        assert reranker.config.min_score_threshold == 0.3
        assert reranker.config.max_final_items == 25

    def test_classify_query(self):
        """Test query classification via reranker"""
        reranker = AdaptiveRetrievalReranker()
        reranker.start()

        query_type, confidence, weights = reranker.classify_query(
            query="Who is the CEO of Apple?",
            hl_keywords=[],
            ll_keywords=["CEO", "Apple"],
        )

        assert query_type is not None
        assert confidence > 0.0
        assert "vector" in weights
        assert "entity" in weights
        assert "relation" in weights

    def test_create_evidence_trace(self):
        """Test creating evidence trace via reranker"""
        reranker = AdaptiveRetrievalReranker()
        reranker.start()

        trace = reranker.create_evidence_trace(
            query_type=QueryType.FACTOID,
            confidence=0.85,
            weights={"vector": 0.2, "entity": 0.5, "relation": 0.3},
        )

        assert trace.query_type == QueryType.FACTOID
        assert trace.query_type_confidence == 0.85
        assert trace.retrieval_weights_used["entity"] == 0.5


@pytest.mark.offline
class TestIntegration:
    """Integration tests for retrieval reranking"""

    @pytest.mark.asyncio
    async def test_full_retrieval_rerank_workflow(self):
        """Test the complete retrieval rerank workflow"""
        config = RetrievalRerankConfig(
            enable_adaptive_weights=True,
            enable_content_deduplication=True,
            enable_evidence_tracing=True,
            min_score_threshold=0.1,
        )

        reranker = AdaptiveRetrievalReranker(config)
        reranker.start()

        query = "What is Apple Inc. known for?"
        query_type, confidence, weights = reranker.classify_query(
            query=query,
            hl_keywords=["Apple Inc."],
            ll_keywords=["known for", "famous"],
        )

        trace = reranker.create_evidence_trace(
            query_type=query_type,
            confidence=confidence,
            weights=weights,
        )

        entities = [
            {
                "entity_name": "Apple Inc.",
                "entity_type": "organization",
                "description": "A multinational technology company",
                "rank": 10,
            }
        ]

        for i, entity in enumerate(entities):
            item = build_evidence_item_from_entity(
                entity=entity,
                retrieval_score=0.85,
                query_type=query_type,
                weights=weights,
                rank=i + 1,
            )
            trace.add_evidence(item)

        vector_chunks = [
            {
                "content": "Apple Inc. is known for the iPhone, iPad, and Mac computers.",
                "chunk_id": "chunk_1",
                "file_path": "/docs/apple_products.txt",
            },
            {
                "content": "Apple Inc. is known for the iPhone, iPad, and Mac computers.",
                "chunk_id": "chunk_2",
                "file_path": "/docs/apple_products_duplicate.txt",
            },
        ]

        for i, chunk in enumerate(vector_chunks):
            item = build_evidence_item_from_chunk(
                chunk=chunk,
                retrieval_score=0.8 - i * 0.05,
                query_type=query_type,
                weights=weights,
                source_type=EvidenceSource.VECTOR,
                rank=i + 1,
            )
            trace.add_evidence(item)

        all_evidence = list(trace.all_evidence)

        deduplicated = deduplicate_evidence(
            evidence_list=all_evidence,
            config=config,
            evidence_trace=trace,
        )

        final_evidence = rerank_evidence(
            evidence_list=deduplicated,
            query_type=query_type,
            config=config,
            evidence_trace=trace,
        )

        reranker.finalize_trace(trace, final_evidence)

        summary = trace.get_summary()

        assert summary["total_evidence_count"] == 3
        assert summary["kept_evidence_count"] == 2
        assert summary["discarded_evidence_count"] == 1
        assert "duplicate" in summary["discard_statistics"]

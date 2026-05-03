from __future__ import annotations

from enum import Enum
from datetime import datetime
from typing import Any, Optional, List, Dict, Union
from pydantic import BaseModel, Field


class QueryType(str, Enum):
    FACTOID = "factoid"
    COMPARATIVE = "comparative"
    ANALYTICAL = "analytical"
    OPEN_ENDED = "open_ended"
    SEMANTIC = "semantic"
    KEYWORD_BASED = "keyword_based"


class EvidenceSource(str, Enum):
    VECTOR = "vector"
    ENTITY = "entity"
    RELATION = "relation"
    NAIVE = "naive"
    MIXED = "mixed"


class DiscardReason(str, Enum):
    LOW_SCORE = "low_score"
    DUPLICATE = "duplicate"
    TOKEN_LIMIT = "token_limit"
    IRRELEVANT = "irrelevant"
    THRESHOLD = "threshold"


class EvidenceItem(BaseModel):
    evidence_id: str
    source_type: EvidenceSource
    content: str
    score: float = 0.0
    retrieval_score: Optional[float] = None
    rerank_score: Optional[float] = None
    weight_score: Optional[float] = None

    source_entity: Optional[str] = None
    source_relation: Optional[List[str]] = None
    chunk_id: Optional[str] = None
    file_path: Optional[str] = None

    hit_reason: str = ""
    query_type_contribution: Dict[str, float] = Field(default_factory=dict)

    is_discarded: bool = False
    discard_reason: Optional[DiscardReason] = None
    discard_detail: str = ""

    created_at: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True
        use_enum_values = False


class RetrievalRerankConfig(BaseModel):
    enable_adaptive_weights: bool = True
    enable_content_deduplication: bool = True
    enable_evidence_tracing: bool = True

    vector_weight: float = 0.4
    entity_weight: float = 0.35
    relation_weight: float = 0.25

    factoid_entity_weight: float = 0.5
    factoid_relation_weight: float = 0.35
    factoid_vector_weight: float = 0.15

    analytical_entity_weight: float = 0.3
    analytical_relation_weight: float = 0.4
    analytical_vector_weight: float = 0.3

    semantic_vector_weight: float = 0.6
    semantic_entity_weight: float = 0.25
    semantic_relation_weight: float = 0.15

    min_score_threshold: float = 0.1
    content_similarity_threshold: float = 0.85

    max_retrieved_items: int = 200
    max_final_items: int = 50

    enable_source_diversity: bool = True
    diversity_penalty: float = 0.1

    class Config:
        arbitrary_types_allowed = True


class EvidenceTrace(BaseModel):
    query_type: Optional[QueryType] = None
    query_type_confidence: float = 0.0

    retrieval_weights_used: Dict[str, float] = Field(default_factory=dict)

    all_evidence: List[EvidenceItem] = Field(default_factory=list)
    kept_evidence: List[EvidenceItem] = Field(default_factory=list)
    discarded_evidence: List[EvidenceItem] = Field(default_factory=list)

    final_context_order: List[str] = Field(default_factory=list)

    source_distribution: Dict[str, int] = Field(default_factory=dict)
    discard_statistics: Dict[str, int] = Field(default_factory=dict)

    created_at: datetime = Field(default_factory=datetime.now)
    total_time_ms: float = 0.0

    class Config:
        arbitrary_types_allowed = True
        use_enum_values = False

    def add_evidence(self, item: EvidenceItem) -> None:
        self.all_evidence.append(item)
        source_key = item.source_type.value
        self.source_distribution[source_key] = self.source_distribution.get(source_key, 0) + 1

    def mark_kept(self, item: EvidenceItem) -> None:
        if item not in self.kept_evidence:
            self.kept_evidence.append(item)
            item.is_discarded = False

    def mark_discarded(self, item: EvidenceItem, reason: DiscardReason, detail: str = "") -> None:
        if item not in self.discarded_evidence:
            self.discarded_evidence.append(item)
            item.is_discarded = True
            item.discard_reason = reason
            item.discard_detail = detail
            reason_key = reason.value
            self.discard_statistics[reason_key] = self.discard_statistics.get(reason_key, 0) + 1

    def get_summary(self) -> Dict[str, Any]:
        return {
            "query_type": self.query_type.value if self.query_type else None,
            "query_type_confidence": self.query_type_confidence,
            "retrieval_weights_used": self.retrieval_weights_used,
            "total_evidence_count": len(self.all_evidence),
            "kept_evidence_count": len(self.kept_evidence),
            "discarded_evidence_count": len(self.discarded_evidence),
            "source_distribution": dict(self.source_distribution),
            "discard_statistics": dict(self.discard_statistics),
            "total_time_ms": self.total_time_ms,
        }


class GPTKeywordExtractionFormat(BaseModel):
    high_level_keywords: List[str]
    low_level_keywords: List[str]


class KnowledgeGraphNode(BaseModel):
    id: str
    labels: List[str]
    properties: Dict[str, Any]


class KnowledgeGraphEdge(BaseModel):
    id: str
    type: Optional[str]
    source: str
    target: str
    properties: Dict[str, Any]


class KnowledgeGraph(BaseModel):
    nodes: List[KnowledgeGraphNode] = []
    edges: List[KnowledgeGraphEdge] = []
    is_truncated: bool = False

"""Tests for incremental indexing and evidence tracing functionality."""
from __future__ import annotations

import hashlib
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from lightrag.base import (
    ChunkManifest,
    DocumentManifest,
    ChunkChangeInfo,
    ChunkChangeType,
    ChunkEvidence,
    EntityEvidence,
    RelationEvidence,
    GraphPath,
    EvidenceTrace,
    IncrementalIndexResult,
)
from lightrag.constants import (
    DEFAULT_ENABLE_INCREMENTAL_INDEXING,
    DEFAULT_ENABLE_EVIDENCE_TRACE,
    DEFAULT_CLEANUP_ORPHAN_ENTITIES,
    DEFAULT_CLEANUP_ORPHAN_RELATIONS,
    RELATION_KEY_SEPARATOR,
)


# ============================================================================
# Test Helpers
# ============================================================================


def compute_content_hash(content: str) -> str:
    """Compute MD5 hash of content for change detection."""
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def make_relation_key(src: str, tgt: str) -> str:
    """Create a normalized relation key from source and target entity names."""
    sorted_pair = sorted([src, tgt])
    return f"{sorted_pair[0]}{RELATION_KEY_SEPARATOR}{sorted_pair[1]}"


# ============================================================================
# Manifest Data Class Tests
# ============================================================================


@pytest.mark.offline
class TestChunkManifest:
    """Tests for ChunkManifest data class."""

    def test_create_with_defaults(self):
        """Test creating a ChunkManifest with default values."""
        manifest = ChunkManifest(
            chunk_id="chunk-123",
            doc_id="doc-456",
            content_hash="abc123",
            token_count=100,
            chunk_order_index=0,
            embedding_id="chunk-123",
        )

        assert manifest.chunk_id == "chunk-123"
        assert manifest.doc_id == "doc-456"
        assert manifest.content_hash == "abc123"
        assert manifest.token_count == 100
        assert manifest.chunk_order_index == 0
        assert manifest.embedding_id == "chunk-123"
        assert manifest.entity_names == []
        assert manifest.relation_keys == []
        assert manifest.version == 1

    def test_to_dict_and_from_dict(self):
        """Test serialization and deserialization."""
        manifest = ChunkManifest(
            chunk_id="chunk-123",
            doc_id="doc-456",
            content_hash="abc123",
            token_count=100,
            chunk_order_index=0,
            embedding_id="chunk-123",
            entity_names=["EntityA", "EntityB"],
            relation_keys=["EntityA|EntityB"],
            created_at="2024-01-01T00:00:00",
            updated_at="2024-01-01T01:00:00",
            version=2,
            file_path="/path/to/doc.txt",
        )

        data = manifest.to_dict()
        assert data["chunk_id"] == "chunk-123"
        assert data["entity_names"] == ["EntityA", "EntityB"]
        assert data["version"] == 2

        restored = ChunkManifest.from_dict(data)
        assert restored.chunk_id == manifest.chunk_id
        assert restored.entity_names == manifest.entity_names
        assert restored.version == manifest.version


@pytest.mark.offline
class TestDocumentManifest:
    """Tests for DocumentManifest data class."""

    def test_create_with_defaults(self):
        """Test creating a DocumentManifest with default values."""
        manifest = DocumentManifest(
            doc_id="doc-456",
            content_hash="def456",
            chunk_ids=["chunk-1", "chunk-2"],
            chunks_count=2,
            created_at="2024-01-01T00:00:00",
            updated_at="2024-01-01T00:00:00",
            version=1,
        )

        assert manifest.doc_id == "doc-456"
        assert manifest.content_hash == "def456"
        assert manifest.chunk_ids == ["chunk-1", "chunk-2"]
        assert manifest.chunks_count == 2
        assert manifest.entity_names == []
        assert manifest.relation_keys == []

    def test_to_dict_and_from_dict(self):
        """Test serialization and deserialization."""
        manifest = DocumentManifest(
            doc_id="doc-456",
            content_hash="def456",
            chunk_ids=["chunk-1", "chunk-2"],
            chunks_count=2,
            entity_names=["EntityA", "EntityB"],
            relation_keys=["EntityA|EntityB"],
            created_at="2024-01-01T00:00:00",
            updated_at="2024-01-01T01:00:00",
            version=3,
            file_path="/path/to/doc.txt",
            content_length=1000,
        )

        data = manifest.to_dict()
        assert data["doc_id"] == "doc-456"
        assert data["entity_names"] == ["EntityA", "EntityB"]
        assert data["version"] == 3

        restored = DocumentManifest.from_dict(data)
        assert restored.doc_id == manifest.doc_id
        assert restored.entity_names == manifest.entity_names
        assert restored.version == manifest.version


@pytest.mark.offline
class TestChunkChangeInfo:
    """Tests for ChunkChangeInfo data class."""

    def test_change_types(self):
        """Test all change types."""
        new_change = ChunkChangeInfo(
            chunk_id="chunk-new",
            change_type=ChunkChangeType.NEW,
            new_hash="abc123",
        )
        assert new_change.change_type == ChunkChangeType.NEW

        modified_change = ChunkChangeInfo(
            chunk_id="chunk-mod",
            change_type=ChunkChangeType.MODIFIED,
            old_hash="old",
            new_hash="new",
        )
        assert modified_change.change_type == ChunkChangeType.MODIFIED

        deleted_change = ChunkChangeInfo(
            chunk_id="chunk-del",
            change_type=ChunkChangeType.DELETED,
            old_hash="old",
        )
        assert deleted_change.change_type == ChunkChangeType.DELETED

        unchanged_change = ChunkChangeInfo(
            chunk_id="chunk-same",
            change_type=ChunkChangeType.UNCHANGED,
            old_hash="same",
            new_hash="same",
        )
        assert unchanged_change.change_type == ChunkChangeType.UNCHANGED


@pytest.mark.offline
class TestEvidenceTrace:
    """Tests for EvidenceTrace data class."""

    def test_create_empty(self):
        """Test creating an empty EvidenceTrace."""
        trace = EvidenceTrace(
            query="What is LightRAG?",
            query_mode="hybrid",
        )

        assert trace.query == "What is LightRAG?"
        assert trace.query_mode == "hybrid"
        assert trace.chunks == []
        assert trace.entities == []
        assert trace.relations == []
        assert trace.graph_paths == []
        assert trace.reference_sources == []

    def test_create_with_data(self):
        """Test creating an EvidenceTrace with data."""
        chunk_evidence = ChunkEvidence(
            chunk_id="chunk-1",
            score=0.95,
            content_preview="LightRAG is a graph-based RAG system...",
            doc_id="doc-1",
            file_path="/path/to/doc.txt",
            chunk_order_index=0,
        )

        entity_evidence = EntityEvidence(
            entity_name="LightRAG",
            score=0.9,
            description="A graph-based RAG system",
            entity_type="Software",
            source_chunk_ids=["chunk-1"],
            file_paths=["/path/to/doc.txt"],
        )

        relation_evidence = RelationEvidence(
            src_entity="LightRAG",
            tgt_entity="GraphRAG",
            score=0.85,
            description="LightRAG is inspired by GraphRAG",
            keywords=["inspired", "based on"],
            source_chunk_ids=["chunk-1"],
            weight=1.0,
        )

        graph_path = GraphPath(
            path=["LightRAG", "uses", "GraphRAG"],
            total_score=0.9,
            supporting_chunk_ids=["chunk-1"],
            depth=2,
        )

        trace = EvidenceTrace(
            query="What is LightRAG?",
            query_mode="hybrid",
            chunks=[chunk_evidence],
            entities=[entity_evidence],
            relations=[relation_evidence],
            graph_paths=[graph_path],
            reference_sources=[{"reference_id": 1, "file_path": "/path/to/doc.txt"}],
            generated_at="2024-01-01T00:00:00",
            latency_ms=150.5,
        )

        assert len(trace.chunks) == 1
        assert len(trace.entities) == 1
        assert len(trace.relations) == 1
        assert len(trace.graph_paths) == 1
        assert trace.latency_ms == 150.5

    def test_to_dict(self):
        """Test to_dict method."""
        chunk_evidence = ChunkEvidence(
            chunk_id="chunk-1",
            score=0.95,
            content_preview="test content",
            doc_id="doc-1",
            file_path="/path/to/doc.txt",
            chunk_order_index=0,
        )

        trace = EvidenceTrace(
            query="test query",
            query_mode="naive",
            chunks=[chunk_evidence],
            reference_sources=[{"reference_id": 1, "file_path": "/path/to/doc.txt"}],
        )

        data = trace.to_dict()
        assert data["query"] == "test query"
        assert data["query_mode"] == "naive"
        assert len(data["chunks"]) == 1
        assert data["chunks"][0]["chunk_id"] == "chunk-1"
        assert len(data["reference_sources"]) == 1


# ============================================================================
# Incremental Module Function Tests
# ============================================================================


@pytest.mark.offline
class TestContentHash:
    """Tests for content hash computation."""

    def test_same_content_same_hash(self):
        """Test that same content produces same hash."""
        content = "Hello, World!"
        hash1 = compute_content_hash(content)
        hash2 = compute_content_hash(content)

        assert hash1 == hash2
        assert len(hash1) == 32  # MD5 hash is 32 hex chars

    def test_different_content_different_hash(self):
        """Test that different content produces different hash."""
        content1 = "Hello, World!"
        content2 = "Hello, Universe!"

        hash1 = compute_content_hash(content1)
        hash2 = compute_content_hash(content2)

        assert hash1 != hash2

    def test_empty_content(self):
        """Test empty content hash."""
        hash_empty = compute_content_hash("")
        assert len(hash_empty) == 32


@pytest.mark.offline
class TestRelationKey:
    """Tests for relation key creation and parsing."""

    def test_make_relation_key_normalized(self):
        """Test that relation key is normalized (order-independent)."""
        key1 = make_relation_key("A", "B")
        key2 = make_relation_key("B", "A")

        assert key1 == key2
        assert RELATION_KEY_SEPARATOR in key1


# ============================================================================
# Mock Storage Tests
# ============================================================================


class MockKVStorage:
    """Mock KV storage for testing."""

    def __init__(self):
        self._data: Dict[str, Any] = {}

    async def get_by_id(self, id: str) -> Optional[Dict[str, Any]]:
        return self._data.get(id)

    async def get_by_ids(self, ids: List[str]) -> List[Optional[Dict[str, Any]]]:
        return [self._data.get(id) for id in ids]

    async def upsert(self, data: Dict[str, Any]) -> None:
        self._data.update(data)

    async def delete(self, ids: List[str]) -> None:
        for id in ids:
            if id in self._data:
                del self._data[id]


@pytest.mark.offline
class TestManifestStorage:
    """Tests for manifest storage operations."""

    @pytest.mark.asyncio
    async def test_create_and_get_document_manifest(self):
        """Test creating and retrieving a document manifest."""
        from lightrag.incremental import (
            create_document_manifest,
            get_document_manifest,
        )

        storage = MockKVStorage()

        manifest = await create_document_manifest(
            doc_manifest_storage=storage,
            doc_id="doc-1",
            content="This is a test document.",
            chunk_ids=["chunk-1", "chunk-2"],
            file_path="/path/to/test.txt",
        )

        assert manifest.doc_id == "doc-1"
        assert manifest.chunks_count == 2

        retrieved = await get_document_manifest(storage, "doc-1")
        assert retrieved is not None
        assert retrieved.doc_id == "doc-1"
        assert retrieved.chunk_ids == ["chunk-1", "chunk-2"]

    @pytest.mark.asyncio
    async def test_create_and_get_chunk_manifest(self):
        """Test creating and retrieving a chunk manifest."""
        from lightrag.incremental import (
            create_chunk_manifest,
            get_chunk_manifest,
            update_chunk_manifest_entities_relations,
        )

        storage = MockKVStorage()

        manifest = await create_chunk_manifest(
            chunk_manifest_storage=storage,
            chunk_id="chunk-1",
            doc_id="doc-1",
            content="This is chunk content.",
            token_count=50,
            chunk_order_index=0,
            file_path="/path/to/test.txt",
        )

        assert manifest.chunk_id == "chunk-1"
        assert manifest.doc_id == "doc-1"
        assert manifest.entity_names == []

        updated = await update_chunk_manifest_entities_relations(
            chunk_manifest_storage=storage,
            chunk_id="chunk-1",
            entity_names=["EntityA", "EntityB"],
            relation_keys=["EntityA|EntityB"],
        )

        assert updated is not None
        assert updated.entity_names == ["EntityA", "EntityB"]
        assert updated.relation_keys == ["EntityA|EntityB"]
        assert updated.version == 2

        retrieved = await get_chunk_manifest(storage, "chunk-1")
        assert retrieved is not None
        assert retrieved.entity_names == ["EntityA", "EntityB"]

    @pytest.mark.asyncio
    async def test_get_nonexistent_manifest(self):
        """Test retrieving a non-existent manifest."""
        from lightrag.incremental import get_document_manifest, get_chunk_manifest

        storage = MockKVStorage()

        doc_manifest = await get_document_manifest(storage, "nonexistent")
        assert doc_manifest is None

        chunk_manifest = await get_chunk_manifest(storage, "nonexistent")
        assert chunk_manifest is None


# ============================================================================
# ManifestTransaction Tests
# ============================================================================


@pytest.mark.offline
class TestManifestTransaction:
    """Tests for ManifestTransaction context manager."""

    @pytest.mark.asyncio
    async def test_transaction_commit(self):
        """Test successful transaction commit."""
        from lightrag.incremental import (
            ManifestTransaction,
            create_document_manifest,
            create_chunk_manifest,
        )

        doc_storage = MockKVStorage()
        chunk_storage = MockKVStorage()

        await create_document_manifest(
            doc_manifest_storage=doc_storage,
            doc_id="doc-1",
            content="Original content",
            chunk_ids=["chunk-old"],
            file_path="/path/to/test.txt",
        )

        await create_chunk_manifest(
            chunk_manifest_storage=chunk_storage,
            chunk_id="chunk-old",
            doc_id="doc-1",
            content="Old chunk",
            token_count=10,
            chunk_order_index=0,
        )

        async with ManifestTransaction(
            doc_manifest_storage=doc_storage,
            chunk_manifest_storage=chunk_storage,
            doc_id="doc-1",
        ) as tx:
            new_chunk_manifest = await create_chunk_manifest(
                chunk_manifest_storage=chunk_storage,
                chunk_id="chunk-new",
                doc_id="doc-1",
                content="New chunk",
                token_count=20,
                chunk_order_index=0,
            )
            await tx.save_chunk_manifest("chunk-new", new_chunk_manifest, is_new=True)

            await tx.delete_chunk_manifest("chunk-old")

            new_doc_manifest = await create_document_manifest(
                doc_manifest_storage=doc_storage,
                doc_id="doc-1",
                content="Updated content",
                chunk_ids=["chunk-new"],
                file_path="/path/to/test.txt",
            )
            await tx.save_doc_manifest(new_doc_manifest)

            await tx.commit()

        from lightrag.incremental import get_chunk_manifest

        old_chunk = await get_chunk_manifest(chunk_storage, "chunk-old")
        assert old_chunk is None

        new_chunk = await get_chunk_manifest(chunk_storage, "chunk-new")
        assert new_chunk is not None

    @pytest.mark.asyncio
    async def test_transaction_rollback_on_error(self):
        """Test transaction rollback when error occurs."""
        from lightrag.incremental import (
            ManifestTransaction,
            create_document_manifest,
            create_chunk_manifest,
            get_document_manifest,
            get_chunk_manifest,
        )

        doc_storage = MockKVStorage()
        chunk_storage = MockKVStorage()

        original_doc_manifest = await create_document_manifest(
            doc_manifest_storage=doc_storage,
            doc_id="doc-1",
            content="Original content",
            chunk_ids=["chunk-original"],
            file_path="/path/to/test.txt",
        )

        original_chunk_manifest = await create_chunk_manifest(
            chunk_manifest_storage=chunk_storage,
            chunk_id="chunk-original",
            doc_id="doc-1",
            content="Original chunk",
            token_count=10,
            chunk_order_index=0,
        )

        with pytest.raises(Exception):
            async with ManifestTransaction(
                doc_manifest_storage=doc_storage,
                chunk_manifest_storage=chunk_storage,
                doc_id="doc-1",
            ) as tx:
                modified_doc_manifest = await create_document_manifest(
                    doc_manifest_storage=doc_storage,
                    doc_id="doc-1",
                    content="Modified content",
                    chunk_ids=["chunk-modified"],
                    file_path="/path/to/modified.txt",
                )
                await tx.save_doc_manifest(modified_doc_manifest)

                raise Exception("Simulated error during transaction")

        doc_after = await get_document_manifest(doc_storage, "doc-1")
        assert doc_after is not None
        assert doc_after.content_hash == original_doc_manifest.content_hash
        assert doc_after.chunk_ids == original_doc_manifest.chunk_ids

        chunk_after = await get_chunk_manifest(chunk_storage, "chunk-original")
        assert chunk_after is not None
        assert chunk_after.content_hash == original_chunk_manifest.content_hash


# ============================================================================
# Build Evidence Trace Tests
# ============================================================================


@pytest.mark.offline
class TestBuildEvidenceTrace:
    """Tests for build_evidence_trace function."""

    def test_build_from_empty_data(self):
        """Test building evidence trace from empty data."""
        from lightrag.incremental import build_evidence_trace

        trace = build_evidence_trace(
            query="test query",
            query_mode="naive",
            retrieved_chunks=[],
            retrieved_entities=[],
            retrieved_relations=[],
            graph_paths=[],
            reference_sources=[],
        )

        assert trace.query == "test query"
        assert trace.query_mode == "naive"
        assert trace.chunks == []
        assert trace.entities == []
        assert trace.relations == []

    def test_build_with_chunk_data(self):
        """Test building evidence trace with chunk data."""
        from lightrag.incremental import build_evidence_trace

        chunks = [
            {
                "chunk_id": "chunk-1",
                "content": "This is a test chunk content.",
                "full_doc_id": "doc-1",
                "file_path": "/path/to/doc.txt",
                "chunk_order_index": 0,
                "score": 0.95,
            }
        ]

        trace = build_evidence_trace(
            query="test query",
            query_mode="naive",
            retrieved_chunks=chunks,
            retrieved_entities=[],
            retrieved_relations=[],
            graph_paths=[],
            reference_sources=[],
        )

        assert len(trace.chunks) == 1
        assert trace.chunks[0].chunk_id == "chunk-1"
        assert trace.chunks[0].score == 0.95
        assert "test chunk" in trace.chunks[0].content_preview

    def test_build_with_entity_data(self):
        """Test building evidence trace with entity data."""
        from lightrag.incremental import build_evidence_trace

        entities = [
            {
                "entity_name": "TestEntity",
                "score": 0.9,
                "description": "A test entity",
                "entity_type": "Concept",
                "source_chunk_ids": ["chunk-1"],
                "file_paths": ["/path/to/doc.txt"],
            }
        ]

        trace = build_evidence_trace(
            query="test query",
            query_mode="hybrid",
            retrieved_chunks=[],
            retrieved_entities=entities,
            retrieved_relations=[],
            graph_paths=[],
            reference_sources=[],
        )

        assert len(trace.entities) == 1
        assert trace.entities[0].entity_name == "TestEntity"
        assert trace.entities[0].score == 0.9

    def test_build_with_relation_data(self):
        """Test building evidence trace with relation data."""
        from lightrag.incremental import build_evidence_trace

        relations = [
            {
                "src_id": "EntityA",
                "tgt_id": "EntityB",
                "score": 0.85,
                "description": "EntityA relates to EntityB",
                "keywords": ["relates", "connected"],
                "source_chunk_ids": ["chunk-1"],
                "weight": 1.0,
            }
        ]

        trace = build_evidence_trace(
            query="test query",
            query_mode="hybrid",
            retrieved_chunks=[],
            retrieved_entities=[],
            retrieved_relations=relations,
            graph_paths=[],
            reference_sources=[],
        )

        assert len(trace.relations) == 1
        assert trace.relations[0].src_entity == "EntityA"
        assert trace.relations[0].tgt_entity == "EntityB"
        assert trace.relations[0].score == 0.85


# ============================================================================
# Detect Changes Tests
# ============================================================================


@pytest.mark.offline
class TestDetectChanges:
    """Tests for detect_changes function."""

    @pytest.mark.asyncio
    async def test_detect_new_document(self):
        """Test detecting changes for a new document (no existing manifest)."""
        from lightrag.incremental import detect_changes

        doc_storage = MockKVStorage()
        chunk_storage = MockKVStorage()

        new_content = "This is a new document."
        new_chunks = [
            {"content": "This is a new document.", "tokens": 8}
        ]

        changes, old_manifest = await detect_changes(
            doc_manifest_storage=doc_storage,
            chunk_manifest_storage=chunk_storage,
            doc_id="new-doc",
            new_content=new_content,
            new_chunks=new_chunks,
        )

        assert old_manifest is None
        assert len(changes) == 1
        assert changes[0].change_type == ChunkChangeType.NEW

    @pytest.mark.asyncio
    async def test_detect_unchanged_document(self):
        """Test detecting that document is unchanged."""
        from lightrag.incremental import (
            detect_changes,
            create_document_manifest,
            create_chunk_manifest,
            compute_content_hash,
        )

        doc_storage = MockKVStorage()
        chunk_storage = MockKVStorage()

        content = "This is a test document."
        chunk_content = "This is a test document."

        chunk_hash = compute_content_hash(chunk_content)
        doc_hash = compute_content_hash(content)

        await create_document_manifest(
            doc_manifest_storage=doc_storage,
            doc_id="doc-1",
            content=content,
            chunk_ids=["chunk-test"],
            file_path="/path/to/test.txt",
        )

        await create_chunk_manifest(
            chunk_manifest_storage=chunk_storage,
            chunk_id="chunk-test",
            doc_id="doc-1",
            content=chunk_content,
            token_count=8,
            chunk_order_index=0,
        )

        new_chunks = [
            {"content": chunk_content, "tokens": 8}
        ]

        changes, old_manifest = await detect_changes(
            doc_manifest_storage=doc_storage,
            chunk_manifest_storage=chunk_storage,
            doc_id="doc-1",
            new_content=content,
            new_chunks=new_chunks,
        )

        assert old_manifest is not None
        assert len(changes) == 1
        assert changes[0].change_type == ChunkChangeType.UNCHANGED

    @pytest.mark.asyncio
    async def test_detect_modified_chunks(self):
        """Test detecting modified chunks."""
        from lightrag.incremental import (
            detect_changes,
            create_document_manifest,
            create_chunk_manifest,
            compute_content_hash,
        )
        from lightrag.utils import compute_mdhash_id

        doc_storage = MockKVStorage()
        chunk_storage = MockKVStorage()

        old_content = "Original content here."
        new_content = "Modified content here."

        old_chunk_content = "Original content here."
        new_chunk_content = "Modified content here."

        await create_document_manifest(
            doc_manifest_storage=doc_storage,
            doc_id="doc-1",
            content=old_content,
            chunk_ids=["chunk-original"],
            file_path="/path/to/test.txt",
        )

        await create_chunk_manifest(
            chunk_manifest_storage=chunk_storage,
            chunk_id="chunk-original",
            doc_id="doc-1",
            content=old_chunk_content,
            token_count=5,
            chunk_order_index=0,
        )

        new_chunks = [
            {"content": new_chunk_content, "tokens": 5}
        ]

        changes, old_manifest = await detect_changes(
            doc_manifest_storage=doc_storage,
            chunk_manifest_storage=chunk_storage,
            doc_id="doc-1",
            new_content=new_content,
            new_chunks=new_chunks,
        )

        assert old_manifest is not None

        new_count = sum(1 for c in changes if c.change_type == ChunkChangeType.NEW)
        deleted_count = sum(1 for c in changes if c.change_type == ChunkChangeType.DELETED)

        assert new_count == 1
        assert deleted_count == 1


# ============================================================================
# Orphan Detection Tests
# ============================================================================


@pytest.mark.offline
class TestOrphanDetection:
    """Tests for orphan entity/relation detection."""

    @pytest.mark.asyncio
    async def test_entity_is_orphan_when_no_sources(self):
        """Test that entity is orphan when no sources."""
        from lightrag.incremental import check_entity_is_orphan

        entity_chunks = MockKVStorage()
        chunk_manifests = MockKVStorage()

        is_orphan = await check_entity_is_orphan(
            entity_name="OrphanEntity",
            entity_chunks_storage=entity_chunks,
            chunk_manifest_storage=chunk_manifests,
        )

        assert is_orphan is True

    @pytest.mark.asyncio
    async def test_entity_is_not_orphan_with_sources(self):
        """Test that entity is not orphan when it has sources."""
        from lightrag.incremental import check_entity_is_orphan, create_chunk_manifest

        entity_chunks = MockKVStorage()
        chunk_manifests = MockKVStorage()

        await entity_chunks.upsert({
            "TestEntity": {
                "chunk_ids": ["chunk-1", "chunk-2"],
                "count": 2,
            }
        })

        await create_chunk_manifest(
            chunk_manifest_storage=chunk_manifests,
            chunk_id="chunk-1",
            doc_id="doc-1",
            content="Test chunk content",
            token_count=10,
            chunk_order_index=0,
        )

        from lightrag.incremental import update_chunk_manifest_entities_relations

        await update_chunk_manifest_entities_relations(
            chunk_manifest_storage=chunk_manifests,
            chunk_id="chunk-1",
            entity_names=["TestEntity"],
            relation_keys=[],
        )

        is_orphan = await check_entity_is_orphan(
            entity_name="TestEntity",
            entity_chunks_storage=entity_chunks,
            chunk_manifest_storage=chunk_manifests,
        )

        assert is_orphan is False

    @pytest.mark.asyncio
    async def test_relation_is_orphan_when_no_sources(self):
        """Test that relation is orphan when no sources."""
        from lightrag.incremental import check_relation_is_orphan

        relation_chunks = MockKVStorage()
        chunk_manifests = MockKVStorage()

        is_orphan = await check_relation_is_orphan(
            relation_key="EntityA|EntityB",
            relation_chunks_storage=relation_chunks,
            chunk_manifest_storage=chunk_manifests,
        )

        assert is_orphan is True


# ============================================================================
# IncrementalIndexResult Tests
# ============================================================================


@pytest.mark.offline
class TestIncrementalIndexResult:
    """Tests for IncrementalIndexResult data class."""

    def test_create_with_defaults(self):
        """Test creating an IncrementalIndexResult with default values."""
        result = IncrementalIndexResult(
            doc_id="doc-1",
            status="success",
        )

        assert result.doc_id == "doc-1"
        assert result.status == "success"
        assert result.new_chunks == 0
        assert result.modified_chunks == 0
        assert result.deleted_chunks == 0
        assert result.unchanged_chunks == 0

    def test_create_with_full_data(self):
        """Test creating an IncrementalIndexResult with full data."""
        result = IncrementalIndexResult(
            doc_id="doc-1",
            status="success",
            new_chunks=2,
            modified_chunks=1,
            deleted_chunks=1,
            unchanged_chunks=3,
            new_entities=["EntityC"],
            modified_entities=["EntityA", "EntityB"],
            deleted_entities=["EntityOld"],
            new_relations=["EntityC|EntityD"],
            modified_relations=["EntityA|EntityB"],
            deleted_relations=["EntityOld|EntityA"],
            orphan_entities_cleaned=2,
            orphan_relations_cleaned=1,
            message="Successfully processed",
        )

        assert result.doc_id == "doc-1"
        assert result.new_chunks == 2
        assert result.modified_chunks == 1
        assert result.deleted_chunks == 1
        assert result.unchanged_chunks == 3
        assert result.orphan_entities_cleaned == 2
        assert result.orphan_relations_cleaned == 1

    def test_to_dict(self):
        """Test to_dict method."""
        result = IncrementalIndexResult(
            doc_id="doc-1",
            status="success",
            new_chunks=1,
            modified_chunks=2,
            message="Test message",
        )

        data = result.to_dict()
        assert data["doc_id"] == "doc-1"
        assert data["status"] == "success"
        assert data["new_chunks"] == 1
        assert data["modified_chunks"] == 2
        assert data["message"] == "Test message"

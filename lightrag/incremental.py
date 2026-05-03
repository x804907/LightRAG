"""
Incremental Indexing and Manifest Management Module for LightRAG.

This module provides:
1. Manifest management for documents and chunks
2. Incremental indexing with change detection
3. Minimal graph updates
4. Orphan cleanup
5. Evidence tracing for queries
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Set,
    Tuple,
)

from lightrag.base import (
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    ChunkChangeInfo,
    ChunkChangeType,
    ChunkManifest,
    ChunkEvidence,
    DocumentManifest,
    EntityEvidence,
    EvidenceTrace,
    GraphPath,
    IncrementalIndexResult,
    RelationEvidence,
)
from lightrag.constants import (
    RELATION_KEY_SEPARATOR,
    DEFAULT_MAX_MANIFEST_RETRY_ATTEMPTS,
)
from lightrag.utils import logger, compute_mdhash_id


def compute_content_hash(content: str) -> str:
    """Compute MD5 hash of content for change detection."""
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def make_relation_key(src: str, tgt: str) -> str:
    """Create a normalized relation key from source and target entity names."""
    sorted_pair = sorted([src, tgt])
    return f"{sorted_pair[0]}{RELATION_KEY_SEPARATOR}{sorted_pair[1]}"


def parse_relation_key(relation_key: str) -> Tuple[str, str]:
    """Parse a relation key into source and target entity names."""
    parts = relation_key.split(RELATION_KEY_SEPARATOR, 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return "", ""


async def get_document_manifest(
    doc_manifest_storage: BaseKVStorage, doc_id: str
) -> Optional[DocumentManifest]:
    """Get a document manifest from storage.

    Args:
        doc_manifest_storage: KV storage for document manifests
        doc_id: Document ID to retrieve

    Returns:
        DocumentManifest if found, None otherwise
    """
    data = await doc_manifest_storage.get_by_id(doc_id)
    if data:
        return DocumentManifest.from_dict(data)
    return None


async def get_chunk_manifest(
    chunk_manifest_storage: BaseKVStorage, chunk_id: str
) -> Optional[ChunkManifest]:
    """Get a chunk manifest from storage.

    Args:
        chunk_manifest_storage: KV storage for chunk manifests
        chunk_id: Chunk ID to retrieve

    Returns:
        ChunkManifest if found, None otherwise
    """
    data = await chunk_manifest_storage.get_by_id(chunk_id)
    if data:
        return ChunkManifest.from_dict(data)
    return None


async def get_chunk_manifests_batch(
    chunk_manifest_storage: BaseKVStorage, chunk_ids: List[str]
) -> Dict[str, ChunkManifest]:
    """Get multiple chunk manifests in batch.

    Args:
        chunk_manifest_storage: KV storage for chunk manifests
        chunk_ids: List of chunk IDs to retrieve

    Returns:
        Dictionary mapping chunk IDs to their manifests
    """
    results = {}
    data_list = await chunk_manifest_storage.get_by_ids(chunk_ids)
    for data in data_list:
        if data:
            chunk_id = data.get("chunk_id")
            if chunk_id:
                results[chunk_id] = ChunkManifest.from_dict(data)
    return results


async def create_document_manifest(
    doc_manifest_storage: BaseKVStorage,
    doc_id: str,
    content: str,
    chunk_ids: List[str],
    file_path: str = "",
) -> DocumentManifest:
    """Create a new document manifest.

    Args:
        doc_manifest_storage: KV storage for document manifests
        doc_id: Document ID
        content: Full document content
        chunk_ids: List of chunk IDs for this document
        file_path: File path of the document

    Returns:
        Created DocumentManifest
    """
    now = datetime.now(timezone.utc).isoformat()
    manifest = DocumentManifest(
        doc_id=doc_id,
        content_hash=compute_content_hash(content),
        chunk_ids=chunk_ids,
        chunks_count=len(chunk_ids),
        created_at=now,
        updated_at=now,
        version=1,
        file_path=file_path,
        content_length=len(content),
    )
    await doc_manifest_storage.upsert({doc_id: manifest.to_dict()})
    logger.debug(f"Created document manifest for {doc_id}")
    return manifest


async def update_document_manifest(
    doc_manifest_storage: BaseKVStorage,
    doc_id: str,
    chunk_ids: List[str],
    entity_names: List[str],
    relation_keys: List[str],
    content: Optional[str] = None,
    file_path: Optional[str] = None,
) -> Optional[DocumentManifest]:
    """Update an existing document manifest.

    Args:
        doc_manifest_storage: KV storage for document manifests
        doc_id: Document ID
        chunk_ids: Updated list of chunk IDs
        entity_names: Updated list of entity names
        relation_keys: Updated list of relation keys
        content: Optional new document content (for hash update)
        file_path: Optional new file path

    Returns:
        Updated DocumentManifest, or None if not found
    """
    manifest = await get_document_manifest(doc_manifest_storage, doc_id)
    if not manifest:
        return None

    manifest.chunk_ids = chunk_ids
    manifest.chunks_count = len(chunk_ids)
    manifest.entity_names = entity_names
    manifest.relation_keys = relation_keys
    manifest.updated_at = datetime.now(timezone.utc).isoformat()
    manifest.version += 1

    if content is not None:
        manifest.content_hash = compute_content_hash(content)
        manifest.content_length = len(content)

    if file_path is not None:
        manifest.file_path = file_path

    await doc_manifest_storage.upsert({doc_id: manifest.to_dict()})
    logger.debug(f"Updated document manifest for {doc_id}, version {manifest.version}")
    return manifest


async def create_chunk_manifest(
    chunk_manifest_storage: BaseKVStorage,
    chunk_id: str,
    doc_id: str,
    content: str,
    token_count: int,
    chunk_order_index: int,
    file_path: str = "",
) -> ChunkManifest:
    """Create a new chunk manifest.

    Args:
        chunk_manifest_storage: KV storage for chunk manifests
        chunk_id: Chunk ID
        doc_id: Parent document ID
        content: Chunk content
        token_count: Number of tokens in this chunk
        chunk_order_index: Index within the document
        file_path: File path of the source document

    Returns:
        Created ChunkManifest
    """
    now = datetime.now(timezone.utc).isoformat()
    manifest = ChunkManifest(
        chunk_id=chunk_id,
        doc_id=doc_id,
        content_hash=compute_content_hash(content),
        token_count=token_count,
        chunk_order_index=chunk_order_index,
        embedding_id=chunk_id,
        created_at=now,
        updated_at=now,
        version=1,
        file_path=file_path,
    )
    await chunk_manifest_storage.upsert({chunk_id: manifest.to_dict()})
    logger.debug(f"Created chunk manifest for {chunk_id}")
    return manifest


async def update_chunk_manifest_entities_relations(
    chunk_manifest_storage: BaseKVStorage,
    chunk_id: str,
    entity_names: List[str],
    relation_keys: List[str],
) -> Optional[ChunkManifest]:
    """Update entities and relations in a chunk manifest.

    Args:
        chunk_manifest_storage: KV storage for chunk manifests
        chunk_id: Chunk ID
        entity_names: List of entity names extracted from this chunk
        relation_keys: List of relation keys extracted from this chunk

    Returns:
        Updated ChunkManifest, or None if not found
    """
    manifest = await get_chunk_manifest(chunk_manifest_storage, chunk_id)
    if not manifest:
        return None

    manifest.entity_names = entity_names
    manifest.relation_keys = relation_keys
    manifest.updated_at = datetime.now(timezone.utc).isoformat()
    manifest.version += 1

    await chunk_manifest_storage.upsert({chunk_id: manifest.to_dict()})
    logger.debug(
        f"Updated chunk manifest entities/relations for {chunk_id}, version {manifest.version}"
    )
    return manifest


async def delete_chunk_manifests(
    chunk_manifest_storage: BaseKVStorage, chunk_ids: List[str]
) -> int:
    """Delete multiple chunk manifests.

    Args:
        chunk_manifest_storage: KV storage for chunk manifests
        chunk_ids: List of chunk IDs to delete

    Returns:
        Number of manifests deleted
    """
    if not chunk_ids:
        return 0
    await chunk_manifest_storage.delete(chunk_ids)
    logger.debug(f"Deleted {len(chunk_ids)} chunk manifests")
    return len(chunk_ids)


async def detect_changes(
    doc_manifest_storage: BaseKVStorage,
    chunk_manifest_storage: BaseKVStorage,
    doc_id: str,
    new_content: str,
    new_chunks: List[Dict[str, Any]],
) -> Tuple[List[ChunkChangeInfo], Optional[DocumentManifest]]:
    """Detect changes between existing and new document chunks.

    This function compares:
    1. Document content hash to detect if the document changed at all
    2. Individual chunk content hashes to detect which chunks changed

    Args:
        doc_manifest_storage: KV storage for document manifests
        chunk_manifest_storage: KV storage for chunk manifests
        doc_id: Document ID
        new_content: New document content
        new_chunks: List of new chunks (each with 'content' and 'tokens' keys)

    Returns:
        Tuple of (list of chunk changes, old document manifest or None)
    """
    old_doc_manifest = await get_document_manifest(doc_manifest_storage, doc_id)
    changes: List[ChunkChangeInfo] = []

    new_content_hash = compute_content_hash(new_content)

    if not old_doc_manifest:
        logger.debug(f"No existing manifest for {doc_id}, treating all chunks as new")
        for chunk_data in new_chunks:
            chunk_content = chunk_data["content"]
            chunk_id = compute_mdhash_id(chunk_content, prefix="chunk-")
            changes.append(
                ChunkChangeInfo(
                    chunk_id=chunk_id,
                    change_type=ChunkChangeType.NEW,
                    new_hash=compute_content_hash(chunk_content),
                )
            )
        return changes, None

    if old_doc_manifest.content_hash == new_content_hash:
        logger.debug(f"Document {doc_id} content unchanged, no changes detected")
        for chunk_data in new_chunks:
            chunk_content = chunk_data["content"]
            chunk_id = compute_mdhash_id(chunk_content, prefix="chunk-")
            changes.append(
                ChunkChangeInfo(
                    chunk_id=chunk_id,
                    change_type=ChunkChangeType.UNCHANGED,
                    old_hash=compute_content_hash(chunk_content),
                    new_hash=compute_content_hash(chunk_content),
                )
            )
        return changes, old_doc_manifest

    old_chunk_ids = set(old_doc_manifest.chunk_ids)
    new_chunk_map: Dict[str, Dict[str, Any]] = {}
    new_chunk_ids: Set[str] = set()

    for chunk_data in new_chunks:
        chunk_content = chunk_data["content"]
        chunk_id = compute_mdhash_id(chunk_content, prefix="chunk-")
        new_chunk_map[chunk_id] = chunk_data
        new_chunk_ids.add(chunk_id)

    old_chunk_manifests = await get_chunk_manifests_batch(
        chunk_manifest_storage, list(old_chunk_ids)
    )

    for chunk_id in new_chunk_ids:
        chunk_data = new_chunk_map[chunk_id]
        new_hash = compute_content_hash(chunk_data["content"])

        if chunk_id in old_chunk_manifests:
            old_manifest = old_chunk_manifests[chunk_id]
            old_hash = old_manifest.content_hash

            if old_hash == new_hash:
                changes.append(
                    ChunkChangeInfo(
                        chunk_id=chunk_id,
                        change_type=ChunkChangeType.UNCHANGED,
                        old_hash=old_hash,
                        new_hash=new_hash,
                        old_entities=old_manifest.entity_names,
                        old_relations=old_manifest.relation_keys,
                        old_chunk_manifest=old_manifest,
                    )
                )
            else:
                changes.append(
                    ChunkChangeInfo(
                        chunk_id=chunk_id,
                        change_type=ChunkChangeType.MODIFIED,
                        old_hash=old_hash,
                        new_hash=new_hash,
                        old_entities=old_manifest.entity_names,
                        old_relations=old_manifest.relation_keys,
                        old_chunk_manifest=old_manifest,
                    )
                )
        else:
            changes.append(
                ChunkChangeInfo(
                    chunk_id=chunk_id,
                    change_type=ChunkChangeType.NEW,
                    new_hash=new_hash,
                )
            )

    for chunk_id in old_chunk_ids - new_chunk_ids:
        old_manifest = old_chunk_manifests.get(chunk_id)
        if old_manifest:
            changes.append(
                ChunkChangeInfo(
                    chunk_id=chunk_id,
                    change_type=ChunkChangeType.DELETED,
                    old_hash=old_manifest.content_hash,
                    old_entities=old_manifest.entity_names,
                    old_relations=old_manifest.relation_keys,
                    old_chunk_manifest=old_manifest,
                )
            )
        else:
            changes.append(
                ChunkChangeInfo(
                    chunk_id=chunk_id,
                    change_type=ChunkChangeType.DELETED,
                )
            )

    new_count = sum(1 for c in changes if c.change_type == ChunkChangeType.NEW)
    modified_count = sum(
        1 for c in changes if c.change_type == ChunkChangeType.MODIFIED
    )
    deleted_count = sum(
        1 for c in changes if c.change_type == ChunkChangeType.DELETED
    )
    unchanged_count = sum(
        1 for c in changes if c.change_type == ChunkChangeType.UNCHANGED
    )

    logger.info(
        f"Change detection for {doc_id}: "
        f"{new_count} new, {modified_count} modified, {deleted_count} deleted, {unchanged_count} unchanged"
    )

    return changes, old_doc_manifest


async def collect_entities_to_update(
    changes: List[ChunkChangeInfo],
) -> Tuple[Set[str], Set[str]]:
    """Collect entities that need to be updated or deleted based on chunk changes.

    Args:
        changes: List of chunk change information

    Returns:
        Tuple of (entities_affected, entities_to_remove_check)
        - entities_affected: Entities that are in new/modified chunks (need upsert)
        - entities_to_remove_check: Entities that were in deleted chunks (need orphan check)
    """
    entities_affected: Set[str] = set()
    entities_to_remove_check: Set[str] = set()

    for change in changes:
        if change.change_type in (ChunkChangeType.NEW, ChunkChangeType.MODIFIED):
            for entity in change.new_entities:
                entities_affected.add(entity)

        if change.change_type == ChunkChangeType.MODIFIED:
            for entity in change.old_entities:
                if entity not in change.new_entities:
                    entities_to_remove_check.add(entity)

        if change.change_type == ChunkChangeType.DELETED:
            for entity in change.old_entities:
                entities_to_remove_check.add(entity)

    return entities_affected, entities_to_remove_check


async def collect_relations_to_update(
    changes: List[ChunkChangeInfo],
) -> Tuple[Set[str], Set[str]]:
    """Collect relations that need to be updated or deleted based on chunk changes.

    Args:
        changes: List of chunk change information

    Returns:
        Tuple of (relations_affected, relations_to_remove_check)
        - relations_affected: Relations that are in new/modified chunks (need upsert)
        - relations_to_remove_check: Relations that were in deleted chunks (need orphan check)
    """
    relations_affected: Set[str] = set()
    relations_to_remove_check: Set[str] = set()

    for change in changes:
        if change.change_type in (ChunkChangeType.NEW, ChunkChangeType.MODIFIED):
            for relation in change.new_relations:
                relations_affected.add(relation)

        if change.change_type == ChunkChangeType.MODIFIED:
            for relation in change.old_relations:
                if relation not in change.new_relations:
                    relations_to_remove_check.add(relation)

        if change.change_type == ChunkChangeType.DELETED:
            for relation in change.old_relations:
                relations_to_remove_check.add(relation)

    return relations_affected, relations_to_remove_check


async def check_entity_is_orphan(
    entity_name: str,
    entity_chunks_storage: BaseKVStorage,
    chunk_manifest_storage: BaseKVStorage,
    excluding_chunk_ids: Optional[Set[str]] = None,
) -> bool:
    """Check if an entity is orphan (has no source chunks).

    Args:
        entity_name: Name of the entity to check
        entity_chunks_storage: KV storage mapping entities to their source chunks
        chunk_manifest_storage: KV storage for chunk manifests
        excluding_chunk_ids: Optional set of chunk IDs to exclude from the check
            (useful when checking after chunk deletion)

    Returns:
        True if entity is orphan, False otherwise
    """
    entity_data = await entity_chunks_storage.get_by_id(entity_name)
    if not entity_data:
        return True

    chunk_ids = entity_data.get("chunk_ids", [])
    if not chunk_ids:
        return True

    if excluding_chunk_ids:
        remaining_chunks = [cid for cid in chunk_ids if cid not in excluding_chunk_ids]
        if not remaining_chunks:
            return True

        for chunk_id in remaining_chunks:
            chunk_manifest = await get_chunk_manifest(chunk_manifest_storage, chunk_id)
            if chunk_manifest and entity_name in chunk_manifest.entity_names:
                return False
        return True

    return False


async def check_relation_is_orphan(
    relation_key: str,
    relation_chunks_storage: BaseKVStorage,
    chunk_manifest_storage: BaseKVStorage,
    excluding_chunk_ids: Optional[Set[str]] = None,
) -> bool:
    """Check if a relation is orphan (has no source chunks).

    Args:
        relation_key: Relation key to check (format: "src|tgt")
        relation_chunks_storage: KV storage mapping relations to their source chunks
        chunk_manifest_storage: KV storage for chunk manifests
        excluding_chunk_ids: Optional set of chunk IDs to exclude from the check

    Returns:
        True if relation is orphan, False otherwise
    """
    relation_data = await relation_chunks_storage.get_by_id(relation_key)
    if not relation_data:
        return True

    chunk_ids = relation_data.get("chunk_ids", [])
    if not chunk_ids:
        return True

    if excluding_chunk_ids:
        remaining_chunks = [cid for cid in chunk_ids if cid not in excluding_chunk_ids]
        if not remaining_chunks:
            return True

        for chunk_id in remaining_chunks:
            chunk_manifest = await get_chunk_manifest(chunk_manifest_storage, chunk_id)
            if chunk_manifest and relation_key in chunk_manifest.relation_keys:
                return False
        return True

    return False


async def cleanup_orphan_entity(
    entity_name: str,
    graph_storage: BaseGraphStorage,
    entity_vdb: BaseVectorStorage,
    full_entities_storage: BaseKVStorage,
    entity_chunks_storage: BaseKVStorage,
) -> bool:
    """Clean up an orphan entity from all storages.

    Args:
        entity_name: Name of the entity to clean up
        graph_storage: Graph storage
        entity_vdb: Entity vector storage
        full_entities_storage: Full entities KV storage
        entity_chunks_storage: Entity chunks KV storage

    Returns:
        True if cleanup was successful
    """
    try:
        if await graph_storage.has_node(entity_name):
            await graph_storage.delete_node(entity_name)

        await entity_vdb.delete_entity(entity_name)

        await entity_chunks_storage.delete([entity_name])

        logger.info(f"Cleaned up orphan entity: {entity_name}")
        return True
    except Exception as e:
        logger.error(f"Failed to clean up orphan entity {entity_name}: {e}")
        return False


async def cleanup_orphan_relation(
    relation_key: str,
    graph_storage: BaseGraphStorage,
    relationships_vdb: BaseVectorStorage,
    full_relations_storage: BaseKVStorage,
    relation_chunks_storage: BaseKVStorage,
) -> bool:
    """Clean up an orphan relation from all storages.

    Args:
        relation_key: Relation key to clean up (format: "src|tgt")
        graph_storage: Graph storage
        relationships_vdb: Relation vector storage
        full_relations_storage: Full relations KV storage
        relation_chunks_storage: Relation chunks KV storage

    Returns:
        True if cleanup was successful
    """
    try:
        src, tgt = parse_relation_key(relation_key)
        if src and tgt:
            if await graph_storage.has_edge(src, tgt):
                await graph_storage.remove_edges([(src, tgt)])

            await relationships_vdb.delete_entity_relation(src)

        await relation_chunks_storage.delete([relation_key])

        logger.info(f"Cleaned up orphan relation: {relation_key}")
        return True
    except Exception as e:
        logger.error(f"Failed to clean up orphan relation {relation_key}: {e}")
        return False


def build_evidence_trace(
    query: str,
    query_mode: str,
    retrieved_chunks: List[Dict[str, Any]],
    retrieved_entities: List[Dict[str, Any]],
    retrieved_relations: List[Dict[str, Any]],
    graph_paths: List[Dict[str, Any]],
    reference_sources: List[Dict[str, Any]],
    latency_ms: float = 0.0,
) -> EvidenceTrace:
    """Build evidence trace from retrieval results.

    Args:
        query: Original query string
        query_mode: Query mode used
        retrieved_chunks: List of retrieved chunks with scores
        retrieved_entities: List of retrieved entities with scores
        retrieved_relations: List of retrieved relations with scores
        graph_paths: List of graph expansion paths
        reference_sources: Final reference sources for citation
        latency_ms: Query latency in milliseconds

    Returns:
        EvidenceTrace object containing all trace information
    """
    chunk_evidences: List[ChunkEvidence] = []
    for chunk_data in retrieved_chunks:
        chunk_id = chunk_data.get("chunk_id", "") or chunk_data.get("id", "")
        score = chunk_data.get("score", 0.0)
        content_preview = chunk_data.get("content", "")[:200]
        doc_id = chunk_data.get("full_doc_id", "")
        file_path = chunk_data.get("file_path", "")
        chunk_order_index = chunk_data.get("chunk_order_index", 0)
        rerank_score = chunk_data.get("rerank_score")

        chunk_evidences.append(
            ChunkEvidence(
                chunk_id=chunk_id,
                score=score,
                content_preview=content_preview,
                doc_id=doc_id,
                file_path=file_path,
                chunk_order_index=chunk_order_index,
                rerank_score=rerank_score,
            )
        )

    entity_evidences: List[EntityEvidence] = []
    for entity_data in retrieved_entities:
        entity_name = entity_data.get("entity_name", "")
        score = entity_data.get("score", 0.0)
        description = entity_data.get("description", "")
        entity_type = entity_data.get("entity_type", "")
        source_chunk_ids = entity_data.get("source_chunk_ids", [])
        file_paths = entity_data.get("file_paths", [])

        entity_evidences.append(
            EntityEvidence(
                entity_name=entity_name,
                score=score,
                description=description,
                entity_type=entity_type,
                source_chunk_ids=source_chunk_ids,
                file_paths=file_paths,
            )
        )

    relation_evidences: List[RelationEvidence] = []
    for relation_data in retrieved_relations:
        src_entity = relation_data.get("src_id", "")
        tgt_entity = relation_data.get("tgt_id", "")
        score = relation_data.get("score", 0.0)
        description = relation_data.get("description", "")
        keywords = relation_data.get("keywords", [])
        source_chunk_ids = relation_data.get("source_chunk_ids", [])
        weight = relation_data.get("weight", 1.0)

        relation_evidences.append(
            RelationEvidence(
                src_entity=src_entity,
                tgt_entity=tgt_entity,
                score=score,
                description=description,
                keywords=keywords,
                source_chunk_ids=source_chunk_ids,
                weight=weight,
            )
        )

    graph_path_objects: List[GraphPath] = []
    for path_data in graph_paths:
        path = path_data.get("path", [])
        total_score = path_data.get("total_score", 0.0)
        supporting_chunk_ids = path_data.get("supporting_chunk_ids", [])
        depth = path_data.get("depth", 0)

        graph_path_objects.append(
            GraphPath(
                path=path,
                total_score=total_score,
                supporting_chunk_ids=supporting_chunk_ids,
                depth=depth,
            )
        )

    return EvidenceTrace(
        query=query,
        query_mode=query_mode,
        chunks=chunk_evidences,
        entities=entity_evidences,
        relations=relation_evidences,
        graph_paths=graph_path_objects,
        reference_sources=reference_sources,
        generated_at=datetime.now(timezone.utc).isoformat(),
        latency_ms=latency_ms,
    )


class ManifestTransaction:
    """Context manager for manifest operations with rollback support.

    This ensures that manifest updates are atomic: if any step fails,
    the manifests are rolled back to their original state.
    """

    def __init__(
        self,
        doc_manifest_storage: BaseKVStorage,
        chunk_manifest_storage: BaseKVStorage,
        doc_id: str,
    ):
        self.doc_manifest_storage = doc_manifest_storage
        self.chunk_manifest_storage = chunk_manifest_storage
        self.doc_id = doc_id
        self._original_doc_manifest: Optional[DocumentManifest] = None
        self._original_chunk_manifests: Dict[str, ChunkManifest] = {}
        self._new_chunk_ids: Set[str] = set()
        self._updated_chunk_ids: Set[str] = set()
        self._deleted_chunk_ids: Set[str] = set()
        self._committed = False

    async def __aenter__(self) -> "ManifestTransaction":
        self._original_doc_manifest = await get_document_manifest(
            self.doc_manifest_storage, self.doc_id
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> bool:
        if exc_type is not None and not self._committed:
            await self._rollback()
            logger.warning(
                f"Manifest transaction rolled back for {self.doc_id} due to error: {exc_val}"
            )
            return False
        return True

    async def _rollback(self) -> None:
        """Rollback all changes made during this transaction."""
        if self._original_doc_manifest:
            await self.doc_manifest_storage.upsert(
                {self.doc_id: self._original_doc_manifest.to_dict()}
            )

        for chunk_id, manifest in self._original_chunk_manifests.items():
            await self.chunk_manifest_storage.upsert({chunk_id: manifest.to_dict()})

        if self._new_chunk_ids:
            await self.chunk_manifest_storage.delete(list(self._new_chunk_ids))

        logger.info(
            f"Rolled back manifest transaction for {self.doc_id}: "
            f"restored {len(self._original_chunk_manifests)} chunk manifests, "
            f"deleted {len(self._new_chunk_ids)} new chunks"
        )

    async def save_doc_manifest(self, manifest: DocumentManifest) -> None:
        """Save a document manifest (tracked for rollback)."""
        await self.doc_manifest_storage.upsert({self.doc_id: manifest.to_dict()})

    async def save_chunk_manifest(
        self, chunk_id: str, manifest: ChunkManifest, is_new: bool = False
    ) -> None:
        """Save a chunk manifest (tracked for rollback)."""
        if chunk_id not in self._original_chunk_manifests:
            original = await get_chunk_manifest(self.chunk_manifest_storage, chunk_id)
            if original:
                self._original_chunk_manifests[chunk_id] = original

        await self.chunk_manifest_storage.upsert({chunk_id: manifest.to_dict()})

        if is_new:
            self._new_chunk_ids.add(chunk_id)
        else:
            self._updated_chunk_ids.add(chunk_id)

    async def delete_chunk_manifest(self, chunk_id: str) -> None:
        """Delete a chunk manifest (tracked for rollback)."""
        if chunk_id not in self._original_chunk_manifests:
            original = await get_chunk_manifest(self.chunk_manifest_storage, chunk_id)
            if original:
                self._original_chunk_manifests[chunk_id] = original

        await self.chunk_manifest_storage.delete([chunk_id])
        self._deleted_chunk_ids.add(chunk_id)

    async def commit(self) -> None:
        """Commit the transaction."""
        self._committed = True
        logger.info(f"Manifest transaction committed for {self.doc_id}")

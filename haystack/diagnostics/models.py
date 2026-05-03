# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from haystack.dataclasses import Document


class EmptyRetrievalReason(Enum):
    NO_DOCUMENTS_IN_STORE = "no_documents_in_store"
    QUERY_TOO_SPECIFIC = "query_too_specific"
    FILTER_TOO_STRICT = "filter_too_strict"
    NO_MATCHING_EMBEDDING = "no_matching_embedding"
    UNKNOWN = "unknown"


@dataclass
class TopKDistribution:
    position: int
    document_id: str
    score: float | None
    content_preview: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": self.position,
            "document_id": self.document_id,
            "score": self.score,
            "content_preview": self.content_preview[:100] if self.content_preview else None,
        }


@dataclass
class RerankChange:
    document_id: str
    original_position: int
    new_position: int
    position_change: int
    original_score: float | None
    new_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "original_position": self.original_position,
            "new_position": self.new_position,
            "position_change": self.position_change,
            "original_score": self.original_score,
            "new_score": self.new_score,
        }


@dataclass
class DocumentReference:
    document_id: str
    position_in_prompt: int
    content_snippet: str
    source_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "position_in_prompt": self.position_in_prompt,
            "content_snippet": self.content_snippet[:200] if self.content_snippet else None,
            "source_metadata": self.source_metadata,
        }


@dataclass
class LowRelevanceSnippet:
    document_id: str
    score: float | None
    score_threshold: float
    content_preview: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "score": self.score,
            "score_threshold": self.score_threshold,
            "content_preview": self.content_preview[:100] if self.content_preview else None,
        }


@dataclass
class RetrieverDiagnostics:
    component_name: str
    retrieved_count: int = 0
    top_k_distribution: list[TopKDistribution] = field(default_factory=list)
    empty_retrieval_reason: EmptyRetrievalReason | None = None
    duplicate_documents: list[str] = field(default_factory=list)
    duplicate_count: int = 0
    scores: list[float | None] = field(default_factory=list)
    query: str | None = None
    top_k_requested: int | None = None
    filters_applied: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_name": self.component_name,
            "retrieved_count": self.retrieved_count,
            "top_k_distribution": [d.to_dict() for d in self.top_k_distribution],
            "empty_retrieval_reason": self.empty_retrieval_reason.value if self.empty_retrieval_reason else None,
            "duplicate_documents": self.duplicate_documents,
            "duplicate_count": self.duplicate_count,
            "scores": self.scores,
            "query": self.query,
            "top_k_requested": self.top_k_requested,
            "filters_applied": self.filters_applied,
        }

    @classmethod
    def from_documents(
        cls,
        component_name: str,
        documents: list[Document],
        query: str | None = None,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> "RetrieverDiagnostics":
        retrieved_count = len(documents)
        scores = [doc.score for doc in documents]

        top_k_distribution = []
        for idx, doc in enumerate(documents):
            preview = doc.content[:100] if doc.content else None
            top_k_distribution.append(
                TopKDistribution(
                    position=idx + 1,
                    document_id=doc.id,
                    score=doc.score,
                    content_preview=preview,
                )
            )

        doc_ids = [doc.id for doc in documents]
        id_counts = Counter(doc_ids)
        duplicate_ids = [doc_id for doc_id, count in id_counts.items() if count > 1]
        duplicate_count = sum(count - 1 for count in id_counts.values() if count > 1)

        empty_reason = None
        if retrieved_count == 0:
            if filters:
                empty_reason = EmptyRetrievalReason.FILTER_TOO_STRICT
            elif query and len(query.split()) > 5:
                empty_reason = EmptyRetrievalReason.QUERY_TOO_SPECIFIC
            else:
                empty_reason = EmptyRetrievalReason.UNKNOWN

        return cls(
            component_name=component_name,
            retrieved_count=retrieved_count,
            top_k_distribution=top_k_distribution,
            empty_retrieval_reason=empty_reason,
            duplicate_documents=duplicate_ids,
            duplicate_count=duplicate_count,
            scores=scores,
            query=query,
            top_k_requested=top_k,
            filters_applied=filters,
        )


@dataclass
class RankerDiagnostics:
    component_name: str
    input_count: int = 0
    output_count: int = 0
    rerank_changes: list[RerankChange] = field(default_factory=list)
    significant_changes_count: int = 0
    input_scores: list[float | None] = field(default_factory=list)
    output_scores: list[float | None] = field(default_factory=list)
    top_k_applied: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_name": self.component_name,
            "input_count": self.input_count,
            "output_count": self.output_count,
            "rerank_changes": [c.to_dict() for c in self.rerank_changes],
            "significant_changes_count": self.significant_changes_count,
            "input_scores": self.input_scores,
            "output_scores": self.output_scores,
            "top_k_applied": self.top_k_applied,
        }

    @classmethod
    def from_documents(
        cls,
        component_name: str,
        input_documents: list[Document],
        output_documents: list[Document],
        top_k: int | None = None,
    ) -> "RankerDiagnostics":
        input_count = len(input_documents)
        output_count = len(output_documents)
        input_scores = [doc.score for doc in input_documents]
        output_scores = [doc.score for doc in output_documents]

        input_positions = {doc.id: idx for idx, doc in enumerate(input_documents)}
        input_scores_map = {doc.id: doc.score for doc in input_documents}

        rerank_changes = []
        significant_changes = 0

        for new_idx, doc in enumerate(output_documents):
            doc_id = doc.id
            original_idx = input_positions.get(doc_id, -1)
            if original_idx >= 0:
                position_change = original_idx - new_idx
                if abs(position_change) > 2:
                    significant_changes += 1

                rerank_changes.append(
                    RerankChange(
                        document_id=doc_id,
                        original_position=original_idx + 1,
                        new_position=new_idx + 1,
                        position_change=position_change,
                        original_score=input_scores_map.get(doc_id),
                        new_score=doc.score,
                    )
                )

        return cls(
            component_name=component_name,
            input_count=input_count,
            output_count=output_count,
            rerank_changes=rerank_changes,
            significant_changes_count=significant_changes,
            input_scores=input_scores,
            output_scores=output_scores,
            top_k_applied=top_k,
        )


@dataclass
class PromptBuilderDiagnostics:
    component_name: str
    template_used: str | None = None
    document_references: list[DocumentReference] = field(default_factory=list)
    referenced_document_count: int = 0
    low_relevance_snippets: list[LowRelevanceSnippet] = field(default_factory=list)
    low_relevance_count: int = 0
    relevance_threshold: float = 0.0
    prompt_length: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "component_name": self.component_name,
            "template_used": self.template_used[:200] if self.template_used else None,
            "document_references": [r.to_dict() for r in self.document_references],
            "referenced_document_count": self.referenced_document_count,
            "low_relevance_snippets": [s.to_dict() for s in self.low_relevance_snippets],
            "low_relevance_count": self.low_relevance_count,
            "relevance_threshold": self.relevance_threshold,
            "prompt_length": self.prompt_length,
        }

    @classmethod
    def from_documents_and_prompt(
        cls,
        component_name: str,
        documents: list[Document],
        prompt: str | None = None,
        template: str | None = None,
        relevance_threshold: float = 0.0,
    ) -> "PromptBuilderDiagnostics":
        document_references = []
        low_relevance_snippets = []
        unique_doc_ids = set()

        for idx, doc in enumerate(documents):
            unique_doc_ids.add(doc.id)
            snippet = doc.content[:150] if doc.content else ""
            document_references.append(
                DocumentReference(
                    document_id=doc.id,
                    position_in_prompt=idx + 1,
                    content_snippet=snippet,
                    source_metadata=doc.meta.copy(),
                )
            )

            if doc.score is not None and doc.score < relevance_threshold:
                low_relevance_snippets.append(
                    LowRelevanceSnippet(
                        document_id=doc.id,
                        score=doc.score,
                        score_threshold=relevance_threshold,
                        content_preview=doc.content,
                    )
                )

        return cls(
            component_name=component_name,
            template_used=template,
            document_references=document_references,
            referenced_document_count=len(unique_doc_ids),
            low_relevance_snippets=low_relevance_snippets,
            low_relevance_count=len(low_relevance_snippets),
            relevance_threshold=relevance_threshold,
            prompt_length=len(prompt) if prompt else 0,
        )


@dataclass
class RetrievalDiagnosticsSummary:
    run_id: str
    timestamp: datetime = field(default_factory=datetime.now)
    total_retrieved: int = 0
    total_reranked: int = 0
    documents_in_prompt: int = 0
    has_empty_retrieval: bool = False
    has_duplicates: bool = False
    has_low_relevance: bool = False
    retrievers: list[RetrieverDiagnostics] = field(default_factory=list)
    rankers: list[RankerDiagnostics] = field(default_factory=list)
    prompt_builders: list[PromptBuilderDiagnostics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp.isoformat(),
            "total_retrieved": self.total_retrieved,
            "total_reranked": self.total_reranked,
            "documents_in_prompt": self.documents_in_prompt,
            "has_empty_retrieval": self.has_empty_retrieval,
            "has_duplicates": self.has_duplicates,
            "has_low_relevance": self.has_low_relevance,
            "retrievers": [r.to_dict() for r in self.retrievers],
            "rankers": [r.to_dict() for r in self.rankers],
            "prompt_builders": [p.to_dict() for p in self.prompt_builders],
        }

    def compute_summary(self) -> None:
        self.total_retrieved = sum(r.retrieved_count for r in self.retrievers)
        self.total_reranked = sum(r.output_count for r in self.rankers)
        self.documents_in_prompt = sum(p.referenced_document_count for p in self.prompt_builders)
        self.has_empty_retrieval = any(r.empty_retrieval_reason is not None for r in self.retrievers)
        self.has_duplicates = any(r.duplicate_count > 0 for r in self.retrievers)
        self.has_low_relevance = any(p.low_relevance_count > 0 for p in self.prompt_builders)


@dataclass
class RetrievalDiagnostics:
    run_id: str
    retrievers: dict[str, RetrieverDiagnostics] = field(default_factory=dict)
    rankers: dict[str, RankerDiagnostics] = field(default_factory=dict)
    prompt_builders: dict[str, PromptBuilderDiagnostics] = field(default_factory=dict)
    component_inputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    component_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_summary(self) -> RetrievalDiagnosticsSummary:
        summary = RetrievalDiagnosticsSummary(
            run_id=self.run_id,
            retrievers=list(self.retrievers.values()),
            rankers=list(self.rankers.values()),
            prompt_builders=list(self.prompt_builders.values()),
        )
        summary.compute_summary()
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "retrievers": {name: d.to_dict() for name, d in self.retrievers.items()},
            "rankers": {name: d.to_dict() for name, d in self.rankers.items()},
            "prompt_builders": {name: d.to_dict() for name, d in self.prompt_builders.items()},
        }

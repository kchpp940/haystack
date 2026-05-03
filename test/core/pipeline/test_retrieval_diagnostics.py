# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from haystack import Document
from haystack.core.component import component
from haystack.core.pipeline import AsyncPipeline, Pipeline
from haystack.dataclasses import ChatMessage


@component
class MockRetriever:
    @component.output_types(documents=list[Document])
    def run(self, query: str, top_k: int = 5) -> dict:
        docs = [
            Document(content=f"Document {i} about {query}", score=0.9 - i * 0.1, id=f"doc_{i}")
            for i in range(min(top_k, 3))
        ]
        return {"documents": docs}


@component
class MockEmptyRetriever:
    @component.output_types(documents=list[Document])
    def run(self, query: str, top_k: int = 5) -> dict:
        return {"documents": []}


@component
class MockDuplicateRetriever:
    @component.output_types(documents=list[Document])
    def run(self, query: str, top_k: int = 5) -> dict:
        docs = [
            Document(content=f"Document 0 about {query}", score=0.9, id="doc_0"),
            Document(content=f"Document 1 about {query}", score=0.8, id="doc_0"),
            Document(content=f"Document 2 about {query}", score=0.7, id="doc_1"),
        ]
        return {"documents": docs}


@component
class MockRanker:
    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document], top_k: int = 3) -> dict:
        reranked = sorted(documents, key=lambda d: d.score if d.score else 0, reverse=True)
        for i, doc in enumerate(reranked):
            doc.score = 0.95 - i * 0.15
        return {"documents": reranked[:top_k]}


@component
class MockPromptBuilder:
    def __init__(self, template: str = "Context: {{ documents }}\nQuestion: {{ question }}"):
        self.template = template

    @component.output_types(prompt=str)
    def run(self, documents: list[Document], question: str) -> dict:
        context = "\n".join([doc.content for doc in documents])
        prompt = f"Context: {context}\nQuestion: {question}"
        return {"prompt": prompt}


@component
class MockChatPromptBuilder:
    def __init__(self, template: list | None = None):
        self.template = template or [ChatMessage.from_user("Context: {{ documents }}\nQuestion: {{ question }}")]

    @component.output_types(prompt=str, messages=list[ChatMessage])
    def run(self, documents: list[Document], question: str) -> dict:
        context = "\n".join([doc.content for doc in documents])
        messages = [
            ChatMessage.from_user(f"Context: {context}\nQuestion: {question}")
        ]
        return {"prompt": str(messages), "messages": messages}


@component
class MockGenerator:
    @component.output_types(replies=list[ChatMessage])
    def run(self, prompt: str | None = None, messages: list[ChatMessage] | None = None) -> dict:
        return {"replies": [ChatMessage.from_assistant("This is a generated answer.")]}


class TestRetrievalDiagnosticsModels:
    def test_retriever_diagnostics_from_documents(self):
        from haystack.diagnostics.models import RetrieverDiagnostics, EmptyRetrievalReason, TopKDistribution

        docs = [
            Document(content="Document 1", score=0.9, id="doc_1"),
            Document(content="Document 2", score=0.8, id="doc_2"),
        ]

        diag = RetrieverDiagnostics.from_documents(
            component_name="retriever",
            documents=docs,
            query="test query",
            top_k=5,
        )

        assert diag.component_name == "retriever"
        assert diag.retrieved_count == 2
        assert diag.query == "test query"
        assert diag.top_k_requested == 5
        assert len(diag.top_k_distribution) == 2
        assert diag.top_k_distribution[0].position == 1
        assert diag.top_k_distribution[0].document_id == "doc_1"
        assert diag.empty_retrieval_reason is None

    def test_retriever_diagnostics_empty_retrieval(self):
        from haystack.diagnostics.models import RetrieverDiagnostics, EmptyRetrievalReason

        diag = RetrieverDiagnostics.from_documents(
            component_name="retriever",
            documents=[],
            query="test query",
        )

        assert diag.retrieved_count == 0
        assert diag.empty_retrieval_reason is not None
        assert isinstance(diag.empty_retrieval_reason, EmptyRetrievalReason)

    def test_retriever_diagnostics_duplicates(self):
        from haystack.diagnostics.models import RetrieverDiagnostics

        docs = [
            Document(content="Document 1", score=0.9, id="doc_1"),
            Document(content="Document 2", score=0.8, id="doc_1"),
            Document(content="Document 3", score=0.7, id="doc_2"),
        ]

        diag = RetrieverDiagnostics.from_documents("retriever", docs)

        assert diag.duplicate_count == 1
        assert "doc_1" in diag.duplicate_documents

    def test_ranker_diagnostics_from_documents(self):
        from haystack.diagnostics.models import RankerDiagnostics, RerankChange

        input_docs = [
            Document(content="Document 1", score=0.9, id="doc_1"),
            Document(content="Document 2", score=0.8, id="doc_2"),
            Document(content="Document 3", score=0.7, id="doc_3"),
        ]

        output_docs = [
            Document(content="Document 3", score=0.95, id="doc_3"),
            Document(content="Document 1", score=0.85, id="doc_1"),
        ]

        diag = RankerDiagnostics.from_documents(
            component_name="ranker",
            input_documents=input_docs,
            output_documents=output_docs,
        )

        assert diag.component_name == "ranker"
        assert diag.input_count == 3
        assert diag.output_count == 2
        assert len(diag.rerank_changes) == 2

        doc_3_change = [c for c in diag.rerank_changes if c.document_id == "doc_3"][0]
        assert doc_3_change.original_position == 3
        assert doc_3_change.new_position == 1
        assert doc_3_change.position_change == 2

    def test_prompt_builder_diagnostics(self):
        from haystack.diagnostics.models import PromptBuilderDiagnostics, DocumentReference, LowRelevanceSnippet

        docs = [
            Document(content="Document 1 content", score=0.9, id="doc_1", meta={"source": "test"}),
            Document(content="Document 2 content", score=0.05, id="doc_2"),
        ]

        diag = PromptBuilderDiagnostics.from_documents_and_prompt(
            component_name="prompt_builder",
            documents=docs,
            prompt="Test prompt content",
            template="Test template",
            relevance_threshold=0.1,
        )

        assert diag.component_name == "prompt_builder"
        assert diag.template_used == "Test template"
        assert diag.prompt_length == len("Test prompt content")
        assert diag.referenced_document_count == 2
        assert len(diag.document_references) == 2

        assert diag.low_relevance_count == 1
        assert diag.low_relevance_snippets[0].document_id == "doc_2"
        assert diag.low_relevance_snippets[0].score < 0.1

    def test_diagnostics_summary(self):
        from haystack.diagnostics.models import (
            RetrievalDiagnostics,
            RetrievalDiagnosticsSummary,
            RetrieverDiagnostics,
            RankerDiagnostics,
            PromptBuilderDiagnostics,
        )

        diagnostics = RetrievalDiagnostics(run_id="test-run-123")

        retriever_diag = RetrieverDiagnostics(component_name="retriever", retrieved_count=5)
        ranker_diag = RankerDiagnostics(component_name="ranker", input_count=5, output_count=3)
        prompt_diag = PromptBuilderDiagnostics(
            component_name="prompt_builder", referenced_document_count=3, low_relevance_count=1
        )

        diagnostics.retrievers["retriever"] = retriever_diag
        diagnostics.rankers["ranker"] = ranker_diag
        diagnostics.prompt_builders["prompt_builder"] = prompt_diag

        summary = diagnostics.to_summary()

        assert isinstance(summary, RetrievalDiagnosticsSummary)
        assert summary.run_id == "test-run-123"
        assert summary.total_retrieved == 5
        assert summary.total_reranked == 3
        assert summary.documents_in_prompt == 3
        assert summary.has_low_relevance is True

        summary_dict = summary.to_dict()
        assert summary_dict["run_id"] == "test-run-123"
        assert summary_dict["total_retrieved"] == 5
        assert "retrievers" in summary_dict
        assert "rankers" in summary_dict
        assert "prompt_builders" in summary_dict


class TestRetrievalDiagnosticsContext:
    def test_enable_disable_diagnostics(self):
        from haystack.diagnostics import (
            enable_retrieval_diagnostics,
            disable_retrieval_diagnostics,
            is_retrieval_diagnostics_enabled,
            get_retrieval_diagnostics,
        )

        assert is_retrieval_diagnostics_enabled() is False
        assert get_retrieval_diagnostics() is None

        diagnostics = enable_retrieval_diagnostics()

        assert is_retrieval_diagnostics_enabled() is True
        assert get_retrieval_diagnostics() is diagnostics
        assert diagnostics.run_id is not None

        disable_retrieval_diagnostics()

        assert is_retrieval_diagnostics_enabled() is False
        assert get_retrieval_diagnostics() is None

    def test_context_manager_basic(self):
        from haystack.diagnostics import (
            retrieval_diagnostics,
            is_retrieval_diagnostics_enabled,
            get_retrieval_diagnostics,
        )

        assert is_retrieval_diagnostics_enabled() is False
        assert get_retrieval_diagnostics() is None

        with retrieval_diagnostics() as diag:
            assert is_retrieval_diagnostics_enabled() is True
            assert get_retrieval_diagnostics() is diag
            assert diag.run_id is not None

        assert is_retrieval_diagnostics_enabled() is False
        assert get_retrieval_diagnostics() is None

    def test_context_manager_nested(self):
        from haystack.diagnostics import (
            retrieval_diagnostics,
            is_retrieval_diagnostics_enabled,
            get_retrieval_diagnostics,
        )

        with retrieval_diagnostics() as outer_diag:
            assert is_retrieval_diagnostics_enabled() is True
            assert get_retrieval_diagnostics() is outer_diag

            with retrieval_diagnostics() as inner_diag:
                assert is_retrieval_diagnostics_enabled() is True
                assert get_retrieval_diagnostics() is outer_diag
                assert inner_diag is outer_diag

            assert is_retrieval_diagnostics_enabled() is True
            assert get_retrieval_diagnostics() is outer_diag

        assert is_retrieval_diagnostics_enabled() is False

    def test_diagnostics_context_isolation(self):
        from haystack.diagnostics import (
            enable_retrieval_diagnostics,
            disable_retrieval_diagnostics,
            is_retrieval_diagnostics_enabled,
            get_retrieval_diagnostics,
        )
        import contextvars

        ctx = contextvars.copy_context()

        def in_context():
            diag = enable_retrieval_diagnostics()
            assert is_retrieval_diagnostics_enabled() is True
            return diag.run_id

        run_id_in_ctx = ctx.run(in_context)

        assert is_retrieval_diagnostics_enabled() is False
        assert get_retrieval_diagnostics() is None


class TestPipelineRetrievalDiagnostics:
    def test_pipeline_diagnostics_disabled_by_default(self):
        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        result = pipe.run({
            "retriever": {"query": "test question", "top_k": 5},
            "prompt_builder": {"question": "test question"},
        })

        assert "_retrieval_diagnostics" not in result

    def test_pipeline_diagnostics_with_context_manager(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = pipe.run({
                "retriever": {"query": "test question", "top_k": 5},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert "run_id" in diagnostics
            assert "timestamp" in diagnostics
            assert "total_retrieved" in diagnostics
            assert "retrievers" in diagnostics
            assert "prompt_builders" in diagnostics

            assert diagnostics["total_retrieved"] == 3
            assert len(diagnostics["retrievers"]) == 1

            retriever_diag = diagnostics["retrievers"][0]
            assert retriever_diag["component_name"] == "retriever"
            assert retriever_diag["retrieved_count"] == 3
            assert retriever_diag["query"] == "test question"
            assert retriever_diag["top_k_requested"] == 5
            assert len(retriever_diag["top_k_distribution"]) == 3

    def test_pipeline_diagnostics_with_ranker(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("ranker", MockRanker())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "ranker.documents")
        pipe.connect("ranker", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = pipe.run({
                "retriever": {"query": "test question", "top_k": 5},
                "ranker": {"top_k": 2},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert "rankers" in diagnostics
            assert len(diagnostics["rankers"]) == 1

            ranker_diag = diagnostics["rankers"][0]
            assert ranker_diag["component_name"] == "ranker"
            assert ranker_diag["input_count"] == 3
            assert ranker_diag["output_count"] == 2
            assert len(ranker_diag["rerank_changes"]) == 2

    def test_pipeline_diagnostics_with_chat_prompt_builder(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("prompt_builder", MockChatPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder.messages", "generator.messages")

        with retrieval_diagnostics():
            result = pipe.run({
                "retriever": {"query": "test question"},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert "prompt_builders" in diagnostics
            assert len(diagnostics["prompt_builders"]) == 1

            prompt_diag = diagnostics["prompt_builders"][0]
            assert prompt_diag["component_name"] == "prompt_builder"
            assert prompt_diag["referenced_document_count"] == 3
            assert len(prompt_diag["document_references"]) == 3

    def test_pipeline_diagnostics_empty_retrieval(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = Pipeline()
        pipe.add_component("retriever", MockEmptyRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = pipe.run({
                "retriever": {"query": "this is a very long and specific test query", "top_k": 5},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert diagnostics["total_retrieved"] == 0
            assert diagnostics["has_empty_retrieval"] is True

            retriever_diag = diagnostics["retrievers"][0]
            assert retriever_diag["component_name"] == "retriever"
            assert retriever_diag["retrieved_count"] == 0
            assert retriever_diag["empty_retrieval_reason"] is not None
            assert retriever_diag["empty_retrieval_reason"] != "unknown"

    def test_pipeline_diagnostics_duplicate_documents(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = Pipeline()
        pipe.add_component("retriever", MockDuplicateRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = pipe.run({
                "retriever": {"query": "test question", "top_k": 5},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert diagnostics["total_retrieved"] == 3
            assert diagnostics["has_duplicates"] is True

            retriever_diag = diagnostics["retrievers"][0]
            assert retriever_diag["component_name"] == "retriever"
            assert retriever_diag["duplicate_count"] == 1
            assert len(retriever_diag["duplicate_documents"]) == 1
            assert "doc_0" in retriever_diag["duplicate_documents"]

    def test_pipeline_diagnostics_component_inputs_outputs_recorded(self):
        from haystack.diagnostics import retrieval_diagnostics, get_retrieval_diagnostics

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = pipe.run({
                "retriever": {"query": "test question"},
                "prompt_builder": {"question": "test question"},
            })

            diagnostics = get_retrieval_diagnostics()
            assert diagnostics is not None

            assert "retriever" in diagnostics.component_inputs
            assert "retriever" in diagnostics.component_outputs
            assert diagnostics.component_inputs["retriever"]["query"] == "test question"


class TestAsyncPipelineRetrievalDiagnostics:
    @pytest.mark.asyncio
    async def test_async_pipeline_diagnostics_disabled_by_default(self):
        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        result = await pipe.run_async({
            "retriever": {"query": "test question", "top_k": 5},
            "prompt_builder": {"question": "test question"},
        })

        assert "_retrieval_diagnostics" not in result

    @pytest.mark.asyncio
    async def test_async_pipeline_diagnostics_with_context_manager(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = await pipe.run_async({
                "retriever": {"query": "test question", "top_k": 5},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert "run_id" in diagnostics
            assert "total_retrieved" in diagnostics
            assert diagnostics["total_retrieved"] == 3

    def test_async_pipeline_sync_run_diagnostics(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = pipe.run({
                "retriever": {"query": "test question", "top_k": 5},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert "run_id" in diagnostics
            assert diagnostics["total_retrieved"] == 3

    @pytest.mark.asyncio
    async def test_async_pipeline_diagnostics_with_ranker(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever())
        pipe.add_component("ranker", MockRanker())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "ranker.documents")
        pipe.connect("ranker", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = await pipe.run_async({
                "retriever": {"query": "test question", "top_k": 5},
                "ranker": {"top_k": 2},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert "rankers" in diagnostics
            assert len(diagnostics["rankers"]) == 1
            ranker_diag = diagnostics["rankers"][0]
            assert ranker_diag["component_name"] == "ranker"
            assert ranker_diag["input_count"] == 3
            assert ranker_diag["output_count"] == 2

    @pytest.mark.asyncio
    async def test_async_pipeline_diagnostics_empty_retrieval(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockEmptyRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = await pipe.run_async({
                "retriever": {"query": "test question", "top_k": 5},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert diagnostics["total_retrieved"] == 0
            assert diagnostics["has_empty_retrieval"] is True

    @pytest.mark.asyncio
    async def test_async_pipeline_diagnostics_duplicate_documents(self):
        from haystack.diagnostics import retrieval_diagnostics

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockDuplicateRetriever())
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever", "prompt_builder.documents")
        pipe.connect("prompt_builder", "generator")

        with retrieval_diagnostics():
            result = await pipe.run_async({
                "retriever": {"query": "test question", "top_k": 5},
                "prompt_builder": {"question": "test question"},
            })

            assert "_retrieval_diagnostics" in result
            diagnostics = result["_retrieval_diagnostics"]

            assert diagnostics["has_duplicates"] is True


class TestComponentTypeDetection:
    def test_is_retriever_component(self):
        from haystack.core.pipeline.pipeline import _is_retriever_component

        retriever = MockRetriever()
        assert _is_retriever_component(retriever) is True

        generator = MockGenerator()
        assert _is_retriever_component(generator) is False

    def test_is_ranker_component(self):
        from haystack.core.pipeline.pipeline import _is_ranker_component

        ranker = MockRanker()
        assert _is_ranker_component(ranker) is True

        generator = MockGenerator()
        assert _is_ranker_component(generator) is False

    def test_is_prompt_builder_component(self):
        from haystack.core.pipeline.pipeline import _is_prompt_builder_component

        prompt_builder = MockPromptBuilder()
        assert _is_prompt_builder_component(prompt_builder) is True

        generator = MockGenerator()
        assert _is_prompt_builder_component(generator) is False

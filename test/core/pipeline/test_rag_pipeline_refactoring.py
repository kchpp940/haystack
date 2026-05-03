# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import asyncio
from typing import Any

import pytest

from haystack import AsyncPipeline, Document, Pipeline, component
from haystack.dataclasses import ChatMessage
from haystack.document_stores.in_memory import InMemoryDocumentStore


@component
class MockRetriever:
    """A mock retriever that returns predefined documents."""

    def __init__(self, documents: list[Document]):
        self.documents = documents

    @component.output_types(documents=list[Document])
    def run(self, query: str) -> dict[str, Any]:
        return {"documents": self.documents}

    @component.output_types(documents=list[Document])
    async def run_async(self, query: str) -> dict[str, Any]:
        return {"documents": self.documents}


@component
class MockRanker:
    """A mock ranker that takes documents and returns them (simulating reranking)."""

    def __init__(self, reverse: bool = False):
        self.reverse = reverse

    @component.output_types(documents=list[Document])
    def run(self, query: str, documents: list[Document]) -> dict[str, Any]:
        ranked = list(reversed(documents)) if self.reverse else documents
        return {"documents": ranked}

    @component.output_types(documents=list[Document])
    async def run_async(self, query: str, documents: list[Document]) -> dict[str, Any]:
        ranked = list(reversed(documents)) if self.reverse else documents
        return {"documents": ranked}


@component
class MockPromptBuilder:
    """A mock prompt builder that creates a prompt from documents and query."""

    @component.output_types(prompt=str)
    def run(self, query: str, documents: list[Document]) -> dict[str, Any]:
        doc_contents = "\n".join([f"- {doc.content}" for doc in documents])
        prompt = f"Query: {query}\nDocuments:\n{doc_contents}"
        return {"prompt": prompt}

    @component.output_types(prompt=str)
    async def run_async(self, query: str, documents: list[Document]) -> dict[str, Any]:
        doc_contents = "\n".join([f"- {doc.content}" for doc in documents])
        prompt = f"Query: {query}\nDocuments:\n{doc_contents}"
        return {"prompt": prompt}


@component
class MockGenerator:
    """A mock generator that takes a prompt and returns replies."""

    @component.output_types(replies=list[str])
    def run(self, prompt: str) -> dict[str, Any]:
        return {"replies": [f"Generated reply for: {prompt[:50]}..."]}

    @component.output_types(replies=list[str])
    async def run_async(self, prompt: str) -> dict[str, Any]:
        return {"replies": [f"Generated reply for: {prompt[:50]}..."]}


@component
class MockChatGenerator:
    """A mock chat generator that takes messages and returns replies."""

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages: list[ChatMessage]) -> dict[str, Any]:
        return {"replies": [ChatMessage.from_assistant(f"Reply to: {messages[-1].text[:50]}")]}

    @component.output_types(replies=list[ChatMessage])
    async def run_async(self, messages: list[ChatMessage]) -> dict[str, Any]:
        return {"replies": [ChatMessage.from_assistant(f"Reply to: {messages[-1].text[:50]}")]}


class TestRAGPipelineSync:
    """Test RAG pipeline with synchronous Pipeline."""

    def test_retriever_output_goes_to_prompt_builder(self):
        """Test that Retriever documents flow to PromptBuilder."""
        docs = [
            Document(content="Document 1: Paris is the capital of France."),
            Document(content="Document 2: Berlin is the capital of Germany."),
        ]

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            }
        )

        assert "generator" in result
        assert "replies" in result["generator"]
        assert len(result["generator"]["replies"]) == 1
        assert "Generated reply for:" in result["generator"]["replies"][0]

    def test_retriever_output_goes_to_ranker_then_prompt_builder(self):
        """Test that Retriever documents flow through Ranker to PromptBuilder."""
        docs = [
            Document(content="Document 1: Paris is the capital of France."),
            Document(content="Document 2: Berlin is the capital of Germany."),
            Document(content="Document 3: Rome is the capital of Italy."),
        ]

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("ranker", MockRanker(reverse=True))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "What is the capital of France?"},
                "ranker": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            }
        )

        assert "generator" in result
        assert "replies" in result["generator"]

    def test_include_outputs_from_gets_intermediate_documents(self):
        """Test that include_outputs_from can retrieve intermediate documents."""
        docs = [
            Document(content="Document 1: Paris is the capital of France."),
            Document(content="Document 2: Berlin is the capital of Germany."),
        ]

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            },
            include_outputs_from={"retriever", "prompt_builder"},
        )

        assert "retriever" in result
        assert "documents" in result["retriever"]
        assert len(result["retriever"]["documents"]) == 2
        assert result["retriever"]["documents"][0].content == "Document 1: Paris is the capital of France."

        assert "prompt_builder" in result
        assert "prompt" in result["prompt_builder"]
        assert "Query: What is the capital of France?" in result["prompt_builder"]["prompt"]
        assert "Document 1" in result["prompt_builder"]["prompt"]

        assert "generator" in result

    def test_include_outputs_from_with_ranker(self):
        """Test that include_outputs_from can retrieve Ranker's reranked documents."""
        docs = [
            Document(content="Document 1: Paris"),
            Document(content="Document 2: Berlin"),
            Document(content="Document 3: Rome"),
        ]

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("ranker", MockRanker(reverse=True))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "capitals"},
                "ranker": {"query": "capitals"},
                "prompt_builder": {"query": "capitals"},
            },
            include_outputs_from={"retriever", "ranker"},
        )

        assert "retriever" in result
        assert "ranker" in result

        assert result["retriever"]["documents"][0].content == "Document 1: Paris"
        assert result["ranker"]["documents"][0].content == "Document 3: Rome"

    def test_generator_output_unchanged(self):
        """Test that Generator output structure remains unchanged."""
        docs = [Document(content="Test document")]

        pipe = Pipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "test"},
                "prompt_builder": {"query": "test"},
            }
        )

        assert "generator" in result
        assert isinstance(result["generator"], dict)
        assert "replies" in result["generator"]
        assert isinstance(result["generator"]["replies"], list)
        assert len(result["generator"]["replies"]) == 1
        assert isinstance(result["generator"]["replies"][0], str)


class TestRAGPipelineAsync:
    """Test RAG pipeline with asynchronous AsyncPipeline."""

    @pytest.mark.asyncio
    async def test_retriever_output_goes_to_prompt_builder_async(self):
        """Test that Retriever documents flow to PromptBuilder in async pipeline."""
        docs = [
            Document(content="Document 1: Paris is the capital of France."),
            Document(content="Document 2: Berlin is the capital of Germany."),
        ]

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = await pipe.run_async(
            {
                "retriever": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            }
        )

        assert "generator" in result
        assert "replies" in result["generator"]
        assert len(result["generator"]["replies"]) == 1
        assert "Generated reply for:" in result["generator"]["replies"][0]

    @pytest.mark.asyncio
    async def test_retriever_output_goes_to_ranker_then_prompt_builder_async(self):
        """Test that Retriever documents flow through Ranker to PromptBuilder in async pipeline."""
        docs = [
            Document(content="Document 1: Paris is the capital of France."),
            Document(content="Document 2: Berlin is the capital of Germany."),
            Document(content="Document 3: Rome is the capital of Italy."),
        ]

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("ranker", MockRanker(reverse=True))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = await pipe.run_async(
            {
                "retriever": {"query": "What is the capital of France?"},
                "ranker": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            }
        )

        assert "generator" in result
        assert "replies" in result["generator"]

    @pytest.mark.asyncio
    async def test_include_outputs_from_gets_intermediate_documents_async(self):
        """Test that include_outputs_from can retrieve intermediate documents in async pipeline."""
        docs = [
            Document(content="Document 1: Paris is the capital of France."),
            Document(content="Document 2: Berlin is the capital of Germany."),
        ]

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = await pipe.run_async(
            {
                "retriever": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            },
            include_outputs_from={"retriever", "prompt_builder"},
        )

        assert "retriever" in result
        assert "documents" in result["retriever"]
        assert len(result["retriever"]["documents"]) == 2
        assert result["retriever"]["documents"][0].content == "Document 1: Paris is the capital of France."

        assert "prompt_builder" in result
        assert "prompt" in result["prompt_builder"]
        assert "Query: What is the capital of France?" in result["prompt_builder"]["prompt"]
        assert "Document 1" in result["prompt_builder"]["prompt"]

        assert "generator" in result

    @pytest.mark.asyncio
    async def test_include_outputs_from_with_ranker_async(self):
        """Test that include_outputs_from can retrieve Ranker's reranked documents in async pipeline."""
        docs = [
            Document(content="Document 1: Paris"),
            Document(content="Document 2: Berlin"),
            Document(content="Document 3: Rome"),
        ]

        pipe = AsyncPipeline()
        pipe.add_component("retriever", MockRetriever(documents=docs))
        pipe.add_component("ranker", MockRanker(reverse=True))
        pipe.add_component("prompt_builder", MockPromptBuilder())
        pipe.add_component("generator", MockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = await pipe.run_async(
            {
                "retriever": {"query": "capitals"},
                "ranker": {"query": "capitals"},
                "prompt_builder": {"query": "capitals"},
            },
            include_outputs_from={"retriever", "ranker"},
        )

        assert "retriever" in result
        assert "ranker" in result

        assert result["retriever"]["documents"][0].content == "Document 1: Paris"
        assert result["ranker"]["documents"][0].content == "Document 3: Rome"


class TestSyncAsyncBehaviorConsistency:
    """Test that synchronous and asynchronous pipelines behave consistently."""

    def test_sync_async_same_result_structure(self):
        """Test that sync and async pipelines return the same result structure."""
        docs = [
            Document(content="Document 1: Paris is the capital of France."),
            Document(content="Document 2: Berlin is the capital of Germany."),
        ]

        sync_pipe = Pipeline()
        sync_pipe.add_component("retriever", MockRetriever(documents=docs))
        sync_pipe.add_component("prompt_builder", MockPromptBuilder())
        sync_pipe.add_component("generator", MockGenerator())
        sync_pipe.connect("retriever.documents", "prompt_builder.documents")
        sync_pipe.connect("prompt_builder.prompt", "generator.prompt")

        async_pipe = AsyncPipeline()
        async_pipe.add_component("retriever", MockRetriever(documents=docs))
        async_pipe.add_component("prompt_builder", MockPromptBuilder())
        async_pipe.add_component("generator", MockGenerator())
        async_pipe.connect("retriever.documents", "prompt_builder.documents")
        async_pipe.connect("prompt_builder.prompt", "generator.prompt")

        sync_result = sync_pipe.run(
            {
                "retriever": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            },
            include_outputs_from={"retriever", "prompt_builder"},
        )

        async def run_async():
            return await async_pipe.run_async(
                {
                    "retriever": {"query": "What is the capital of France?"},
                    "prompt_builder": {"query": "What is the capital of France?"},
                },
                include_outputs_from={"retriever", "prompt_builder"},
            )

        async_result = asyncio.run(run_async())

        assert sync_result.keys() == async_result.keys()
        assert "retriever" in sync_result
        assert "retriever" in async_result
        assert "prompt_builder" in sync_result
        assert "prompt_builder" in async_result
        assert "generator" in sync_result
        assert "generator" in async_result

        assert len(sync_result["retriever"]["documents"]) == len(async_result["retriever"]["documents"])
        assert sync_result["prompt_builder"]["prompt"] == async_result["prompt_builder"]["prompt"]

    def test_sync_async_leaf_components_only(self):
        """Test that both sync and async return only leaf components by default."""
        docs = [Document(content="Test document")]

        sync_pipe = Pipeline()
        sync_pipe.add_component("retriever", MockRetriever(documents=docs))
        sync_pipe.add_component("prompt_builder", MockPromptBuilder())
        sync_pipe.add_component("generator", MockGenerator())
        sync_pipe.connect("retriever.documents", "prompt_builder.documents")
        sync_pipe.connect("prompt_builder.prompt", "generator.prompt")

        async_pipe = AsyncPipeline()
        async_pipe.add_component("retriever", MockRetriever(documents=docs))
        async_pipe.add_component("prompt_builder", MockPromptBuilder())
        async_pipe.add_component("generator", MockGenerator())
        async_pipe.connect("retriever.documents", "prompt_builder.documents")
        async_pipe.connect("prompt_builder.prompt", "generator.prompt")

        sync_result = sync_pipe.run(
            {
                "retriever": {"query": "test"},
                "prompt_builder": {"query": "test"},
            }
        )

        async def run_async():
            return await async_pipe.run_async(
                {
                    "retriever": {"query": "test"},
                    "prompt_builder": {"query": "test"},
                }
            )

        async_result = asyncio.run(run_async())

        assert list(sync_result.keys()) == list(async_result.keys())
        assert "generator" in sync_result
        assert "generator" in async_result
        assert "retriever" not in sync_result
        assert "retriever" not in async_result
        assert "prompt_builder" not in sync_result
        assert "prompt_builder" not in async_result


class TestEmptyOutputHandling:
    """Test handling of components that return empty dicts with include_outputs_from."""

    def test_empty_dict_in_include_outputs_from_sync(self):
        """Test that components returning empty dicts appear in results when in include_outputs_from."""

        @component
        class EmptyOutputComponent:
            @component.output_types()
            def run(self, value: str) -> dict:
                return {}

        pipe = Pipeline()
        pipe.add_component("producer", MockRetriever(documents=[Document(content="test")]))
        pipe.add_component("empty_processor", EmptyOutputComponent())
        pipe.add_component("consumer", MockPromptBuilder())
        pipe.connect("producer.documents", "consumer.documents")

        result = pipe.run(
            {
                "producer": {"query": "test"},
                "empty_processor": {"value": "test"},
                "consumer": {"query": "test"},
            },
            include_outputs_from={"producer", "empty_processor"},
        )

        assert "producer" in result
        assert "empty_processor" in result
        assert result["empty_processor"] == {}

    @pytest.mark.asyncio
    async def test_empty_dict_in_include_outputs_from_async(self):
        """Test that components returning empty dicts appear in results when in include_outputs_from (async)."""

        @component
        class EmptyOutputComponent:
            @component.output_types()
            def run(self, value: str) -> dict:
                return {}

            @component.output_types()
            async def run_async(self, value: str) -> dict:
                return {}

        pipe = AsyncPipeline()
        pipe.add_component("producer", MockRetriever(documents=[Document(content="test")]))
        pipe.add_component("empty_processor", EmptyOutputComponent())
        pipe.add_component("consumer", MockPromptBuilder())
        pipe.connect("producer.documents", "consumer.documents")

        result = await pipe.run_async(
            {
                "producer": {"query": "test"},
                "empty_processor": {"value": "test"},
                "consumer": {"query": "test"},
            },
            include_outputs_from={"producer", "empty_processor"},
        )

        assert "producer" in result
        assert "empty_processor" in result
        assert result["empty_processor"] == {}


class TestRealInMemoryComponents:
    """Test with real InMemory components to verify the refactoring works end-to-end."""

    def test_in_memory_bm25_retriever_to_prompt_builder(self):
        """Test using real InMemoryBM25Retriever with PromptBuilder."""
        from haystack.components.builders import PromptBuilder
        from haystack.components.retrievers.in_memory import InMemoryBM25Retriever

        document_store = InMemoryDocumentStore()
        document_store.write_documents([
            Document(content="Paris is the capital of France."),
            Document(content="Berlin is the capital of Germany."),
            Document(content="Madrid is the capital of Spain."),
        ])

        template = "Given these documents, answer the question.\nDocuments:\n{% for doc in documents %}\n{{ doc.content }}\n{% endfor %}\nQuestion: {{ query }}\nAnswer:"

        pipe = Pipeline()
        pipe.add_component("retriever", InMemoryBM25Retriever(document_store=document_store))
        pipe.add_component("prompt_builder", PromptBuilder(template=template))
        pipe.connect("retriever.documents", "prompt_builder.documents")

        result = pipe.run(
            {
                "retriever": {"query": "What is the capital of France?"},
                "prompt_builder": {"query": "What is the capital of France?"},
            },
            include_outputs_from={"retriever", "prompt_builder"},
        )

        assert "retriever" in result
        assert "documents" in result["retriever"]
        assert len(result["retriever"]["documents"]) > 0

        assert "prompt_builder" in result
        assert "prompt" in result["prompt_builder"]
        assert "What is the capital of France?" in result["prompt_builder"]["prompt"]
        assert "Paris" in result["prompt_builder"]["prompt"]


@component
class DetailedMockRetriever:
    """A mock retriever that returns documents with all fields populated (content, score, meta, id)."""

    def __init__(self, documents: list[Document]):
        self._documents = documents

    @component.output_types(documents=list[Document])
    def run(self, query: str) -> dict[str, Any]:
        return {"documents": self._documents}

    @component.output_types(documents=list[Document])
    async def run_async(self, query: str) -> dict[str, Any]:
        return {"documents": self._documents}


@component
class DetailedMockRanker:
    """A mock ranker that reranks documents and can modify scores to simulate real ranking."""

    def __init__(self, reverse: bool = True, assign_new_scores: bool = True):
        self.reverse = reverse
        self.assign_new_scores = assign_new_scores
        self.last_received_documents: list[Document] | None = None

    @component.output_types(documents=list[Document])
    def run(self, query: str, documents: list[Document]) -> dict[str, Any]:
        from dataclasses import replace

        self.last_received_documents = documents
        ranked = list(reversed(documents)) if self.reverse else documents
        if self.assign_new_scores:
            ranked = [replace(doc, score=1.0 - (i * 0.1)) for i, doc in enumerate(ranked)]
        return {"documents": ranked}

    @component.output_types(documents=list[Document])
    async def run_async(self, query: str, documents: list[Document]) -> dict[str, Any]:
        from dataclasses import replace

        self.last_received_documents = documents
        ranked = list(reversed(documents)) if self.reverse else documents
        if self.assign_new_scores:
            ranked = [replace(doc, score=1.0 - (i * 0.1)) for i, doc in enumerate(ranked)]
        return {"documents": ranked}


@component
class CapturingMockPromptBuilder:
    """A mock prompt builder that captures its inputs and uses all Document fields in the template."""

    def __init__(self):
        self.last_documents: list[Document] | None = None
        self.last_query: str | None = None

    @component.output_types(prompt=str)
    def run(self, query: str, documents: list[Document]) -> dict[str, Any]:
        self.last_documents = documents
        self.last_query = query
        doc_sections = []
        for i, doc in enumerate(documents):
            meta_str = ", ".join([f"{k}: {v}" for k, v in doc.meta.items()])
            section = (
                f"[Doc {i + 1}]\n"
                f"ID: {doc.id}\n"
                f"Content: {doc.content}\n"
                f"Score: {doc.score}\n"
                f"Meta: {meta_str}"
            )
            doc_sections.append(section)
        prompt = f"Query: {query}\n\n" + "\n\n".join(doc_sections)
        return {"prompt": prompt}

    @component.output_types(prompt=str)
    async def run_async(self, query: str, documents: list[Document]) -> dict[str, Any]:
        self.last_documents = documents
        self.last_query = query
        doc_sections = []
        for i, doc in enumerate(documents):
            meta_str = ", ".join([f"{k}: {v}" for k, v in doc.meta.items()])
            section = (
                f"[Doc {i + 1}]\n"
                f"ID: {doc.id}\n"
                f"Content: {doc.content}\n"
                f"Score: {doc.score}\n"
                f"Meta: {meta_str}"
            )
            doc_sections.append(section)
        prompt = f"Query: {query}\n\n" + "\n\n".join(doc_sections)
        return {"prompt": prompt}


@component
class CapturingMockGenerator:
    """A mock generator that captures the prompt it receives for verification."""

    def __init__(self):
        self.last_prompt: str | None = None

    @component.output_types(replies=list[str])
    def run(self, prompt: str) -> dict[str, Any]:
        self.last_prompt = prompt
        return {"replies": [f"Generated reply for prompt of length {len(prompt)}"]}

    @component.output_types(replies=list[str])
    async def run_async(self, prompt: str) -> dict[str, Any]:
        self.last_prompt = prompt
        return {"replies": [f"Generated reply for prompt of length {len(prompt)}"]}


class TestRAGDataFlowIntegrity:
    """
    Test data flow integrity in RAG Pipeline: Retriever → Ranker → PromptBuilder → Generator.

    Focus areas:
    1. Document fields (content, score, meta, id) preservation through the pipeline
    2. PromptBuilder template can access all Document fields after reranking
    3. Generator receives prompt with documents in the correct (reranked) order
    4. include_outputs_from retrieves intermediate results from all components
    """

    def create_test_documents(self) -> list[Document]:
        """Create test documents with all fields populated."""
        return [
            Document(
                id="doc-001",
                content="Paris is the capital of France. It is known for the Eiffel Tower.",
                score=0.95,
                meta={"source": "wikipedia", "language": "en", "page": 42},
            ),
            Document(
                id="doc-002",
                content="Berlin is the capital of Germany. It has a rich history.",
                score=0.85,
                meta={"source": "encyclopedia", "language": "en", "page": 15},
            ),
            Document(
                id="doc-003",
                content="Rome is the capital of Italy. The Colosseum is a famous landmark.",
                score=0.75,
                meta={"source": "travel_guide", "language": "en", "page": 8},
            ),
        ]

    def test_document_fields_preserved_through_ranker(self):
        """
        Test that Document fields (content, score, meta, id) are preserved
        when passing from Retriever through Ranker.
        """
        docs = self.create_test_documents()

        retriever = DetailedMockRetriever(documents=docs)
        ranker = DetailedMockRanker(reverse=True, assign_new_scores=False)

        pipe = Pipeline()
        pipe.add_component("retriever", retriever)
        pipe.add_component("ranker", ranker)
        pipe.connect("retriever.documents", "ranker.documents")

        result = pipe.run(
            {
                "retriever": {"query": "What is the capital of France?"},
                "ranker": {"query": "What is the capital of France?"},
            },
            include_outputs_from={"retriever", "ranker"},
        )

        assert "retriever" in result
        assert "ranker" in result

        retrieved_docs = result["retriever"]["documents"]
        ranked_docs = result["ranker"]["documents"]

        assert len(retrieved_docs) == 3
        assert len(ranked_docs) == 3

        assert retrieved_docs[0].id == "doc-001"
        assert retrieved_docs[1].id == "doc-002"
        assert retrieved_docs[2].id == "doc-003"

        assert ranked_docs[0].id == "doc-003"
        assert ranked_docs[1].id == "doc-002"
        assert ranked_docs[2].id == "doc-001"

        for doc in ranked_docs:
            original_doc = next(d for d in docs if d.id == doc.id)
            assert doc.content == original_doc.content
            assert doc.meta == original_doc.meta
            assert doc.id == original_doc.id

    def test_prompt_builder_accesses_all_document_fields(self):
        """
        Test that PromptBuilder can access all Document fields (content, score, meta, id)
        after documents have been reranked by Ranker.
        """
        docs = self.create_test_documents()

        prompt_builder = CapturingMockPromptBuilder()

        pipe = Pipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", prompt_builder)
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")

        result = pipe.run(
            {
                "retriever": {"query": "European capitals"},
                "ranker": {"query": "European capitals"},
                "prompt_builder": {"query": "European capitals"},
            },
            include_outputs_from={"retriever", "ranker", "prompt_builder"},
        )

        assert "prompt_builder" in result
        prompt = result["prompt_builder"]["prompt"]

        assert "Query: European capitals" in prompt

        assert "[Doc 1]" in prompt
        assert "ID: doc-003" in prompt
        assert "Content: Rome is the capital of Italy" in prompt
        assert "Score: 1.0" in prompt
        assert "source: travel_guide" in prompt

        assert "[Doc 2]" in prompt
        assert "ID: doc-002" in prompt
        assert "Content: Berlin is the capital of Germany" in prompt
        assert "Score: 0.9" in prompt
        assert "source: encyclopedia" in prompt

        assert "[Doc 3]" in prompt
        assert "ID: doc-001" in prompt
        assert "Content: Paris is the capital of France" in prompt
        assert "Score: 0.8" in prompt
        assert "source: wikipedia" in prompt

    def test_generator_receives_prompt_with_correct_order(self):
        """
        Test that Generator receives a prompt where documents appear
        in the same order as the Ranker output (reranked order).
        """
        docs = self.create_test_documents()

        generator = CapturingMockGenerator()

        pipe = Pipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", generator)
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "test query"},
                "ranker": {"query": "test query"},
                "prompt_builder": {"query": "test query"},
            },
            include_outputs_from={"ranker", "prompt_builder"},
        )

        assert generator.last_prompt is not None
        prompt = generator.last_prompt

        ranked_docs = result["ranker"]["documents"]
        assert len(ranked_docs) == 3
        assert ranked_docs[0].id == "doc-003"
        assert ranked_docs[1].id == "doc-002"
        assert ranked_docs[2].id == "doc-001"

        doc1_pos = prompt.find("[Doc 1]")
        doc2_pos = prompt.find("[Doc 2]")
        doc3_pos = prompt.find("[Doc 3]")

        assert doc1_pos < doc2_pos < doc3_pos

        assert prompt.find("ID: doc-003") < prompt.find("ID: doc-002") < prompt.find("ID: doc-001")

    def test_include_outputs_from_all_intermediate_components(self):
        """
        Test that include_outputs_from can retrieve intermediate results
        from retriever, ranker, and prompt_builder.
        """
        docs = self.create_test_documents()

        pipe = Pipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", CapturingMockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "full flow test"},
                "ranker": {"query": "full flow test"},
                "prompt_builder": {"query": "full flow test"},
            },
            include_outputs_from={"retriever", "ranker", "prompt_builder"},
        )

        assert "retriever" in result
        assert "documents" in result["retriever"]
        assert len(result["retriever"]["documents"]) == 3

        assert "ranker" in result
        assert "documents" in result["ranker"]
        assert len(result["ranker"]["documents"]) == 3

        assert result["retriever"]["documents"][0].id == "doc-001"
        assert result["ranker"]["documents"][0].id == "doc-003"

        assert "prompt_builder" in result
        assert "prompt" in result["prompt_builder"]
        assert "Query: full flow test" in result["prompt_builder"]["prompt"]

        assert "generator" in result
        assert "replies" in result["generator"]

    def test_default_returns_only_leaf_components(self):
        """
        Test that by default (without include_outputs_from),
        only leaf components (generator) are returned.
        """
        docs = self.create_test_documents()

        pipe = Pipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", CapturingMockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = pipe.run(
            {
                "retriever": {"query": "test"},
                "ranker": {"query": "test"},
                "prompt_builder": {"query": "test"},
            }
        )

        assert "generator" in result
        assert "retriever" not in result
        assert "ranker" not in result
        assert "prompt_builder" not in result


class TestRAGDataFlowIntegrityAsync:
    """
    Async version of TestRAGDataFlowIntegrity - tests the same data flow integrity
    but using AsyncPipeline.
    """

    def create_test_documents(self) -> list[Document]:
        """Create test documents with all fields populated."""
        return [
            Document(
                id="doc-001",
                content="Paris is the capital of France. It is known for the Eiffel Tower.",
                score=0.95,
                meta={"source": "wikipedia", "language": "en", "page": 42},
            ),
            Document(
                id="doc-002",
                content="Berlin is the capital of Germany. It has a rich history.",
                score=0.85,
                meta={"source": "encyclopedia", "language": "en", "page": 15},
            ),
            Document(
                id="doc-003",
                content="Rome is the capital of Italy. The Colosseum is a famous landmark.",
                score=0.75,
                meta={"source": "travel_guide", "language": "en", "page": 8},
            ),
        ]

    @pytest.mark.asyncio
    async def test_document_fields_preserved_through_ranker_async(self):
        """
        Async test: Document fields preserved through Ranker.
        """
        docs = self.create_test_documents()

        retriever = DetailedMockRetriever(documents=docs)
        ranker = DetailedMockRanker(reverse=True, assign_new_scores=False)

        pipe = AsyncPipeline()
        pipe.add_component("retriever", retriever)
        pipe.add_component("ranker", ranker)
        pipe.connect("retriever.documents", "ranker.documents")

        result = await pipe.run_async(
            {
                "retriever": {"query": "What is the capital of France?"},
                "ranker": {"query": "What is the capital of France?"},
            },
            include_outputs_from={"retriever", "ranker"},
        )

        assert "retriever" in result
        assert "ranker" in result

        retrieved_docs = result["retriever"]["documents"]
        ranked_docs = result["ranker"]["documents"]

        assert len(retrieved_docs) == 3
        assert len(ranked_docs) == 3

        assert retrieved_docs[0].id == "doc-001"
        assert ranked_docs[0].id == "doc-003"

        for doc in ranked_docs:
            original_doc = next(d for d in docs if d.id == doc.id)
            assert doc.content == original_doc.content
            assert doc.meta == original_doc.meta
            assert doc.id == original_doc.id

    @pytest.mark.asyncio
    async def test_prompt_builder_accesses_all_document_fields_async(self):
        """
        Async test: PromptBuilder can access all Document fields after reranking.
        """
        docs = self.create_test_documents()

        prompt_builder = CapturingMockPromptBuilder()

        pipe = AsyncPipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", prompt_builder)
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")

        result = await pipe.run_async(
            {
                "retriever": {"query": "European capitals"},
                "ranker": {"query": "European capitals"},
                "prompt_builder": {"query": "European capitals"},
            },
            include_outputs_from={"retriever", "ranker", "prompt_builder"},
        )

        assert "prompt_builder" in result
        prompt = result["prompt_builder"]["prompt"]

        assert "[Doc 1]" in prompt
        assert "ID: doc-003" in prompt
        assert "Score: 1.0" in prompt
        assert "source: travel_guide" in prompt

        assert "[Doc 2]" in prompt
        assert "ID: doc-002" in prompt
        assert "Score: 0.9" in prompt

        assert "[Doc 3]" in prompt
        assert "ID: doc-001" in prompt
        assert "Score: 0.8" in prompt

    @pytest.mark.asyncio
    async def test_generator_receives_prompt_with_correct_order_async(self):
        """
        Async test: Generator receives prompt with documents in reranked order.
        """
        docs = self.create_test_documents()

        generator = CapturingMockGenerator()

        pipe = AsyncPipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", generator)
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = await pipe.run_async(
            {
                "retriever": {"query": "test query"},
                "ranker": {"query": "test query"},
                "prompt_builder": {"query": "test query"},
            },
            include_outputs_from={"ranker", "prompt_builder"},
        )

        assert generator.last_prompt is not None
        prompt = generator.last_prompt

        ranked_docs = result["ranker"]["documents"]
        assert ranked_docs[0].id == "doc-003"
        assert ranked_docs[1].id == "doc-002"
        assert ranked_docs[2].id == "doc-001"

        assert prompt.find("ID: doc-003") < prompt.find("ID: doc-002") < prompt.find("ID: doc-001")

    @pytest.mark.asyncio
    async def test_include_outputs_from_all_intermediate_components_async(self):
        """
        Async test: include_outputs_from retrieves all intermediate results.
        """
        docs = self.create_test_documents()

        pipe = AsyncPipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", CapturingMockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = await pipe.run_async(
            {
                "retriever": {"query": "full flow test"},
                "ranker": {"query": "full flow test"},
                "prompt_builder": {"query": "full flow test"},
            },
            include_outputs_from={"retriever", "ranker", "prompt_builder"},
        )

        assert "retriever" in result
        assert "ranker" in result
        assert "prompt_builder" in result
        assert "generator" in result

        assert result["retriever"]["documents"][0].id == "doc-001"
        assert result["ranker"]["documents"][0].id == "doc-003"

    @pytest.mark.asyncio
    async def test_default_returns_only_leaf_components_async(self):
        """
        Async test: default returns only leaf components.
        """
        docs = self.create_test_documents()

        pipe = AsyncPipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", CapturingMockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        result = await pipe.run_async(
            {
                "retriever": {"query": "test"},
                "ranker": {"query": "test"},
                "prompt_builder": {"query": "test"},
            }
        )

        assert "generator" in result
        assert "retriever" not in result
        assert "ranker" not in result
        assert "prompt_builder" not in result


class TestSyncAsyncBehaviorConsistencyDetailed:
    """
    Detailed tests comparing Pipeline and AsyncPipeline behavior to ensure consistency.
    """

    def create_test_documents(self) -> list[Document]:
        return [
            Document(
                id="doc-001",
                content="Paris is the capital of France.",
                score=0.95,
                meta={"source": "wikipedia", "page": 42},
            ),
            Document(
                id="doc-002",
                content="Berlin is the capital of Germany.",
                score=0.85,
                meta={"source": "encyclopedia", "page": 15},
            ),
        ]

    def build_sync_pipeline(self, docs: list[Document]) -> tuple[Pipeline, dict]:
        """Build a synchronous pipeline and return inputs."""
        pipe = Pipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", CapturingMockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        inputs = {
            "retriever": {"query": "consistency test"},
            "ranker": {"query": "consistency test"},
            "prompt_builder": {"query": "consistency test"},
        }
        return pipe, inputs

    def build_async_pipeline(self, docs: list[Document]) -> tuple[AsyncPipeline, dict]:
        """Build an asynchronous pipeline and return inputs."""
        pipe = AsyncPipeline()
        pipe.add_component("retriever", DetailedMockRetriever(documents=docs))
        pipe.add_component("ranker", DetailedMockRanker(reverse=True, assign_new_scores=True))
        pipe.add_component("prompt_builder", CapturingMockPromptBuilder())
        pipe.add_component("generator", CapturingMockGenerator())
        pipe.connect("retriever.documents", "ranker.documents")
        pipe.connect("ranker.documents", "prompt_builder.documents")
        pipe.connect("prompt_builder.prompt", "generator.prompt")

        inputs = {
            "retriever": {"query": "consistency test"},
            "ranker": {"query": "consistency test"},
            "prompt_builder": {"query": "consistency test"},
        }
        return pipe, inputs

    def test_sync_async_result_keys_consistency(self):
        """Test that sync and async pipelines return the same result keys."""
        docs = self.create_test_documents()

        sync_pipe, sync_inputs = self.build_sync_pipeline(docs)
        async_pipe, async_inputs = self.build_async_pipeline(docs)

        sync_result = sync_pipe.run(sync_inputs, include_outputs_from={"retriever", "ranker", "prompt_builder"})

        async def run_async():
            return await async_pipe.run_async(
                async_inputs, include_outputs_from={"retriever", "ranker", "prompt_builder"}
            )

        async_result = asyncio.run(run_async())

        assert set(sync_result.keys()) == set(async_result.keys())
        assert "retriever" in sync_result
        assert "ranker" in sync_result
        assert "prompt_builder" in sync_result
        assert "generator" in sync_result

    def test_sync_async_document_order_consistency(self):
        """Test that sync and async pipelines produce the same document ordering."""
        docs = self.create_test_documents()

        sync_pipe, sync_inputs = self.build_sync_pipeline(docs)
        async_pipe, async_inputs = self.build_async_pipeline(docs)

        sync_result = sync_pipe.run(sync_inputs, include_outputs_from={"retriever", "ranker"})

        async def run_async():
            return await async_pipe.run_async(async_inputs, include_outputs_from={"retriever", "ranker"})

        async_result = asyncio.run(run_async())

        sync_retrieved = sync_result["retriever"]["documents"]
        async_retrieved = async_result["retriever"]["documents"]
        assert len(sync_retrieved) == len(async_retrieved)
        for s_doc, a_doc in zip(sync_retrieved, async_retrieved):
            assert s_doc.id == a_doc.id
            assert s_doc.content == a_doc.content

        sync_ranked = sync_result["ranker"]["documents"]
        async_ranked = async_result["ranker"]["documents"]
        assert len(sync_ranked) == len(async_ranked)
        for s_doc, a_doc in zip(sync_ranked, async_ranked):
            assert s_doc.id == a_doc.id
            assert s_doc.score == a_doc.score
            assert s_doc.meta == a_doc.meta

    def test_sync_async_leaf_only_consistency(self):
        """Test that both sync and async return only leaf components by default."""
        docs = self.create_test_documents()

        sync_pipe, sync_inputs = self.build_sync_pipeline(docs)
        async_pipe, async_inputs = self.build_async_pipeline(docs)

        sync_result = sync_pipe.run(sync_inputs)

        async def run_async():
            return await async_pipe.run_async(async_inputs)

        async_result = asyncio.run(run_async())

        assert list(sync_result.keys()) == ["generator"]
        assert list(async_result.keys()) == ["generator"]
        assert "retriever" not in sync_result
        assert "retriever" not in async_result

    def test_sync_async_prompt_content_consistency(self):
        """Test that sync and async pipelines produce identical prompt content."""
        docs = self.create_test_documents()

        sync_pipe, sync_inputs = self.build_sync_pipeline(docs)
        async_pipe, async_inputs = self.build_async_pipeline(docs)

        sync_result = sync_pipe.run(sync_inputs, include_outputs_from={"prompt_builder"})

        async def run_async():
            return await async_pipe.run_async(async_inputs, include_outputs_from={"prompt_builder"})

        async_result = asyncio.run(run_async())

        assert sync_result["prompt_builder"]["prompt"] == async_result["prompt_builder"]["prompt"]

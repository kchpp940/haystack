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

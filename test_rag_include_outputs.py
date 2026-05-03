"""Test script to simulate RAG pipeline and find include_outputs_from inconsistencies."""

import asyncio
from haystack import Document, Pipeline, AsyncPipeline, component


@component
class MockRetriever:
    """Mock retriever that returns documents."""
    
    def __init__(self, documents: list[Document] | None = None):
        self._documents = documents or [
            Document(content="Paris is the capital of France.", meta={"relevance": 0.9}),
            Document(content="Berlin is the capital of Germany.", meta={"relevance": 0.8}),
        ]
    
    @component.output_types(documents=list[Document])
    def run(self, query: str) -> dict:
        return {"documents": list(self._documents)}
    
    @component.output_types(documents=list[Document])
    async def run_async(self, query: str) -> dict:
        return self.run(query)


@component
class MockRanker:
    """Mock ranker that reranks documents."""
    
    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict:
        sorted_docs = sorted(documents, key=lambda d: d.meta.get("relevance", 0.0), reverse=True)
        return {"documents": sorted_docs}
    
    @component.output_types(documents=list[Document])
    async def run_async(self, documents: list[Document]) -> dict:
        return self.run(documents)


@component
class MockPromptBuilder:
    """Mock prompt builder."""
    
    @component.output_types(prompt=str)
    def run(self, documents: list[Document], query: str) -> dict:
        docs_content = "\n".join(doc.content for doc in documents)
        prompt = f"Query: {query}\nDocuments:\n{docs_content}\nAnswer:"
        return {"prompt": prompt}
    
    @component.output_types(prompt=str)
    async def run_async(self, documents: list[Document], query: str) -> dict:
        return self.run(documents, query)


@component
class MockGenerator:
    """Mock generator."""
    
    @component.output_types(replies=list[str], meta=dict)
    def run(self, prompt: str) -> dict:
        return {
            "replies": ["Based on the documents, Paris is the capital of France."],
            "meta": {"model": "mock-model"},
        }
    
    @component.output_types(replies=list[str], meta=dict)
    async def run_async(self, prompt: str) -> dict:
        return self.run(prompt)


def build_rag_pipeline(pipeline_class):
    """Build a RAG pipeline: Retriever -> Ranker -> PromptBuilder -> Generator."""
    pipe = pipeline_class()
    
    retriever = MockRetriever()
    ranker = MockRanker()
    prompt_builder = MockPromptBuilder()
    generator = MockGenerator()
    
    pipe.add_component("retriever", retriever)
    pipe.add_component("ranker", ranker)
    pipe.add_component("prompt_builder", prompt_builder)
    pipe.add_component("generator", generator)
    
    pipe.connect("retriever.documents", "ranker.documents")
    pipe.connect("ranker.documents", "prompt_builder.documents")
    pipe.connect("prompt_builder.prompt", "generator.prompt")
    
    return pipe


def test_sync_rag_pipeline():
    """Test sync RAG pipeline with include_outputs_from."""
    pipe = build_rag_pipeline(Pipeline)
    
    result = pipe.run(
        {
            "retriever": {"query": "What is the capital of France?"},
            "prompt_builder": {"query": "What is the capital of France?"},
        },
        include_outputs_from={"retriever", "ranker", "prompt_builder", "generator"},
    )
    
    print("Sync RAG Pipeline Result:")
    print(f"  Keys: {sorted(result.keys())}")
    for key in sorted(result.keys()):
        value = result[key]
        if key == "retriever":
            print(f"  {key}: documents count = {len(value.get('documents', []))}")
        elif key == "ranker":
            print(f"  {key}: documents count = {len(value.get('documents', []))}")
        elif key == "prompt_builder":
            print(f"  {key}: has prompt = {'prompt' in value}")
        elif key == "generator":
            print(f"  {key}: has replies = {'replies' in value}")
    
    # Assertions
    assert "retriever" in result, f"retriever should be in result. Keys: {result.keys()}"
    assert "ranker" in result, f"ranker should be in result. Keys: {result.keys()}"
    assert "prompt_builder" in result, f"prompt_builder should be in result. Keys: {result.keys()}"
    assert "generator" in result, f"generator should be in result. Keys: {result.keys()}"
    
    assert len(result["retriever"]["documents"]) == 2
    assert len(result["ranker"]["documents"]) == 2
    assert "prompt" in result["prompt_builder"]
    assert "replies" in result["generator"]
    
    print("✓ Sync RAG test passed!")
    return result


async def test_async_rag_pipeline():
    """Test async RAG pipeline with include_outputs_from."""
    pipe = build_rag_pipeline(AsyncPipeline)
    
    result = await pipe.run_async(
        {
            "retriever": {"query": "What is the capital of France?"},
            "prompt_builder": {"query": "What is the capital of France?"},
        },
        include_outputs_from={"retriever", "ranker", "prompt_builder", "generator"},
    )
    
    print("\nAsync RAG Pipeline Result (run_async):")
    print(f"  Keys: {sorted(result.keys())}")
    for key in sorted(result.keys()):
        value = result[key]
        if key == "retriever":
            print(f"  {key}: documents count = {len(value.get('documents', []))}")
        elif key == "ranker":
            print(f"  {key}: documents count = {len(value.get('documents', []))}")
        elif key == "prompt_builder":
            print(f"  {key}: has prompt = {'prompt' in value}")
        elif key == "generator":
            print(f"  {key}: has replies = {'replies' in value}")
    
    # Also test run_async_generator directly
    print("\nAsync Generator Outputs:")
    all_outputs = []
    async for partial in pipe.run_async_generator(
        {
            "retriever": {"query": "What is the capital of France?"},
            "prompt_builder": {"query": "What is the capital of France?"},
        },
        include_outputs_from={"retriever", "ranker", "prompt_builder", "generator"},
    ):
        all_outputs.append(partial)
        print(f"  Yielded keys: {sorted(partial.keys())}")
    
    print(f"\nTotal yielded: {len(all_outputs)}")
    print(f"Last yielded keys: {sorted(all_outputs[-1].keys()) if all_outputs else 'None'}")
    
    # Assertions for run_async result
    assert "retriever" in result, f"retriever should be in result. Keys: {result.keys()}"
    assert "ranker" in result, f"ranker should be in result. Keys: {result.keys()}"
    assert "prompt_builder" in result, f"prompt_builder should be in result. Keys: {result.keys()}"
    assert "generator" in result, f"generator should be in result. Keys: {result.keys()}"
    
    assert len(result["retriever"]["documents"]) == 2
    assert len(result["ranker"]["documents"]) == 2
    assert "prompt" in result["prompt_builder"]
    assert "replies" in result["generator"]
    
    print("✓ Async RAG test passed!")
    return result


@component
class EmptyRetriever:
    """Retriever that returns empty documents list."""
    
    @component.output_types(documents=list[Document])
    def run(self, query: str) -> dict:
        return {"documents": []}
    
    @component.output_types(documents=list[Document])
    async def run_async(self, query: str) -> dict:
        return {"documents": []}


def test_empty_retriever_sync():
    """Test sync pipeline with empty retriever."""
    pipe = Pipeline()
    
    retriever = EmptyRetriever()
    ranker = MockRanker()
    prompt_builder = MockPromptBuilder()
    
    pipe.add_component("retriever", retriever)
    pipe.add_component("ranker", ranker)
    pipe.add_component("prompt_builder", prompt_builder)
    
    pipe.connect("retriever.documents", "ranker.documents")
    pipe.connect("ranker.documents", "prompt_builder.documents")
    
    result = pipe.run(
        {
            "retriever": {"query": "test"},
            "prompt_builder": {"query": "test"},
        },
        include_outputs_from={"retriever", "ranker", "prompt_builder"},
    )
    
    print("\nSync Empty Retriever Result:")
    print(f"  Keys: {sorted(result.keys())}")
    for key in sorted(result.keys()):
        print(f"  {key}: {result[key]}")
    
    return result


async def test_empty_retriever_async():
    """Test async pipeline with empty retriever."""
    pipe = AsyncPipeline()
    
    retriever = EmptyRetriever()
    ranker = MockRanker()
    prompt_builder = MockPromptBuilder()
    
    pipe.add_component("retriever", retriever)
    pipe.add_component("ranker", ranker)
    pipe.add_component("prompt_builder", prompt_builder)
    
    pipe.connect("retriever.documents", "ranker.documents")
    pipe.connect("ranker.documents", "prompt_builder.documents")
    
    result = await pipe.run_async(
        {
            "retriever": {"query": "test"},
            "prompt_builder": {"query": "test"},
        },
        include_outputs_from={"retriever", "ranker", "prompt_builder"},
    )
    
    print("\nAsync Empty Retriever Result:")
    print(f"  Keys: {sorted(result.keys())}")
    for key in sorted(result.keys()):
        print(f"  {key}: {result[key]}")
    
    return result


if __name__ == "__main__":
    print("=" * 60)
    print("Testing RAG Pipeline include_outputs_from")
    print("=" * 60)
    
    # Test normal RAG pipeline
    sync_result = test_sync_rag_pipeline()
    async_result = asyncio.run(test_async_rag_pipeline())
    
    print("\n" + "=" * 60)
    print("Comparing sync and async RAG results...")
    print("=" * 60)
    
    print(f"Sync keys: {sorted(sync_result.keys())}")
    print(f"Async keys: {sorted(async_result.keys())}")
    
    assert sorted(sync_result.keys()) == sorted(async_result.keys()), \
        f"Keys mismatch! Sync: {sync_result.keys()}, Async: {async_result.keys()}"
    
    print("\n✓ RAG Pipeline keys match!")
    
    # Test empty retriever
    print("\n" + "=" * 60)
    print("Testing Empty Retriever Pipeline")
    print("=" * 60)
    
    sync_empty = test_empty_retriever_sync()
    async_empty = asyncio.run(test_empty_retriever_async())
    
    print("\n" + "=" * 60)
    print("Comparing empty retriever results...")
    print("=" * 60)
    
    print(f"Sync keys: {sorted(sync_empty.keys())}")
    print(f"Async keys: {sorted(async_empty.keys())}")
    
    assert sorted(sync_empty.keys()) == sorted(async_empty.keys()), \
        f"Keys mismatch! Sync: {sync_empty.keys()}, Async: {async_empty.keys()}"
    
    for key in sync_empty:
        print(f"  {key}: sync={sync_empty[key]}, async={async_empty[key]}")
        assert sync_empty[key] == async_empty[key], \
            f"Value mismatch for {key}! Sync: {sync_empty[key]}, Async: {async_empty[key]}"
    
    print("\n✓ All tests passed!")

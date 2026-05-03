"""
Test script to verify consistency between Pipeline and AsyncPipeline
when using include_outputs_from with empty outputs.
"""
import asyncio
from typing import Any, Dict, List
from haystack import Pipeline, Document, component
from haystack.core.pipeline.async_pipeline import AsyncPipeline


@component
class EmptyOutputComponent:
    """A component that returns empty outputs."""
    
    @component.output_types(documents=List[Document], extra=Dict[str, Any])
    def run(self, query: str = "") -> Dict[str, Any]:
        return {"documents": [], "extra": {}}


@component
class EmptyDictOutputComponent:
    """A component that returns empty dict."""
    
    @component.output_types(output=Dict[str, Any])
    def run(self, input_data: Any = None) -> Dict[str, Any]:
        return {"output": {}}


@component
class ConsumerComponent:
    """A component that consumes documents and produces something else."""
    
    @component.output_types(result=str)
    def run(self, documents: List[Document] = None) -> Dict[str, Any]:
        docs = documents or []
        return {"result": f"Consumed {len(docs)} documents"}


@component
class MockRetriever:
    """A mock retriever that returns some documents."""
    
    @component.output_types(documents=List[Document])
    def run(self, query: str = "") -> Dict[str, Any]:
        return {"documents": [
            Document(content="doc1"),
            Document(content="doc2"),
        ]}


@component
class MockRanker:
    """A mock ranker that reorders documents."""
    
    @component.output_types(documents=List[Document])
    def run(self, documents: List[Document] = None) -> Dict[str, Any]:
        docs = documents or []
        # Reverse order to show ranking effect
        return {"documents": list(reversed(docs))}


@component
class MockPromptBuilder:
    """A mock prompt builder."""
    
    @component.output_types(prompt=str)
    def run(self, documents: List[Document] = None, query: str = "") -> Dict[str, Any]:
        docs = documents or []
        doc_contents = "\n".join([d.content for d in docs])
        return {"prompt": f"Query: {query}\nDocs: {doc_contents}"}


@component
class MockGenerator:
    """A mock generator."""
    
    @component.output_types(replies=List[str])
    def run(self, prompt: str = "") -> Dict[str, Any]:
        return {"replies": [f"Generated response for: {prompt[:30]}..."]}


def test_sync_pipeline_empty_outputs():
    """Test sync Pipeline with empty outputs."""
    pipe = Pipeline()
    pipe.add_component("empty_comp", EmptyOutputComponent())
    pipe.add_component("consumer", ConsumerComponent())
    pipe.connect("empty_comp.documents", "consumer.documents")
    
    # Test with include_outputs_from
    result = pipe.run(
        data={"empty_comp": {"query": "test"}},
        include_outputs_from={"empty_comp", "consumer"}
    )
    
    print("=== Sync Pipeline Result ===")
    print(f"Keys: {list(result.keys())}")
    print(f"empty_comp: {result.get('empty_comp')}")
    print(f"consumer: {result.get('consumer')}")
    
    # Check if empty_comp is in result even with empty outputs
    assert "empty_comp" in result, f"empty_comp should be in result. Keys: {list(result.keys())}"
    assert "consumer" in result, f"consumer should be in result. Keys: {list(result.keys())}"
    
    return result


async def test_async_pipeline_empty_outputs():
    """Test async AsyncPipeline with empty outputs."""
    pipe = AsyncPipeline()
    pipe.add_component("empty_comp", EmptyOutputComponent())
    pipe.add_component("consumer", ConsumerComponent())
    pipe.connect("empty_comp.documents", "consumer.documents")
    
    # Test with include_outputs_from
    result = await pipe.run_async(
        data={"empty_comp": {"query": "test"}},
        include_outputs_from={"empty_comp", "consumer"}
    )
    
    print("\n=== Async Pipeline Result ===")
    print(f"Keys: {list(result.keys())}")
    print(f"empty_comp: {result.get('empty_comp')}")
    print(f"consumer: {result.get('consumer')}")
    
    # Check if empty_comp is in result even with empty outputs
    assert "empty_comp" in result, f"empty_comp should be in result. Keys: {list(result.keys())}"
    assert "consumer" in result, f"consumer should be in result. Keys: {list(result.keys())}"
    
    return result


def test_sync_rag_pipeline():
    """Test sync RAG pipeline."""
    pipe = Pipeline()
    pipe.add_component("retriever", MockRetriever())
    pipe.add_component("ranker", MockRanker())
    pipe.add_component("prompt_builder", MockPromptBuilder())
    pipe.add_component("generator", MockGenerator())
    
    pipe.connect("retriever.documents", "ranker.documents")
    pipe.connect("ranker.documents", "prompt_builder.documents")
    pipe.connect("prompt_builder.prompt", "generator.prompt")
    
    result = pipe.run(
        data={
            "retriever": {"query": "test query"},
            "prompt_builder": {"query": "test query"}
        },
        include_outputs_from={"retriever", "ranker", "prompt_builder", "generator"}
    )
    
    print("\n=== Sync RAG Pipeline Result ===")
    print(f"Keys: {list(result.keys())}")
    for key in result:
        print(f"  {key}: {result[key]}")
    
    return result


async def test_async_rag_pipeline():
    """Test async RAG pipeline."""
    pipe = AsyncPipeline()
    pipe.add_component("retriever", MockRetriever())
    pipe.add_component("ranker", MockRanker())
    pipe.add_component("prompt_builder", MockPromptBuilder())
    pipe.add_component("generator", MockGenerator())
    
    pipe.connect("retriever.documents", "ranker.documents")
    pipe.connect("ranker.documents", "prompt_builder.documents")
    pipe.connect("prompt_builder.prompt", "generator.prompt")
    
    result = await pipe.run_async(
        data={
            "retriever": {"query": "test query"},
            "prompt_builder": {"query": "test query"}
        },
        include_outputs_from={"retriever", "ranker", "prompt_builder", "generator"}
    )
    
    print("\n=== Async RAG Pipeline Result ===")
    print(f"Keys: {list(result.keys())}")
    for key in result:
        print(f"  {key}: {result[key]}")
    
    return result


def compare_results(sync_result, async_result, name=""):
    """Compare sync and async results."""
    print(f"\n=== Comparing {name} Results ===")
    print(f"Sync keys: {list(sync_result.keys())}")
    print(f"Async keys: {list(async_result.keys())}")
    
    sync_keys = set(sync_result.keys())
    async_keys = set(async_result.keys())
    
    if sync_keys != async_keys:
        print(f"WARNING: Keys differ!")
        print(f"  Sync only: {sync_keys - async_keys}")
        print(f"  Async only: {async_keys - sync_keys}")
        return False
    
    # Compare values for each key
    for key in sync_keys:
        sync_val = sync_result[key]
        async_val = async_result[key]
        
        # Special handling for documents
        if key in ["retriever", "ranker"]:
            sync_docs = sync_val.get("documents", [])
            async_docs = async_val.get("documents", [])
            
            sync_contents = [d.content for d in sync_docs]
            async_contents = [d.content for d in async_docs]
            
            if sync_contents != async_contents:
                print(f"WARNING: {key} documents differ!")
                print(f"  Sync: {sync_contents}")
                print(f"  Async: {async_contents}")
                return False
        elif sync_val != async_val:
            print(f"WARNING: {key} values differ!")
            print(f"  Sync: {sync_val}")
            print(f"  Async: {async_val}")
            return False
    
    print("Results are consistent!")
    return True


async def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Empty Outputs Consistency")
    print("=" * 60)
    
    # Test empty outputs
    sync_result = test_sync_pipeline_empty_outputs()
    async_result = await test_async_pipeline_empty_outputs()
    compare_results(sync_result, async_result, "Empty Outputs")
    
    print("\n" + "=" * 60)
    print("Testing RAG Pipeline Consistency")
    print("=" * 60)
    
    # Test RAG pipeline
    sync_rag = test_sync_rag_pipeline()
    async_rag = await test_async_rag_pipeline()
    compare_results(sync_rag, async_rag, "RAG Pipeline")


if __name__ == "__main__":
    asyncio.run(main())

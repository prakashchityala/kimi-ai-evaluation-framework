"""
Tests for DocumentLoader class
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from pathlib import Path
import tempfile
import shutil
from rag.document_loader import DocumentLoader


@pytest.fixture
def temp_data_dir():
    """Create temporary data directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_documents(temp_data_dir):
    """Create sample documents for testing."""
    # Create a text document
    txt_content = """This is a sample document about artificial intelligence.
AI is transforming the world. Machine learning is a subset of AI.
Deep learning uses neural networks."""
    
    txt_path = Path(temp_data_dir) / "sample.txt"
    txt_path.write_text(txt_content, encoding='utf-8')
    
    # Create a markdown document
    md_content = """# Machine Learning Guide

## What is ML?
Machine Learning is a branch of AI that focuses on learning from data.

## Types of ML
- Supervised Learning
- Unsupervised Learning
- Reinforcement Learning"""
    
    md_path = Path(temp_data_dir) / "guide.md"
    md_path.write_text(md_content, encoding='utf-8')
    
    return temp_data_dir, txt_content, md_content


def test_document_loader_initialization(temp_data_dir):
    """Test DocumentLoader initialization."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    assert loader.data_dir == Path(temp_data_dir)
    assert loader.documents == []
    assert Path(temp_data_dir).exists()


def test_load_text_file(temp_data_dir, sample_documents):
    """Test loading a single text file."""
    _, txt_content, _ = sample_documents
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    txt_path = Path(temp_data_dir) / "sample.txt"
    doc = loader.load_text_file(str(txt_path))
    
    assert doc is not None
    assert doc["content"] == txt_content
    assert doc["source"] == str(txt_path)
    assert doc["type"] == "text"
    assert doc["size"] == len(txt_content)
    assert doc["chunks"] == []


def test_load_text_file_not_found(temp_data_dir):
    """Test loading a non-existent file."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    result = loader.load_text_file("/nonexistent/file.txt")
    
    assert result is None


def test_load_directory(temp_data_dir, sample_documents):
    """Test loading all documents from directory."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    documents = loader.load_directory()
    
    # Should load both txt and md files
    assert len(documents) >= 2
    assert loader.documents == documents
    
    # Check document properties
    for doc in documents:
        assert "content" in doc
        assert "source" in doc
        assert "type" in doc
        assert len(doc["content"]) > 0


def test_load_directory_not_exists(temp_data_dir):
    """Test loading from non-existent directory."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    result = loader.load_directory(directory="/nonexistent/dir")
    
    assert result == []


def test_chunk_document_basic(temp_data_dir, sample_documents):
    """Test basic document chunking."""
    _, txt_content, _ = sample_documents
    
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    document = {
        "content": txt_content,
        "source": "test.txt",
        "type": "text"
    }
    
    chunks = loader.chunk_document(document, chunk_size=50, overlap=10)
    
    assert len(chunks) > 0
    
    # Check chunk structure
    for i, chunk in enumerate(chunks):
        assert "id" in chunk
        assert "content" in chunk
        assert "source" in chunk
        assert chunk["chunk_index"] == i
        assert "metadata" in chunk
        assert len(chunk["content"]) <= 50 or i == len(chunks) - 1


def test_chunk_document_overlap(temp_data_dir):
    """Test that chunks have proper overlap."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    content = "0123456789" * 10  # 100 characters
    document = {
        "content": content,
        "source": "test.txt",
        "type": "text"
    }
    
    chunks = loader.chunk_document(document, chunk_size=30, overlap=5)
    
    assert len(chunks) >= 3
    
    # Check that overlap exists between consecutive chunks
    for i in range(len(chunks) - 1):
        current_chunk = chunks[i]
        next_chunk = chunks[i + 1]
        
        # The end of current chunk should overlap with start of next chunk
        assert current_chunk["end_char"] > next_chunk["start_char"]


def test_chunk_document_small_chunk_size(temp_data_dir, sample_documents):
    """Test chunking with small chunk size."""
    _, txt_content, _ = sample_documents
    
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    document = {
        "content": txt_content,
        "source": "test.txt",
        "type": "text"
    }
    
    chunks = loader.chunk_document(document, chunk_size=20, overlap=5)
    
    # Should create multiple chunks
    assert len(chunks) > 1
    
    # All content should be preserved
    reconstructed = ""
    for chunk in chunks:
        reconstructed += chunk["content"]
    
    # Note: due to overlap, direct comparison won't work, but first chunk should start with document
    assert reconstructed.startswith(txt_content[:20])


def test_load_and_chunk_all(temp_data_dir, sample_documents):
    """Test loading and chunking all documents."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    all_chunks = loader.load_and_chunk_all(chunk_size=100)
    
    assert len(all_chunks) > 0
    assert len(loader.documents) >= 2
    
    # Verify that documents have chunks attached
    for doc in loader.documents:
        assert len(doc["chunks"]) > 0


def test_load_and_chunk_all_no_documents(temp_data_dir):
    """Test loading and chunking when no documents exist."""
    empty_dir = Path(temp_data_dir) / "empty"
    empty_dir.mkdir()
    
    loader = DocumentLoader(data_dir=str(empty_dir))
    all_chunks = loader.load_and_chunk_all()
    
    assert len(all_chunks) == 0
    assert len(loader.documents) == 0


def test_chunk_metadata(temp_data_dir):
    """Test that chunk metadata is correct."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    
    content = "Hello world! This is test content."
    document = {
        "content": content,
        "source": "test.txt",
        "type": "text"
    }
    
    chunks = loader.chunk_document(document, chunk_size=15, overlap=5)
    
    for i, chunk in enumerate(chunks):
        assert chunk["metadata"]["original_size"] == len(content)
        assert chunk["metadata"]["chunk_size"] == len(chunk["content"])
        assert chunk["start_char"] >= 0
        # The actual content should not exceed chunk_size limit
        assert len(chunk["content"]) <= 15
        # Metadata should match reality
        assert chunk["metadata"]["chunk_size"] == len(chunk["content"])


def test_supported_file_types(temp_data_dir):
    """Test that only supported file types are loaded."""
    # Create various file types
    Path(temp_data_dir, "doc.txt").write_text("text content")
    Path(temp_data_dir, "readme.md").write_text("markdown content")
    Path(temp_data_dir, "data.json").write_text('{"key": "value"}')
    Path(temp_data_dir, "image.png").write_text("not a real image")
    Path(temp_data_dir, "code.py").write_text("print('hello')")
    
    loader = DocumentLoader(data_dir=temp_data_dir)
    documents = loader.load_directory()
    
    # Should load only txt, md, and json files
    sources = [doc["source"] for doc in documents]
    
    assert any("doc.txt" in s for s in sources)
    assert any("readme.md" in s for s in sources)
    assert any("data.json" in s for s in sources)
    
    # Should not load png and py files
    assert not any("image.png" in s for s in sources)
    assert not any("code.py" in s for s in sources)


def test_chunk_id_uniqueness(temp_data_dir, sample_documents):
    """Test that chunk IDs are unique."""
    loader = DocumentLoader(data_dir=temp_data_dir)
    all_chunks = loader.load_and_chunk_all(chunk_size=100)
    
    chunk_ids = [chunk["id"] for chunk in all_chunks]
    
    # All IDs should be unique
    assert len(chunk_ids) == len(set(chunk_ids))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

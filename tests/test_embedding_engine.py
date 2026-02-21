"""
Tests for EmbeddingEngine class
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
from rag.embedding_engine import EmbeddingEngine


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-api-key"}):
        with patch('rag.embedding_engine.OpenAI') as mock_client:
            mock_instance = MagicMock()
            mock_client.return_value = mock_instance
            
            # Create mock embedding response
            def create_mock_embedding(embedding_values):
                mock_response = MagicMock()
                mock_response.data = [MagicMock()]
                mock_response.data[0].embedding = embedding_values
                return mock_response
            
            # Default embedding response
            test_embedding = [0.1] * 1536
            mock_instance.embeddings.create.return_value = create_mock_embedding(test_embedding)
            
            yield mock_client, mock_instance, create_mock_embedding


def test_embedding_engine_initialization(mock_openai_client):
    """Test EmbeddingEngine initialization."""
    mock_client, mock_instance, _ = mock_openai_client
    
    engine = EmbeddingEngine(model="text-embedding-ada-002")
    
    assert engine.model == "text-embedding-ada-002"
    assert engine.embedding_cache == {}
    assert engine.dimensions["text-embedding-ada-002"] == 1536


def test_embedding_engine_model_variants(mock_openai_client):
    """Test EmbeddingEngine with different model variants."""
    mock_client, mock_instance, _ = mock_openai_client
    
    models = [
        ("text-embedding-ada-002", 1536),
        ("text-embedding-3-small", 1536),
        ("text-embedding-3-large", 3072)
    ]
    
    for model, expected_dims in models:
        engine = EmbeddingEngine(model=model)
        assert engine.model == model
        assert engine.dimensions[model] == expected_dims


def test_create_embedding(mock_openai_client):
    """Test creating a single embedding."""
    mock_client, mock_instance, create_mock = mock_openai_client
    
    test_embedding = [0.1, 0.2, 0.3, 0.4, 0.5] + [0.0] * 1531
    mock_instance.embeddings.create.return_value = create_mock(test_embedding)
    
    engine = EmbeddingEngine()
    text = "Test text for embedding"
    
    embedding = engine.create_embedding(text)
    
    assert embedding == test_embedding
    assert len(embedding) == 1536
    
    # Verify API was called correctly
    call_args = mock_instance.embeddings.create.call_args
    assert call_args[1]['input'] == text
    assert call_args[1]['model'] == "text-embedding-ada-002"


def test_embedding_caching(mock_openai_client):
    """Test that embeddings are cached."""
    mock_client, mock_instance, create_mock = mock_openai_client
    
    test_embedding = [0.1] * 1536
    mock_instance.embeddings.create.return_value = create_mock(test_embedding)
    
    engine = EmbeddingEngine()
    text = "Test text"
    
    # First call
    embedding1 = engine.create_embedding(text)
    assert mock_instance.embeddings.create.call_count == 1
    
    # Second call - should use cache
    embedding2 = engine.create_embedding(text)
    assert mock_instance.embeddings.create.call_count == 1  # Still 1, not called again
    
    assert embedding1 == embedding2
    assert text in engine.embedding_cache


def test_create_embeddings_batch(mock_openai_client):
    """Test batch embedding creation."""
    mock_client, mock_instance, create_mock = mock_openai_client
    
    # Mock batch response
    def batch_create(**kwargs):
        texts = kwargs['input']
        mock_response = MagicMock()
        mock_response.data = []
        for i, text in enumerate(texts):
            item = MagicMock()
            item.embedding = [float(i) / 10] * 1536
            mock_response.data.append(item)
        return mock_response
    
    mock_instance.embeddings.create.side_effect = batch_create
    
    engine = EmbeddingEngine()
    texts = ["Text 1", "Text 2", "Text 3"]
    
    embeddings = engine.create_embeddings_batch(texts, batch_size=10)
    
    assert len(embeddings) == 3
    for embedding in embeddings:
        assert len(embedding) == 1536
    
    # Verify all texts are cached
    for text in texts:
        assert text in engine.embedding_cache


def test_batch_with_multiple_batches(mock_openai_client):
    """Test batch processing with multiple API calls."""
    mock_client, mock_instance, create_mock = mock_openai_client
    
    call_count = [0]
    
    def batch_create(**kwargs):
        call_count[0] += 1
        texts = kwargs['input']
        mock_response = MagicMock()
        mock_response.data = []
        for i, text in enumerate(texts):
            item = MagicMock()
            item.embedding = [float(call_count[0])] * 1536
            mock_response.data.append(item)
        return mock_response
    
    mock_instance.embeddings.create.side_effect = batch_create
    
    engine = EmbeddingEngine()
    texts = [f"Text {i}" for i in range(25)]
    
    embeddings = engine.create_embeddings_batch(texts, batch_size=10)
    
    assert len(embeddings) == 25
    # Should have made 3 API calls (10 + 10 + 5)
    assert mock_instance.embeddings.create.call_count == 3


def test_add_embeddings_to_chunks(mock_openai_client):
    """Test adding embeddings to document chunks."""
    mock_client, mock_instance, create_mock = mock_openai_client
    
    def batch_create(**kwargs):
        texts = kwargs['input']
        mock_response = MagicMock()
        mock_response.data = []
        for i, text in enumerate(texts):
            item = MagicMock()
            item.embedding = [float(i) / 10] * 1536
            mock_response.data.append(item)
        return mock_response
    
    mock_instance.embeddings.create.side_effect = batch_create
    
    engine = EmbeddingEngine()
    
    chunks = [
        {"content": "Chunk 1 content", "id": "chunk_1"},
        {"content": "Chunk 2 content", "id": "chunk_2"},
        {"content": "Chunk 3 content", "id": "chunk_3"}
    ]
    
    result_chunks = engine.add_embeddings_to_chunks(chunks)
    
    assert len(result_chunks) == 3
    for chunk in result_chunks:
        assert "embedding" in chunk
        assert "embedding_model" in chunk
        assert len(chunk["embedding"]) == 1536
        assert chunk["embedding_model"] == "text-embedding-ada-002"


def test_compute_similarity_identical(mock_openai_client):
    """Test cosine similarity of identical vectors."""
    mock_client, mock_instance, _ = mock_openai_client
    
    engine = EmbeddingEngine()
    
    embedding = [1.0, 2.0, 3.0]
    similarity = engine.compute_similarity(embedding, embedding)
    
    # Identical vectors should have similarity of 1.0
    assert abs(similarity - 1.0) < 0.0001


def test_compute_similarity_orthogonal(mock_openai_client):
    """Test cosine similarity of orthogonal vectors."""
    mock_client, mock_instance, _ = mock_openai_client
    
    engine = EmbeddingEngine()
    
    embedding1 = [1.0, 0.0, 0.0]
    embedding2 = [0.0, 1.0, 0.0]
    
    similarity = engine.compute_similarity(embedding1, embedding2)
    
    # Orthogonal vectors should have similarity of 0
    assert abs(similarity) < 0.0001


def test_compute_similarity_opposite(mock_openai_client):
    """Test cosine similarity of opposite vectors."""
    mock_client, mock_instance, _ = mock_openai_client
    
    engine = EmbeddingEngine()
    
    embedding1 = [1.0, 2.0, 3.0]
    embedding2 = [-1.0, -2.0, -3.0]
    
    similarity = engine.compute_similarity(embedding1, embedding2)
    
    # Opposite vectors should have similarity of -1.0
    assert abs(similarity - (-1.0)) < 0.0001


def test_compute_similarity_zero_vector(mock_openai_client):
    """Test cosine similarity with zero vector."""
    mock_client, mock_instance, _ = mock_openai_client
    
    engine = EmbeddingEngine()
    
    embedding1 = [1.0, 2.0, 3.0]
    zero_vector = [0.0, 0.0, 0.0]
    
    similarity = engine.compute_similarity(embedding1, zero_vector)
    
    # Similarity with zero vector should be 0
    assert similarity == 0.0


def test_compute_similarity_partial(mock_openai_client):
    """Test cosine similarity of partially similar vectors."""
    mock_client, mock_instance, _ = mock_openai_client
    
    engine = EmbeddingEngine()
    
    embedding1 = [1.0, 0.0, 0.0]
    embedding2 = [1.0, 1.0, 0.0]
    
    similarity = engine.compute_similarity(embedding1, embedding2)
    
    # Should be between 0 and 1
    assert 0 < similarity < 1
    # Normalize: [1,0,0] dot [1,1,0] / (1 * sqrt(2)) = 1 / sqrt(2) ≈ 0.707
    assert abs(similarity - 0.7071) < 0.01


def test_embedding_engine_error_handling(mock_openai_client):
    """Test error handling in embedding creation."""
    mock_client, mock_instance, _ = mock_openai_client
    
    # Mock an error response
    mock_instance.embeddings.create.side_effect = Exception("API Error")
    
    engine = EmbeddingEngine()
    embedding = engine.create_embedding("Test text")
    
    # Should return zero vector on error
    assert embedding == [0.0] * 1536


def test_embedding_batch_error_handling(mock_openai_client):
    """Test error handling in batch embedding creation."""
    mock_client, mock_instance, _ = mock_openai_client
    
    # Mock an error response
    mock_instance.embeddings.create.side_effect = Exception("API Error")
    
    engine = EmbeddingEngine()
    texts = ["Text 1", "Text 2"]
    embeddings = engine.create_embeddings_batch(texts)
    
    # Should return zero vectors on error
    assert len(embeddings) == 2
    assert all(emb == [0.0] * 1536 for emb in embeddings)


def test_embedding_cache_isolation(mock_openai_client):
    """Test that embeddings from different texts are cached separately."""
    mock_client, mock_instance, create_mock = mock_openai_client
    
    call_count = [0]
    
    def create_sequential(**kwargs):
        call_count[0] += 1
        text = kwargs['input']
        return create_mock([float(call_count[0])] * 1536)
    
    mock_instance.embeddings.create.side_effect = create_sequential
    
    engine = EmbeddingEngine()
    
    emb1 = engine.create_embedding("Text A")
    emb2 = engine.create_embedding("Text B")
    
    # Should be different
    assert emb1[0] != emb2[0]
    
    # But retrieval should return same cached values
    emb1_cached = engine.create_embedding("Text A")
    assert emb1 == emb1_cached


def test_embedding_consistency_across_batches(mock_openai_client):
    """Test that batch and single embeddings give same results."""
    mock_client, mock_instance, create_mock = mock_openai_client
    
    # Use deterministic embeddings based on text hash
    def consistent_create(**kwargs):
        texts = kwargs['input']
        if isinstance(texts, str):
            texts = [texts]
        
        mock_response = MagicMock()
        mock_response.data = []
        for text in texts:
            item = MagicMock()
            # Deterministic hash-based embedding
            hash_val = hash(text) % 100 / 100.0
            item.embedding = [hash_val] * 1536
            mock_response.data.append(item)
        return mock_response
    
    mock_instance.embeddings.create.side_effect = consistent_create
    
    engine = EmbeddingEngine()
    
    text = "Consistent text"
    
    # Single embedding
    emb_single = engine.create_embedding(text)
    
    # Clear cache and get via batch
    engine.embedding_cache.clear()
    emb_batch = engine.create_embeddings_batch([text])[0]
    
    assert emb_single == emb_batch


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

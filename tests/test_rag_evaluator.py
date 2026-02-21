"""
Tests for RAGEvaluator class
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from unittest.mock import Mock, patch, MagicMock
import numpy as np
from rag.rag_evaluator import RAGEvaluator


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-api-key"}):
        with patch('rag.rag_evaluator.OpenAI') as mock_client:
            mock_instance = MagicMock()
            mock_client.return_value = mock_instance
            yield mock_client, mock_instance


def test_rag_evaluator_initialization(mock_openai_client):
    """Test RAGEvaluator initialization."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    assert evaluator.client is not None


def test_evaluate_retrieval_no_docs(mock_openai_client):
    """Test retrieval evaluation with no documents."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    result = evaluator.evaluate_retrieval("test query", [])
    
    assert result["num_docs_retrieved"] == 0
    assert len(result["issues"]) > 0
    assert "No documents retrieved" in result["issues"]
    assert result["metrics"]["retrieval_success"] == 0.0


def test_evaluate_retrieval_with_docs(mock_openai_client):
    """Test retrieval evaluation with documents."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    retrieved_docs = [
        {
            "id": "doc1",
            "content": "Content 1",
            "metadata": {"source": "file1.txt"},
            "score": 0.9
        },
        {
            "id": "doc2",
            "content": "Content 2",
            "metadata": {"source": "file2.txt"},
            "score": 0.8
        }
    ]
    
    result = evaluator.evaluate_retrieval("test query", retrieved_docs)
    
    assert result["num_docs_retrieved"] == 2
    assert abs(result["metrics"]["avg_score"] - 0.85) < 0.0001  # Use tolerance for floating point
    assert result["metrics"]["min_score"] == 0.8
    assert result["metrics"]["max_score"] == 0.9
    assert result["metrics"]["source_diversity"] == 2
    assert result["metrics"]["retrieval_success"] == 1.0


def test_evaluate_retrieval_low_scores(mock_openai_client):
    """Test retrieval evaluation with low relevance scores."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    retrieved_docs = [
        {
            "id": "doc1",
            "content": "Content 1",
            "metadata": {"source": "file1.txt"},
            "score": 0.4
        },
        {
            "id": "doc2",
            "content": "Content 2",
            "metadata": {"source": "file2.txt"},
            "score": 0.3
        }
    ]
    
    result = evaluator.evaluate_retrieval("test query", retrieved_docs)
    
    assert result["metrics"]["retrieval_success"] <= 0.5
    assert any("low relevance" in issue.lower() for issue in result["issues"])


def test_evaluate_retrieval_single_source(mock_openai_client):
    """Test retrieval evaluation with single source (low diversity)."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    retrieved_docs = [
        {
            "id": "doc1",
            "content": "Content 1",
            "metadata": {"source": "file1.txt"},
            "score": 0.9
        },
        {
            "id": "doc2",
            "content": "Content 2",
            "metadata": {"source": "file1.txt"},
            "score": 0.8
        }
    ]
    
    result = evaluator.evaluate_retrieval("test query", retrieved_docs)
    
    assert result["metrics"]["source_diversity"] == 1
    assert any("single source" in issue.lower() for issue in result["issues"])


def test_detect_hallucination_no_hallucination(mock_openai_client):
    """Test hallucination detection - no hallucination."""
    mock_client, mock_instance = mock_openai_client
    
    # Mock LLM response indicating no hallucination
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = """HALLUCINATION_SCORE: 2
UNSUPPORTED_CLAIMS: None
SUPPORTED_CLAIMS: All claims are supported by context
CONFIDENCE: HIGH
EXPLANATION: The answer closely follows the provided context."""
    
    mock_instance.chat.completions.create.return_value = mock_response
    
    evaluator = RAGEvaluator()
    
    answer = "The company provides laptops and monitors."
    contexts = ["The company provides laptops and monitors to all remote workers."]
    query = "What equipment does the company provide?"
    
    result = evaluator.detect_hallucination(answer, contexts, query)
    
    assert result["hallucination_score"] == 2
    assert result["is_hallucination"] is False
    assert result["confidence"] == "HIGH"
    assert result["risk_level"] == "LOW"


def test_detect_hallucination_with_hallucination(mock_openai_client):
    """Test hallucination detection - contains hallucination."""
    mock_client, mock_instance = mock_openai_client
    
    # Mock LLM response indicating hallucination
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = """HALLUCINATION_SCORE: 8
UNSUPPORTED_CLAIMS: Company provides free flights
SUPPORTED_CLAIMS: Company provides laptops
CONFIDENCE: HIGH
EXPLANATION: "Free flights" is not mentioned in the context."""
    
    mock_instance.chat.completions.create.return_value = mock_response
    
    evaluator = RAGEvaluator()
    
    answer = "The company provides laptops and free flights."
    contexts = ["The company provides laptops to remote workers."]
    query = "What benefits does the company provide?"
    
    result = evaluator.detect_hallucination(answer, contexts, query)
    
    assert result["hallucination_score"] == 8
    assert result["is_hallucination"] is True
    assert result["risk_level"] == "HIGH"


def test_detect_hallucination_medium_risk(mock_openai_client):
    """Test hallucination detection - medium risk."""
    mock_client, mock_instance = mock_openai_client
    
    # Mock LLM response with medium hallucination
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = """HALLUCINATION_SCORE: 5
UNSUPPORTED_CLAIMS: Some details unclear
SUPPORTED_CLAIMS: Main points supported
CONFIDENCE: MEDIUM
EXPLANATION: Partially supported by context."""
    
    mock_instance.chat.completions.create.return_value = mock_response
    
    evaluator = RAGEvaluator()
    
    answer = "The company provides equipment."
    contexts = ["Equipment provision details are in the policy."]
    query = "What equipment?"
    
    result = evaluator.detect_hallucination(answer, contexts, query)
    
    assert result["hallucination_score"] == 5
    assert result["is_hallucination"] is False
    assert result["risk_level"] == "MEDIUM"


def test_detect_hallucination_error_handling(mock_openai_client):
    """Test hallucination detection error handling."""
    mock_client, mock_instance = mock_openai_client
    
    # Mock API error
    mock_instance.chat.completions.create.side_effect = Exception("API Error")
    
    evaluator = RAGEvaluator()
    
    answer = "Test answer"
    contexts = ["Test context"]
    query = "Test query"
    
    result = evaluator.detect_hallucination(answer, contexts, query)
    
    assert result["hallucination_score"] is None
    assert result["is_hallucination"] is None
    assert "error" in result


def test_evaluate_answer_completeness_no_aspects(mock_openai_client):
    """Test completeness evaluation without expected aspects."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    result = evaluator.evaluate_answer_completeness(
        "What equipment?",
        "Laptops and monitors",
        expected_aspects=None
    )
    
    assert result["completeness_score"] is None
    assert "no expected" in result.get("note", "").lower()


def test_evaluate_answer_completeness_all_covered(mock_openai_client):
    """Test completeness evaluation - all aspects covered."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    answer = "The company provides laptops, monitors, keyboards, mice, and headsets."
    expected_aspects = ["laptop", "monitor", "keyboard", "mice", "headset"]
    
    result = evaluator.evaluate_answer_completeness(
        "What equipment?",
        answer,
        expected_aspects=expected_aspects
    )
    
    assert result["completeness_score"] == 10.0
    assert result["coverage_percentage"] == 100.0
    assert len(result["covered_aspects"]) == 5
    assert len(result["missing_aspects"]) == 0


def test_evaluate_answer_completeness_partial_coverage(mock_openai_client):
    """Test completeness evaluation - partial coverage."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    answer = "The company provides laptops and monitors."
    expected_aspects = ["laptop", "monitor", "keyboard", "mouse", "headset"]
    
    result = evaluator.evaluate_answer_completeness(
        "What equipment?",
        answer,
        expected_aspects=expected_aspects
    )
    
    assert result["completeness_score"] == 4.0  # 2/5 = 0.4 * 10
    assert result["coverage_percentage"] == 40.0
    assert len(result["covered_aspects"]) == 2
    assert len(result["missing_aspects"]) == 3


def test_evaluate_answer_completeness_no_coverage(mock_openai_client):
    """Test completeness evaluation - no coverage."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    answer = "The weather is nice."
    expected_aspects = ["laptop", "monitor"]
    
    result = evaluator.evaluate_answer_completeness(
        "What equipment?",
        answer,
        expected_aspects=expected_aspects
    )
    
    assert result["completeness_score"] == 0.0
    assert result["coverage_percentage"] == 0.0
    assert len(result["covered_aspects"]) == 0
    assert len(result["missing_aspects"]) == 2


def test_full_rag_evaluation(mock_openai_client):
    """Test complete RAG evaluation."""
    mock_client, mock_instance = mock_openai_client
    
    # Mock hallucination detection
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "HALLUCINATION_SCORE: 2\nCONFIDENCE: HIGH"
    mock_instance.chat.completions.create.return_value = mock_response
    
    evaluator = RAGEvaluator()
    
    query = "What equipment?"
    answer = "Laptops, monitors, keyboards, mice, and headsets."
    
    retrieved_docs = [
        {
            "id": "doc1",
            "content": "The company will provide: Laptop computer, External monitor, Keyboard and mouse, Headset for meetings",
            "metadata": {"source": "file1.txt"},
            "score": 0.92
        }
    ]
    
    expected_aspects = ["laptop", "monitor", "keyboard", "mouse", "headset"]
    
    result = evaluator.full_rag_evaluation(query, answer, retrieved_docs, expected_aspects)
    
    assert "overall_score" in result
    assert "retrieval" in result
    assert "hallucination" in result
    assert "completeness" in result
    assert "recommendations" in result
    assert result["overall_score"] > 0


def test_full_rag_evaluation_poor_quality(mock_openai_client):
    """Test complete RAG evaluation with poor quality."""
    mock_client, mock_instance = mock_openai_client
    
    # Mock hallucination detection - high hallucination
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "HALLUCINATION_SCORE: 9\nCONFIDENCE: HIGH"
    mock_instance.chat.completions.create.return_value = mock_response
    
    evaluator = RAGEvaluator()
    
    query = "What equipment?"
    answer = "The company provides flying cars and teleportation devices."  # Clearly hallucinated
    
    retrieved_docs = [
        {
            "id": "doc1",
            "content": "The company will provide: Laptop computer",
            "metadata": {"source": "file1.txt"},
            "score": 0.3  # Low score
        }
    ]
    
    expected_aspects = ["laptop", "monitor"]
    
    result = evaluator.full_rag_evaluation(query, answer, retrieved_docs, expected_aspects)
    
    # Should have recommendations for hallucination and retrieval issues
    assert any("hallucination" in rec.lower() or "context" in rec.lower() for rec in result["recommendations"])


def test_recommendations_good_system(mock_openai_client):
    """Test recommendations for well-performing system."""
    mock_client, mock_instance = mock_openai_client
    
    # Mock hallucination detection - no hallucination
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "HALLUCINATION_SCORE: 1\nCONFIDENCE: HIGH"
    mock_instance.chat.completions.create.return_value = mock_response
    
    evaluator = RAGEvaluator()
    
    query = "What equipment?"
    answer = "Laptops and monitors."
    
    retrieved_docs = [
        {
            "id": "doc1",
            "content": "Company provides laptops and monitors",
            "metadata": {"source": "file1.txt"},
            "score": 0.95
        },
        {
            "id": "doc2",
            "content": "Monitor specifications",
            "metadata": {"source": "file2.txt"},
            "score": 0.9
        }
    ]
    
    expected_aspects = ["laptop", "monitor"]
    
    result = evaluator.full_rag_evaluation(query, answer, retrieved_docs, expected_aspects)
    
    # Should recommend maintaining current configuration
    assert any("maintain" in rec.lower() or "performing well" in rec.lower() for rec in result["recommendations"])


def test_evaluate_retrieval_score_distribution(mock_openai_client):
    """Test that score statistics are calculated correctly."""
    mock_client, mock_instance = mock_openai_client
    
    evaluator = RAGEvaluator()
    
    retrieved_docs = [
        {"id": "doc1", "content": "C1", "metadata": {"source": "f1"}, "score": 0.9},
        {"id": "doc2", "content": "C2", "metadata": {"source": "f1"}, "score": 0.8},
        {"id": "doc3", "content": "C3", "metadata": {"source": "f1"}, "score": 0.7}
    ]
    
    result = evaluator.evaluate_retrieval("test", retrieved_docs)
    
    expected_mean = np.mean([0.9, 0.8, 0.7])
    expected_std = np.std([0.9, 0.8, 0.7])
    
    assert abs(result["metrics"]["avg_score"] - expected_mean) < 0.001
    assert abs(result["metrics"]["score_std"] - expected_std) < 0.001


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""
Tests for MultiStepAgent class
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pytest
from unittest.mock import Mock, patch, MagicMock
import json
from multi_step_agent import MultiStepAgent
from openai import OpenAIError


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-api-key"}):
        with patch('multi_step_agent.OpenAI') as mock_client:
            mock_instance = MagicMock()
            mock_client.return_value = mock_instance
            
            # Mock structured response
            structured_response = {
                "steps": [
                    {"step": 1, "thought": "Identify the problem", "action": "Parse input"},
                    {"step": 2, "thought": "Calculate percentage", "action": "500 * 0.6 = 300 engineers"},
                    {"step": 3, "thought": "Calculate senior engineers", "action": "300 * 0.3 = 90"}
                ],
                "final_answer": "There are 90 senior engineers.",
                "confidence": 0.95
            }
            
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = json.dumps(structured_response)
            mock_response.choices[0].finish_reason = "stop"
            mock_response.usage.prompt_tokens = 50
            mock_response.usage.completion_tokens = 150
            mock_response.usage.total_tokens = 200
            
            mock_instance.chat.completions.create.return_value = mock_response
            
            yield mock_client, mock_instance, mock_response


def test_multi_step_agent_initialization(mock_openai_client):
    """Test MultiStepAgent initialization."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent(name="ReasoningAgent", model="gpt-4")
    
    assert agent.name == "ReasoningAgent"
    assert agent.model == "gpt-4"
    assert agent.system_prompt is not None
    assert "step by step" in agent.system_prompt.lower()


def test_multi_step_agent_missing_api_key():
    """Test that MultiStepAgent raises error when API key is missing."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(OpenAIError):
            MultiStepAgent()


def test_multi_step_agent_process_structured(mock_openai_client):
    """Test that process parses structured JSON response."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent()
    result = agent.process("Calculate: 500 * 0.6 * 0.3")
    
    assert result["response"] == "There are 90 senior engineers."
    assert len(result["reasoning_steps"]) == 3
    assert result["confidence"] == 0.95
    assert result["tokens"]["total"] == 200


def test_multi_step_agent_process_unstructured(mock_openai_client):
    """Test that process handles non-JSON responses gracefully."""
    mock_client, mock_instance, _ = mock_openai_client
    
    # Mock unstructured response
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "This is a plain text response"
    mock_response.choices[0].finish_reason = "stop"
    mock_response.usage.prompt_tokens = 50
    mock_response.usage.completion_tokens = 20
    mock_response.usage.total_tokens = 70
    
    mock_instance.chat.completions.create.return_value = mock_response
    
    agent = MultiStepAgent()
    result = agent.process("Any question")
    
    # Should still return valid structure even if not JSON
    assert result["response"] == "This is a plain text response"
    assert len(result["reasoning_steps"]) >= 1
    assert result["confidence"] == 0.5  # Default for non-JSON


def test_multi_step_agent_execute(mock_openai_client):
    """Test the execute method with memory."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent()
    result = agent.execute("Test problem")
    
    assert result["response"] == "There are 90 senior engineers."
    assert agent.metrics["total_calls"] == 1
    assert agent.metrics["errors"] == 0
    assert len(agent.memory) == 2  # user + assistant


def test_multi_step_agent_validate_reasoning_valid(mock_openai_client):
    """Test validation of valid reasoning."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent()
    result = agent.process("Test problem")
    
    validation = agent.validate_reasoning(result)
    
    assert validation["is_valid"] is True
    assert validation["has_steps"] is True
    assert validation["has_final_answer"] is True
    assert validation["confidence_valid"] is True
    assert validation["step_count"] == 3
    assert len(validation["issues"]) == 0


def test_multi_step_agent_validate_reasoning_missing_steps():
    """Test validation when steps are missing."""
    agent = MultiStepAgent(name="TestAgent")
    
    result = {
        "response": "Some answer",
        "reasoning_steps": [],
        "confidence": 0.8
    }
    
    validation = agent.validate_reasoning(result)
    
    assert validation["is_valid"] is False
    assert len(validation["issues"]) > 0
    assert "No reasoning steps found" in validation["issues"]


def test_multi_step_agent_validate_reasoning_missing_answer():
    """Test validation when final answer is missing."""
    agent = MultiStepAgent(name="TestAgent")
    
    result = {
        "response": None,
        "reasoning_steps": [{"step": 1, "thought": "test", "action": "test"}],
        "confidence": 0.8
    }
    
    validation = agent.validate_reasoning(result)
    
    assert validation["is_valid"] is False
    assert len(validation["issues"]) > 0
    assert "No final answer found" in validation["issues"]


def test_multi_step_agent_validate_reasoning_invalid_confidence():
    """Test validation when confidence is out of range."""
    agent = MultiStepAgent(name="TestAgent")
    
    result = {
        "response": "Some answer",
        "reasoning_steps": [{"step": 1, "thought": "test", "action": "test"}],
        "confidence": 1.5  # Invalid: > 1
    }
    
    validation = agent.validate_reasoning(result)
    
    assert validation["is_valid"] is False
    assert "Confidence score out of range" in validation["issues"]


def test_multi_step_agent_temperature_setting(mock_openai_client):
    """Test that temperature is set to lower value for reasoning."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent()
    agent.process("Test problem")
    
    # Verify the API was called with lower temperature
    call_args = mock_instance.chat.completions.create.call_args
    assert call_args[1]['temperature'] == 0.3  # Lower temp for reasoning


def test_multi_step_agent_metrics_accumulation(mock_openai_client):
    """Test that metrics accumulate correctly."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent()
    
    # Make multiple calls
    agent.execute("Problem 1")
    agent.execute("Problem 2")
    
    metrics = agent.get_metrics()
    assert metrics["total_calls"] == 2
    assert metrics["total_tokens"] == 400  # 200 * 2
    assert metrics["memory_size"] == 4  # 2 pairs of user/assistant


def test_multi_step_agent_step_count_in_metadata(mock_openai_client):
    """Test that step count is recorded in metadata."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent()
    result = agent.process("Test problem")
    
    assert result["metadata"]["step_count"] == 3
    assert result["metadata"]["finish_reason"] == "stop"


def test_multi_step_agent_confidence_tracking(mock_openai_client):
    """Test that confidence scores are tracked."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = MultiStepAgent()
    result = agent.process("Test problem")
    
    assert result["confidence"] == 0.95
    assert 0 <= result["confidence"] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

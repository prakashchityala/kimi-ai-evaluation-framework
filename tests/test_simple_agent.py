"""
Tests for SimpleAgent class
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pytest
from unittest.mock import Mock, patch, MagicMock
from simple_agent import SimpleAgent
from typing import Dict, Any


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for testing."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-api-key"}):
        with patch('simple_agent.OpenAI') as mock_client:
            mock_instance = MagicMock()
            mock_client.return_value = mock_instance
            
            # Mock response
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]
            mock_response.choices[0].message.content = "This is a test response."
            mock_response.choices[0].finish_reason = "stop"
            mock_response.usage.prompt_tokens = 10
            mock_response.usage.completion_tokens = 15
            mock_response.usage.total_tokens = 25
            
            mock_instance.chat.completions.create.return_value = mock_response
            
            yield mock_client, mock_instance, mock_response


def test_simple_agent_initialization(mock_openai_client):
    """Test SimpleAgent initialization."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = SimpleAgent(name="TestAgent", model="gpt-3.5-turbo")
    
    assert agent.name == "TestAgent"
    assert agent.model == "gpt-3.5-turbo"
    assert agent.system_prompt is not None
    assert "helpful AI assistant" in agent.system_prompt


def test_simple_agent_missing_api_key():
    """Test that SimpleAgent raises error when API key is missing."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="OPENAI_API_KEY not found"):
            SimpleAgent()


def test_simple_agent_process(mock_openai_client):
    """Test the process method."""
    mock_client, mock_instance, mock_response = mock_openai_client
    
    agent = SimpleAgent()
    result = agent.process("What is AI?")
    
    assert result["response"] == "This is a test response."
    assert result["model"] == "gpt-3.5-turbo"
    assert result["tokens"]["total"] == 25
    assert result["tokens"]["prompt"] == 10
    assert result["tokens"]["completion"] == 15
    assert result["metadata"]["finish_reason"] == "stop"


def test_simple_agent_execute(mock_openai_client):
    """Test the execute method with error handling."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = SimpleAgent()
    result = agent.execute("Test question")
    
    assert result["response"] == "This is a test response."
    assert agent.metrics["total_calls"] == 1
    assert agent.metrics["errors"] == 0
    assert len(agent.memory) == 2  # user + assistant


def test_simple_agent_with_memory(mock_openai_client):
    """Test SimpleAgent with conversation memory."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = SimpleAgent()
    
    # First call
    agent.execute("First question")
    
    # Second call (should include memory)
    agent.execute("Second question")
    
    # Check that memory context was included
    calls = mock_instance.chat.completions.create.call_args_list
    assert len(calls) == 2
    
    # Second call should have more messages (including previous context)
    second_call_messages = calls[1][1]['messages']
    assert len(second_call_messages) > 0


def test_simple_agent_temperature_setting(mock_openai_client):
    """Test that temperature setting is passed correctly."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = SimpleAgent()
    agent.process("Test", temperature=0.3)
    
    # Verify the API was called with correct temperature
    call_args = mock_instance.chat.completions.create.call_args
    assert call_args[1]['temperature'] == 0.3


def test_simple_agent_max_tokens_setting(mock_openai_client):
    """Test that max_tokens setting is passed correctly."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = SimpleAgent()
    agent.process("Test", max_tokens=100)
    
    # Verify the API was called with correct max_tokens
    call_args = mock_instance.chat.completions.create.call_args
    assert call_args[1]['max_tokens'] == 100


def test_simple_agent_metrics_accumulation(mock_openai_client):
    """Test that metrics accumulate correctly."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = SimpleAgent()
    
    # Make multiple calls
    agent.execute("Question 1")
    agent.execute("Question 2")
    agent.execute("Question 3")
    
    metrics = agent.get_metrics()
    assert metrics["total_calls"] == 3
    assert metrics["total_tokens"] == 75  # 25 * 3
    assert metrics["memory_size"] == 6  # 3 pairs of user/assistant


def test_simple_agent_memory_context_in_request(mock_openai_client):
    """Test that previous conversations are included in memory context."""
    mock_client, mock_instance, _ = mock_openai_client
    
    agent = SimpleAgent()
    
    # Add some memory
    agent.add_to_memory("user", "What is Python?")
    agent.add_to_memory("assistant", "Python is a programming language.")
    
    # Process new input
    agent.process("Tell me more")
    
    # Verify that the request included the memory context
    call_args = mock_instance.chat.completions.create.call_args
    messages = call_args[1]['messages']
    
    # Should have system message, previous context, and current user message
    assert len(messages) >= 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

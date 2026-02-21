"""
Tests for BaseAgent and AgentResponse classes
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pytest
from base_agent import BaseAgent, AgentResponse
from typing import Dict, Any


class ConcreteAgent(BaseAgent):
    """Concrete implementation of BaseAgent for testing."""
    
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        """Simple test implementation."""
        return {
            "response": f"Processed: {input_data}",
            "metadata": {"tokens": len(input_data.split())}
        }


def test_agent_initialization():
    """Test that agent initializes correctly."""
    agent = ConcreteAgent(name="test_agent", model="gpt-3.5-turbo")
    assert agent.name == "test_agent"
    assert agent.model == "gpt-3.5-turbo"
    assert len(agent.memory) == 0
    assert agent.metrics["total_calls"] == 0


def test_agent_add_to_memory():
    """Test adding items to agent memory."""
    agent = ConcreteAgent(name="test_agent")
    agent.add_to_memory("user", "Hello")
    agent.add_to_memory("assistant", "Hi there")
    
    assert len(agent.memory) == 2
    assert agent.memory[0]["role"] == "user"
    assert agent.memory[1]["role"] == "assistant"


def test_agent_execute():
    """Test agent execution with error handling."""
    agent = ConcreteAgent(name="test_agent")
    result = agent.execute("test input")
    
    assert result["response"] == "Processed: test input"
    assert agent.metrics["total_calls"] == 1
    assert len(agent.memory) == 2  # user + assistant


def test_agent_metrics():
    """Test agent metrics collection."""
    agent = ConcreteAgent(name="test_agent")
    agent.execute("test")
    
    metrics = agent.get_metrics()
    assert metrics["total_calls"] == 1
    assert metrics["errors"] == 0
    assert metrics["memory_size"] == 2


def test_agent_reset_memory():
    """Test memory reset functionality."""
    agent = ConcreteAgent(name="test_agent")
    agent.add_to_memory("user", "Hello")
    assert len(agent.memory) == 1
    
    agent.reset_memory()
    assert len(agent.memory) == 0


def test_agent_response():
    """Test AgentResponse class."""
    response = AgentResponse(
        content="Test response",
        confidence=0.95,
        reasoning="This is a test",
        metadata={"key": "value"}
    )
    
    assert response.content == "Test response"
    assert response.confidence == 0.95
    assert response.reasoning == "This is a test"
    
    response_dict = response.to_dict()
    assert response_dict["content"] == "Test response"
    assert response_dict["timestamp"] is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

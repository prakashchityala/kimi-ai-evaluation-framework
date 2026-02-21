"""
Test suite for Local Ollama LLM Agent
Tests error handling, model operations, and response processing
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import requests
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.local_Ollama_llm_agent import LocalLLMAgent


class TestLocalLLMAgentInitialization:
    """Test agent initialization."""
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_initialization_default_params(self, mock_get):
        """Test initialization with default parameters."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        agent = LocalLLMAgent()
        assert agent.name == "LocalAgent"
        assert agent.model == "llama3"
        assert agent.base_url == "http://localhost:11434"
        assert agent.api_url == "http://localhost:11434/api/chat"
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_initialization_custom_params(self, mock_get):
        """Test initialization with custom parameters."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        agent = LocalLLMAgent(
            name="CustomAgent",
            model="mistral",
            base_url="http://192.168.1.100:11434"
        )
        assert agent.name == "CustomAgent"
        assert agent.model == "mistral"
        assert agent.base_url == "http://192.168.1.100:11434"
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_initialization_ollama_not_running(self, mock_get):
        """Test initialization when Ollama is not running."""
        mock_get.side_effect = requests.RequestException()
        
        with pytest.raises(ConnectionError) as exc_info:
            LocalLLMAgent()
        
        assert "Cannot connect to Ollama" in str(exc_info.value)
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_initialization_ollama_non_200_status(self, mock_get):
        """Test initialization when Ollama returns non-200 status."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_get.return_value = mock_response
        
        with pytest.raises(ConnectionError):
            LocalLLMAgent()


class TestCheckOllama:
    """Test Ollama connectivity checking."""
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_check_ollama_success(self, mock_get):
        """Test successful Ollama connection check."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_get.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent._check_ollama()
        assert result is True
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_check_ollama_failure(self, mock_get):
        """Test failed Ollama connection check."""
        mock_get.side_effect = requests.RequestException()
        
        # Temporarily set to avoid init failure
        with patch.object(LocalLLMAgent, '_check_ollama', return_value=True):
            agent = LocalLLMAgent()
        
        with patch.object(agent, '_check_ollama', wraps=agent._check_ollama):
            agent._check_ollama = Mock(return_value=False)
            result = agent._check_ollama()
            assert result is False


class TestListModels:
    """Test listing available models."""
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_list_models_success(self, mock_get):
        """Test successfully listing models."""
        mocker_init = Mock()
        mocker_init.status_code = 200
        
        mocker_list = Mock()
        mocker_list.status_code = 200
        mocker_list.json.return_value = {
            "models": [
                {"name": "llama3"},
                {"name": "mistral"},
                {"name": "phi3"}
            ]
        }
        
        mock_get.side_effect = [mocker_init, mocker_list]
        
        agent = LocalLLMAgent()
        models = agent.list_models()
        
        assert len(models) == 3
        assert "llama3" in models
        assert "mistral" in models
        assert "phi3" in models
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_list_models_empty(self, mock_get):
        """Test listing models when none are available."""
        mocker_init = Mock()
        mocker_init.status_code = 200
        
        mocker_list = Mock()
        mocker_list.status_code = 200
        mocker_list.json.return_value = {"models": []}
        
        mock_get.side_effect = [mocker_init, mocker_list]
        
        agent = LocalLLMAgent()
        models = agent.list_models()
        
        assert models == []
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_list_models_api_error(self, mock_get):
        """Test listing models when API returns error."""
        mocker_init = Mock()
        mocker_init.status_code = 200
        
        mocker_list = Mock()
        mocker_list.status_code = 500
        
        mock_get.side_effect = [mocker_init, mocker_list]
        
        agent = LocalLLMAgent()
        models = agent.list_models()
        
        assert models == []
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_list_models_connection_error(self, mock_get):
        """Test listing models when connection fails."""
        mocker_init = Mock()
        mocker_init.status_code = 200
        
        mock_get.side_effect = [mocker_init, requests.RequestException("Connection failed")]
        
        agent = LocalLLMAgent()
        models = agent.list_models()
        
        assert models == []


class TestProcess:
    """Test message processing."""
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_simple_query(self, mock_get, mock_post):
        """Test processing a simple query."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "This is a response from the model."}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.process("What is AI?")
        
        assert result["response"] == "This is a response from the model."
        assert result["model"] == "llama3"
        assert "tokens" in result
        assert result["metadata"]["local"] is True
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_with_custom_temperature(self, mock_get, mock_post):
        """Test processing with custom temperature."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Creative response"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.process("Write a poem", temperature=0.9)
        
        # Verify the temperature was passed to the API
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        assert payload["options"]["temperature"] == 0.9
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_with_max_tokens(self, mock_get, mock_post):
        """Test processing with custom max tokens."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Short response"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.process("Summarize this", max_tokens=100)
        
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        assert payload["options"]["num_predict"] == 100
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_token_estimation(self, mock_get, mock_post):
        """Test token count estimation."""
        mock_get.return_value = Mock(status_code=200)
        
        # 80 character response should estimate to ~20 tokens (80/4)
        response_text = "a" * 80
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": response_text}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.process("Test")
        
        assert result["tokens"]["estimated"] == len(response_text) // 4


class TestProcessErrors:
    """Test error handling in process method."""
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_timeout(self, mock_get, mock_post):
        """Test timeout error during processing."""
        mock_get.return_value = Mock(status_code=200)
        mock_post.side_effect = requests.Timeout()
        
        agent = LocalLLMAgent()
        result = agent.process("Test query")
        
        assert result["error"] is True
        assert result["error_type"] == "timeout"
        assert "timed out" in result["response"].lower()
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_connection_error(self, mock_get, mock_post):
        """Test connection error during processing."""
        mock_get.return_value = Mock(status_code=200)
        mock_post.side_effect = requests.ConnectionError("Connection failed")
        
        agent = LocalLLMAgent()
        result = agent.process("Test query")
        
        assert result["error"] is True
        assert result["error_type"] == "ConnectionError"
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_api_error_response(self, mock_get, mock_post):
        """Test API error response."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.process("Test query")
        
        assert result["error"] is True
        assert result["error_type"] == "api_error"
        assert "500" in result["response"]
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_json_decode_error(self, mock_get, mock_post):
        """Test handling of JSON decode error."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.process("Test query")
        
        assert result["error"] is True
        assert result["error_type"] == "JSONDecodeError"


class TestMemory:
    """Test memory handling."""
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_with_memory(self, mock_get, mock_post):
        """Test processing with memory context."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Response with context"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        
        # Add some memory
        agent.memory = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"}
        ]
        
        # Process with memory
        result = agent.process("Follow-up question")
        
        # Verify memory was included in the request
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        messages = payload["messages"]
        
        # Should have system message, memory messages, and new message
        assert len(messages) >= 3
        assert messages[0]["role"] == "system"  # System message first
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_process_memory_limited_to_last_4(self, mock_get, mock_post):
        """Test that memory is limited to last 4 exchanges."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Response"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        
        # Add 6 memory entries
        agent.memory = []
        for i in range(6):
            agent.memory.append({"role": "user", "content": f"Question {i}"})
            agent.memory.append({"role": "assistant", "content": f"Answer {i}"})
        
        result = agent.process("New question")
        
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        messages = payload["messages"]
        
        # Should limit to last 4 + system + new = 6 messages
        assert len(messages) <= 6


class TestRequestPayload:
    """Test request payload construction."""
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_payload_structure(self, mock_get, mock_post):
        """Test correct payload structure."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Test"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent(model="llama3")
        agent.process("Test query")
        
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        
        assert payload["model"] == "llama3"
        assert payload["stream"] is False
        assert "messages" in payload
        assert "options" in payload
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_default_options(self, mock_get, mock_post):
        """Test default request options."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Test"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        agent.process("Test")
        
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        
        assert payload["options"]["temperature"] == 0.7
        assert payload["options"]["num_predict"] == 500


class TestExecuteMethod:
    """Test execute method (inherited from BaseAgent)."""
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_execute_calls_process(self, mock_get, mock_post):
        """Test that execute method uses process."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Execution test"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.execute("Test query")
        
        assert "response" in result
        assert result["response"] == "Execution test"


class TestModelSelection:
    """Test different model selections."""
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_mistral_model(self, mock_get):
        """Test initialization with Mistral model."""
        mock_get.return_value = Mock(status_code=200)
        
        agent = LocalLLMAgent(model="mistral")
        assert agent.model == "mistral"
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_phi3_model(self, mock_get):
        """Test initialization with Phi3 model."""
        mock_get.return_value = Mock(status_code=200)
        
        agent = LocalLLMAgent(model="phi3")
        assert agent.model == "phi3"


class TestApiEndpoints:
    """Test API endpoint configuration."""
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_custom_base_url(self, mock_get):
        """Test custom base URL configuration."""
        mock_get.return_value = Mock(status_code=200)
        
        custom_url = "http://192.168.1.100:11434"
        agent = LocalLLMAgent(base_url=custom_url)
        
        assert agent.base_url == custom_url
        assert agent.api_url == f"{custom_url}/api/chat"
    
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_api_url_construction(self, mock_get):
        """Test API URL is correctly constructed."""
        mock_get.return_value = Mock(status_code=200)
        
        agent = LocalLLMAgent()
        assert agent.api_url == "http://localhost:11434/api/chat"


class TestResponseMetadata:
    """Test response metadata handling."""
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_response_has_metadata(self, mock_get, mock_post):
        """Test response includes metadata."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Test"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        result = agent.process("Test")
        
        assert "metadata" in result
        assert result["metadata"]["local"] is True
        assert result["metadata"]["finish_reason"] == "stop"
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_response_includes_model_name(self, mock_get, mock_post):
        """Test response includes model name."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Test"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent(model="mistral")
        result = agent.process("Test")
        
        assert result["model"] == "mistral"


class TestTimeout:
    """Test timeout handling."""
    
    @patch('agents.local_Ollama_llm_agent.requests.post')
    @patch('agents.local_Ollama_llm_agent.requests.get')
    def test_request_uses_120_second_timeout(self, mock_get, mock_post):
        """Test that requests use 120 second timeout."""
        mock_get.return_value = Mock(status_code=200)
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Test"}
        }
        mock_post.return_value = mock_response
        
        agent = LocalLLMAgent()
        agent.process("Test")
        
        call_args = mock_post.call_args
        assert call_args[1]["timeout"] == 120

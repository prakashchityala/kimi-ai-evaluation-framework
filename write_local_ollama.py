import os

filepath = r'agents\local_Ollama_llm_agent.py'

code = '''"""
Local LLM Agent - Uses Ollama (no API required)
Enterprise AI Framework
"""

import requests
from typing import Dict, Any, List
import json
import logging

from .base_agent import BaseAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LocalLLMAgent(BaseAgent):
    """
    Agent that uses locally-running LLM via Ollama.
    
    Benefits:
    - No API costs
    - No internet required (after download)
    - Data stays on your machine
    - Good for testing and development
    """
    
    def __init__(self, 
                 name: str = "LocalAgent",
                 model: str = "llama3",
                 base_url: str = "http://localhost:11434"):
        """
        Initialize local LLM agent.
        
        Args:
            name: Agent name
            model: Ollama model name (llama3, mistral, phi3, etc.)
            base_url: Ollama API endpoint
        """
        super().__init__(name, model)
        self.base_url = base_url
        self.api_url = f"{base_url}/api/chat"
        
        # Check if Ollama is running
        if not self._check_ollama():
            raise ConnectionError(
                f"Cannot connect to Ollama at {base_url}. "
                "Make sure Ollama is installed and running."
            )
        
        logger.info(f"Local LLM Agent initialized with model: {model}")
    
    def _check_ollama(self) -> bool:
        """Check if Ollama server is running."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def list_models(self) -> List[str]:
        """List available local models."""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                return [m["name"] for m in models]
            return []
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []
    
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        """
        Process input using local LLM.
        """
        # Build messages
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": input_data}
        ]
        
        # Add memory if available
        if self.memory:
            # Insert memory before current message
            context_msgs = []
            for entry in self.memory[-4:]:  # Last 4 exchanges
                context_msgs.append({
                    "role": entry["role"],
                    "content": entry["content"]
                })
            messages = [messages[0]] + context_msgs + [messages[-1]]
        
        # Prepare request
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", 0.7),
                "num_predict": kwargs.get("max_tokens", 500)
            }
        }
        
        try:
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                ai_response = result["message"]["content"]
                
                # Ollama doesn't provide token counts in the same way
                # Estimate based on characters (rough approximation)
                estimated_tokens = len(ai_response) // 4
                
                return {
                    "response": ai_response,
                    "model": self.model,
                    "tokens": {
                        "estimated": estimated_tokens
                    },
                    "metadata": {
                        "local": True,
                        "finish_reason": "stop"
                    }
                }
            else:
                return {
                    "response": f"Error: {response.status_code} - {response.text}",
                    "error": True,
                    "error_type": "api_error"
                }
                
        except requests.Timeout:
            return {
                "response": "Request timed out. Local model may be slow.",
                "error": True,
                "error_type": "timeout"
            }
        except Exception as e:
            return {
                "response": f"Error: {str(e)}",
                "error": True,
                "error_type": type(e).__name__
            }


# Example usage
if __name__ == "__main__":
    print("=" * 60)
    print("LOCAL LLM AGENT TEST")
    print("=" * 60)
    
    try:
        # Create agent
        agent = LocalLLMAgent(model="llama3")
        
        # List available models
        print("\\nAvailable models:")
        for model in agent.list_models():
            print(f"  - {model}")
        
        # Test query
        print("\\nTesting query...")
        result = agent.execute("What is artificial intelligence? Explain in 2 sentences.")
        
        print(f"\\nResponse:")
        print(result["response"])
        print(f"\\nModel: {result['model']}")
        
        # Test follow-up (memory)
        print("\\nTesting memory (follow-up)...")
        result2 = agent.execute("What are its main applications?")
        print(f"Response: {result2['response']}")
        
    except ConnectionError as e:
        print(f"\\n❌ {e}")
        print("\\nTo fix:")
        print("1. Install Ollama: https://ollama.com/download")
        print("2. Pull a model: ollama pull llama3")
        print("3. Start Ollama: ollama serve")
    except Exception as e:
        print(f"\\n❌ Error: {e}")
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from agents.local_Ollama_llm_agent import LocalLLMAgent
    print("Import successful!")
    print(f"LocalLLMAgent class: {LocalLLMAgent}")
except Exception as e:
    print(f"Import failed: {e}")
    import traceback
    traceback.print_exc()

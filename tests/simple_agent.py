"""
Simple Q&A Agent - Basic implementation for beginners
Enterprise AI Framework
"""

import os
from typing import Dict, Any
from openai import OpenAI
from dotenv import load_dotenv

from base_agent import BaseAgent

# Load environment variables
load_dotenv()


class SimpleAgent(BaseAgent):
    """
    Simple question-answering agent.
    
    Perfect for beginners - demonstrates basic LLM interaction.
    Uses OpenAI API (or can be configured for local LLM).
    """
    
    def __init__(self, name: str = "SimpleAgent", model: str = "gpt-3.5-turbo"):
        super().__init__(name, model)
        
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        self.client = OpenAI(api_key=api_key)
        
        # System prompt defines agent's behavior
        self.system_prompt = """You are a helpful AI assistant. 
Provide clear, accurate, and concise answers.
If you're unsure about something, say so."""
    
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        """
        Process user input and return AI response.
        
        Args:
            input_data: User's question or prompt
            **kwargs: Additional options (temperature, max_tokens, etc.)
            
        Returns:
            Dictionary with response and metadata
        """
        # Build messages array
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": input_data}
        ]
        
        # Add memory context if available
        if self.memory:
            context = self.get_memory_context(n=3)
            if context:
                messages.insert(1, {
                    "role": "system", 
                    "content": f"Previous conversation:\n{context}"
                })
        
        # Call LLM
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.7),
            max_tokens=kwargs.get("max_tokens", 500)
        )
        
        # Extract response
        ai_response = response.choices[0].message.content
        usage = response.usage
        
        # Update metrics
        self.metrics["total_tokens"] += usage.total_tokens
        
        return {
            "response": ai_response,
            "model": self.model,
            "tokens": {
                "prompt": usage.prompt_tokens,
                "completion": usage.completion_tokens,
                "total": usage.total_tokens
            },
            "metadata": {
                "finish_reason": response.choices[0].finish_reason,
                "temperature": kwargs.get("temperature", 0.7)
            }
        }


# Example usage (for testing)
if __name__ == "__main__":
    # Create agent
    agent = SimpleAgent()
    
    # Test interaction
    print("=" * 50)
    print("Testing Simple Agent")
    print("=" * 50)
    
    # Test 1: Simple question
    result = agent.execute("What is machine learning?")
    print(f"\nQ: What is machine learning?")
    print(f"A: {result['response']}")
    print(f"Tokens used: {result['tokens']['total']}")
    
    # Test 2: Follow-up question (tests memory)
    result = agent.execute("Give me an example of supervised learning.")
    print(f"\nQ: Give me an example of supervised learning.")
    print(f"A: {result['response']}")
    
    # Show metrics
    print(f"\nAgent Metrics: {agent.get_metrics()}")
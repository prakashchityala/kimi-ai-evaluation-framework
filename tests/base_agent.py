
"""
Base Agent Class - Foundation for all AI agents
Enterprise AI Framework
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import json
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for all AI agents.
    
    Every agent in the enterprise framework must inherit from this class.
    It provides common functionality like memory, logging, and error handling.
    """
    
    def __init__(self, name: str, model: str = "gpt-3.5-turbo"):
        """
        Initialize the base agent.
        
        Args:
            name: Unique identifier for this agent
            model: LLM model to use (gpt-3.5-turbo, gpt-4, llama3, etc.)
        """
        self.name = name
        self.model = model
        self.memory: List[Dict[str, Any]] = []  # Conversation history
        self.metrics = {
            "total_calls": 0,
            "total_tokens": 0,
            "errors": 0,
            "start_time": datetime.now()
        }
        logger.info(f"Agent '{name}' initialized with model '{model}'")
    
    def add_to_memory(self, role: str, content: str, metadata: Optional[Dict] = None):
        """
        Store interaction in agent's memory.
        
        Args:
            role: 'user', 'assistant', or 'system'
            content: The message content
            metadata: Additional info (timestamp, tokens, etc.)
        """
        entry = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        self.memory.append(entry)
        
        # Keep memory manageable (last 20 interactions)
        if len(self.memory) > 20:
            self.memory = self.memory[-20:]
    
    def get_memory_context(self, n: int = 5) -> str:
        """
        Get recent conversation history as formatted string.
        
        Args:
            n: Number of recent interactions to include
            
        Returns:
            Formatted conversation history
        """
        recent = self.memory[-n:] if len(self.memory) > n else self.memory
        context = []
        for entry in recent:
            context.append(f"{entry['role'].upper()}: {entry['content']}")
        return "\n".join(context)
    
    @abstractmethod
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        """
        Main processing method - MUST be implemented by subclasses.
        
        Args:
            input_data: The input to process
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing response and metadata
        """
        pass
    
    def execute(self, input_data: str, **kwargs) -> Dict[str, Any]:
        """
        Wrapper around process() with error handling and logging.
        
        This is the method external systems call.
        """
        try:
            self.metrics["total_calls"] += 1
            logger.info(f"[{self.name}] Processing input: {input_data[:50]}...")
            
            # Call the actual implementation
            result = self.process(input_data, **kwargs)
            
            # Store in memory
            self.add_to_memory("user", input_data)
            self.add_to_memory("assistant", result.get("response", ""), 
                             result.get("metadata", {}))
            
            logger.info(f"[{self.name}] Processing completed successfully")
            return result
            
        except Exception as e:
            self.metrics["errors"] += 1
            logger.error(f"[{self.name}] Error processing input: {str(e)}")
            return {
                "response": f"Error: {str(e)}",
                "error": True,
                "error_type": type(e).__name__,
                "metadata": {"input": input_data}
            }
    
    def get_metrics(self) -> Dict[str, Any]:
        """Return agent performance metrics."""
        return {
            **self.metrics,
            "memory_size": len(self.memory),
            "uptime_seconds": (datetime.now() - self.metrics["start_time"]).total_seconds()
        }
    
    def reset_memory(self):
        """Clear conversation history."""
        self.memory = []
        logger.info(f"[{self.name}] Memory reset")


class AgentResponse:
    """
    Standardized response format for all agents.
    Ensures consistency across the enterprise framework.
    """
    
    def __init__(self, 
                 content: str, 
                 confidence: float = 0.0,
                 reasoning: Optional[str] = None,
                 metadata: Optional[Dict] = None):
        self.content = content
        self.confidence = confidence
        self.reasoning = reasoning
        self.metadata = metadata or {}
        self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "metadata": self.metadata,
            "timestamp": self.timestamp
        }
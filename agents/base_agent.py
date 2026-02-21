"""
Base Agent Class - Foundation for all agent types
Enterprise AI Framework
"""


class BaseAgent:
    """
    Base class for all agent implementations.
    
    Provides common functionality for:
    - Name and model management
    - Memory tracking
    - Response formatting
    - Error handling
    """
    
    def __init__(self, name: str = "Agent", model: str = "default"):
        """
        Initialize the base agent.
        
        Args:
            name: Agent name
            model: Model identifier
        """
        self.name = name
        self.model = model
        self.memory = []
    
    def add_to_memory(self, role: str, content: str):
        """
        Add a message to agent memory.
        
        Args:
            role: Message role (user, assistant, system)
            content: Message content
        """
        self.memory.append({
            "role": role,
            "content": content
        })
    
    def clear_memory(self):
        """Clear all agent memory."""
        self.memory = []
    
    def get_memory_context(self) -> list:
        """
        Get memory context.
        
        Returns:
            List of memory entries
        """
        return self.memory
    
    def process(self, input_data: str, **kwargs) -> dict:
        """
        Process input data.
        
        Subclasses should override this method.
        
        Args:
            input_data: Input to process
            **kwargs: Additional arguments
            
        Returns:
            Response dictionary
        """
        raise NotImplementedError("Subclasses must implement process()")
    
    def execute(self, query: str, **kwargs) -> dict:
        """
        Execute a query using the agent.
        
        Args:
            query: Query to execute
            **kwargs: Additional arguments
            
        Returns:
            Response from agent
        """
        # Process the query
        result = self.process(query, **kwargs)
        
        # Add to memory if successful
        if isinstance(result, dict) and not result.get("error"):
            self.add_to_memory("user", query)
            self.add_to_memory("assistant", result.get("response", ""))
        
        return result
    
    def get_name(self) -> str:
        """Get agent name."""
        return self.name
    
    def get_model(self) -> str:
        """Get model identifier."""
        return self.model

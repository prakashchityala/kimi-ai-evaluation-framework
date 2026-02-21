"""
Simple Agent for testing and basic operations
"""


class SimpleAgent:
    """A simple agent for testing purposes."""
    
    def __init__(self):
        """Initialize the simple agent."""
        self.name = "SimpleAgent"
        self.memory = []
    
    def add_to_memory(self, role: str, message: str):
        """Add a message to agent memory."""
        self.memory.append({"role": role, "message": message})
    
    def get_memory_context(self) -> str:
        """Get the memory context as a string."""
        if not self.memory:
            return ""
        return "\n".join(f"{item['role']}: {item['message']}" for item in self.memory)
    
    def execute(self, query: str) -> dict:
        """Execute a query and return a response."""
        return {
            "response": f"Response to: {query}",
            "error": False
        }
    
    def run(self, *args, **kwargs):
        """Run the agent."""
        return self.execute(*args, **kwargs)

"""
Locust Load Testing - Performance testing for AI system
"""

from locust import HttpUser, task, between
import json
import random


class AIUser(HttpUser):
    """Simulates user interacting with AI system."""
    
    wait_time = between(1, 5)  # Wait 1-5 seconds between tasks
    
    def on_start(self):
        """Called when user starts."""
        self.test_prompts = [
            "What is machine learning?",
            "Explain quantum computing",
            "How does blockchain work?",
            "What are the benefits of cloud computing?",
            "Explain neural networks"
        ]
    
    @task(3)  # Weight 3 - most common
    def ask_question(self):
        """Simulate asking a question."""
        prompt = random.choice(self.test_prompts)
        
        # If you have an API endpoint
        # response = self.client.post("/api/ask", json={"prompt": prompt})
        
        # For local testing, simulate processing
        import time
        time.sleep(random.uniform(0.5, 2.0))
    
    @task(1)  # Weight 1 - less common
    def complex_query(self):
        """Simulate complex multi-step query."""
        prompt = "Analyze the pros and cons of AI in healthcare with examples"
        
        # response = self.client.post("/api/ask", json={"prompt": prompt})
        
        import time
        time.sleep(random.uniform(1.0, 3.0))
    
    @task(1)
    def rag_query(self):
        """Simulate RAG-based query."""
        prompt = "What is our company's remote work policy?"
        
        # response = self.client.post("/api/rag-query", json={"prompt": prompt})
        
        import time
        time.sleep(random.uniform(0.5, 2.0))


# Run with: locust -f automation/load_test.py --host=http://localhost:8000
# Metrics to watch: Response time (p50, p95, p99), Failure rate, Requests per second, CPU/Memory usage

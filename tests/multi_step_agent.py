"""
Multi-Step Agent with Chain-of-Thought Reasoning
Enterprise AI Framework
"""

import json
from typing import Dict, Any, List
from openai import OpenAI
import os
from dotenv import load_dotenv

from base_agent import BaseAgent

load_dotenv()


class MultiStepAgent(BaseAgent):
    """
    Agent that shows its reasoning process step-by-step.
    
    This is crucial for enterprise use because:
    1. Auditors can see how decisions were made
    2. Easier to debug when things go wrong
    3. Builds trust with users
    """
    
    def __init__(self, name: str = "MultiStepAgent", model: str = "gpt-4"):
        super().__init__(name, model)
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # System prompt that forces step-by-step thinking
        self.system_prompt = """You are an AI assistant that solves problems step by step.

For every task, you MUST:
1. Break down the problem into clear steps
2. Show your reasoning for each step
3. Provide the final answer

Format your response as JSON:
{
    "steps": [
        {"step": 1, "thought": "your reasoning", "action": "what you did"},
        {"step": 2, "thought": "your reasoning", "action": "what you did"}
    ],
    "final_answer": "your final response",
    "confidence": 0.95
}"""
    
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        """
        Process with explicit reasoning steps.
        """
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": input_data}
        ]
        
        # Call LLM
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=kwargs.get("temperature", 0.3),  # Lower temp for reasoning
            max_tokens=kwargs.get("max_tokens", 1000)
        )
        
        raw_response = response.choices[0].message.content
        
        # Parse the structured response
        try:
            # Try to parse as JSON
            parsed = json.loads(raw_response)
            steps = parsed.get("steps", [])
            final_answer = parsed.get("final_answer", "")
            confidence = parsed.get("confidence", 0.0)
        except json.JSONDecodeError:
            # If not valid JSON, treat entire response as answer
            steps = [{"step": 1, "thought": "Direct response", "action": "Generated answer"}]
            final_answer = raw_response
            confidence = 0.5
        
        # Update metrics
        self.metrics["total_tokens"] += response.usage.total_tokens
        
        return {
            "response": final_answer,
            "reasoning_steps": steps,
            "confidence": confidence,
            "raw_response": raw_response,
            "tokens": {
                "prompt": response.usage.prompt_tokens,
                "completion": response.usage.completion_tokens,
                "total": response.usage.total_tokens
            },
            "metadata": {
                "step_count": len(steps),
                "finish_reason": response.choices[0].finish_reason
            }
        }
    
    def validate_reasoning(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate the reasoning process.
        
        Returns validation report.
        """
        validation = {
            "has_steps": False,
            "step_count": 0,
            "has_final_answer": False,
            "confidence_valid": False,
            "issues": []
        }
        
        # Check for steps
        steps = result.get("reasoning_steps", [])
        if steps and len(steps) > 0:
            validation["has_steps"] = True
            validation["step_count"] = len(steps)
        else:
            validation["issues"].append("No reasoning steps found")
        
        # Check for final answer
        if result.get("response"):
            validation["has_final_answer"] = True
        else:
            validation["issues"].append("No final answer found")
        
        # Check confidence
        confidence = result.get("confidence", 0)
        if 0 <= confidence <= 1:
            validation["confidence_valid"] = True
        else:
            validation["issues"].append("Confidence score out of range")
        
        validation["is_valid"] = (
            validation["has_steps"] and 
            validation["has_final_answer"] and 
            validation["confidence_valid"]
        )
        
        return validation


# Example usage
if __name__ == "__main__":
    agent = MultiStepAgent()
    
    # Test with a reasoning problem
    problem = """
    A company has 500 employees. 
    60% are engineers. 
    Of the engineers, 30% are senior.
    How many senior engineers are there?
    """
    
    print("=" * 60)
    print("Multi-Step Agent Test")
    print("=" * 60)
    print(f"Problem: {problem}")
    
    result = agent.execute(problem)
    
    print("\n--- Reasoning Steps ---")
    for step in result["reasoning_steps"]:
        print(f"Step {step['step']}: {step['thought']}")
        print(f"  Action: {step['action']}\n")
    
    print(f"--- Final Answer ---")
    print(result["response"])
    
    print(f"\n--- Validation ---")
    validation = agent.validate_reasoning(result)
    print(f"Valid: {validation['is_valid']}")
    print(f"Issues: {validation['issues']}")
"""
Multi-Agent System - Planner + Executor + Reviewer
Enterprise AI Framework
"""

from typing import Dict, Any, List
from openai import OpenAI
import os
from dotenv import load_dotenv

from base_agent import BaseAgent

load_dotenv()


class PlannerAgent(BaseAgent):
    """
    Breaks complex tasks into subtasks.
    Like a project manager.
    """
    
    def __init__(self):
        super().__init__("Planner", "gpt-4")
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        prompt = f"""You are a task planner. Break down the following task into clear, actionable subtasks.
        
Task: {input_data}

Return a JSON array of subtasks:
[
    {{"id": 1, "description": "subtask description", "depends_on": []}},
    {{"id": 2, "description": "subtask description", "depends_on": [1]}}
]

Rules:
- Each subtask should be specific and actionable
- Use "depends_on" to show dependencies
- Maximum 5 subtasks
"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        import json
        try:
            subtasks = json.loads(response.choices[0].message.content)
        except:
            subtasks = [{"id": 1, "description": input_data, "depends_on": []}]
        
        return {
            "response": f"Planned {len(subtasks)} subtasks",
            "subtasks": subtasks,
            "tokens": {"total": response.usage.total_tokens}
        }


class ExecutorAgent(BaseAgent):
    """
    Executes individual subtasks.
    Like a developer/worker.
    """
    
    def __init__(self):
        super().__init__("Executor", "gpt-3.5-turbo")
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        subtask = kwargs.get("subtask", input_data)
        context = kwargs.get("context", "")
        
        prompt = f"""Execute the following subtask:

Subtask: {subtask}
Context from previous steps: {context}

Provide a clear, actionable result."""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5
        )
        
        return {
            "response": response.choices[0].message.content,
            "subtask_id": kwargs.get("subtask_id"),
            "tokens": {"total": response.usage.total_tokens}
        }


class ReviewerAgent(BaseAgent):
    """
    Reviews the final output for quality.
    Like a QA engineer or editor.
    """
    
    def __init__(self):
        super().__init__("Reviewer", "gpt-4")
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    def process(self, input_data: str, **kwargs) -> Dict[str, Any]:
        original_task = kwargs.get("original_task", "")
        execution_results = kwargs.get("results", [])
        
        results_text = "\n\n".join([
            f"Step {i+1}: {r['response']}" 
            for i, r in enumerate(execution_results)
        ])
        
        prompt = f"""Review the following work for quality and completeness:

Original Task: {original_task}

Execution Results:
{results_text}

Provide a review in this format:
- Quality Score (1-10):
- Completeness Score (1-10):
- Issues Found:
- Suggested Improvements:
- Final Approval (YES/NO with conditions):
"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        
        review_text = response.choices[0].message.content
        
        # Parse scores (simplified)
        quality_score = 7  # Default
        if "Quality Score" in review_text:
            try:
                line = [l for l in review_text.split('\n') if 'Quality Score' in l][0]
                # Extract the score value after the colon
                parts = line.split(':')
                if len(parts) > 1:
                    score_str = parts[1].strip().split()[0]
                    quality_score = int(score_str)
            except:
                pass
        
        # Parse approval - look for the actual value after the colon
        approved = False
        for line in review_text.split('\n'):
            if 'Final Approval' in line or 'Approval' in line:
                # Get the part after the colon
                if ':' in line:
                    value = line.split(':')[-1].strip().upper()
                    # Check if it starts with YES (might have conditions after)
                    approved = value.startswith('YES')
                break
        
        return {
            "response": review_text,
            "quality_score": quality_score,
            "approved": approved,
            "tokens": {"total": response.usage.total_tokens}
        }


class MultiAgentOrchestrator:
    """
    Orchestrates the workflow between Planner, Executor, and Reviewer.
    """
    
    def __init__(self):
        self.planner = PlannerAgent()
        self.executor = ExecutorAgent()
        self.reviewer = ReviewerAgent()
        self.workflow_log = []
    
    def execute_task(self, task: str) -> Dict[str, Any]:
        """
        Execute full multi-agent workflow.
        """
        print(f"\n{'='*60}")
        print(f"MULTI-AGENT WORKFLOW")
        print(f"{'='*60}")
        print(f"Task: {task}\n")
        
        # Step 1: Planning
        print("[1] PLANNER: Creating execution plan...")
        plan = self.planner.execute(task)
        subtasks = plan["subtasks"]
        print(f"      Created {len(subtasks)} subtasks")
        for st in subtasks:
            print(f"      - {st['id']}: {st['description']}")
        
        self.workflow_log.append({"agent": "planner", "result": plan})
        
        # Step 2: Execution
        print("\n[2] EXECUTOR: Executing subtasks...")
        execution_results = []
        context = ""
        
        for subtask in subtasks:
            print(f"      Executing: {subtask['description'][:50]}...")
            result = self.executor.execute(
                subtask["description"],
                subtask_id=subtask["id"],
                context=context
            )
            execution_results.append(result)
            context += f"\n{result['response']}"
            self.workflow_log.append({
                "agent": "executor", 
                "subtask_id": subtask["id"],
                "result": result
            })
        
        # Step 3: Review
        print("\n[3] REVIEWER: Reviewing results...")
        review = self.reviewer.execute(
            "Review execution",
            original_task=task,
            results=execution_results
        )
        print(f"      Quality Score: {review['quality_score']}/10")
        print(f"      Approved: {review['approved']}")
        
        self.workflow_log.append({"agent": "reviewer", "result": review})
        
        # Compile final result
        final_output = "\n\n".join([r["response"] for r in execution_results])
        
        return {
            "final_output": final_output,
            "plan": plan,
            "execution_results": execution_results,
            "review": review,
            "workflow_log": self.workflow_log,
            "approved": review["approved"],
            "quality_score": review["quality_score"]
        }


# Example usage
if __name__ == "__main__":
    orchestrator = MultiAgentOrchestrator()
    
    task = "Create a marketing plan for launching a new AI-powered fitness app"
    result = orchestrator.execute_task(task)
    
    print(f"\n{'='*60}")
    print("FINAL RESULT")
    print(f"{'='*60}")
    print(result["final_output"][:500] + "...")
    print(f"\nQuality Score: {result['quality_score']}/10")
    print(f"Approved: {result['approved']}")
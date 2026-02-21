import os

filepath = r'workflows\reasoning_trace.py'

code = '''"""
Reasoning Trace - Track and validate multi-step agent reasoning
Enterprise AI Framework
"""

from typing import Dict, Any, List, Optional
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum


class StepStatus(Enum):
    """Status of a reasoning step."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class ReasoningStep:
    """Single step in reasoning chain."""
    step_number: int
    description: str
    input_data: str
    output_data: str
    reasoning: str
    status: StepStatus
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class ReasoningTrace:
    """
    Tracks and validates multi-step reasoning processes.
    
    Essential for:
    - Debugging agent behavior
    - Auditing decisions
    - Identifying failure points
    - Improving prompts
    """
    
    def __init__(self, workflow_name: str):
        self.workflow_name = workflow_name
        self.steps: List[ReasoningStep] = []
        self.start_time = datetime.now()
        self.end_time: Optional[datetime] = None
        self.status = "running"
    
    def add_step(self,
                description: str,
                input_data: str,
                output_data: str,
                reasoning: str = "",
                status: StepStatus = StepStatus.COMPLETED,
                metadata: Dict[str, Any] = None) -> ReasoningStep:
        """Add a step to the trace."""
        step = ReasoningStep(
            step_number=len(self.steps) + 1,
            description=description,
            input_data=input_data,
            output_data=output_data,
            reasoning=reasoning,
            status=status,
            metadata=metadata or {}
        )
        self.steps.append(step)
        return step
    
    def add_error(self, step_number: int, error: str):
        """Add error to a specific step."""
        for step in self.steps:
            if step.step_number == step_number:
                step.errors.append(error)
                step.status = StepStatus.FAILED
    
    def finalize(self, status: str = "completed"):
        """Mark workflow as complete."""
        self.end_time = datetime.now()
        self.status = status
    
    def get_duration_seconds(self) -> float:
        """Get total workflow duration."""
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()
    
    def validate(self) -> Dict[str, Any]:
        """
        Validate the reasoning trace.
        
        Checks:
        - All steps completed
        - No errors
        - Logical flow maintained
        - Context properly passed
        """
        validation = {
            "is_valid": True,
            "issues": [],
            "checks": {}
        }
        
        # Check 1: All steps completed
        incomplete = [s for s in self.steps if s.status != StepStatus.COMPLETED]
        validation["checks"]["all_steps_completed"] = len(incomplete) == 0
        if incomplete:
            validation["issues"].append(f"{len(incomplete)} steps not completed")
            validation["is_valid"] = False
        
        # Check 2: No errors
        steps_with_errors = [s for s in self.steps if s.errors]
        validation["checks"]["no_errors"] = len(steps_with_errors) == 0
        if steps_with_errors:
            validation["issues"].append(f"{len(steps_with_errors)} steps have errors")
            validation["is_valid"] = False
        
        # Check 3: Logical progression
        validation["checks"]["logical_flow"] = self._check_logical_flow()
        if not validation["checks"]["logical_flow"]:
            validation["issues"].append("Logical flow issues detected")
        
        # Check 4: Context passing
        validation["checks"]["context_preserved"] = self._check_context_passing()
        if not validation["checks"]["context_preserved"]:
            validation["issues"].append("Context may not be properly passed between steps")
        
        return validation
    
    def _check_logical_flow(self) -> bool:
        """Check if steps follow logical progression."""
        # Simple check: steps should be in order
        step_numbers = [s.step_number for s in self.steps]
        return step_numbers == list(range(1, len(self.steps) + 1))
    
    def _check_context_passing(self) -> bool:
        """Check if context is passed between steps."""
        # Check if output of step N appears in input of step N+1
        for i in range(len(self.steps) - 1):
            current_output = self.steps[i].output_data.lower()
            next_input = self.steps[i + 1].input_data.lower()
            
            # Simple heuristic: some overlap in content
            current_words = set(current_output.split())
            next_words = set(next_input.split())
            
            if not current_words.intersection(next_words):
                return False
        
        return True
    
    def generate_report(self) -> str:
        """Generate human-readable trace report."""
        lines = []
        lines.append("=" * 70)
        lines.append(f"REASONING TRACE: {self.workflow_name}")
        lines.append("=" * 70)
        lines.append(f"Status: {self.status}")
        lines.append(f"Duration: {self.get_duration_seconds():.2f} seconds")
        lines.append(f"Total Steps: {len(self.steps)}")
        lines.append("")
        
        for step in self.steps:
            lines.append(f"Step {step.step_number}: {step.description}")
            lines.append(f"  Status: {step.status.value}")
            lines.append(f"  Time: {step.timestamp}")
            lines.append(f"  Input: {step.input_data[:100]}...")
            lines.append(f"  Output: {step.output_data[:100]}...")
            if step.reasoning:
                lines.append(f"  Reasoning: {step.reasoning[:100]}...")
            if step.errors:
                lines.append(f"  Errors: {', '.join(step.errors)}")
            lines.append("")
        
        # Validation
        validation = self.validate()
        lines.append("-" * 70)
        lines.append("VALIDATION RESULTS")
        lines.append("-" * 70)
        lines.append(f"Valid: {'YES' if validation['is_valid'] else 'NO'}")
        for check, passed in validation["checks"].items():
            lines.append(f"  {check}: {'YES' if passed else 'NO'}")
        if validation["issues"]:
            lines.append("\\nIssues Found:")
            for issue in validation["issues"]:
                lines.append(f"  - {issue}")
        
        lines.append("=" * 70)
        return "\\n".join(lines)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert trace to dictionary."""
        return {
            "workflow_name": self.workflow_name,
            "status": self.status,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": self.get_duration_seconds(),
            "steps": [
                {
                    "step_number": s.step_number,
                    "description": s.description,
                    "input": s.input_data,
                    "output": s.output_data,
                    "reasoning": s.reasoning,
                    "status": s.status.value,
                    "timestamp": s.timestamp,
                    "errors": s.errors,
                    "metadata": s.metadata
                }
                for s in self.steps
            ]
        }


# Example usage
if __name__ == "__main__":
    # Create a sample workflow trace
    trace = ReasoningTrace("Customer Support Ticket Resolution")
    
    # Step 1: Classify ticket
    trace.add_step(
        description="Classify ticket type",
        input_data="Customer: 'I can't log into my account'",
        output_data="Classification: LOGIN_ISSUE",
        reasoning="Keywords 'can't log' indicate authentication problem",
        metadata={"confidence": 0.95}
    )
    
    # Step 2: Retrieve solution
    trace.add_step(
        description="Retrieve solution from KB",
        input_data="LOGIN_ISSUE",
        output_data="Solution: Reset password, check caps lock, clear cookies",
        reasoning="Matched with KB article #1234"
    )
    
    # Step 3: Generate response
    trace.add_step(
        description="Generate customer response",
        input_data="Solution steps from KB",
        output_data="Dear customer, please try these steps...",
        reasoning="Personalized template with solution steps"
    )
    
    trace.finalize()
    
    # Print report
    print(trace.generate_report())
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from workflows.reasoning_trace import ReasoningTrace, ReasoningStep, StepStatus
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")

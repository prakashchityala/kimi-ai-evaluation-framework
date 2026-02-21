import os

filepath = r'evaluation\failure_detector.py'

code = '''"""
Failure Pattern Detector - Identify and cluster AI failure modes
Enterprise AI Framework
"""

from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from datetime import datetime
from collections import defaultdict
import re
import json


@dataclass
class FailurePattern:
    """Structure for identified failure patterns."""
    pattern_id: str
    pattern_type: str
    description: str
    symptoms: List[str]
    severity: str  # critical, high, medium, low
    frequency: int
    examples: List[Dict[str, Any]]
    recommended_fix: str


class FailurePatternDetector:
    """
    Detects and categorizes AI failure patterns from evaluation logs.
    
    Pattern Types:
    - Repeated hallucinations
    - Truncated outputs
    - Instruction ignoring
    - Wrong format
    - Missing fields
    - Incorrect calculations
    - API timeouts
    - Retrieval mismatches
    """
    
    def __init__(self):
        self.patterns = defaultdict(list)
        self.detection_rules = self._initialize_rules()
    
    def _initialize_rules(self) -> Dict[str, Dict]:
        """Initialize pattern detection rules."""
        return {
            "hallucination": {
                "indicators": [
                    "hallucination_score",
                    "unsupported_claims",
                    "not in context",
                    "fabricated"
                ],
                "threshold": 0.7,
                "severity": "critical"
            },
            "truncation": {
                "indicators": [
                    "finish_reason",
                    "length",
                    "incomplete",
                    "cut off"
                ],
                "threshold": 0.5,
                "severity": "high"
            },
            "instruction_ignore": {
                "indicators": [
                    "instruction_adherence",
                    "did not follow",
                    "ignored",
                    "format not followed"
                ],
                "threshold": 0.3,
                "severity": "high"
            },
            "format_error": {
                "indicators": [
                    "json parse error",
                    "invalid format",
                    "wrong structure",
                    "missing field"
                ],
                "threshold": 0.5,
                "severity": "medium"
            },
            "calculation_error": {
                "indicators": [
                    "math error",
                    "incorrect calculation",
                    "wrong answer",
                    "computation"
                ],
                "threshold": 0.5,
                "severity": "high"
            },
            "timeout": {
                "indicators": [
                    "timeout",
                    "timed out",
                    "api error",
                    "connection"
                ],
                "threshold": 0.5,
                "severity": "medium"
            },
            "retrieval_mismatch": {
                "indicators": [
                    "retrieval failed",
                    "no documents",
                    "irrelevant context",
                    "wrong source"
                ],
                "threshold": 0.5,
                "severity": "high"
            },
            "repetition": {
                "indicators": [
                    "repeated text",
                    "looping",
                    "same phrase",
                    "redundant"
                ],
                "threshold": 0.6,
                "severity": "low"
            }
        }
    
    def analyze_evaluation(self, evaluation: Dict[str, Any]) -> List[str]:
        """
        Analyze a single evaluation result for failure patterns.
        
        Returns:
            List of detected pattern types
        """
        detected = []
        eval_text = json.dumps(evaluation).lower()
        
        for pattern_type, rules in self.detection_rules.items():
            score = 0
            for indicator in rules["indicators"]:
                if indicator.lower() in eval_text:
                    score += 0.2
            
            # Check specific fields
            if pattern_type == "hallucination":
                hall_score = evaluation.get("hallucination", {}).get("hallucination_score", 0)
                if hall_score > 7:
                    score += 0.5
            
            if pattern_type == "truncation":
                finish_reason = evaluation.get("metadata", {}).get("finish_reason", "")
                if finish_reason == "length":
                    score += 1.0
            
            if pattern_type == "instruction_ignore":
                adherence = evaluation.get("scores", {}).get("instruction_adherence", 5)
                if adherence < 3:
                    score += 0.5
            
            if score >= rules["threshold"]:
                detected.append(pattern_type)
        
        return detected
    
    def analyze_batch(self, evaluations: List[Dict[str, Any]]) -> Dict[str, FailurePattern]:
        """
        Analyze batch of evaluations to identify recurring patterns.
        
        Returns:
            Dictionary of pattern_id -> FailurePattern
        """
        pattern_counts = defaultdict(lambda: {"count": 0, "examples": []})
        
        for eval_result in evaluations:
            detected = self.analyze_evaluation(eval_result)
            
            for pattern_type in detected:
                pattern_counts[pattern_type]["count"] += 1
                pattern_counts[pattern_type]["examples"].append({
                    "timestamp": eval_result.get("timestamp", datetime.now().isoformat()),
                    "prompt": eval_result.get("prompt", "")[:100],
                    "response": eval_result.get("response", "")[:100],
                    "score": eval_result.get("overall_score", 0)
                })
        
        # Create pattern objects
        patterns = {}
        for pattern_type, data in pattern_counts.items():
            if data["count"] >= 2:  # Only report if occurred multiple times
                rules = self.detection_rules[pattern_type]
                patterns[pattern_type] = FailurePattern(
                    pattern_id=f"PATTERN-{pattern_type.upper()}",
                    pattern_type=pattern_type,
                    description=self._get_description(pattern_type),
                    symptoms=rules["indicators"],
                    severity=rules["severity"],
                    frequency=data["count"],
                    examples=data["examples"][:5],  # Keep top 5 examples
                    recommended_fix=self._get_recommended_fix(pattern_type)
                )
        
        return patterns
    
    def _get_description(self, pattern_type: str) -> str:
        """Get human-readable description of pattern."""
        descriptions = {
            "hallucination": "AI generates information not present in context or training",
            "truncation": "Response is cut off before completion",
            "instruction_ignore": "AI fails to follow specific instructions",
            "format_error": "Output does not match required format",
            "calculation_error": "Mathematical or logical errors in reasoning",
            "timeout": "Request times out or API fails",
            "retrieval_mismatch": "Retrieved context not relevant to query",
            "repetition": "AI repeats same phrases or gets stuck in loops"
        }
        return descriptions.get(pattern_type, "Unknown pattern")
    
    def _get_recommended_fix(self, pattern_type: str) -> str:
        """Get recommended fix for pattern."""
        fixes = {
            "hallucination": "Add citation requirements to prompt; improve RAG context; add fact-checking layer",
            "truncation": "Increase max_tokens; add continuation prompts; implement chunking",
            "instruction_ignore": "Make instructions more explicit; use few-shot examples; add format enforcement",
            "format_error": "Use structured output (JSON mode); add validation layer; improve system prompt",
            "calculation_error": "Add calculator tool; require step-by-step work; validate with Python",
            "timeout": "Implement retry logic; add caching; optimize prompts; use faster model",
            "retrieval_mismatch": "Improve embedding model; tune retrieval parameters; add reranking",
            "repetition": "Increase temperature; add diversity penalties; implement anti-repetition checks"
        }
        return fixes.get(pattern_type, "Review and adjust prompts")
    
    def generate_report(self, patterns: Dict[str, FailurePattern]) -> str:
        """Generate failure pattern analysis report."""
        if not patterns:
            return "No significant failure patterns detected."
        
        lines = []
        lines.append("=" * 70)
        lines.append("FAILURE PATTERN ANALYSIS REPORT")
        lines.append("=" * 70)
        lines.append(f"Total Patterns Detected: {len(patterns)}")
        lines.append("")
        
        # Sort by severity and frequency
        sorted_patterns = sorted(
            patterns.values(),
            key=lambda p: (p.severity != "critical", p.severity != "high", -p.frequency)
        )
        
        for pattern in sorted_patterns:
            severity_emoji = "🔴" if pattern.severity == "critical" else "🟠" if pattern.severity == "high" else "🟡"
            lines.append(f"\\n{severity_emoji} {pattern.pattern_id}: {pattern.pattern_type.upper()}")
            lines.append("-" * 70)
            lines.append(f"Severity: {pattern.severity.upper()}")
            lines.append(f"Frequency: {pattern.frequency} occurrences")
            lines.append(f"Description: {pattern.description}")
            lines.append(f"\\nSymptoms:")
            for symptom in pattern.symptoms:
                lines.append(f"  • {symptom}")
            lines.append(f"\\nRecommended Fix:")
            lines.append(f"  → {pattern.recommended_fix}")
            
            if pattern.examples:
                lines.append(f"\\nExample Occurrences:")
                for i, ex in enumerate(pattern.examples[:3], 1):
                    lines.append(f"  {i}. Score: {ex['score']}, Prompt: {ex['prompt'][:50]}...")
        
        lines.append("\\n" + "=" * 70)
        return "\\n".join(lines)
    
    def get_critical_issues(self, patterns: Dict[str, FailurePattern]) -> List[FailurePattern]:
        """Get only critical and high severity patterns."""
        return [p for p in patterns.values() if p.severity in ["critical", "high"]]


# Log analysis script
class LogAnalyzer:
    """Analyze evaluation logs for patterns."""
    
    def __init__(self, log_file: str):
        self.log_file = log_file
        self.detector = FailurePatternDetector()
    
    def analyze_file(self) -> Dict[str, FailurePattern]:
        """Analyze entire log file."""
        evaluations = []
        
        try:
            with open(self.log_file, 'r') as f:
                for line in f:
                    try:
                        eval_data = json.loads(line)
                        evaluations.append(eval_data)
                    except json.JSONDecodeError:
                        continue
        except FileNotFoundError:
            print(f"Log file not found: {self.log_file}")
            return {}
        
        return self.detector.analyze_batch(evaluations)
    
    def generate_summary(self) -> str:
        """Generate summary of log analysis."""
        patterns = self.analyze_file()
        return self.detector.generate_report(patterns)


# Example usage
if __name__ == "__main__":
    detector = FailurePatternDetector()
    
    # Simulate some evaluation results
    sample_evaluations = [
        {
            "timestamp": "2024-01-15T10:00:00",
            "prompt": "What is the capital of France?",
            "response": "The capital of France is Berlin.",
            "overall_score": 20,
            "hallucination": {"hallucination_score": 9},
            "scores": {"accuracy": 1, "instruction_adherence": 4}
        },
        {
            "timestamp": "2024-01-15T10:05:00",
            "prompt": "Calculate 2+2",
            "response": "The answer is 5",
            "overall_score": 30,
            "hallucination": {"hallucination_score": 2},
            "scores": {"accuracy": 1, "instruction_adherence": 4}
        },
        {
            "timestamp": "2024-01-15T10:10:00",
            "prompt": "Summarize this text",
            "response": "This is a summary that goes on and on...",
            "metadata": {"finish_reason": "length"},
            "overall_score": 50,
            "scores": {"accuracy": 3, "instruction_adherence": 2}
        }
    ]
    
    patterns = detector.analyze_batch(sample_evaluations)
    print(detector.generate_report(patterns))
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from evaluation.failure_detector import FailurePatternDetector, FailurePattern, LogAnalyzer
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")

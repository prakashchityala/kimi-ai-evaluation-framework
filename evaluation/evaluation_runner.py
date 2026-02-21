"""
Main Evaluation Runner - Execute comprehensive AI evaluation
Enterprise AI Framework

This is the main entry point for running evaluations.
"""

import os
import sys
import json
import csv
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from agents.simple_agent import SimpleAgent

# Try importing optional agents
try:
    from agents.multi_step_agent import MultiStepAgent
except ImportError:
    MultiStepAgent = None

from evaluation.evaluator import LLMEvaluator
from evaluation.failure_detector import FailurePatternDetector, LogAnalyzer

# Try importing test library (may be named tests.test_prompts or tests.prompts)
try:
    from tests.test_prompts import TestPromptLibrary, TestCategory
except ImportError:
    try:
        from tests.prompts import TestPromptLibrary, TestCategory
    except ImportError:
        TestPromptLibrary = None
        TestCategory = None

from benchmarks.benchmark_runner import BenchmarkRunner, BenchmarkResult
from rag.rag_evaluator import RAGEvaluator
from workflows.validation_checklist import WorkflowValidationChecklist


class EvaluationRunner:
    """
    Main evaluation orchestrator.
    
    Features:
    - Run test suite
    - Score outputs
    - Log results
    - Detect failure patterns
    - Generate CSV reports
    - Update dashboard data
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """
        Initialize evaluation runner.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.output_dir = Path(self.config.get("output_dir", "reports/outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.agent = SimpleAgent(model=self.config.get("model", "gpt-3.5-turbo"))
        self.evaluator = LLMEvaluator()
        self.failure_detector = FailurePatternDetector()
        self.benchmark_runner = BenchmarkRunner()
        
        # Results storage
        self.results = []
        self.failure_patterns = {}
        
        print(f"🚀 Evaluation Runner initialized")
        print(f"   Output directory: {self.output_dir}")
        print(f"   Model: {self.config.get('model', 'gpt-3.5-turbo')}")
    
    def run_test_suite(self, 
                      test_categories: List[TestCategory] = None,
                      limit: int = None) -> Dict[str, Any]:
        """
        Run full test suite.
        
        Args:
            test_categories: Categories to test (None = all)
            limit: Maximum number of tests to run
            
        Returns:
            Summary of results
        """
        # Load test library
        test_lib = TestPromptLibrary()
        
        # Filter tests
        if test_categories:
            tests = []
            for category in test_categories:
                tests.extend(test_lib.get_tests_by_category(category))
        else:
            tests = test_lib.get_all_tests()
        
        if limit:
            tests = tests[:limit]
        
        print(f"\n📋 Running {len(tests)} tests...")
        print("=" * 70)
        
        # Run each test
        for test in tqdm(tests, desc="Evaluating"):
            try:
                result = self._run_single_test(test)
                self.results.append(result)
                
                # Add to benchmark runner
                benchmark_result = BenchmarkResult(
                    timestamp=result["timestamp"],
                    model=self.config.get("model", "unknown"),
                    test_id=test.id,
                    test_name=test.name,
                    prompt=test.prompt,
                    response=result["response"],
                    overall_score=result["evaluation"]["overall_score"],
                    accuracy=result["evaluation"]["scores"].get("accuracy", 0),
                    completeness=result["evaluation"]["scores"].get("completeness", 0),
                    logical_consistency=result["evaluation"]["scores"].get("logical_consistency", 0),
                    relevance=result["evaluation"]["scores"].get("relevance", 0),
                    hallucination_risk=result["evaluation"]["scores"].get("hallucination_risk", 0),
                    instruction_adherence=result["evaluation"]["scores"].get("instruction_adherence", 0),
                    response_structure=result["evaluation"]["scores"].get("response_structure", 0),
                    latency_ms=result["latency_ms"],
                    tokens_used=result.get("tokens", {}).get("total", 0)
                )
                self.benchmark_runner.add_result(benchmark_result)
                
            except Exception as e:
                print(f"\n❌ Error in test {test.id}: {e}")
                self.results.append({
                    "test_id": test.id,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                })
        
        # Detect failure patterns
        print("\n🔍 Analyzing failure patterns...")
        self.failure_patterns = self.failure_detector.analyze_batch(
            [r.get("evaluation", {}) for r in self.results if "evaluation" in r]
        )
        
        return self._generate_summary()
    
    def _run_single_test(self, test) -> Dict[str, Any]:
        """Run a single test case."""
        start_time = datetime.now()
        
        # Get AI response
        agent_result = self.agent.execute(test.prompt)
        
        end_time = datetime.now()
        latency_ms = (end_time - start_time).total_seconds() * 1000
        
        # Evaluate response
        evaluation = self.evaluator.evaluate(
            prompt=test.prompt,
            response=agent_result["response"],
            context=test.context,
            expected_keywords=test.expected_keywords,
            forbidden_content=test.forbidden_content
        )
        
        return {
            "test_id": test.id,
            "test_name": test.name,
            "category": test.category.value,
            "timestamp": start_time.isoformat(),
            "prompt": test.prompt,
            "response": agent_result["response"],
            "evaluation": evaluation,
            "latency_ms": latency_ms,
            "tokens": agent_result.get("tokens", {}),
            "model": self.config.get("model", "unknown")
        }
    
    def _generate_summary(self) -> Dict[str, Any]:
        """Generate evaluation summary."""
        successful = [r for r in self.results if "evaluation" in r]
        
        if not successful:
            return {"error": "No successful evaluations"}
        
        scores = [r["evaluation"]["overall_score"] for r in successful]
        
        summary = {
            "timestamp": datetime.now().isoformat(),
            "total_tests": len(self.results),
            "successful": len(successful),
            "failed": len(self.results) - len(successful),
            "average_score": sum(scores) / len(scores),
            "min_score": min(scores),
            "max_score": max(scores),
            "pass_rate": len([s for s in scores if s >= 70]) / len(scores),
            "failure_patterns_detected": len(self.failure_patterns),
            "model": self.config.get("model", "unknown")
        }
        
        return summary
    
    def save_results(self):
        """Save all results to files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed results as JSON
        json_file = self.output_dir / f"evaluation_results_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump({
                "summary": self._generate_summary(),
                "results": self.results,
                "failure_patterns": {
                    k: {
                        "pattern_id": v.pattern_id,
                        "pattern_type": v.pattern_type,
                        "severity": v.severity,
                        "frequency": v.frequency,
                        "recommended_fix": v.recommended_fix
                    }
                    for k, v in self.failure_patterns.items()
                }
            }, f, indent=2)
        
        print(f"\n💾 Results saved to: {json_file}")
        
        # Save CSV for dashboard
        csv_file = self.output_dir / f"evaluation_results_{timestamp}.csv"
        self.benchmark_runner.save_results(csv_file.name)
        
        # Save failure pattern report
        if self.failure_patterns:
            report_file = self.output_dir / f"failure_report_{timestamp}.txt"
            with open(report_file, 'w') as f:
                f.write(self.failure_detector.generate_report(self.failure_patterns))
            print(f"📄 Failure report saved to: {report_file}")
    
    def generate_executive_report(self) -> str:
        """Generate executive summary report."""
        summary = self._generate_summary()
        
        lines = []
        lines.append("=" * 70)
        lines.append("AI SYSTEM EVALUATION - EXECUTIVE REPORT")
        lines.append("=" * 70)
        lines.append(f"\nGenerated: {summary['timestamp']}")
        lines.append(f"Model: {summary['model']}")
        lines.append("")
        lines.append("-" * 70)
        lines.append("SUMMARY")
        lines.append("-" * 70)
        lines.append(f"Total Tests Run:     {summary['total_tests']}")
        lines.append(f"Successful:          {summary['successful']}")
        lines.append(f"Failed:              {summary['failed']}")
        lines.append(f"\nAverage Score:       {summary['average_score']:.1f}/100")
        lines.append(f"Score Range:         {summary['min_score']:.1f} - {summary['max_score']:.1f}")
        lines.append(f"Pass Rate (≥70):     {summary['pass_rate']*100:.1f}%")
        lines.append(f"\nFailure Patterns:    {summary['failure_patterns_detected']}")
        
        # Grade
        avg = summary['average_score']
        if avg >= 90:
            grade = "A (Excellent)"
        elif avg >= 80:
            grade = "B (Good)"
        elif avg >= 70:
            grade = "C (Satisfactory)"
        elif avg >= 60:
            grade = "D (Needs Improvement)"
        else:
            grade = "F (Unacceptable)"
        
        lines.append(f"\nOverall Grade:       {grade}")
        
        # Failure patterns
        if self.failure_patterns:
            lines.append("\n" + "-" * 70)
            lines.append("TOP FAILURE PATTERNS")
            lines.append("-" * 70)
            
            sorted_patterns = sorted(
                self.failure_patterns.values(),
                key=lambda p: p.frequency,
                reverse=True
            )[:5]
            
            for i, pattern in enumerate(sorted_patterns, 1):
                lines.append(f"\n{i}. {pattern.pattern_type.upper()}")
                lines.append(f"   Severity: {pattern.severity}")
                lines.append(f"   Frequency: {pattern.frequency}")
                lines.append(f"   Fix: {pattern.recommended_fix}")
        
        # Recommendations
        lines.append("\n" + "-" * 70)
        lines.append("RECOMMENDATIONS")
        lines.append("-" * 70)
        
        if summary['average_score'] < 70:
            lines.append("⚠️  System requires significant improvement before deployment")
        elif summary['average_score'] < 80:
            lines.append("📋 Address identified failure patterns before production")
        else:
            lines.append("✅ System performing well, monitor for regression")
        
        if summary['failure_patterns_detected'] > 0:
            lines.append(f"🔧 Prioritize fixing {summary['failure_patterns_detected']} detected failure patterns")
        
        lines.append("\n" + "=" * 70)
        
        return "\n".join(lines)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="AI Evaluation Runner")
    parser.add_argument("--model", default="gpt-3.5-turbo", help="Model to test")
    parser.add_argument("--limit", type=int, help="Limit number of tests")
    parser.add_argument("--categories", nargs="+", help="Test categories to run")
    parser.add_argument("--output-dir", default="reports/outputs", help="Output directory")
    
    args = parser.parse_args()
    
    # Build config
    config = {
        "model": args.model,
        "output_dir": args.output_dir
    }
    
    # Map category strings to enums
    category_map = {cat.value: cat for cat in TestCategory}
    categories = None
    if args.categories:
        categories = [category_map.get(c) for c in args.categories if c in category_map]
    
    # Create runner and execute
    runner = EvaluationRunner(config)
    
    print("\n" + "=" * 70)
    print("ENTERPRISE AI EVALUATION FRAMEWORK")
    print("=" * 70)
    
    # Run evaluation
    summary = runner.run_test_suite(test_categories=categories, limit=args.limit)
    
    # Save results
    runner.save_results()
    
    # Print executive report
    print("\n" + runner.generate_executive_report())
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()

# Usage examples:
# python evaluation_runner.py --model gpt-4 --limit 10
# python evaluation_runner.py --categories question_answering reasoning
# python evaluation_runner.py --output-dir custom_reports
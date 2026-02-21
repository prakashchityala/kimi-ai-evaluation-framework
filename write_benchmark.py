import os

filepath = r'benchmarks\benchmark_runner.py'

code = '''"""
Benchmark Runner - Compare models, prompts, and track improvements
Enterprise AI Framework
"""

import json
import csv
from datetime import datetime
from typing import Dict, Any, List
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from dataclasses import dataclass, asdict


@dataclass
class BenchmarkResult:
    """Structure for benchmark results."""
    timestamp: str
    model: str
    test_id: str
    test_name: str
    prompt: str
    response: str
    overall_score: float
    accuracy: int
    completeness: int
    logical_consistency: int
    relevance: int
    hallucination_risk: int
    instruction_adherence: int
    response_structure: int
    latency_ms: float
    tokens_used: int


class BenchmarkRunner:
    """
    Runs benchmarks and compares AI model performance.
    
    Features:
    - Run tests against multiple models
    - Compare prompt variations
    - Track performance over time
    - Generate comparison reports
    """
    
    def __init__(self, results_dir: str = "benchmarks/results"):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.results: List[BenchmarkResult] = []
    
    def add_result(self, result: BenchmarkResult):
        """Add a benchmark result."""
        self.results.append(result)
    
    def save_results(self, filename: str = None):
        """Save results to CSV."""
        if not filename:
            filename = f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        filepath = self.results_dir / filename
        
        if self.results:
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=asdict(self.results[0]).keys())
                writer.writeheader()
                for result in self.results:
                    writer.writerow(asdict(result))
            
            print(f"Results saved to: {filepath}")
    
    def compare_models(self, model_names: List[str] = None) -> Dict[str, Any]:
        """
        Compare performance across different models.
        
        Returns:
            Comparison statistics
        """
        if not model_names:
            model_names = list(set(r.model for r in self.results))
        
        comparison = {}
        
        for model in model_names:
            model_results = [r for r in self.results if r.model == model]
            
            if model_results:
                scores = [r.overall_score for r in model_results]
                comparison[model] = {
                    "count": len(model_results),
                    "avg_score": sum(scores) / len(scores),
                    "min_score": min(scores),
                    "max_score": max(scores),
                    "std_dev": pd.Series(scores).std(),
                    "avg_latency": sum(r.latency_ms for r in model_results) / len(model_results),
                    "total_tokens": sum(r.tokens_used for r in model_results)
                }
        
        return comparison
    
    def generate_comparison_chart(self, output_file: str = None):
        """Generate bar chart comparing models."""
        comparison = self.compare_models()
        
        if not comparison:
            print("No results to chart")
            return
        
        models = list(comparison.keys())
        avg_scores = [comparison[m]["avg_score"] for m in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, avg_scores, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
        plt.xlabel('Model')
        plt.ylabel('Average Score')
        plt.title('Model Performance Comparison')
        plt.ylim(0, 100)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}',
                    ha='center', va='bottom')
        
        if not output_file:
            output_file = self.results_dir / f"comparison_{datetime.now().strftime('%Y%m%d')}.png"
        
        plt.tight_layout()
        plt.savefig(output_file)
        plt.close()
        
        print(f"Chart saved to: {output_file}")
    
    def track_improvement(self, metric: str = "overall_score") -> Dict[str, Any]:
        """
        Track performance improvement over time.
        
        Returns:
            Trend analysis
        """
        if not self.results:
            return {}
        
        # Sort by timestamp
        sorted_results = sorted(self.results, key=lambda x: x.timestamp)
        
        # Group by date
        daily_scores = {}
        for result in sorted_results:
            date = result.timestamp.split()[0]  # Get date part
            if date not in daily_scores:
                daily_scores[date] = []
            daily_scores[date].append(getattr(result, metric))
        
        # Calculate daily averages
        trend = {
            date: sum(scores) / len(scores)
            for date, scores in daily_scores.items()
        }
        
        return {
            "trend": trend,
            "improvement": list(trend.values())[-1] - list(trend.values())[0] if len(trend) > 1 else 0,
            "dates": list(trend.keys()),
            "scores": list(trend.values())
        }
    
    def generate_trend_chart(self, output_file: str = None):
        """Generate trend chart over time."""
        trend_data = self.track_improvement()
        
        if not trend_data or not trend_data["dates"]:
            print("No trend data available")
            return
        
        plt.figure(figsize=(12, 6))
        plt.plot(trend_data["dates"], trend_data["scores"], 
                marker='o', linewidth=2, markersize=8)
        plt.xlabel('Date')
        plt.ylabel('Average Score')
        plt.title('Performance Trend Over Time')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 100)
        
        if not output_file:
            output_file = self.results_dir / f"trend_{datetime.now().strftime('%Y%m%d')}.png"
        
        plt.tight_layout()
        plt.savefig(output_file)
        plt.close()
        
        print(f"Trend chart saved to: {output_file}")
    
    def load_historical_results(self, pattern: str = "benchmark_*.csv"):
        """Load historical benchmark results."""
        for csv_file in self.results_dir.glob(pattern):
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    result = BenchmarkResult(**row)
                    self.results.append(result)
        
        print(f"Loaded {len(self.results)} historical results")


# Example usage
if __name__ == "__main__":
    runner = BenchmarkRunner()
    
    # Simulate some results
    from datetime import datetime, timedelta
    
    models = ["gpt-3.5-turbo", "gpt-4", "claude-3-sonnet"]
    
    for i, model in enumerate(models):
        result = BenchmarkResult(
            timestamp=(datetime.now() - timedelta(days=i)).isoformat(),
            model=model,
            test_id=f"TEST-{i}",
            test_name="Sample Test",
            prompt="What is AI?",
            response="AI is artificial intelligence...",
            overall_score=75 + i * 5,
            accuracy=4,
            completeness=4,
            logical_consistency=4,
            relevance=5,
            hallucination_risk=4,
            instruction_adherence=4,
            response_structure=4,
            latency_ms=1000 + i * 500,
            tokens_used=150
        )
        runner.add_result(result)
    
    # Save results
    runner.save_results()
    
    # Compare models
    comparison = runner.compare_models()
    print("\\nModel Comparison:")
    for model, stats in comparison.items():
        print(f"  {model}: {stats['avg_score']:.1f} avg score")
    
    # Generate charts
    runner.generate_comparison_chart()
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from benchmarks.benchmark_runner import BenchmarkRunner, BenchmarkResult
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")

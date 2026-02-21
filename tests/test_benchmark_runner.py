"""
Comprehensive test suite for BenchmarkRunner
Tests cover initialization, result tracking, model comparison, and analysis
"""

import pytest
import tempfile
import csv
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock
from benchmarks.benchmark_runner import BenchmarkRunner, BenchmarkResult


class TestBenchmarkResultDataclass:
    """Tests for BenchmarkResult dataclass."""
    
    def test_benchmark_result_creation(self):
        """Test creating a BenchmarkResult."""
        result = BenchmarkResult(
            timestamp="2026-02-20T10:00:00",
            model="gpt-4",
            test_id="TEST-001",
            test_name="Accuracy Test",
            prompt="What is 2+2?",
            response="The answer is 4",
            overall_score=95.0,
            accuracy=5,
            completeness=5,
            logical_consistency=5,
            relevance=5,
            hallucination_risk=5,
            instruction_adherence=5,
            response_structure=4,
            latency_ms=500.0,
            tokens_used=150
        )
        
        assert result.model == "gpt-4"
        assert result.overall_score == 95.0
        assert result.accuracy == 5
    
    def test_benchmark_result_all_fields(self):
        """Test all fields are present in BenchmarkResult."""
        result = BenchmarkResult(
            timestamp="2026-02-20T10:00:00",
            model="test-model",
            test_id="T1",
            test_name="Test",
            prompt="P",
            response="R",
            overall_score=50.0,
            accuracy=2,
            completeness=2,
            logical_consistency=2,
            relevance=2,
            hallucination_risk=2,
            instruction_adherence=2,
            response_structure=2,
            latency_ms=100.0,
            tokens_used=100
        )
        
        expected_fields = [
            'timestamp', 'model', 'test_id', 'test_name', 'prompt', 'response',
            'overall_score', 'accuracy', 'completeness', 'logical_consistency',
            'relevance', 'hallucination_risk', 'instruction_adherence',
            'response_structure', 'latency_ms', 'tokens_used'
        ]
        
        for field in expected_fields:
            assert hasattr(result, field)


class TestBenchmarkRunnerInitialization:
    """Tests for BenchmarkRunner initialization."""
    
    def test_runner_initialization_default(self):
        """Test runner initializes with default directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            assert runner.results == []
            assert isinstance(runner.results_dir, Path)
    
    def test_runner_creates_results_directory(self):
        """Test runner creates results directory if it doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            results_path = Path(tmpdir) / "new_results"
            assert not results_path.exists()
            
            runner = BenchmarkRunner(str(results_path))
            assert results_path.exists()
    
    def test_runner_initialization_custom_dir(self):
        """Test runner initializes with custom directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_dir = Path(tmpdir) / "custom_results"
            runner = BenchmarkRunner(str(custom_dir))
            assert runner.results_dir == custom_dir


class TestAddingResults:
    """Tests for adding benchmark results."""
    
    def test_add_single_result(self):
        """Test adding a single result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            result = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="gpt-4",
                test_id="T1",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=80.0,
                accuracy=4,
                completeness=4,
                logical_consistency=4,
                relevance=4,
                hallucination_risk=4,
                instruction_adherence=4,
                response_structure=4,
                latency_ms=500.0,
                tokens_used=150
            )
            
            runner.add_result(result)
            assert len(runner.results) == 1
            assert runner.results[0].model == "gpt-4"
    
    def test_add_multiple_results(self):
        """Test adding multiple results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            for i in range(5):
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model=f"model-{i}",
                    test_id=f"T{i}",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=70 + i * 5,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            assert len(runner.results) == 5


class TestSavingResults:
    """Tests for saving benchmark results to CSV."""
    
    def test_save_results_creates_file(self):
        """Test saving results creates a CSV file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            result = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="gpt-4",
                test_id="T1",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=80.0,
                accuracy=4,
                completeness=4,
                logical_consistency=4,
                relevance=4,
                hallucination_risk=4,
                instruction_adherence=4,
                response_structure=4,
                latency_ms=500.0,
                tokens_used=150
            )
            runner.add_result(result)
            
            runner.save_results("test_results.csv")
            
            csv_file = Path(tmpdir) / "test_results.csv"
            assert csv_file.exists()
    
    def test_save_results_with_timestamp_filename(self):
        """Test saving with auto-generated timestamp filename."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            result = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="gpt-4",
                test_id="T1",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=80.0,
                accuracy=4,
                completeness=4,
                logical_consistency=4,
                relevance=4,
                hallucination_risk=4,
                instruction_adherence=4,
                response_structure=4,
                latency_ms=500.0,
                tokens_used=150
            )
            runner.add_result(result)
            runner.save_results()
            
            # Check that at least one benchmark file was created
            benchmark_files = list(Path(tmpdir).glob("benchmark_*.csv"))
            assert len(benchmark_files) > 0
    
    def test_save_results_csv_content(self):
        """Test saved CSV has correct content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            result = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="gpt-4",
                test_id="TEST-001",
                test_name="Sample Test",
                prompt="What is AI?",
                response="AI is artificial intelligence",
                overall_score=85.5,
                accuracy=4,
                completeness=5,
                logical_consistency=4,
                relevance=5,
                hallucination_risk=4,
                instruction_adherence=3,
                response_structure=4,
                latency_ms=750.5,
                tokens_used=200
            )
            runner.add_result(result)
            runner.save_results("test.csv")
            
            csv_file = Path(tmpdir) / "test.csv"
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            assert len(rows) == 1
            assert rows[0]['model'] == 'gpt-4'
            assert rows[0]['test_id'] == 'TEST-001'
    
    def test_save_empty_results(self):
        """Test saving with no results does nothing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            runner.save_results("empty.csv")
            
            csv_file = Path(tmpdir) / "empty.csv"
            assert not csv_file.exists()


class TestCompareModels:
    """Tests for comparing model performance."""
    
    def test_compare_models_single_model(self):
        """Test comparing a single model."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            for i in range(3):
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model="gpt-4",
                    test_id=f"T{i}",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=80.0 + i * 5,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            comparison = runner.compare_models()
            
            assert "gpt-4" in comparison
            assert comparison["gpt-4"]["count"] == 3
            assert comparison["gpt-4"]["avg_score"] == 85.0
    
    def test_compare_models_multiple_models(self):
        """Test comparing multiple models."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            models = ["gpt-4", "gpt-3.5-turbo", "claude-3"]
            for model in models:
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model=model,
                    test_id="T1",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=80.0,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            comparison = runner.compare_models()
            
            assert len(comparison) == 3
            assert all(model in comparison for model in models)
    
    def test_compare_models_statistics(self):
        """Test comparison includes correct statistics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            scores = [75.0, 80.0, 85.0, 90.0]
            for score in scores:
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model="test-model",
                    test_id="T1",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=score,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            comparison = runner.compare_models()
            stats = comparison["test-model"]
            
            assert stats["count"] == 4
            assert stats["avg_score"] == 82.5
            assert stats["min_score"] == 75.0
            assert stats["max_score"] == 90.0
    
    def test_compare_models_latency_and_tokens(self):
        """Test comparison includes latency and token metrics."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            result1 = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="model-1",
                test_id="T1",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=80.0,
                accuracy=4,
                completeness=4,
                logical_consistency=4,
                relevance=4,
                hallucination_risk=4,
                instruction_adherence=4,
                response_structure=4,
                latency_ms=1000.0,
                tokens_used=200
            )
            runner.add_result(result1)
            
            result2 = BenchmarkResult(
                timestamp="2026-02-20T11:00:00",
                model="model-1",
                test_id="T2",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=85.0,
                accuracy=4,
                completeness=4,
                logical_consistency=4,
                relevance=4,
                hallucination_risk=4,
                instruction_adherence=4,
                response_structure=4,
                latency_ms=1500.0,
                tokens_used=300
            )
            runner.add_result(result2)
            
            comparison = runner.compare_models()
            stats = comparison["model-1"]
            
            assert stats["avg_latency"] == 1250.0
            assert stats["total_tokens"] == 500


class TestTrackingImprovement:
    """Tests for tracking performance improvement over time."""
    
    def test_track_improvement_empty_results(self):
        """Test tracking improvement with no results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            trend = runner.track_improvement()
            
            assert trend == {}
    
    def test_track_improvement_single_result(self):
        """Test tracking improvement with single result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            result = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="gpt-4",
                test_id="T1",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=80.0,
                accuracy=4,
                completeness=4,
                logical_consistency=4,
                relevance=4,
                hallucination_risk=4,
                instruction_adherence=4,
                response_structure=4,
                latency_ms=500.0,
                tokens_used=150
            )
            runner.add_result(result)
            
            trend = runner.track_improvement()
            
            assert "trend" in trend
            assert "improvement" in trend
            assert trend["improvement"] == 0  # Only one day
    
    def test_track_improvement_multiple_days(self):
        """Test tracking improvement across multiple days."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            # Add results for different days
            base_date = datetime(2026, 2, 20)
            for day in range(3):
                date = base_date + timedelta(days=day)
                result = BenchmarkResult(
                    timestamp=date.isoformat(),
                    model="gpt-4",
                    test_id=f"T{day}",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=70.0 + day * 10,  # Scores improve over time
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            trend = runner.track_improvement()
            
            assert len(trend["dates"]) == 3
            assert trend["scores"][0] < trend["scores"][-1]
    
    def test_track_improvement_multiple_tests_per_day(self):
        """Test tracking improvement with average scores per day."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            # Add multiple results for the same day (using space separator for timestamp)
            date = "2026-02-20"
            for i in range(3):
                result = BenchmarkResult(
                    timestamp=f"{date} {10+i}:00:00",
                    model="gpt-4",
                    test_id=f"T{i}",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=80.0 + i * 5,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            trend = runner.track_improvement()
            
            # Should have one entry for the day with average score
            assert len(trend["dates"]) == 1
            assert trend["scores"][0] == 85.0  # Average of 80, 85, 90


class TestChartGeneration:
    """Tests for chart generation (mocked)."""
    
    @patch('benchmarks.benchmark_runner.plt.savefig')
    @patch('benchmarks.benchmark_runner.plt.close')
    def test_generate_comparison_chart(self, mock_close, mock_savefig):
        """Test comparison chart generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            for model in ["gpt-4", "gpt-3.5", "claude"]:
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model=model,
                    test_id="T1",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=80.0,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            runner.generate_comparison_chart()
            
            mock_savefig.assert_called_once()
            mock_close.assert_called_once()
    
    @patch('benchmarks.benchmark_runner.plt.savefig')
    @patch('benchmarks.benchmark_runner.plt.close')
    def test_generate_trend_chart(self, mock_close, mock_savefig):
        """Test trend chart generation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            base_date = datetime(2026, 2, 20)
            for day in range(3):
                date = base_date + timedelta(days=day)
                result = BenchmarkResult(
                    timestamp=date.isoformat(),
                    model="gpt-4",
                    test_id=f"T{day}",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=70.0 + day * 10,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            runner.generate_trend_chart()
            
            mock_savefig.assert_called_once()
            mock_close.assert_called_once()
    
    def test_generate_comparison_chart_no_results(self):
        """Test comparison chart with no results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            # Should not raise error, just print message
            runner.generate_comparison_chart()
    
    def test_generate_trend_chart_no_data(self):
        """Test trend chart with no trend data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            # Should not raise error, just print message
            runner.generate_trend_chart()


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    def test_compare_models_with_filter(self):
        """Test comparing specific models only."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            models = ["gpt-4", "gpt-3.5", "claude"]
            for model in models:
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model=model,
                    test_id="T1",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=80.0,
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            # Compare only specific models
            comparison = runner.compare_models(["gpt-4", "claude"])
            
            assert len(comparison) == 2
            assert "gpt-3.5" not in comparison
    
    def test_very_high_scores(self):
        """Test with very high performance scores."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            result = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="perfect-model",
                test_id="T1",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=100.0,
                accuracy=5,
                completeness=5,
                logical_consistency=5,
                relevance=5,
                hallucination_risk=5,
                instruction_adherence=5,
                response_structure=5,
                latency_ms=100.0,
                tokens_used=50
            )
            runner.add_result(result)
            
            comparison = runner.compare_models()
            assert comparison["perfect-model"]["avg_score"] == 100.0
    
    def test_very_low_scores(self):
        """Test with very low performance scores."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            result = BenchmarkResult(
                timestamp="2026-02-20T10:00:00",
                model="poor-model",
                test_id="T1",
                test_name="Test",
                prompt="Q",
                response="A",
                overall_score=0.0,
                accuracy=0,
                completeness=0,
                logical_consistency=0,
                relevance=0,
                hallucination_risk=0,
                instruction_adherence=0,
                response_structure=0,
                latency_ms=5000.0,
                tokens_used=5000
            )
            runner.add_result(result)
            
            comparison = runner.compare_models()
            assert comparison["poor-model"]["avg_score"] == 0.0
    
    def test_large_number_of_results(self):
        """Test with large number of benchmark results."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            # Add 100 results
            for i in range(100):
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model="gpt-4",
                    test_id=f"T{i}",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=50 + (i % 50),
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            assert len(runner.results) == 100
            comparison = runner.compare_models()
            assert comparison["gpt-4"]["count"] == 100


class TestMetricsCalculation:
    """Tests for accurate metrics calculation."""
    
    def test_standard_deviation_calculation(self):
        """Test standard deviation is calculated correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = BenchmarkRunner(tmpdir)
            
            scores = [60, 70, 80, 90, 100]
            for i, score in enumerate(scores):
                result = BenchmarkResult(
                    timestamp="2026-02-20T10:00:00",
                    model="test-model",
                    test_id=f"T{i}",
                    test_name="Test",
                    prompt="Q",
                    response="A",
                    overall_score=float(score),
                    accuracy=4,
                    completeness=4,
                    logical_consistency=4,
                    relevance=4,
                    hallucination_risk=4,
                    instruction_adherence=4,
                    response_structure=4,
                    latency_ms=500.0,
                    tokens_used=150
                )
                runner.add_result(result)
            
            comparison = runner.compare_models()
            stats = comparison["test-model"]
            
            # STD should be non-zero for varied data
            assert stats["std_dev"] > 0

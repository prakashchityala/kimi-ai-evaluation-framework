"""
Test suite for Evaluation Runner module
Comprehensive testing of EvaluationRunner orchestrator
"""

import pytest
import sys
import os
import json
import tempfile
from pathlib import Path
from datetime import datetime
from unittest.mock import Mock, MagicMock, patch, PropertyMock
from dataclasses import dataclass

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.evaluation_runner import EvaluationRunner


@dataclass
class MockTest:
    """Mock test for testing."""
    id: str
    name: str
    prompt: str
    context: str
    category: object
    expected_keywords: list
    forbidden_content: list


class MockTestCategory:
    """Mock test category."""
    QUESTION_ANSWERING = "question_answering"
    value = "question_answering"


class TestEvaluationRunnerInitialization:
    """Test EvaluationRunner initialization."""
    
    def test_initialization_default_config(self):
        """Test initialization with default configuration."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            assert runner.config == {}
            assert runner.results == []
            assert runner.failure_patterns == {}
    
    def test_initialization_custom_config(self):
        """Test initialization with custom configuration."""
        config = {
            "model": "gpt-4",
            "output_dir": "custom_reports"
        }
        
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner(config)
            assert runner.config["model"] == "gpt-4"
            assert runner.config["output_dir"] == "custom_reports"
    
    def test_initialization_creates_output_directory(self):
        """Test that initialization creates output directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {"output_dir": os.path.join(tmpdir, "test_reports")}
            
            with patch('evaluation.evaluation_runner.SimpleAgent'), \
                 patch('evaluation.evaluation_runner.LLMEvaluator'), \
                 patch('evaluation.evaluation_runner.FailurePatternDetector'), \
                 patch('evaluation.evaluation_runner.BenchmarkRunner'):
                
                runner = EvaluationRunner(config)
                assert runner.output_dir.exists()
    
    def test_initialization_with_model_config(self):
        """Test initialization stores model configuration."""
        config = {"model": "claude-3-opus"}
        
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner(config)
            mock_agent.assert_called_once_with(model="claude-3-opus")


class TestRunSingleTest:
    """Test _run_single_test method."""
    
    def test_run_single_test_success(self):
        """Test successful single test execution."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator') as mock_evaluator, \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.execute.return_value = {
                "response": "Test response",
                "tokens": {"total": 50}
            }
            mock_agent.return_value = mock_agent_instance
            
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate.return_value = {
                "overall_score": 85,
                "scores": {"accuracy": 90, "completeness": 80}
            }
            mock_evaluator.return_value = mock_eval_instance
            
            runner = EvaluationRunner({"model": "test-model"})
            
            test = MockTest(
                id="test1",
                name="Test 1",
                prompt="What is 2+2?",
                context="Math question",
                category=MockTestCategory(),
                expected_keywords=["4"],
                forbidden_content=[]
            )
            
            result = runner._run_single_test(test)
            
            assert result["test_id"] == "test1"
            assert result["test_name"] == "Test 1"
            assert result["response"] == "Test response"
            assert result["evaluation"]["overall_score"] == 85
            assert "timestamp" in result
            assert "latency_ms" in result
    
    def test_run_single_test_includes_tokens(self):
        """Test that token usage is included in result."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator') as mock_evaluator, \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.execute.return_value = {
                "response": "Response",
                "tokens": {"total": 100, "prompt": 50, "completion": 50}
            }
            mock_agent.return_value = mock_agent_instance
            
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate.return_value = {"overall_score": 90, "scores": {}}
            mock_evaluator.return_value = mock_eval_instance
            
            runner = EvaluationRunner()
            test = MockTest("id", "name", "prompt", "context", MockTestCategory(), [], [])
            result = runner._run_single_test(test)
            
            assert result["tokens"]["total"] == 100
    
    def test_run_single_test_calculates_latency(self):
        """Test that latency is calculated correctly."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator') as mock_evaluator, \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.execute.return_value = {"response": "Response", "tokens": {}}
            mock_agent.return_value = mock_agent_instance
            
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate.return_value = {"overall_score": 80, "scores": {}}
            mock_evaluator.return_value = mock_eval_instance
            
            runner = EvaluationRunner()
            test = MockTest("id", "name", "prompt", "context", MockTestCategory(), [], [])
            result = runner._run_single_test(test)
            
            assert isinstance(result["latency_ms"], float)
            assert result["latency_ms"] >= 0


class TestGenerateSummary:
    """Test _generate_summary method."""
    
    def test_generate_summary_no_results(self):
        """Test summary generation with no results."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            summary = runner._generate_summary()
            
            assert "error" in summary
    
    def test_generate_summary_with_results(self):
        """Test summary generation with successful results."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner({"model": "test-model"})
            runner.results = [
                {"evaluation": {"overall_score": 80}, "test_id": "1"},
                {"evaluation": {"overall_score": 90}, "test_id": "2"},
                {"evaluation": {"overall_score": 70}, "test_id": "3"}
            ]
            
            summary = runner._generate_summary()
            
            assert summary["total_tests"] == 3
            assert summary["successful"] == 3
            assert summary["failed"] == 0
            assert summary["average_score"] == 80
            assert summary["min_score"] == 70
            assert summary["max_score"] == 90
    
    def test_generate_summary_calculates_pass_rate(self):
        """Test pass rate calculation (>= 70)."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            runner.results = [
                {"evaluation": {"overall_score": 75}, "test_id": "1"},
                {"evaluation": {"overall_score": 65}, "test_id": "2"},
                {"evaluation": {"overall_score": 85}, "test_id": "3"}
            ]
            
            summary = runner._generate_summary()
            
            # 2 out of 3 >= 70
            assert summary["pass_rate"] == pytest.approx(2/3)
    
    def test_generate_summary_includes_model(self):
        """Test that summary includes model information."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner({"model": "gpt-4"})
            runner.results = [
                {"evaluation": {"overall_score": 80}, "test_id": "1"}
            ]
            
            summary = runner._generate_summary()
            
            assert summary["model"] == "gpt-4"
    
    def test_generate_summary_with_failed_tests(self):
        """Test summary with some failed tests."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            runner.results = [
                {"evaluation": {"overall_score": 80}},
                {"error": "Test failed"},  # No evaluation
                {"evaluation": {"overall_score": 90}}
            ]
            
            summary = runner._generate_summary()
            
            assert summary["total_tests"] == 3
            assert summary["successful"] == 2
            assert summary["failed"] == 1


class TestGenerateExecutiveReport:
    """Test generate_executive_report method."""
    
    def test_generate_report_includes_header(self):
        """Test that report includes header."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner({"model": "test-model"})
            runner.results = [
                {"evaluation": {"overall_score": 85}}
            ]
            
            report = runner.generate_executive_report()
            
            assert "EXECUTIVE REPORT" in report
            assert "=" * 70 in report
    
    def test_generate_report_includes_summary_stats(self):
        """Test that report includes summary statistics."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            runner.results = [
                {"evaluation": {"overall_score": 85}},
                {"evaluation": {"overall_score": 95}}
            ]
            
            report = runner.generate_executive_report()
            
            assert "Total Tests Run:" in report
            assert "Average Score:" in report
            assert "Pass Rate" in report
    
    def test_generate_report_assigns_grades(self):
        """Test report assigns correct grades based on score."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            
            # Test A grade (>= 90)
            runner.results = [{"evaluation": {"overall_score": 92}}]
            report = runner.generate_executive_report()
            assert "A (Excellent)" in report
            
            # Test B grade (80-89)
            runner.results = [{"evaluation": {"overall_score": 85}}]
            report = runner.generate_executive_report()
            assert "B (Good)" in report
            
            # Test C grade (70-79)
            runner.results = [{"evaluation": {"overall_score": 75}}]
            report = runner.generate_executive_report()
            assert "C (Satisfactory)" in report
    
    def test_generate_report_includes_failure_patterns(self):
        """Test that report mentions failure patterns when present."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            runner.results = [{"evaluation": {"overall_score": 85}}]
            
            # Mock failure patterns
            mock_pattern = MagicMock()
            mock_pattern.pattern_type = "hallucination"
            mock_pattern.severity = "high"
            mock_pattern.frequency = 5
            mock_pattern.recommended_fix = "Add guardrails"
            
            runner.failure_patterns = {"pattern1": mock_pattern}
            
            report = runner.generate_executive_report()
            
            assert "FAILURE PATTERNS" in report
    
    def test_generate_report_includes_recommendations(self):
        """Test that report includes recommendations."""
        with patch('evaluation.evaluation_runner.SimpleAgent'), \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            runner.results = [{"evaluation": {"overall_score": 85}}]
            
            report = runner.generate_executive_report()
            
            assert "RECOMMENDATIONS" in report


class TestSaveResults:
    """Test save_results method."""
    
    def test_save_results_creates_json_file(self):
        """Test that JSON results file is created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('evaluation.evaluation_runner.SimpleAgent'), \
                 patch('evaluation.evaluation_runner.LLMEvaluator'), \
                 patch('evaluation.evaluation_runner.FailurePatternDetector'), \
                 patch('evaluation.evaluation_runner.BenchmarkRunner') as mock_benchmark:
                
                config = {"output_dir": tmpdir}
                runner = EvaluationRunner(config)
                runner.results = [
                    {"evaluation": {"overall_score": 85}, "test_id": "1"}
                ]
                
                runner.save_results()
                
                # Check JSON file exists
                json_files = list(Path(tmpdir).glob("evaluation_results_*.json"))
                assert len(json_files) > 0
    
    def test_save_results_json_contains_summary(self):
        """Test that saved JSON contains summary data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('evaluation.evaluation_runner.SimpleAgent'), \
                 patch('evaluation.evaluation_runner.LLMEvaluator'), \
                 patch('evaluation.evaluation_runner.FailurePatternDetector'), \
                 patch('evaluation.evaluation_runner.BenchmarkRunner') as mock_benchmark:
                
                config = {"output_dir": tmpdir}
                runner = EvaluationRunner(config)
                runner.results = [
                    {"evaluation": {"overall_score": 85}, "test_id": "1"}
                ]
                
                runner.save_results()
                
                # Read JSON file
                json_files = list(Path(tmpdir).glob("evaluation_results_*.json"))
                with open(json_files[0]) as f:
                    data = json.load(f)
                
                assert "summary" in data
                assert "results" in data
                assert data["summary"]["total_tests"] == 1
    
    def test_save_results_handles_failure_patterns(self):
        """Test that failure patterns are saved correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch('evaluation.evaluation_runner.SimpleAgent'), \
                 patch('evaluation.evaluation_runner.LLMEvaluator'), \
                 patch('evaluation.evaluation_runner.FailurePatternDetector') as mock_detector_class, \
                 patch('evaluation.evaluation_runner.BenchmarkRunner') as mock_benchmark:
                
                config = {"output_dir": tmpdir}
                runner = EvaluationRunner(config)
                runner.results = [{"evaluation": {"overall_score": 85}}]
                
                # Mock failure patterns and detector
                mock_pattern = MagicMock()
                mock_pattern.pattern_id = "p1"
                mock_pattern.pattern_type = "hallucination"
                mock_pattern.severity = "high"
                mock_pattern.frequency = 3
                mock_pattern.recommended_fix = "Add guardrails"
                
                runner.failure_patterns = {"pattern1": mock_pattern}
                
                # Mock the generate_report method to return a string
                runner.failure_detector.generate_report = MagicMock(
                    return_value="Report: Hallucination patterns detected"
                )
                
                runner.save_results()
                
                json_files = list(Path(tmpdir).glob("evaluation_results_*.json"))
                with open(json_files[0]) as f:
                    data = json.load(f)
                
                assert "failure_patterns" in data


class TestRunTestSuite:
    """Test run_test_suite method."""
    
    def test_run_test_suite_returns_summary(self):
        """Test that run_test_suite returns a summary."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator') as mock_evaluator, \
             patch('evaluation.evaluation_runner.FailurePatternDetector') as mock_detector, \
             patch('evaluation.evaluation_runner.BenchmarkRunner'), \
             patch('evaluation.evaluation_runner.TestPromptLibrary') as mock_lib:
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.execute.return_value = {"response": "response", "tokens": {}}
            mock_agent.return_value = mock_agent_instance
            
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate.return_value = {"overall_score": 85, "scores": {}}
            mock_evaluator.return_value = mock_eval_instance
            
            mock_lib_instance = MagicMock()
            mock_lib_instance.get_all_tests.return_value = [
                MockTest("1", "Test 1", "prompt", "context", MockTestCategory(), [], [])
            ]
            mock_lib.return_value = mock_lib_instance
            
            mock_detector_instance = MagicMock()
            mock_detector_instance.analyze_batch.return_value = {}
            mock_detector.return_value = mock_detector_instance
            
            runner = EvaluationRunner()
            summary = runner.run_test_suite()
            
            assert "total_tests" in summary
            assert "average_score" in summary
    
    def test_run_test_suite_respects_limit(self):
        """Test that test limit is respected."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator') as mock_evaluator, \
             patch('evaluation.evaluation_runner.FailurePatternDetector') as mock_detector, \
             patch('evaluation.evaluation_runner.BenchmarkRunner'), \
             patch('evaluation.evaluation_runner.TestPromptLibrary') as mock_lib:
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.execute.return_value = {"response": "response", "tokens": {}}
            mock_agent.return_value = mock_agent_instance
            
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate.return_value = {"overall_score": 85, "scores": {}}
            mock_evaluator.return_value = mock_eval_instance
            
            # Return 10 tests
            tests = [
                MockTest(f"test{i}", f"Test {i}", f"prompt{i}", f"context{i}", 
                        MockTestCategory(), [], [])
                for i in range(10)
            ]
            
            mock_lib_instance = MagicMock()
            mock_lib_instance.get_all_tests.return_value = tests
            mock_lib.return_value = mock_lib_instance
            
            mock_detector_instance = MagicMock()
            mock_detector_instance.analyze_batch.return_value = {}
            mock_detector.return_value = mock_detector_instance
            
            runner = EvaluationRunner()
            summary = runner.run_test_suite(limit=5)
            
            # Should have run only 5 tests
            assert summary["total_tests"] == 5


class TestErrorHandling:
    """Test error handling in EvaluationRunner."""
    
    def test_run_test_suite_handles_test_errors(self):
        """Test that test errors are captured."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator') as mock_evaluator, \
             patch('evaluation.evaluation_runner.FailurePatternDetector') as mock_detector, \
             patch('evaluation.evaluation_runner.BenchmarkRunner'), \
             patch('evaluation.evaluation_runner.TestPromptLibrary') as mock_lib:
            
            mock_agent_instance = MagicMock()
            mock_agent_instance.execute.side_effect = RuntimeError("API error")
            mock_agent.return_value = mock_agent_instance
            
            mock_lib_instance = MagicMock()
            mock_lib_instance.get_all_tests.return_value = [
                MockTest("1", "Test 1", "prompt", "context", MockTestCategory(), [], [])
            ]
            mock_lib.return_value = mock_lib_instance
            
            mock_detector_instance = MagicMock()
            mock_detector_instance.analyze_batch.return_value = {}
            mock_detector.return_value = mock_detector_instance
            
            runner = EvaluationRunner()
            summary = runner.run_test_suite()
            
            # Should capture error
            assert len(runner.results) == 1
            assert "error" in runner.results[0]
    
    def test_run_test_suite_continues_after_error(self):
        """Test that test suite continues after individual test error."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator') as mock_evaluator, \
             patch('evaluation.evaluation_runner.FailurePatternDetector') as mock_detector, \
             patch('evaluation.evaluation_runner.BenchmarkRunner'), \
             patch('evaluation.evaluation_runner.TestPromptLibrary') as mock_lib:
            
            mock_agent_instance = MagicMock()
            # First call fails, second succeeds
            mock_agent_instance.execute.side_effect = [
                RuntimeError("API error"),
                {"response": "response", "tokens": {}}
            ]
            mock_agent.return_value = mock_agent_instance
            
            mock_eval_instance = MagicMock()
            mock_eval_instance.evaluate.return_value = {"overall_score": 85, "scores": {}}
            mock_evaluator.return_value = mock_eval_instance
            
            tests = [
                MockTest("1", "Test 1", "prompt", "context", MockTestCategory(), [], []),
                MockTest("2", "Test 2", "prompt", "context", MockTestCategory(), [], [])
            ]
            
            mock_lib_instance = MagicMock()
            mock_lib_instance.get_all_tests.return_value = tests
            mock_lib.return_value = mock_lib_instance
            
            mock_detector_instance = MagicMock()
            mock_detector_instance.analyze_batch.return_value = {}
            mock_detector.return_value = mock_detector_instance
            
            runner = EvaluationRunner()
            summary = runner.run_test_suite()
            
            # Should have 2 results (one error, one success)
            assert len(runner.results) == 2


class TestConfigurationHandling:
    """Test configuration handling."""
    
    def test_default_model_used_when_not_specified(self):
        """Test default model is used when not in config."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            runner = EvaluationRunner()
            mock_agent.assert_called_once_with(model="gpt-3.5-turbo")
    
    def test_custom_model_from_config(self):
        """Test that custom model from config is used."""
        with patch('evaluation.evaluation_runner.SimpleAgent') as mock_agent, \
             patch('evaluation.evaluation_runner.LLMEvaluator'), \
             patch('evaluation.evaluation_runner.FailurePatternDetector'), \
             patch('evaluation.evaluation_runner.BenchmarkRunner'):
            
            config = {"model": "claude-3"}
            runner = EvaluationRunner(config)
            mock_agent.assert_called_once_with(model="claude-3")

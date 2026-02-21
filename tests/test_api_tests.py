"""
Test suite for API Testing module
Comprehensive testing of APITester class and endpoint tests
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import requests
from datetime import datetime, timedelta
import json
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation.api_tests import APITester


class TestAPITesterInitialization:
    """Test APITester initialization."""
    
    def test_initialization_default_url(self):
        """Test initialization with default URL."""
        tester = APITester()
        assert tester.base_url == "http://localhost:8000"
        assert tester.results == []
    
    def test_initialization_custom_url(self):
        """Test initialization with custom URL."""
        custom_url = "http://192.168.1.100:8000"
        tester = APITester(base_url=custom_url)
        assert tester.base_url == custom_url
        assert tester.results == []
    
    def test_initialization_no_initial_results(self):
        """Test that results list is empty on init."""
        tester = APITester()
        assert isinstance(tester.results, list)
        assert len(tester.results) == 0


class TestHealthEndpoint:
    """Test health endpoint testing."""
    
    @patch('automation.api_tests.requests.get')
    def test_health_endpoint_success(self, mock_get):
        """Test successful health check."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.elapsed = timedelta(milliseconds=100)
        mock_get.return_value = mock_response
        
        tester = APITester()
        result = tester.test_health_endpoint()
        
        assert result["test"] == "health_check"
        assert result["passed"] is True
        assert result["status_code"] == 200
        assert result["response_time_ms"] == pytest.approx(100, abs=1)
        assert "timestamp" in result
    
    @patch('automation.api_tests.requests.get')
    def test_health_endpoint_failure_500(self, mock_get):
        """Test health check with 500 error."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.elapsed = timedelta(milliseconds=50)
        mock_get.return_value = mock_response
        
        tester = APITester()
        result = tester.test_health_endpoint()
        
        assert result["test"] == "health_check"
        assert result["passed"] is False
        assert result["status_code"] == 500
    
    @patch('automation.api_tests.requests.get')
    def test_health_endpoint_connection_error(self, mock_get):
        """Test health check with connection error."""
        mock_get.side_effect = requests.ConnectionError("Connection refused")
        
        tester = APITester()
        result = tester.test_health_endpoint()
        
        assert result["test"] == "health_check"
        assert result["passed"] is False
        assert "error" in result
        assert "Connection refused" in result["error"]
    
    @patch('automation.api_tests.requests.get')
    def test_health_endpoint_timeout(self, mock_get):
        """Test health check with timeout."""
        mock_get.side_effect = requests.Timeout("Request timed out")
        
        tester = APITester()
        result = tester.test_health_endpoint()
        
        assert result["test"] == "health_check"
        assert result["passed"] is False
        assert "error" in result
    
    @patch('automation.api_tests.requests.get')
    def test_health_endpoint_uses_correct_url(self, mock_get):
        """Test that health endpoint uses correct URL."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.elapsed = timedelta(milliseconds=10)
        mock_get.return_value = mock_response
        
        tester = APITester(base_url="http://custom.api:9000")
        tester.test_health_endpoint()
        
        mock_get.assert_called_once()
        call_args = mock_get.call_args[0][0]
        assert "http://custom.api:9000/health" == call_args


class TestQueryEndpoint:
    """Test query endpoint testing."""
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_success(self, mock_post):
        """Test successful query endpoint."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "response": "AI is artificial intelligence.",
            "model": "gpt-3.5-turbo"
        }
        mock_response.elapsed = timedelta(milliseconds=500)
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_query_endpoint(prompt="What is AI?")
        
        assert result["test"] == "query_endpoint"
        assert result["passed"] is True
        assert result["status_code"] == 200
        assert result["has_required_fields"] is True
        assert result["response_length"] > 0
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_missing_required_fields(self, mock_post):
        """Test query endpoint with missing required fields."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Answer"}  # Missing 'model'
        mock_response.elapsed = timedelta(milliseconds=100)
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_query_endpoint()
        
        assert result["test"] == "query_endpoint"
        assert result["passed"] is False
        assert result["has_required_fields"] is False
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_empty_response(self, mock_post):
        """Test query endpoint with empty response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "response": "",
            "model": "gpt-3.5-turbo"
        }
        mock_response.elapsed = timedelta(milliseconds=100)
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_query_endpoint()
        
        assert result["test"] == "query_endpoint"
        assert result["passed"] is False
        assert result["response_length"] == 0
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_500_error(self, mock_post):
        """Test query endpoint with 500 error."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.json.return_value = {"error": "Server error"}
        mock_response.elapsed = timedelta(milliseconds=100)
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_query_endpoint()
        
        assert result["test"] == "query_endpoint"
        assert result["passed"] is False
        assert result["status_code"] == 500
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_timeout(self, mock_post):
        """Test query endpoint with timeout."""
        mock_post.side_effect = requests.Timeout("Request timeout")
        
        tester = APITester()
        result = tester.test_query_endpoint()
        
        assert result["test"] == "query_endpoint"
        assert result["passed"] is False
        assert "error" in result
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_custom_payload(self, mock_post):
        """Test query endpoint with custom payload."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "response": "Response",
            "model": "gpt-4"
        }
        mock_response.elapsed = timedelta(milliseconds=100)
        mock_post.return_value = mock_response
        
        custom_prompt = "Custom question"
        tester = APITester()
        tester.test_query_endpoint(prompt=custom_prompt)
        
        call_args = mock_post.call_args
        payload = call_args[1]["json"]
        assert payload["prompt"] == custom_prompt
        assert payload["temperature"] == 0.7
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_json_decode_error(self, mock_post):
        """Test query endpoint with JSON decode error."""
        mock_post.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)
        
        tester = APITester()
        result = tester.test_query_endpoint()
        
        assert result["test"] == "query_endpoint"
        assert result["passed"] is False
        assert "error" in result


class TestRAGEndpoint:
    """Test RAG endpoint testing."""
    
    @patch('automation.api_tests.requests.post')
    def test_rag_endpoint_success_with_context(self, mock_post):
        """Test successful RAG endpoint with context field."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "context": "Policy information",
            "response": "Based on policy..."
        }
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_rag_endpoint(query="What policy applies?")
        
        assert result["test"] == "rag_endpoint"
        assert result["passed"] is True
        assert result["status_code"] == 200
        assert result["has_context"] is True
    
    @patch('automation.api_tests.requests.post')
    def test_rag_endpoint_success_with_sources(self, mock_post):
        """Test successful RAG endpoint with sources field."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "sources": ["doc1.pdf", "doc2.pdf"],
            "response": "Based on sources..."
        }
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_rag_endpoint()
        
        assert result["test"] == "rag_endpoint"
        assert result["passed"] is True
        assert result["has_context"] is True
    
    @patch('automation.api_tests.requests.post')
    def test_rag_endpoint_missing_context(self, mock_post):
        """Test RAG endpoint with missing context/sources."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "No context"}
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_rag_endpoint()
        
        assert result["test"] == "rag_endpoint"
        assert result["passed"] is False
        assert result["has_context"] is False
    
    @patch('automation.api_tests.requests.post')
    def test_rag_endpoint_404_error(self, mock_post):
        """Test RAG endpoint with 404 error."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.json.return_value = {"error": "Endpoint not found"}
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_rag_endpoint()
        
        assert result["test"] == "rag_endpoint"
        assert result["passed"] is False
        assert result["status_code"] == 404
    
    @patch('automation.api_tests.requests.post')
    def test_rag_endpoint_connection_error(self, mock_post):
        """Test RAG endpoint with connection error."""
        mock_post.side_effect = requests.ConnectionError()
        
        tester = APITester()
        result = tester.test_rag_endpoint()
        
        assert result["test"] == "rag_endpoint"
        assert result["passed"] is False
        assert "error" in result


class TestErrorHandling:
    """Test error handling endpoint."""
    
    @patch('automation.api_tests.requests.post')
    def test_error_handling_400_response(self, mock_post):
        """Test error handling with 400 response."""
        mock_response = Mock()
        mock_response.status_code = 400
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_error_handling()
        
        assert result["test"] == "error_handling"
        assert result["passed"] is True
        assert result["status_code"] == 400
    
    @patch('automation.api_tests.requests.post')
    def test_error_handling_422_response(self, mock_post):
        """Test error handling with 422 response."""
        mock_response = Mock()
        mock_response.status_code = 422
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_error_handling()
        
        assert result["test"] == "error_handling"
        assert result["passed"] is True
        assert result["status_code"] == 422
    
    @patch('automation.api_tests.requests.post')
    def test_error_handling_unexpected_status(self, mock_post):
        """Test error handling with unexpected status code."""
        mock_response = Mock()
        mock_response.status_code = 200  # Not in expected range
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_error_handling()
        
        assert result["test"] == "error_handling"
        assert result["passed"] is False
    
    @patch('automation.api_tests.requests.post')
    def test_error_handling_exception(self, mock_post):
        """Test error handling with exception."""
        mock_post.side_effect = Exception("Generic error")
        
        tester = APITester()
        result = tester.test_error_handling()
        
        assert result["test"] == "error_handling"
        assert result["passed"] is False
        assert "error" in result


class TestRunAllTests:
    """Test run_all_tests integration."""
    
    @patch('automation.api_tests.requests.post')
    @patch('automation.api_tests.requests.get')
    def test_run_all_tests_all_pass(self, mock_get, mock_post):
        """Test running all tests when all pass."""
        # Setup health endpoint mock
        mock_health = Mock()
        mock_health.status_code = 200
        mock_health.elapsed = timedelta(milliseconds=10)
        mock_get.return_value = mock_health
        
        # Setup POST endpoint mocks
        mock_query_response = Mock()
        mock_query_response.status_code = 200
        mock_query_response.json.return_value = {
            "response": "Answer",
            "model": "gpt-3.5-turbo"
        }
        mock_query_response.elapsed = timedelta(milliseconds=100)
        
        mock_rag_response = Mock()
        mock_rag_response.status_code = 200
        mock_rag_response.json.return_value = {
            "context": "Context",
            "response": "RAG response"
        }
        
        mock_error_response = Mock()
        mock_error_response.status_code = 400
        
        mock_post.side_effect = [
            mock_query_response,
            mock_rag_response,
            mock_error_response
        ]
        
        tester = APITester()
        results = tester.run_all_tests()
        
        assert results["summary"]["total_tests"] == 4
        assert results["summary"]["passed"] >= 3
        assert "details" in results
        assert len(results["details"]) == 4
    
    @patch('automation.api_tests.requests.post')
    @patch('automation.api_tests.requests.get')
    def test_run_all_tests_stores_results(self, mock_get, mock_post):
        """Test that run_all_tests stores results."""
        mock_health = Mock()
        mock_health.status_code = 200
        mock_health.elapsed = timedelta(milliseconds=10)
        mock_get.return_value = mock_health
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Test", "model": "test"}
        mock_response.elapsed = timedelta(milliseconds=50)
        
        mock_post.return_value = mock_response
        
        tester = APITester()
        assert len(tester.results) == 0
        
        tester.run_all_tests()
        
        assert len(tester.results) == 4
        assert all("test" in r for r in tester.results)
    
    @patch('automation.api_tests.requests.post')
    @patch('automation.api_tests.requests.get')
    def test_run_all_tests_pass_rate_calculation(self, mock_get, mock_post):
        """Test pass rate calculation in run_all_tests."""
        mock_health = Mock()
        mock_health.status_code = 404
        mock_health.elapsed = timedelta(milliseconds=10)
        mock_get.return_value = mock_health
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "OK", "model": "test"}
        mock_response.elapsed = timedelta(milliseconds=50)
        
        mock_post.return_value = mock_response
        
        tester = APITester()
        results = tester.run_all_tests()
        
        passed = results["summary"]["passed"]
        total = results["summary"]["total_tests"]
        expected_rate = passed / total if total > 0 else 0
        assert results["summary"]["pass_rate"] == expected_rate


class TestReportGeneration:
    """Test report generation."""
    
    def test_generate_report_no_tests(self):
        """Test report generation with no tests run."""
        tester = APITester()
        report = tester.generate_report()
        
        assert "No tests run yet" in report
    
    @patch('automation.api_tests.requests.get')
    def test_generate_report_with_results(self, mock_get):
        """Test report generation with results."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.elapsed = timedelta(milliseconds=100)
        mock_get.return_value = mock_response
        
        tester = APITester()
        result = tester.test_health_endpoint()
        tester.results.append(result)  # Manually add to results
        report = tester.generate_report()
        
        assert "API TEST REPORT" in report
        assert "health_check" in report
        assert "PASS" in report
    
    @patch('automation.api_tests.requests.get')
    def test_generate_report_formatting(self, mock_get):
        """Test report formatting and structure."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.elapsed = timedelta(milliseconds=50)
        mock_get.return_value = mock_response
        
        tester = APITester()
        result = tester.test_health_endpoint()
        tester.results.append(result)  # Manually add to results
        report = tester.generate_report()
        
        assert "=" * 60 in report
        assert "Results:" in report
        assert "Status:" in report
        assert "FAIL" in report


class TestTimestamps:
    """Test timestamp handling."""
    
    @patch('automation.api_tests.requests.get')
    def test_health_endpoint_has_timestamp(self, mock_get):
        """Test that health endpoint result includes timestamp."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.elapsed = timedelta(milliseconds=10)
        mock_get.return_value = mock_response
        
        tester = APITester()
        result = tester.test_health_endpoint()
        
        assert "timestamp" in result
        assert isinstance(result["timestamp"], str)
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_has_timestamp(self, mock_post):
        """Test that query endpoint result includes timestamp."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Test", "model": "test"}
        mock_response.elapsed = timedelta(milliseconds=100)
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_query_endpoint()
        
        assert "timestamp" in result
        assert isinstance(result["timestamp"], str)


class TestResponseTimeCalculation:
    """Test response time calculations."""
    
    @patch('automation.api_tests.requests.get')
    def test_health_endpoint_response_time(self, mock_get):
        """Test health endpoint response time calculation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.elapsed = timedelta(milliseconds=250)
        mock_get.return_value = mock_response
        
        tester = APITester()
        result = tester.test_health_endpoint()
        
        assert "response_time_ms" in result
        assert result["response_time_ms"] == pytest.approx(250, abs=1)
    
    @patch('automation.api_tests.requests.post')
    def test_query_endpoint_response_time(self, mock_post):
        """Test query endpoint response time calculation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"response": "Test", "model": "test"}
        mock_response.elapsed = timedelta(seconds=1)  # 1 second = 1000ms
        mock_post.return_value = mock_response
        
        tester = APITester()
        result = tester.test_query_endpoint()
        
        assert "response_time_ms" in result
        # Query endpoint calculates response time based on start/end time, not response.elapsed
        assert "response_time_ms" in result
        assert result["response_time_ms"] >= 0

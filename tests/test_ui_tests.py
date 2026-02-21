"""
Test suite for UI Testing module
Comprehensive testing of DashboardUITester for Selenium automation
"""

import pytest
from unittest.mock import Mock, MagicMock
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from automation.ui_tests import DashboardUITester


class TestDashboardUITesterInitialization:
    """Test DashboardUITester initialization."""
    
    def test_initialization_default_url(self):
        """Test initialization with default URL."""
        tester = DashboardUITester()
        assert tester.dashboard_url == "http://localhost:8501"
        assert tester.driver is None
        assert tester.results == []
    
    def test_initialization_custom_url(self):
        """Test initialization with custom URL."""
        custom_url = "http://192.168.1.100:8501"
        tester = DashboardUITester(dashboard_url=custom_url)
        assert tester.dashboard_url == custom_url
        assert tester.driver is None
        assert tester.results == []
    
    def test_initialization_empty_results(self):
        """Test that results list is empty on init."""
        tester = DashboardUITester()
        assert isinstance(tester.results, list)
        assert len(tester.results) == 0
    
    def test_initialization_with_various_urls(self):
        """Test initialization with various URL formats."""
        urls = [
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://custom.domain:8501",
            "http://192.168.1.1:9000"
        ]
        
        for url in urls:
            tester = DashboardUITester(dashboard_url=url)
            assert tester.dashboard_url == url


class TestTeardown:
    """Test driver teardown."""
    
    def test_teardown_with_no_driver(self):
        """Test teardown when driver is None."""
        tester = DashboardUITester()
        tester.teardown()  # Should not raise
        assert tester.driver is None


class TestPageLoadTest:
    """Test page load testing logic."""
    
    def test_page_load_result_structure_success(self):
        """Test page load result structure."""
        mock_driver = MagicMock()
        mock_driver.page_source = "AI Evaluation Dashboard Content"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_page_load()
        
        assert result["test"] == "page_load"
        assert "passed" in result
        assert "url" in result
        assert "has_header" in result
        assert "timestamp" in result
    
    def test_page_load_detects_header(self):
        """Test that page load detects the dashboard header."""
        mock_driver = MagicMock()
        mock_driver.page_source = "AI Evaluation Dashboard Content"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_page_load()
        
        assert result["has_header"] is True
        assert result["passed"] is True
    
    def test_page_load_missing_header(self):
        """Test page load when header is missing."""
        mock_driver = MagicMock()
        mock_driver.page_source = "Some other content"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_page_load()
        
        assert result["has_header"] is False
        assert result["passed"] is False


class TestKPIDisplay:
    """Test KPI display testing."""
    
    def test_kpi_display_result_structure(self):
        """Test KPI display result structure."""
        mock_driver = MagicMock()
        mock_driver.page_source = "Average Score: 85 | Total Evaluations: 1000"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_kpi_display()
        
        assert result["test"] == "kpi_display"
        assert "passed" in result
        assert "found_kpis" in result
        assert "timestamp" in result
    
    def test_kpi_display_finds_multiple_kpis(self):
        """Test KPI display finds multiple KPIs."""
        mock_driver = MagicMock()
        mock_driver.page_source = (
            "Average Score: 85 Total Evaluations: 1000 Avg Latency: 250ms"
        )
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_kpi_display()
        
        assert len(result["found_kpis"]) >= 2
        assert result["passed"] is True
    
    def test_kpi_display_missing_kpis(self):
        """Test KPI display with missing KPIs."""
        mock_driver = MagicMock()
        mock_driver.page_source = "Some dashboard content"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_kpi_display()
        
        assert len(result["found_kpis"]) < 2
        assert result["passed"] is False
    
    def test_kpi_display_case_insensitive(self):
        """Test KPI display is case-insensitive."""
        mock_driver = MagicMock()
        mock_driver.page_source = "AVERAGE SCORE: 92 TOTAL EVALUATIONS: 5000 AVG LATENCY: 150ms"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_kpi_display()
        
        assert result["passed"] is True
        assert len(result["found_kpis"]) == 3


class TestChartRendering:
    """Test chart rendering testing."""
    
    def test_chart_rendering_result_structure(self):
        """Test chart rendering result structure."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<div>Plotly chart content</div><svg></svg>"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert result["test"] == "chart_rendering"
        assert "passed" in result
        assert "has_charts" in result
        assert "timestamp" in result
    
    def test_chart_rendering_detects_plotly(self):
        """Test chart rendering detects Plotly."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<div>Plotly chart content</div>"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert result["has_charts"] is True
        assert result["passed"] is True
    
    def test_chart_rendering_detects_svg(self):
        """Test chart rendering detects SVG."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<svg></svg>"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert result["has_charts"] is True
    
    def test_chart_rendering_detects_canvas(self):
        """Test chart rendering detects canvas."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<canvas id='chart'></canvas>"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert result["has_charts"] is True
    
    def test_chart_rendering_no_charts(self):
        """Test chart rendering with no charts."""
        mock_driver = MagicMock()
        mock_driver.page_source = "<div>Text content only</div>"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert result["has_charts"] is False
        assert result["passed"] is False
    
    def test_chart_rendering_case_insensitive(self):
        """Test chart rendering is case-insensitive."""
        mock_driver = MagicMock()
        mock_driver.page_source = "PLOTLY CHART CANVAS SVG"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert result["passed"] is True


class TestReportGeneration:
    """Test report generation."""
    
    def test_generate_report_no_tests(self):
        """Test report generation with no tests run."""
        tester = DashboardUITester()
        report = tester.generate_report()
        
        assert "No UI tests run" in report
    
    def test_generate_report_with_results(self):
        """Test report generation with results."""
        tester = DashboardUITester()
        tester.results = [
            {"test": "page_load", "passed": True},
            {"test": "chart_rendering", "passed": False, "error": "No charts found"}
        ]
        
        report = tester.generate_report()
        
        assert "UI TEST REPORT" in report
        assert "page_load" in report
        assert "chart_rendering" in report
        assert "Results: 1/2 tests passed" in report
    
    def test_generate_report_formatting(self):
        """Test report formatting."""
        tester = DashboardUITester()
        tester.results = [
            {"test": "page_load", "passed": True},
            {"test": "kpi_display", "passed": False, "error": "KPIs missing"}
        ]
        
        report = tester.generate_report()
        
        assert "=" * 60 in report
        assert "✅ PASS" in report
        assert "❌ FAIL" in report
    
    def test_generate_report_includes_errors(self):
        """Test that report includes error information."""
        tester = DashboardUITester()
        tester.results = [
            {"test": "test1", "passed": False, "error": "Connection timeout"}
        ]
        
        report = tester.generate_report()
        
        assert "Error:" in report
        assert "Connection timeout" in report


class TestTimestamps:
    """Test timestamp handling."""
    
    def test_page_load_has_timestamp(self):
        """Test that page_load result includes timestamp."""
        mock_driver = MagicMock()
        mock_driver.page_source = "AI Evaluation Dashboard"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_page_load()
        
        assert "timestamp" in result
        assert isinstance(result["timestamp"], str)
    
    def test_kpi_display_has_timestamp(self):
        """Test that kpi_display result includes timestamp."""
        mock_driver = MagicMock()
        mock_driver.page_source = "Average Score: 85"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_kpi_display()
        
        assert "timestamp" in result
        assert isinstance(result["timestamp"], str)
    
    def test_chart_rendering_has_timestamp(self):
        """Test that chart_rendering result includes timestamp."""
        mock_driver = MagicMock()
        mock_driver.page_source = "Plotly chart"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert "timestamp" in result
        assert isinstance(result["timestamp"], str)


class TestResultsAccumulation:
    """Test results accumulation."""
    
    def test_results_accumulate(self):
        """Test that multiple test results can accumulate."""
        tester = DashboardUITester()
        assert len(tester.results) == 0
        
        tester.results.append({"test": "page_load", "passed": True})
        tester.results.append({"test": "kpi_display", "passed": True})
        
        assert len(tester.results) == 2


class TestErrorHandling:
    """Test error handling in test methods."""
    
    def test_kpi_display_empty_page(self):
        """Test KPI display with empty page source."""
        mock_driver = MagicMock()
        mock_driver.page_source = ""
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_kpi_display()
        
        assert result["passed"] is False
        assert len(result["found_kpis"]) == 0
    
    def test_chart_rendering_empty_page(self):
        """Test chart rendering with empty page."""
        mock_driver = MagicMock()
        mock_driver.page_source = ""
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        assert result["passed"] is False
        assert result["has_charts"] is False


class TestDashboardURL:
    """Test dashboard URL configuration."""
    
    def test_custom_dashboard_url_stored(self):
        """Test custom dashboard URL is stored."""
        custom_url = "http://my-dashboard.example.com:8501"
        tester = DashboardUITester(dashboard_url=custom_url)
        
        assert tester.dashboard_url == custom_url
    
    def test_multiple_instances_independent(self):
        """Test that multiple instances have independent URLs."""
        tester1 = DashboardUITester(dashboard_url="http://host1:8501")
        tester2 = DashboardUITester(dashboard_url="http://host2:8501")
        
        assert tester1.dashboard_url != tester2.dashboard_url


class TestResultGeneration:
    """Test result dictionary generation."""
    
    def test_page_load_all_required_fields(self):
        """Test that page_load result has all required fields."""
        mock_driver = MagicMock()
        mock_driver.page_source = "AI Evaluation Dashboard"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_page_load()
        
        required_fields = ["test", "passed", "url", "has_header", "timestamp"]
        for field in required_fields:
            assert field in result
    
    def test_kpi_display_all_required_fields(self):
        """Test that kpi_display result has all required fields."""
        mock_driver = MagicMock()
        mock_driver.page_source = "Average Score"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_kpi_display()
        
        required_fields = ["test", "passed", "found_kpis", "timestamp"]
        for field in required_fields:
            assert field in result
    
    def test_chart_rendering_all_required_fields(self):
        """Test that chart_rendering result has all required fields."""
        mock_driver = MagicMock()
        mock_driver.page_source = "Chart content"
        
        tester = DashboardUITester()
        tester.driver = mock_driver
        result = tester.test_chart_rendering()
        
        required_fields = ["test", "passed", "has_charts", "timestamp"]
        for field in required_fields:
            assert field in result


class TestBooleanResults:
    """Test boolean result values."""
    
    def test_page_load_passed_boolean(self):
        """Test that page_load passed is always boolean."""
        mock_driver = MagicMock()
        
        for page_content in [
            "AI Evaluation Dashboard",
            "No header here",
            "random content"
        ]:
            mock_driver.page_source = page_content
            tester = DashboardUITester()
            tester.driver = mock_driver
            result = tester.test_page_load()
            
            assert isinstance(result["passed"], bool)
    
    def test_kpi_display_passed_boolean(self):
        """Test that kpi_display passed is always boolean."""
        mock_driver = MagicMock()
        
        for page_content in [
            "Average Score: 85 Total Evaluations: 1000",
            "No KPIs here"
        ]:
            mock_driver.page_source = page_content
            tester = DashboardUITester()
            tester.driver = mock_driver
            result = tester.test_kpi_display()
            
            assert isinstance(result["passed"], bool)
    
    def test_chart_rendering_passed_boolean(self):
        """Test that chart_rendering passed is always boolean."""
        mock_driver = MagicMock()
        
        for page_content in [
            "Plotly SVG Canvas",
            "No charts here"
        ]:
            mock_driver.page_source = page_content
            tester = DashboardUITester()
            tester.driver = mock_driver
            result = tester.test_chart_rendering()
            
            assert isinstance(result["passed"], bool)

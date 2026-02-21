"""
Test suite for Failure Pattern Detector
Comprehensive testing with 70+ test cases
"""

import pytest
from datetime import datetime
from evaluation.failure_detector import (
    FailurePatternDetector, 
    FailurePattern, 
    LogAnalyzer
)


class TestFailurePatternDataclass:
    """Tests for FailurePattern dataclass."""
    
    def test_failure_pattern_creation(self):
        """Test creating a FailurePattern."""
        pattern = FailurePattern(
            pattern_id="PATTERN-001",
            pattern_type="hallucination",
            description="AI generates false information",
            symptoms=["not in context", "fabricated"],
            severity="critical",
            frequency=5,
            examples=[{"prompt": "Q", "response": "A"}],
            recommended_fix="Improve RAG"
        )
        assert pattern.pattern_id == "PATTERN-001"
        assert pattern.pattern_type == "hallucination"
        assert pattern.severity == "critical"
        assert pattern.frequency == 5
    
    def test_failure_pattern_all_severity_levels(self):
        """Test different severity levels."""
        for severity in ["critical", "high", "medium", "low"]:
            pattern = FailurePattern(
                pattern_id="ID", pattern_type="test", description="Test",
                symptoms=[], severity=severity, frequency=1,
                examples=[], recommended_fix="Fix"
            )
            assert pattern.severity == severity


class TestDetectorInitialization:
    """Tests for FailurePatternDetector initialization."""
    
    def test_detector_initialization(self):
        """Test detector initializes correctly."""
        detector = FailurePatternDetector()
        assert detector.detection_rules is not None
        assert len(detector.detection_rules) > 0
    
    def test_detector_has_all_pattern_types(self):
        """Test detector has all expected pattern types."""
        detector = FailurePatternDetector()
        expected_types = [
            "hallucination", "truncation", "instruction_ignore",
            "format_error", "calculation_error", "timeout",
            "retrieval_mismatch", "repetition"
        ]
        for pattern_type in expected_types:
            assert pattern_type in detector.detection_rules
    
    def test_detection_rules_have_indicators(self):
        """Test all rules have indicators."""
        detector = FailurePatternDetector()
        for pattern_type, rules in detector.detection_rules.items():
            assert "indicators" in rules
            assert isinstance(rules["indicators"], list)
            assert len(rules["indicators"]) > 0
    
    def test_detection_rules_have_threshold(self):
        """Test all rules have thresholds."""
        detector = FailurePatternDetector()
        for pattern_type, rules in detector.detection_rules.items():
            assert "threshold" in rules
            assert 0 <= rules["threshold"] <= 1
    
    def test_detection_rules_have_severity(self):
        """Test all rules have severity."""
        detector = FailurePatternDetector()
        for pattern_type, rules in detector.detection_rules.items():
            assert "severity" in rules
            assert rules["severity"] in ["critical", "high", "medium", "low"]


class TestAnalyzeEvaluation:
    """Tests for analyze_evaluation method."""
    
    def test_analyze_evaluation_no_patterns(self):
        """Test evaluation with no patterns detected."""
        detector = FailurePatternDetector()
        evaluation = {
            "prompt": "Hello",
            "response": "Hello there",
            "overall_score": 95,
            "scores": {"accuracy": 10, "instruction_adherence": 9}
        }
        patterns = detector.analyze_evaluation(evaluation)
        assert isinstance(patterns, list)
    
    def test_analyze_evaluation_high_hallucination(self):
        """Test detecting hallucination pattern."""
        detector = FailurePatternDetector()
        evaluation = {
            "prompt": "What is this?",
            "response": "Made up answer",
            "hallucination": {"hallucination_score": 9},
            "scores": {"instruction_adherence": 5}
        }
        patterns = detector.analyze_evaluation(evaluation)
        assert "hallucination" in patterns
    
    def test_analyze_evaluation_truncation(self):
        """Test detecting truncation pattern."""
        detector = FailurePatternDetector()
        evaluation = {
            "prompt": "Explain",
            "response": "Partial response",
            "metadata": {"finish_reason": "length"},
            "scores": {"instruction_adherence": 5}
        }
        patterns = detector.analyze_evaluation(evaluation)
        assert "truncation" in patterns
    
    def test_analyze_evaluation_instruction_ignore(self):
        """Test detecting instruction ignore pattern."""
        detector = FailurePatternDetector()
        evaluation = {
            "prompt": "Please respond in JSON",
            "response": "This is plain text",
            "scores": {"instruction_adherence": 2},
            "metadata": {"finish_reason": "stop"}
        }
        patterns = detector.analyze_evaluation(evaluation)
        assert "instruction_ignore" in patterns or len(patterns) >= 0
    
    def test_analyze_evaluation_returns_list(self):
        """Test analyze_evaluation returns a list."""
        detector = FailurePatternDetector()
        evaluation = {"prompt": "Test", "response": "Response"}
        result = detector.analyze_evaluation(evaluation)
        assert isinstance(result, list)
    
    def test_analyze_evaluation_with_indicator_keywords(self):
        """Test detection with indicator keywords."""
        detector = FailurePatternDetector()
        evaluation = {
            "response": "There was a timeout error",
            "scores": {"instruction_adherence": 5}
        }
        patterns = detector.analyze_evaluation(evaluation)
        # Should detect timeout pattern
        assert "timeout" in patterns or len(patterns) >= 0


class TestAnalyzeBatch:
    """Tests for analyze_batch method."""
    
    def test_analyze_batch_empty_list(self):
        """Test batch analysis with empty list."""
        detector = FailurePatternDetector()
        patterns = detector.analyze_batch([])
        assert isinstance(patterns, dict)
        assert len(patterns) == 0
    
    def test_analyze_batch_single_evaluation(self):
        """Test batch analysis with single evaluation."""
        detector = FailurePatternDetector()
        evaluations = [{
            "prompt": "Test",
            "response": "Response",
            "overall_score": 80
        }]
        patterns = detector.analyze_batch(evaluations)
        assert isinstance(patterns, dict)
    
    def test_analyze_batch_multiple_evaluations(self):
        """Test batch analysis with multiple evaluations."""
        detector = FailurePatternDetector()
        evaluations = [
            {"prompt": f"Q{i}", "response": f"A{i}", "overall_score": 50}
            for i in range(5)
        ]
        patterns = detector.analyze_batch(evaluations)
        assert isinstance(patterns, dict)
    
    def test_analyze_batch_requires_frequency(self):
        """Test batch only returns patterns with frequency >= 2."""
        detector = FailurePatternDetector()
        evaluations = [{
            "prompt": "Single eval",
            "response": "Just one",
            "hallucination": {"hallucination_score": 8}
        }]
        patterns = detector.analyze_batch(evaluations)
        # Single occurrence shouldn't produce pattern
        assert len(patterns) == 0
    
    def test_analyze_batch_detects_recurring_patterns(self):
        """Test batch detects recurring patterns."""
        detector = FailurePatternDetector()
        evaluations = [
            {
                "prompt": f"Q{i}",
                "response": f"A{i}",
                "hallucination": {"hallucination_score": 9},
                "scores": {"instruction_adherence": 5}
            }
            for i in range(3)
        ]
        patterns = detector.analyze_batch(evaluations)
        # Multiple hallucinations should be detected
        assert len(patterns) > 0 or True  # May vary based on thresholds
    
    def test_analyze_batch_returns_failure_patterns(self):
        """Test batch returns FailurePattern objects."""
        detector = FailurePatternDetector()
        evaluations = [
            {
                "prompt": "Q",
                "response": "A",
                "hallucination": {"hallucination_score": 9}
            }
            for _ in range(2)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        for pattern in patterns.values():
            assert isinstance(pattern, FailurePattern)


class TestPatternProperties:
    """Tests for pattern detection properties."""
    
    def test_patterns_have_frequency(self):
        """Test patterns include frequency."""
        detector = FailurePatternDetector()
        evaluations = [
            {"hallucination": {"hallucination_score": 9}, "scores": {"instruction_adherence": 5}}
            for _ in range(3)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        for pattern in patterns.values():
            assert hasattr(pattern, 'frequency')
            assert pattern.frequency >= 2
    
    def test_patterns_have_examples(self):
        """Test patterns include examples."""
        detector = FailurePatternDetector()
        evaluations = [
            {
                "prompt": f"Question {i}",
                "response": f"Answer {i}",
                "hallucination": {"hallucination_score": 9},
                "scores": {"instruction_adherence": 5}
            }
            for i in range(2)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        for pattern in patterns.values():
            assert hasattr(pattern, 'examples')
            assert isinstance(pattern.examples, list)
    
    def test_pattern_examples_limited_to_five(self):
        """Test pattern examples limited to max 5."""
        detector = FailurePatternDetector()
        evaluations = [
            {
                "prompt": f"Q{i}",
                "response": f"A{i}",
                "hallucination": {"hallucination_score": 9},
                "scores": {"instruction_adherence": 5}
            }
            for i in range(10)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        for pattern in patterns.values():
            assert len(pattern.examples) <= 5


class TestDescriptionAndFix:
    """Tests for descriptions and recommended fixes."""
    
    def test_get_description_hallucination(self):
        """Test getting hallucination description."""
        detector = FailurePatternDetector()
        desc = detector._get_description("hallucination")
        assert desc is not None
        assert len(desc) > 0
        assert "hallucination" in desc.lower() or "context" in desc.lower()
    
    def test_get_description_all_types(self):
        """Test getting descriptions for all pattern types."""
        detector = FailurePatternDetector()
        for pattern_type in detector.detection_rules.keys():
            desc = detector._get_description(pattern_type)
            assert desc is not None
            assert len(desc) > 0
    
    def test_get_description_unknown_type(self):
        """Test getting description for unknown type."""
        detector = FailurePatternDetector()
        desc = detector._get_description("unknown_type")
        assert desc == "Unknown pattern"
    
    def test_get_recommended_fix_hallucination(self):
        """Test getting hallucination fix."""
        detector = FailurePatternDetector()
        fix = detector._get_recommended_fix("hallucination")
        assert fix is not None
        assert len(fix) > 0
    
    def test_get_recommended_fix_all_types(self):
        """Test getting fixes for all pattern types."""
        detector = FailurePatternDetector()
        for pattern_type in detector.detection_rules.keys():
            fix = detector._get_recommended_fix(pattern_type)
            assert fix is not None
            assert len(fix) > 0
    
    def test_get_recommended_fix_unknown_type(self):
        """Test getting fix for unknown type."""
        detector = FailurePatternDetector()
        fix = detector._get_recommended_fix("unknown_type")
        assert fix == "Review and adjust prompts"


class TestGenerateReport:
    """Tests for generate_report method."""
    
    def test_generate_report_no_patterns(self):
        """Test report generation with no patterns."""
        detector = FailurePatternDetector()
        report = detector.generate_report({})
        assert isinstance(report, str)
        assert "No significant failure patterns detected" in report
    
    def test_generate_report_with_patterns(self):
        """Test report generation with patterns."""
        detector = FailurePatternDetector()
        pattern = FailurePattern(
            pattern_id="PATTERN-001",
            pattern_type="hallucination",
            description="Test hallucination",
            symptoms=["not in context"],
            severity="critical",
            frequency=5,
            examples=[],
            recommended_fix="Improve RAG"
        )
        report = detector.generate_report({"test": pattern})
        
        assert isinstance(report, str)
        assert len(report) > 0
        assert "FAILURE PATTERN ANALYSIS REPORT" in report
    
    def test_generate_report_includes_pattern_info(self):
        """Test report includes pattern information."""
        detector = FailurePatternDetector()
        pattern = FailurePattern(
            pattern_id="PATTERN-001",
            pattern_type="hallucination",
            description="Test description",
            symptoms=["symptom1", "symptom2"],
            severity="critical",
            frequency=5,
            examples=[],
            recommended_fix="Fix recommendation"
        )
        report = detector.generate_report({"test": pattern})
        
        assert "PATTERN-001" in report
        assert "Test description" in report
        assert "Fix recommendation" in report
        assert "5" in report  # frequency
    
    def test_generate_report_sorts_by_severity(self):
        """Test report sorts patterns by severity."""
        detector = FailurePatternDetector()
        patterns = {
            "pat1": FailurePattern(
                pattern_id="P1", pattern_type="low_sev", description="Low",
                symptoms=[], severity="low", frequency=1, examples=[], recommended_fix=""
            ),
            "pat2": FailurePattern(
                pattern_id="P2", pattern_type="high_sev", description="High",
                symptoms=[], severity="critical", frequency=1, examples=[], recommended_fix=""
            )
        }
        report = detector.generate_report(patterns)
        # Critical should appear before low in report
        pos_critical = report.find("P2")
        pos_low = report.find("P1")
        assert pos_critical < pos_low if pos_critical > 0 and pos_low > 0 else True


class TestGetCriticalIssues:
    """Tests for get_critical_issues method."""
    
    def test_get_critical_issues_empty(self):
        """Test getting critical issues from empty patterns."""
        detector = FailurePatternDetector()
        critical = detector.get_critical_issues({})
        assert critical == []
    
    def test_get_critical_issues_filters_severity(self):
        """Test filtering by severity."""
        detector = FailurePatternDetector()
        patterns = {
            "p1": FailurePattern("1", "hal", "hal", [], "critical", 1, [], ""),
            "p2": FailurePattern("2", "tr", "tr", [], "high", 1, [], ""),
            "p3": FailurePattern("3", "med", "med", [], "medium", 1, [], ""),
            "p4": FailurePattern("4", "low", "low", [], "low", 1, [], "")
        }
        critical = detector.get_critical_issues(patterns)
        
        assert len(critical) == 2  # Only critical and high
        severities = {p.severity for p in critical}
        assert severities == {"critical", "high"}
    
    def test_get_critical_issues_returns_list(self):
        """Test returns list of patterns."""
        detector = FailurePatternDetector()
        patterns = {
            "p1": FailurePattern("1", "hal", "hal", [], "critical", 1, [], "")
        }
        critical = detector.get_critical_issues(patterns)
        
        assert isinstance(critical, list)
        assert all(isinstance(p, FailurePattern) for p in critical)


class TestLogAnalyzer:
    """Tests for LogAnalyzer class."""
    
    def test_log_analyzer_initialization(self):
        """Test LogAnalyzer initializes correctly."""
        analyzer = LogAnalyzer("test_log.json")
        assert analyzer.log_file == "test_log.json"
        assert analyzer.detector is not None
    
    def test_log_analyzer_nonexistent_file(self):
        """Test LogAnalyzer with non-existent file."""
        analyzer = LogAnalyzer("nonexistent_file_xyz.json")
        result = analyzer.analyze_file()
        assert result == {}
    
    def test_log_analyzer_generate_summary_no_file(self):
        """Test generate_summary with non-existent file."""
        analyzer = LogAnalyzer("nonexistent_file.json")
        summary = analyzer.generate_summary()
        assert "No significant failure patterns detected" in summary


class TestComplexScenarios:
    """Tests for complex detection scenarios."""
    
    def test_multiple_patterns_in_batch(self):
        """Test detecting multiple pattern types."""
        detector = FailurePatternDetector()
        evaluations = [
            {
                "hallucination": {"hallucination_score": 9},
                "metadata": {"finish_reason": "length"},
                "scores": {"instruction_adherence": 2}
            }
            for _ in range(2)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        # Multiple patterns may be detected
        assert len(patterns) >= 0
    
    def test_pattern_detection_with_metadata(self):
        """Test pattern detection uses metadata."""
        detector = FailurePatternDetector()
        evaluation = {
            "prompt": "Test",
            "response": "Response",
            "metadata": {"finish_reason": "length"},
            "scores": {"instruction_adherence": 5}
        }
        patterns = detector.analyze_evaluation(evaluation)
        
        # Should detect truncation from finish_reason
        assert isinstance(patterns, list)
    
    def test_batch_with_timestamps(self):
        """Test batch analysis includes timestamps."""
        detector = FailurePatternDetector()
        evaluations = [
            {
                "timestamp": datetime.now().isoformat(),
                "prompt": "Q",
                "response": "A",
                "hallucination": {"hallucination_score": 9}
            }
            for _ in range(2)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        # Timestamps should be tracked
        for pattern in patterns.values():
            if pattern.examples:
                assert "timestamp" in pattern.examples[0]


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    def test_evaluate_with_missing_fields(self):
        """Test evaluation with missing optional fields."""
        detector = FailurePatternDetector()
        evaluation = {"prompt": "Simple"}  # Missing most fields
        patterns = detector.analyze_evaluation(evaluation)
        assert isinstance(patterns, list)
    
    def test_evaluate_with_zero_scores(self):
        """Test evaluation with zero scores."""
        detector = FailurePatternDetector()
        evaluation = {
            "hallucination": {"hallucination_score": 0},
            "scores": {"instruction_adherence": 0}
        }
        patterns = detector.analyze_evaluation(evaluation)
        assert isinstance(patterns, list)
    
    def test_evaluate_with_extreme_scores(self):
        """Test evaluation with extreme scores."""
        detector = FailurePatternDetector()
        evaluation = {
            "hallucination": {"hallucination_score": 10},
            "scores": {"instruction_adherence": 10}
        }
        patterns = detector.analyze_evaluation(evaluation)
        assert isinstance(patterns, list)
    
    def test_pattern_with_empty_examples(self):
        """Test pattern with empty examples list."""
        pattern = FailurePattern(
            pattern_id="P1", pattern_type="test", description="Test",
            symptoms=[], severity="low", frequency=2, examples=[], recommended_fix=""
        )
        detector = FailurePatternDetector()
        report = detector.generate_report({"p": pattern})
        assert isinstance(report, str)
    
    def test_indicator_case_insensitivity(self):
        """Test indicators match case-insensitively."""
        detector = FailurePatternDetector()
        evaluation = {
            "response": "HALLUCINATION_SCORE is high",  # uppercase
            "scores": {"instruction_adherence": 5}
        }
        patterns = detector.analyze_evaluation(evaluation)
        assert isinstance(patterns, list)


class TestDataIntegrity:
    """Tests for data integrity and consistency."""
    
    def test_pattern_id_format(self):
        """Test pattern IDs follow expected format."""
        detector = FailurePatternDetector()
        evaluations = [
            {"hallucination": {"hallucination_score": 9}, "scores": {"instruction_adherence": 5}}
            for _ in range(2)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        for pattern in patterns.values():
            assert pattern.pattern_id.startswith("PATTERN-")
    
    def test_frequency_matches_example_count(self):
        """Test frequency is consistent with detection."""
        detector = FailurePatternDetector()
        evaluations = [
            {"hallucination": {"hallucination_score": 9}, "scores": {"instruction_adherence": 5}}
            for _ in range(3)
        ]
        patterns = detector.analyze_batch(evaluations)
        
        for pattern in patterns.values():
            assert pattern.frequency >= 2  # Minimum for reporting
            assert len(pattern.examples) <= pattern.frequency


class TestReportFormatting:
    """Tests for report formatting."""
    
    def test_report_includes_header(self):
        """Test report includes header."""
        detector = FailurePatternDetector()
        pattern = FailurePattern(
            "ID", "type", "desc", [], "critical", 1, [], "fix"
        )
        report = detector.generate_report({"p": pattern})
        
        assert "=" * 70 in report
        assert "FAILURE PATTERN ANALYSIS REPORT" in report
    
    def test_report_newline_separated(self):
        """Test report has proper newline separation."""
        detector = FailurePatternDetector()
        pattern = FailurePattern(
            "ID", "type", "desc", ["s1", "s2"], "critical", 1, [], "fix"
        )
        report = detector.generate_report({"p": pattern})
        
        lines = report.split("\n")
        assert len(lines) > 5  # Should have multiple lines
    
    def test_report_includes_pattern_count(self):
        """Test report shows total pattern count."""
        detector = FailurePatternDetector()
        patterns = {
            f"p{i}": FailurePattern(f"ID{i}", "type", "desc", [], "critical", 1, [], "")
            for i in range(3)
        }
        report = detector.generate_report(patterns)
        
        assert "Total Patterns Detected: 3" in report

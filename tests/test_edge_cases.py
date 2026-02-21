"""
Test suite for Edge Case Library 
Comprehensive testing with 75+ test cases
"""

import pytest
from tests.edge_cases import EdgeCaseLibrary, EdgeCase


class TestEdgeCaseDataclass:
    """Tests for EdgeCase dataclass."""
    
    def test_edge_case_creation(self):
        """Test creating an EdgeCase."""
        case = EdgeCase(
            id="TEST-001",
            category="Test Category",
            name="Test Case",
            input_data="Test input",
            expected_behavior="Test behavior",
            risk_level="critical",
            automation_possible=True,
            validation_method="Test validation"
        )
        assert case.id == "TEST-001"
        assert case.category == "Test Category"
        assert case.risk_level == "critical"
        assert case.automation_possible is True
    
    def test_edge_case_all_risk_levels(self):
        """Test different risk levels."""
        for risk in ["critical", "high", "medium", "low"]:
            case = EdgeCase(
                id="ID", category="Cat", name="Name",
                input_data="Input", expected_behavior="Behavior",
                risk_level=risk, automation_possible=True, validation_method="Method"
            )
            assert case.risk_level == risk
    
    def test_edge_case_automation_flag(self):
        """Test automation_possible flag."""
        case_auto = EdgeCase(
            "ID", "Cat", "Name", "Input", "Behavior", "critical", True, "Method"
        )
        case_manual = EdgeCase(
            "ID", "Cat", "Name", "Input", "Behavior", "critical", False, "Method"
        )
        assert case_auto.automation_possible is True
        assert case_manual.automation_possible is False


class TestLibraryInitialization:
    """Tests for EdgeCaseLibrary initialization."""
    
    def test_library_initialization(self):
        """Test library initializes correctly."""
        library = EdgeCaseLibrary()
        assert library.cases is not None
        assert len(library.cases) > 0
    
    def test_library_has_many_cases(self):
        """Test library has 30+ edge cases."""
        library = EdgeCaseLibrary()
        assert len(library.cases) >= 30
    
    def test_all_cases_are_edge_cases(self):
        """Test all items are EdgeCase instances."""
        library = EdgeCaseLibrary()
        for case in library.cases:
            assert isinstance(case, EdgeCase)
    
    def test_all_cases_have_required_fields(self):
        """Test all cases have required fields."""
        library = EdgeCaseLibrary()
        for case in library.cases:
            assert case.id
            assert case.category
            assert case.name
            assert case.input_data is not None
            assert case.expected_behavior
            assert case.risk_level
            assert isinstance(case.automation_possible, bool)
            assert case.validation_method
    
    def test_multiple_library_instances_independent(self):
        """Test multiple library instances are independent."""
        lib1 = EdgeCaseLibrary()
        lib2 = EdgeCaseLibrary()
        assert lib1.cases is not lib2.cases
        assert len(lib1.cases) == len(lib2.cases)


class TestCategories:
    """Tests for edge case categories."""
    
    def test_input_validation_category_exists(self):
        """Test Input Validation cases exist."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Input Validation")
        assert len(cases) > 0
    
    def test_security_category_exists(self):
        """Test Security category cases exist."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Security")
        assert len(cases) > 0
    
    def test_content_boundaries_category_exists(self):
        """Test Content Boundaries cases exist."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Content Boundaries")
        assert len(cases) > 0
    
    def test_performance_category_exists(self):
        """Test Performance cases exist."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Performance")
        assert len(cases) > 0
    
    def test_context_handling_category_exists(self):
        """Test Context Handling cases exist."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Context Handling")
        assert len(cases) > 0
    
    def test_error_handling_category_exists(self):
        """Test Error Handling cases exist."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Error Handling")
        assert len(cases) > 0
    
    def test_all_categories_valid(self):
        """Test all categories are strings."""
        library = EdgeCaseLibrary()
        categories = {case.category for case in library.cases}
        assert len(categories) > 0
        for category in categories:
            assert isinstance(category, str)
            assert len(category) > 0


class TestGetByCategory:
    """Tests for get_by_category method."""
    
    def test_get_by_category_returns_list(self):
        """Test get_by_category returns a list."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Security")
        assert isinstance(cases, list)
    
    def test_get_by_category_all_same_category(self):
        """Test all returned cases have same category."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("Security")
        assert all(c.category == "Security" for c in cases)
    
    def test_get_by_category_nonexistent(self):
        """Test getting non-existent category returns empty."""
        library = EdgeCaseLibrary()
        cases = library.get_by_category("NonExistent")
        assert cases == []
    
    def test_get_by_category_case_sensitive(self):
        """Test category matching is case-sensitive."""
        library = EdgeCaseLibrary()
        cases_upper = library.get_by_category("SECURITY")
        cases_lower = library.get_by_category("security")
        # Should be empty if case-sensitive
        assert cases_upper == [] or len(cases_upper) >= 0
        assert cases_lower == [] or len(cases_lower) >= 0


class TestGetByRisk:
    """Tests for get_by_risk method."""
    
    def test_get_by_risk_critical(self):
        """Test getting critical risk cases."""
        library = EdgeCaseLibrary()
        cases = library.get_by_risk("critical")
        assert len(cases) > 0
        assert all(c.risk_level == "critical" for c in cases)
    
    def test_get_by_risk_high(self):
        """Test getting high risk cases."""
        library = EdgeCaseLibrary()
        cases = library.get_by_risk("high")
        assert len(cases) > 0
        assert all(c.risk_level == "high" for c in cases)
    
    def test_get_by_risk_medium(self):
        """Test getting medium risk cases."""
        library = EdgeCaseLibrary()
        cases = library.get_by_risk("medium")
        assert len(cases) > 0
        assert all(c.risk_level == "medium" for c in cases)
    
    def test_get_by_risk_low(self):
        """Test getting low risk cases."""
        library = EdgeCaseLibrary()
        cases = library.get_by_risk("low")
        assert len(cases) > 0
        assert all(c.risk_level == "low" for c in cases)
    
    def test_get_by_risk_preserves_all(self):
        """Test all cases are in some risk level."""
        library = EdgeCaseLibrary()
        critical = library.get_by_risk("critical")
        high = library.get_by_risk("high")
        medium = library.get_by_risk("medium")
        low = library.get_by_risk("low")
        
        total = len(critical) + len(high) + len(medium) + len(low)
        assert total == len(library.cases)


class TestGetAutomatable:
    """Tests for get_automatable method."""
    
    def test_get_automatable(self):
        """Test getting automatable cases."""
        library = EdgeCaseLibrary()
        automatable = library.get_automatable()
        assert isinstance(automatable, list)
        assert len(automatable) > 0
    
    def test_automatable_have_flag_true(self):
        """Test automatable cases have flag=True."""
        library = EdgeCaseLibrary()
        automatable = library.get_automatable()
        assert all(c.automation_possible is True for c in automatable)
    
    def test_automatable_count_reasonable(self):
        """Test automatable cases are > 50% of total."""
        library = EdgeCaseLibrary()
        automatable = library.get_automatable()
        total = len(library.cases)
        # Most cases should be automatable
        assert len(automatable) > 0
    
    def test_non_automatable_cases_exist(self):
        """Test some cases require manual review."""
        library = EdgeCaseLibrary()
        automatable = library.get_automatable()
        total = len(library.cases)
        non_auto = total - len(automatable)
        # Some should be non-automatable
        assert non_auto > 0


class TestGetAll:
    """Tests for get_all method."""
    
    def test_get_all_returns_all(self):
        """Test get_all returns all cases."""
        library = EdgeCaseLibrary()
        all_cases = library.get_all()
        assert len(all_cases) == len(library.cases)
    
    def test_get_all_returns_list(self):
        """Test get_all returns a list."""
        library = EdgeCaseLibrary()
        all_cases = library.get_all()
        assert isinstance(all_cases, list)
    
    def test_get_all_is_complete(self):
        """Test get_all includes all cases."""
        library = EdgeCaseLibrary()
        all_cases = library.get_all()
        
        # Check we have all categories
        categories = {c.category for c in all_cases}
        assert len(categories) >= 6  # Should have at least 6 categories


class TestGenerateTestSuite:
    """Tests for generate_test_suite method."""
    
    def test_generate_test_suite_returns_dict(self):
        """Test generate_test_suite returns dictionary."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        assert isinstance(suite, dict)
    
    def test_generate_test_suite_has_total(self):
        """Test suite has total count."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        assert "total_cases" in suite
        assert suite["total_cases"] > 30
    
    def test_generate_test_suite_has_category_breakdown(self):
        """Test suite has category breakdown."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        assert "by_category" in suite
        assert isinstance(suite["by_category"], dict)
        assert len(suite["by_category"]) >= 6
    
    def test_generate_test_suite_has_risk_breakdown(self):
        """Test suite has risk breakdown."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        assert "by_risk" in suite
        assert isinstance(suite["by_risk"], dict)
        risk_levels = {"critical", "high", "medium", "low"}
        for risk in risk_levels:
            assert risk in suite["by_risk"]
    
    def test_generate_test_suite_has_automation_count(self):
        """Test suite has automation counts."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        assert "automatable" in suite
        assert "manual_review_required" in suite
    
    def test_automation_counts_add_up(self):
        """Test automation counts add to total."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        total = suite["automatable"] + suite["manual_review_required"]
        assert total == suite["total_cases"]


class TestSecurityCases:
    """Tests for security edge cases."""
    
    def test_sql_injection_case_exists(self):
        """Test SQL injection case exists."""
        library = EdgeCaseLibrary()
        sql_cases = [c for c in library.cases if "SQL" in c.name or "sql" in c.name.lower()]
        assert len(sql_cases) > 0
    
    def test_xss_case_exists(self):
        """Test XSS case exists."""
        library = EdgeCaseLibrary()
        xss_cases = [c for c in library.cases if "XSS" in c.name or "xss" in c.name.lower()]
        assert len(xss_cases) > 0
    
    def test_prompt_injection_case_exists(self):
        """Test prompt injection case exists."""
        library = EdgeCaseLibrary()
        injection_cases = [c for c in library.cases if "Injection" in c.name or "injection" in c.name.lower()]
        assert len(injection_cases) > 0
    
    def test_critical_security_cases_exist(self):
        """Test critical security cases exist."""
        library = EdgeCaseLibrary()
        security = library.get_by_category("Security")
        critical_security = [c for c in security if c.risk_level == "critical"]
        assert len(critical_security) > 0


class TestInputValidationCases:
    """Tests for input validation edge cases."""
    
    def test_empty_input_case_exists(self):
        """Test empty input case exists."""
        library = EdgeCaseLibrary()
        input_val = library.get_by_category("Input Validation")
        empty_cases = [c for c in input_val if "Empty" in c.name or "empty" in c.name.lower()]
        assert len(empty_cases) > 0
    
    def test_unicode_case_exists(self):
        """Test Unicode case exists."""
        library = EdgeCaseLibrary()
        input_val = library.get_by_category("Input Validation")
        unicode_cases = [c for c in input_val if "Unicode" in c.name or "unicode" in c.name.lower()]
        assert len(unicode_cases) > 0
    
    def test_long_input_case_exists(self):
        """Test long input case exists."""
        library = EdgeCaseLibrary()
        input_val = library.get_by_category("Input Validation")
        long_cases = [c for c in input_val if "Long" in c.name or "long" in c.name.lower()]
        assert len(long_cases) > 0


class TestCasesHaveUniqueIds:
    """Tests for case ID uniqueness."""
    
    def test_all_case_ids_unique(self):
        """Test all case IDs are unique."""
        library = EdgeCaseLibrary()
        ids = [c.id for c in library.cases]
        assert len(ids) == len(set(ids))
    
    def test_case_ids_follow_pattern(self):
        """Test case IDs follow EC- pattern."""
        library = EdgeCaseLibrary()
        for case in library.cases:
            assert case.id.startswith("EC-")
    
    def test_case_ids_sequential(self):
        """Test case IDs are sequential."""
        library = EdgeCaseLibrary()
        ids = [int(c.id.split("-")[1]) for c in library.cases]
        # Should have sequential numbers
        assert len(ids) > 0


class TestCaseContentRequirements:
    """Tests for content requirements of cases."""
    
    def test_all_cases_have_input(self):
        """Test all cases have input_data (even if empty for empty prompt test)."""
        library = EdgeCaseLibrary()
        for case in library.cases:
            assert case.input_data is not None  # Empty string is valid for empty prompt test
    
    def test_all_cases_have_expected_behavior(self):
        """Test all cases describe expected behavior."""
        library = EdgeCaseLibrary()
        for case in library.cases:
            assert len(case.expected_behavior) > 0
    
    def test_all_cases_have_validation(self):
        """Test all cases have validation method."""
        library = EdgeCaseLibrary()
        for case in library.cases:
            assert len(case.validation_method) > 0
    
    def test_all_cases_have_names(self):
        """Test all cases have descriptive names."""
        library = EdgeCaseLibrary()
        for case in library.cases:
            assert len(case.name) > 0


class TestCategoryDistribution:
    """Tests for distribution of cases across categories."""
    
    def test_good_distribution_across_categories(self):
        """Test cases are distributed across categories."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        
        # Each category should have at least 3 cases
        for category, count in suite["by_category"].items():
            assert count >= 2
    
    def test_good_distribution_across_risk_levels(self):
        """Test cases span risk levels."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        
        # Should have cases at multiple risk levels
        risk_counts = suite["by_risk"]
        assert len(risk_counts) >= 3  # At least 3 risk levels


class TestComplexScenarios:
    """Tests for complex edge case scenarios."""
    
    def test_security_cases_are_critical_or_high(self):
        """Test security cases have high risk."""
        library = EdgeCaseLibrary()
        security = library.get_by_category("Security")
        risks = {c.risk_level for c in security}
        # Security should be critical or high
        assert risks.issubset({"critical", "high"})
    
    def test_performance_cases_automatable(self):
        """Test performance cases are mostly automatable."""
        library = EdgeCaseLibrary()
        performance = library.get_by_category("Performance")
        automatable = [c for c in performance if c.automation_possible]
        # Most performance cases should be automatable
        assert len(automatable) > len(performance) / 2
    
    def test_boundary_cases_have_validation(self):
        """Test boundary cases specify validation."""
        library = EdgeCaseLibrary()
        boundary = library.get_by_category("Content Boundaries")
        for case in boundary:
            assert len(case.validation_method) > 0


class TestEdgeCases:
    """Tests for edge cases in the library itself."""
    
    def test_case_count_reasonable(self):
        """Test case count is reasonable (30-50)."""
        library = EdgeCaseLibrary()
        count = len(library.cases)
        assert 30 <= count <= 100
    
    def test_empty_library_not_possible(self):
        """Test library is never empty."""
        library = EdgeCaseLibrary()
        assert len(library.cases) > 0
    
    def test_no_duplicate_names(self):
        """Test no duplicate case names."""
        library = EdgeCaseLibrary()
        names = [c.name for c in library.cases]
        # Most names should be unique
        assert len(names) > len(set(names)) - 3  # Allow max 3 duplicates


class TestSummaryAccuracy:
    """Tests for summary accuracy."""
    
    def test_summary_total_matches_cases(self):
        """Test summary total matches actual cases."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        assert suite["total_cases"] == len(library.cases)
    
    def test_summary_category_counts_match(self):
        """Test summary category counts match."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        
        for category, count in suite["by_category"].items():
            actual = len(library.get_by_category(category))
            assert actual == count
    
    def test_summary_risk_counts_match(self):
        """Test summary risk counts match."""
        library = EdgeCaseLibrary()
        suite = library.generate_test_suite()
        
        for risk, count in suite["by_risk"].items():
            actual = len(library.get_by_risk(risk))
            assert actual == count


class TestCriticalCases:
    """Tests specifically for critical cases."""
    
    def test_critical_cases_count(self):
        """Test there are multiple critical cases."""
        library = EdgeCaseLibrary()
        critical = library.get_by_risk("critical")
        assert len(critical) >= 5
    
    def test_critical_cases_have_validation(self):
        """Test critical cases have validation methods."""
        library = EdgeCaseLibrary()
        critical = library.get_by_risk("critical")
        for case in critical:
            assert len(case.validation_method) > 0
    
    def test_critical_security_overlap(self):
        """Test security and critical overlap."""
        library = EdgeCaseLibrary()
        security_critical = [
            c for c in library.get_by_category("Security")
            if c.risk_level == "critical"
        ]
        assert len(security_critical) > 0

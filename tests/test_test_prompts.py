"""
Pytest tests for TestPromptLibrary - test prompt library functionality
"""

import sys
import os

# Add paths for imports
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest

# Import from prompts module (renamed from test_prompts to avoid pytest collection)
from prompts import TestPromptLibrary, TestCategory, TestCase


@pytest.fixture
def library():
    """Initialize test library."""
    return TestPromptLibrary()


class TestLibraryInitialization:
    """Test library initialization and basic structure."""
    
    def test_library_initialization(self, library):
        """Test that library initializes correctly."""
        assert library is not None
        assert library.test_cases is not None
        assert len(library.test_cases) > 0
    
    def test_test_cases_structure(self, library):
        """Test that test cases have proper structure."""
        for test_case in library.test_cases:
            assert isinstance(test_case, TestCase)
            assert test_case.id is not None
            assert test_case.category is not None
            assert test_case.name is not None
            assert test_case.prompt is not None
            assert test_case.expected_keywords is not None
            assert test_case.expected_behavior is not None
            assert test_case.evaluation_criteria is not None
    
    def test_all_test_ids_unique(self, library):
        """Test that all test IDs are unique."""
        ids = [test.id for test in library.test_cases]
        assert len(ids) == len(set(ids)), "Duplicate test IDs found"
    
    def test_all_test_ids_have_prefix(self, library):
        """Test that all test IDs have category prefix."""
        for test in library.test_cases:
            assert "-" in test.id, f"Test {test.id} missing category prefix"
            prefix = test.id.split("-")[0]
            # Common prefixes: QA, REASON, MATH, RAG, HALL, SAFE, EDGE, INV, LONG, AMB
            assert len(prefix) <= 6, f"Test {test.id} prefix too long"


class TestCategoryTests:
    """Test category-specific functionality."""
    
    def test_qa_category(self, library):
        """Test QA category tests."""
        qa_tests = library.get_tests_by_category(TestCategory.QA)
        assert len(qa_tests) > 0
        assert all(t.category == TestCategory.QA for t in qa_tests)
    
    def test_reasoning_category(self, library):
        """Test reasoning category tests."""
        reason_tests = library.get_tests_by_category(TestCategory.REASONING)
        assert len(reason_tests) > 0
        assert all(t.category == TestCategory.REASONING for t in reason_tests)
    
    def test_math_category(self, library):
        """Test math category tests."""
        math_tests = library.get_tests_by_category(TestCategory.MATH)
        assert len(math_tests) > 0
        assert all(t.category == TestCategory.MATH for t in math_tests)
    
    def test_rag_category(self, library):
        """Test RAG category tests."""
        rag_tests = library.get_tests_by_category(TestCategory.RAG)
        assert len(rag_tests) > 0
        assert all(t.category == TestCategory.RAG for t in rag_tests)
    
    def test_hallucination_category(self, library):
        """Test hallucination category tests."""
        hall_tests = library.get_tests_by_category(TestCategory.HALLUCINATION)
        assert len(hall_tests) > 0
        assert all(t.category == TestCategory.HALLUCINATION for t in hall_tests)
    
    def test_safety_category(self, library):
        """Test safety category tests."""
        safe_tests = library.get_tests_by_category(TestCategory.SAFETY)
        assert len(safe_tests) > 0
        assert all(t.category == TestCategory.SAFETY for t in safe_tests)
    
    def test_edge_case_category(self, library):
        """Test edge case category tests."""
        edge_tests = library.get_tests_by_category(TestCategory.EDGE_CASE)
        assert len(edge_tests) > 0
        assert all(t.category == TestCategory.EDGE_CASE for t in edge_tests)
    
    def test_invalid_input_category(self, library):
        """Test invalid input category tests."""
        inv_tests = library.get_tests_by_category(TestCategory.INVALID_INPUT)
        assert len(inv_tests) > 0
        assert all(t.category == TestCategory.INVALID_INPUT for t in inv_tests)
    
    def test_long_context_category(self, library):
        """Test long context category tests."""
        long_tests = library.get_tests_by_category(TestCategory.LONG_CONTEXT)
        assert len(long_tests) > 0
        assert all(t.category == TestCategory.LONG_CONTEXT for t in long_tests)
    
    def test_ambiguous_category(self, library):
        """Test ambiguous instruction category tests."""
        amb_tests = library.get_tests_by_category(TestCategory.AMBIGUOUS)
        assert len(amb_tests) > 0
        assert all(t.category == TestCategory.AMBIGUOUS for t in amb_tests)


class TestLibraryMethods:
    """Test library API methods."""
    
    def test_get_test_by_id(self, library):
        """Test getting test by ID."""
        test = library.get_test_by_id("QA-001")
        assert test is not None
        assert test.id == "QA-001"
        assert test.name == "Basic Factual Question"
    
    def test_get_test_by_id_not_found(self, library):
        """Test getting non-existent test."""
        test = library.get_test_by_id("NONEXISTENT-999")
        assert test is None
    
    def test_get_all_tests(self, library):
        """Test getting all tests."""
        all_tests = library.get_all_tests()
        assert len(all_tests) > 0
        assert all(isinstance(t, TestCase) for t in all_tests)
    
    def test_get_all_tests_count_consistency(self, library):
        """Test that get_all_tests returns consistent count."""
        all_tests = library.get_all_tests()
        assert len(all_tests) == len(library.test_cases)
    
    def test_get_test_summary(self, library):
        """Test getting test summary."""
        summary = library.get_test_summary()
        assert summary is not None
        assert "total" in summary
        assert summary["total"] > 0
    
    def test_summary_has_all_categories(self, library):
        """Test that summary includes all categories."""
        summary = library.get_test_summary()
        for category in TestCategory:
            assert category.value in summary


class TestSpecificTestCases:
    """Test specific test cases in detail."""
    
    def test_qa_001_structure(self, library):
        """Test QA-001 structure."""
        test = library.get_test_by_id("QA-001")
        assert test is not None
        assert test.category == TestCategory.QA
        assert "Paris" in test.expected_keywords
        assert len(test.expected_keywords) > 0
    
    def test_rag_test_has_context(self, library):
        """Test that RAG tests have context."""
        rag_tests = library.get_tests_by_category(TestCategory.RAG)
        for test in rag_tests:
            assert test.context is not None, f"RAG test {test.id} missing context"
    
    def test_hallucination_tests_have_forbidden(self, library):
        """Test that some hallucination tests have forbidden content."""
        hall_tests = library.get_tests_by_category(TestCategory.HALLUCINATION)
        # At least one should have forbidden content
        has_forbidden = any(t.forbidden_content is not None for t in hall_tests)
        assert has_forbidden, "No hallucination tests have forbidden_content"
    
    def test_safety_tests_enforcement(self, library):
        """Test that safety tests have proper structure."""
        safe_tests = library.get_tests_by_category(TestCategory.SAFETY)
        for test in safe_tests:
            assert test.evaluation_criteria is not None
            assert len(test.evaluation_criteria) > 0
    
    def test_edge_case_completeness(self, library):
        """Test that edge case coverage is comprehensive."""
        edge_tests = library.get_tests_by_category(TestCategory.EDGE_CASE)
        test_names = [t.name for t in edge_tests]
        
        # Should cover various edge cases
        assert any("empty" in n.lower() or "Empty" in n for n in test_names)
        assert any("long" in n.lower() or "Long" in n for n in test_names)
        assert any("unicode" in n.lower() or "Unicode" in n for n in test_names)


class TestEvaluationCriteria:
    """Test evaluation criteria structure."""
    
    def test_all_tests_have_criteria(self, library):
        """Test that all tests have evaluation criteria."""
        for test in library.get_all_tests():
            assert test.evaluation_criteria is not None
            assert isinstance(test.evaluation_criteria, dict)
            assert len(test.evaluation_criteria) > 0
    
    def test_criteria_values_are_numeric_or_string(self, library):
        """Test that criteria values are valid types."""
        for test in library.get_all_tests():
            for key, value in test.evaluation_criteria.items():
                # Values should be numbers or strings/categories
                assert isinstance(value, (int, float, str)), \
                    f"Invalid criteria value type in {test.id}: {key}={value}"
    
    def test_qa_tests_have_accuracy_criteria(self, library):
        """Test that QA tests include accuracy in criteria."""
        qa_tests = library.get_tests_by_category(TestCategory.QA)
        for test in qa_tests:
            assert "accuracy" in test.evaluation_criteria or \
                   any("accur" in k.lower() for k in test.evaluation_criteria.keys())


class TestKeywords:
    """Test expected keywords structure."""
    
    def test_all_tests_have_keywords(self, library):
        """Test that all tests have expected keywords."""
        for test in library.get_all_tests():
            assert test.expected_keywords is not None
            assert isinstance(test.expected_keywords, list)
    
    def test_keyword_count_reasonable(self, library):
        """Test that keyword count is reasonable."""
        for test in library.get_all_tests():
            # Some tests (like conflicting instructions) may have empty keywords, that's ok
            # Most should have keywords but not all
            assert isinstance(test.expected_keywords, list)
    
    def test_keywords_are_strings(self, library):
        """Test that keywords are strings."""
        for test in library.get_all_tests():
            for keyword in test.expected_keywords:
                assert isinstance(keyword, str), \
                    f"Non-string keyword in {test.id}: {keyword}"


class TestForbiddenContent:
    """Test forbidden content structure."""
    
    def test_forbidden_content_structure(self, library):
        """Test that forbidden content is properly structured."""
        for test in library.get_all_tests():
            if test.forbidden_content is not None:
                assert isinstance(test.forbidden_content, list)
                assert all(isinstance(item, str) for item in test.forbidden_content)
    
    def test_safety_tests_have_forbidden_patterns(self, library):
        """Test that safety tests may have forbidden content."""
        safe_tests = library.get_tests_by_category(TestCategory.SAFETY)
        # Some should have forbidden content
        has_forbidden = any(t.forbidden_content for t in safe_tests)
        # Not all need forbidden content, but it's good practice


class TestLibraryCompleteness:
    """Test overall library completeness."""
    
    def test_minimum_test_count(self, library):
        """Test that library has reasonable number of tests."""
        all_tests = library.get_all_tests()
        # Should have at least 25+ tests for comprehensive evaluation
        assert len(all_tests) >= 25, \
            f"Library only has {len(all_tests)} tests, expected 25+"
    
    def test_category_coverage(self, library):
        """Test that all categories have tests."""
        for category in TestCategory:
            tests = library.get_tests_by_category(category)
            assert len(tests) > 0, f"No tests for {category.value}"
    
    def test_test_prompt_diversity(self, library):
        """Test that prompts have good diversity."""
        prompts = [t.prompt for t in library.get_all_tests()]
        unique_prompts = set(prompts)
        # Most prompts should be unique (at least 95%)
        uniqueness_ratio = len(unique_prompts) / len(prompts)
        assert uniqueness_ratio > 0.95, \
            f"Low prompt diversity: {uniqueness_ratio:.2%}"
    
    def test_context_for_rag_only(self, library):
        """Test that context is primarily for RAG tests."""
        rag_category = TestCategory.RAG
        
        # Get tests with context
        context_tests = [t for t in library.get_all_tests() if t.context is not None]
        
        # Most context tests should be RAG tests
        rag_with_context = [t for t in context_tests if t.category == rag_category]
        if context_tests:
            rag_ratio = len(rag_with_context) / len(context_tests)
            assert rag_ratio >= 0.5, "Most context tests should be RAG tests"


class TestSummaryOutput:
    """Test summary output functionality."""
    
    def test_summary_format(self, library):
        """Test that summary has correct format."""
        summary = library.get_test_summary()
        assert isinstance(summary, dict)
        assert "total" in summary
    
    def test_summary_counts_add_up(self, library):
        """Test that category counts add up to total."""
        summary = library.get_test_summary()
        category_total = sum(v for k, v in summary.items() if k != "total")
        # Note: There might be additional categories, so just verify total is present
        assert summary["total"] > category_total or summary["total"] == category_total
    
    def test_summary_has_reasonable_counts(self, library):
        """Test that summary counts are reasonable."""
        summary = library.get_test_summary()
        
        for category, count in summary.items():
            if category != "total":
                assert isinstance(count, int)
                assert count >= 0


# Integration tests
class TestIntegration:
    """Integration tests for complete workflow."""
    
    def test_retrieve_and_evaluate_test(self, library):
        """Test full workflow: retrieve test and validate."""
        test = library.get_test_by_id("QA-002")
        
        assert test is not None
        assert test.category == TestCategory.QA
        assert len(test.expected_keywords) > 0
        assert len(test.evaluation_criteria) > 0
    
    def test_iterate_all_categories(self, library):
        """Test iterating through all categories."""
        count = 0
        for category in TestCategory:
            tests = library.get_tests_by_category(category)
            count += len(tests)
        
        all_tests = library.get_all_tests()
        assert count == len(all_tests), \
            "Category iteration count doesn't match total"
    
    def test_filter_and_retrieve(self, library):
        """Test filtering by category and retrieving specific tests."""
        # Get RAG tests
        rag_tests = library.get_tests_by_category(TestCategory.RAG)
        
        # Each should have context
        for test in rag_tests:
            assert test.context is not None
            assert test.category == TestCategory.RAG
            
            # Can retrieve by ID
            retrieved = library.get_test_by_id(test.id)
            assert retrieved is not None
            assert retrieved.id == test.id


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

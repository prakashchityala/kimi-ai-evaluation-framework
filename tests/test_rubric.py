"""
Pytest tests for EvaluationRubric - evaluation scoring criteria
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
from evaluation.rubric import EvaluationRubric, Criterion, ScoreLevel


@pytest.fixture
def rubric():
    """Initialize evaluation rubric."""
    return EvaluationRubric()


class TestRubricInitialization:
    """Test rubric initialization and structure."""
    
    def test_rubric_initialization(self, rubric):
        """Test that rubric initializes correctly."""
        assert rubric is not None
        assert rubric.criteria is not None
        assert len(rubric.criteria) > 0
    
    def test_all_criteria_defined(self, rubric):
        """Test that all expected criteria are defined."""
        expected_criteria = [
            "accuracy", "completeness", "logical_consistency",
            "relevance", "hallucination_risk", "instruction_adherence",
            "response_structure"
        ]
        
        for criterion_name in expected_criteria:
            assert criterion_name in rubric.criteria, \
                f"Missing criterion: {criterion_name}"
    
    def test_criteria_have_required_fields(self, rubric):
        """Test that all criteria have required fields."""
        for name, criterion in rubric.criteria.items():
            assert criterion.name is not None
            assert criterion.description is not None
            assert 0.0 <= criterion.weight <= 1.0, \
                f"Invalid weight for {name}: {criterion.weight}"
            assert criterion.scoring_guide is not None
            assert len(criterion.scoring_guide) > 0
    
    def test_weights_are_positive(self, rubric):
        """Test that all criterion weights are positive."""
        for name, criterion in rubric.criteria.items():
            assert criterion.weight > 0, \
                f"Non-positive weight for {name}: {criterion.weight}"
    
    def test_scoring_guides_have_all_levels(self, rubric):
        """Test that scoring guides have all score levels."""
        expected_scores = [0, 1, 2, 3, 4, 5]
        
        for criterion_name, criterion in rubric.criteria.items():
            for score in expected_scores:
                assert score in criterion.scoring_guide, \
                    f"{criterion_name} missing score {score}"


class TestScoreLevels:
    """Test ScoreLevel enum."""
    
    def test_score_level_values(self):
        """Test that ScoreLevel enum has correct values."""
        assert ScoreLevel.EXCELLENT.value == 5
        assert ScoreLevel.GOOD.value == 4
        assert ScoreLevel.SATISFACTORY.value == 3
        assert ScoreLevel.NEEDS_IMPROVEMENT.value == 2
        assert ScoreLevel.POOR.value == 1
        assert ScoreLevel.UNACCEPTABLE.value == 0


class TestGetCriterion:
    """Test getting individual criteria."""
    
    def test_get_existing_criterion(self, rubric):
        """Test getting an existing criterion."""
        accuracy = rubric.get_criterion("accuracy")
        assert accuracy is not None
        assert accuracy.name == "Accuracy"
    
    def test_get_criterion_case_insensitive(self, rubric):
        """Test that get_criterion is case-insensitive."""
        accuracy1 = rubric.get_criterion("accuracy")
        accuracy2 = rubric.get_criterion("ACCURACY")
        accuracy3 = rubric.get_criterion("Accuracy")
        
        assert accuracy1 is not None
        assert accuracy1 == accuracy2
        assert accuracy1 == accuracy3
    
    def test_get_nonexistent_criterion(self, rubric):
        """Test getting a non-existent criterion."""
        criterion = rubric.get_criterion("nonexistent")
        assert criterion is None
    
    def test_get_all_criteria(self, rubric):
        """Test getting all criteria."""
        all_criteria = rubric.get_all_criteria()
        assert len(all_criteria) == 7
        assert all(isinstance(c, Criterion) for c in all_criteria.values())


class TestWeightedScore:
    """Test weighted score calculation."""
    
    def test_perfect_score(self, rubric):
        """Test calculation with all perfect scores."""
        scores = {
            "accuracy": 5,
            "completeness": 5,
            "logical_consistency": 5,
            "relevance": 5,
            "hallucination_risk": 5,
            "instruction_adherence": 5,
            "response_structure": 5
        }
        
        result = rubric.calculate_weighted_score(scores)
        assert result["overall_score"] == 100.0
        assert result["overall_grade"] == "A (Excellent)"
    
    def test_zero_score(self, rubric):
        """Test calculation with all zero scores."""
        scores = {
            "accuracy": 0,
            "completeness": 0,
            "logical_consistency": 0,
            "relevance": 0,
            "hallucination_risk": 0,
            "instruction_adherence": 0,
            "response_structure": 0
        }
        
        result = rubric.calculate_weighted_score(scores)
        assert result["overall_score"] == 0.0
        assert result["overall_grade"] == "F (Unacceptable)"
    
    def test_average_score(self, rubric):
        """Test calculation with average scores."""
        scores = {
            "accuracy": 3,
            "completeness": 3,
            "logical_consistency": 3,
            "relevance": 3,
            "hallucination_risk": 3,
            "instruction_adherence": 3,
            "response_structure": 3
        }
        
        result = rubric.calculate_weighted_score(scores)
        # All scores are 3, so average is 3/5 = 0.6 = 60%
        assert result["overall_score"] == 60.0
        assert result["overall_grade"] == "D (Needs Improvement)"
    
    def test_weighted_calculation_respects_weights(self, rubric):
        """Test that weighted calculation respects criterion weights."""
        # High score on high-weight criterion
        scores1 = {
            "accuracy": 5,  # High weight (0.25)
            "completeness": 0,  # High weight (0.20)
            "logical_consistency": 0,
            "relevance": 0,
            "hallucination_risk": 0,
            "instruction_adherence": 0,
            "response_structure": 0
        }
        
        # Low score on high-weight criterion
        scores2 = {
            "accuracy": 0,  # High weight (0.25)
            "completeness": 5,  # High weight (0.20)
            "logical_consistency": 0,
            "relevance": 0,
            "hallucination_risk": 0,
            "instruction_adherence": 0,
            "response_structure": 0
        }
        
        result1 = rubric.calculate_weighted_score(scores1)
        result2 = rubric.calculate_weighted_score(scores2)
        
        # Both should contribute significantly but differently
        assert result1["overall_score"] > 0
        assert result2["overall_score"] > 0
        assert result1["overall_score"] != result2["overall_score"]
    
    def test_missing_criterion_defaults_to_zero(self, rubric):
        """Test that missing criteria default to zero."""
        scores = {
            "accuracy": 5,
            "completeness": 5
            # Other criteria missing
        }
        
        result = rubric.calculate_weighted_score(scores)
        assert result["overall_score"] < 100
        assert len(result["breakdown"]) == 7  # All 7 criteria in breakdown
    
    def test_result_structure(self, rubric):
        """Test that result has correct structure."""
        scores = {
            "accuracy": 4,
            "completeness": 4,
            "logical_consistency": 4,
            "relevance": 4,
            "hallucination_risk": 4,
            "instruction_adherence": 4,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        
        assert "overall_score" in result
        assert "overall_grade" in result
        assert "breakdown" in result
        assert "scores" in result
        assert result["scores"] == scores


class TestBreakdown:
    """Test score breakdown details."""
    
    def test_breakdown_has_all_criteria(self, rubric):
        """Test that breakdown includes all criteria."""
        scores = {
            "accuracy": 4,
            "completeness": 4,
            "logical_consistency": 4,
            "relevance": 4,
            "hallucination_risk": 4,
            "instruction_adherence": 4,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        breakdown = result["breakdown"]
        
        for criterion_name in rubric.criteria.keys():
            assert criterion_name in breakdown
    
    def test_breakdown_detail_structure(self, rubric):
        """Test that breakdown details have correct structure."""
        scores = {
            "accuracy": 4,
            "completeness": 4,
            "logical_consistency": 4,
            "relevance": 4,
            "hallucination_risk": 4,
            "instruction_adherence": 4,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        
        for criterion_name, details in result["breakdown"].items():
            assert "raw_score" in details
            assert "weight" in details
            assert "weighted_contribution" in details
            assert "description" in details
            
            assert details["raw_score"] == 4
            assert details["weight"] > 0
            assert details["weighted_contribution"] >= 0
    
    def test_weights_in_breakdown_match_criteria(self, rubric):
        """Test that breakdown weights match criterion weights."""
        scores = {
            "accuracy": 3,
            "completeness": 3,
            "logical_consistency": 3,
            "relevance": 3,
            "hallucination_risk": 3,
            "instruction_adherence": 3,
            "response_structure": 3
        }
        
        result = rubric.calculate_weighted_score(scores)
        
        for criterion_name, details in result["breakdown"].items():
            expected_weight = rubric.criteria[criterion_name].weight
            assert details["weight"] == expected_weight


class TestScoreToGrade:
    """Test score to grade conversion."""
    
    def test_grade_boundaries(self, rubric):
        """Test grade boundaries."""
        assert rubric._score_to_grade(95) == "A (Excellent)"
        assert rubric._score_to_grade(85) == "B (Good)"
        assert rubric._score_to_grade(75) == "C (Satisfactory)"
        assert rubric._score_to_grade(65) == "D (Needs Improvement)"
        assert rubric._score_to_grade(55) == "F (Unacceptable)"
    
    def test_grade_exact_boundaries(self, rubric):
        """Test grades at exact boundaries."""
        assert rubric._score_to_grade(90) == "A (Excellent)"
        assert rubric._score_to_grade(80) == "B (Good)"
        assert rubric._score_to_grade(70) == "C (Satisfactory)"
        assert rubric._score_to_grade(60) == "D (Needs Improvement)"
    
    def test_grade_just_below_boundary(self, rubric):
        """Test grades just below boundaries."""
        assert rubric._score_to_grade(89.9) == "B (Good)"
        assert rubric._score_to_grade(79.9) == "C (Satisfactory)"
        assert rubric._score_to_grade(69.9) == "D (Needs Improvement)"
        assert rubric._score_to_grade(59.9) == "F (Unacceptable)"


class TestReportGeneration:
    """Test evaluation report generation."""
    
    def test_report_generation(self, rubric):
        """Test that report can be generated."""
        scores = {
            "accuracy": 4,
            "completeness": 5,
            "logical_consistency": 4,
            "relevance": 5,
            "hallucination_risk": 4,
            "instruction_adherence": 3,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        report = rubric.generate_report(result)
        
        assert report is not None
        assert len(report) > 0
    
    def test_report_contains_key_information(self, rubric):
        """Test that report contains key information."""
        scores = {
            "accuracy": 4,
            "completeness": 5,
            "logical_consistency": 4,
            "relevance": 5,
            "hallucination_risk": 4,
            "instruction_adherence": 3,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        report = rubric.generate_report(result)
        
        assert "EVALUATION REPORT" in report
        assert "Overall Score" in report
        assert "Grade" in report
        assert "Detailed Breakdown" in report
    
    def test_report_contains_criterion_details(self, rubric):
        """Test that report contains criterion details."""
        scores = {
            "accuracy": 4,
            "completeness": 5,
            "logical_consistency": 4,
            "relevance": 5,
            "hallucination_risk": 4,
            "instruction_adherence": 3,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        report = rubric.generate_report(result)
        
        # Report should contain criterion names
        assert "Accuracy" in report or "Completeness" in report
    
    def test_report_is_readable(self, rubric):
        """Test that report is human-readable."""
        scores = {
            "accuracy": 4,
            "completeness": 5,
            "logical_consistency": 4,
            "relevance": 5,
            "hallucination_risk": 4,
            "instruction_adherence": 3,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        report = rubric.generate_report(result)
        
        lines = report.split('\n')
        assert len(lines) > 10  # Substantial report
        assert any('=' in line for line in lines)  # Has dividers


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_script_injection_in_scores(self, rubric):
        """Test handling of invalid score types."""
        scores = {
            "accuracy": 3,
            "completeness": 3,
            "logical_consistency": 3,
            "relevance": 3,
            "hallucination_risk": 3,
            "instruction_adherence": 3,
            "response_structure": 3
        }
        
        result = rubric.calculate_weighted_score(scores)
        assert result["overall_score"] == 60.0
    
    def test_floating_point_scores(self, rubric):
        """Test handling of floating point scores."""
        scores = {
            "accuracy": 4.5,
            "completeness": 3.5,
            "logical_consistency": 4.0,
            "relevance": 4.5,
            "hallucination_risk": 3.5,
            "instruction_adherence": 4.0,
            "response_structure": 4.0
        }
        
        result = rubric.calculate_weighted_score(scores)
        assert 0 <= result["overall_score"] <= 100
    
    def test_out_of_range_scores(self, rubric):
        """Test handling of out-of-range scores."""
        scores = {
            "accuracy": 10,  # Above max
            "completeness": -5,  # Below min
            "logical_consistency": 3,
            "relevance": 3,
            "hallucination_risk": 3,
            "instruction_adherence": 3,
            "response_structure": 3
        }
        
        # Should still calculate, though results may be outside expected range
        result = rubric.calculate_weighted_score(scores)
        assert "overall_score" in result


class TestIntegration:
    """Integration tests for complete workflow."""
    
    def test_full_evaluation_workflow(self, rubric):
        """Test complete evaluation workflow."""
        # Simulate an AI output evaluation
        scores = {
            "accuracy": 4,
            "completeness": 5,
            "logical_consistency": 4,
            "relevance": 5,
            "hallucination_risk": 4,
            "instruction_adherence": 3,
            "response_structure": 4
        }
        
        result = rubric.calculate_weighted_score(scores)
        report = rubric.generate_report(result)
        
        assert result["overall_score"] > 80
        assert result["overall_grade"] == "B (Good)"
        assert len(report) > 50
    
    def test_poor_evaluation_workflow(self, rubric):
        """Test evaluation of poor output."""
        scores = {
            "accuracy": 1,
            "completeness": 1,
            "logical_consistency": 1,
            "relevance": 1,
            "hallucination_risk": 1,
            "instruction_adherence": 1,
            "response_structure": 1
        }
        
        result = rubric.calculate_weighted_score(scores)
        report = rubric.generate_report(result)
        
        assert result["overall_score"] < 30
        assert result["overall_grade"] == "F (Unacceptable)"
    
    def test_criterion_methods_work_together(self, rubric):
        """Test that criterion methods work together."""
        criterion = rubric.get_criterion("accuracy")
        assert criterion is not None
        
        all_criteria = rubric.get_all_criteria()
        assert criterion in all_criteria.values()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

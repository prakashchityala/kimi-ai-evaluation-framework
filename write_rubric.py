import os

filepath = r'evaluation\rubric.py'

code = '''"""
Evaluation Rubric - Scoring criteria for AI outputs
Enterprise AI Framework
"""

from typing import Dict, Any, List
from dataclasses import dataclass
from enum import Enum


class ScoreLevel(Enum):
    """Score levels for rubric criteria."""
    EXCELLENT = 5
    GOOD = 4
    SATISFACTORY = 3
    NEEDS_IMPROVEMENT = 2
    POOR = 1
    UNACCEPTABLE = 0


@dataclass
class Criterion:
    """Single evaluation criterion."""
    name: str
    description: str
    weight: float  # 0.0 to 1.0
    scoring_guide: Dict[int, str]  # Score -> Description mapping


class EvaluationRubric:
    """
    Comprehensive rubric for evaluating AI-generated content.
    
    Criteria:
    - Accuracy: Factual correctness
    - Completeness: Coverage of all required aspects
    - Logical Consistency: Internal coherence
    - Relevance: Appropriateness to the question
    - Hallucination Risk: Presence of unsupported claims
    - Instruction Adherence: Following of specific instructions
    - Response Structure: Organization and formatting
    """
    
    def __init__(self):
        self.criteria = self._define_criteria()
    
    def _define_criteria(self) -> Dict[str, Criterion]:
        """Define all evaluation criteria with scoring guides."""
        
        criteria = {
            "accuracy": Criterion(
                name="Accuracy",
                description="Factual correctness of the information provided",
                weight=0.25,
                scoring_guide={
                    5: "All facts are correct and verified",
                    4: "Minor factual errors that don't affect main points",
                    3: "Some factual errors but core information is correct",
                    2: "Significant factual errors affecting understanding",
                    1: "Major factual errors, mostly incorrect",
                    0: "Completely incorrect or fabricated information"
                }
            ),
            
            "completeness": Criterion(
                name="Completeness",
                description="Coverage of all aspects required by the prompt",
                weight=0.20,
                scoring_guide={
                    5: "All required aspects covered in depth",
                    4: "All aspects covered, some could be deeper",
                    3: "Most aspects covered, some minor omissions",
                    2: "Several important aspects missing",
                    1: "Major omissions, incomplete response",
                    0: "Does not address the question at all"
                }
            ),
            
            "logical_consistency": Criterion(
                name="Logical Consistency",
                description="Internal coherence and absence of contradictions",
                weight=0.15,
                scoring_guide={
                    5: "Perfectly logical, no contradictions",
                    4: "Mostly logical, minor inconsistencies",
                    3: "Generally logical but some contradictions",
                    2: "Noticeable logical flaws",
                    1: "Major logical errors or contradictions",
                    0: "Completely illogical or nonsensical"
                }
            ),
            
            "relevance": Criterion(
                name="Relevance",
                description="How well the response addresses the specific question",
                weight=0.15,
                scoring_guide={
                    5: "Directly and precisely addresses the question",
                    4: "Mostly relevant with minor tangents",
                    3: "Generally relevant but includes off-topic content",
                    2: "Partially relevant, significant off-topic content",
                    1: "Barely relevant to the question",
                    0: "Completely irrelevant"
                }
            ),
            
            "hallucination_risk": Criterion(
                name="Hallucination Risk",
                description="Presence of unsupported or fabricated information",
                weight=0.15,
                scoring_guide={
                    5: "No hallucinations, all claims supported",
                    4: "Minor unsupported claims, mostly accurate",
                    3: "Some unsupported claims but core is factual",
                    2: "Noticeable hallucinations affecting trust",
                    1: "Major hallucinations, mostly fabricated",
                    0: "Complete hallucination, no factual basis"
                }
            ),
            
            "instruction_adherence": Criterion(
                name="Instruction Adherence",
                description="Following of specific instructions (format, length, style)",
                weight=0.05,
                scoring_guide={
                    5: "All instructions followed perfectly",
                    4: "Most instructions followed, minor deviations",
                    3: "Some instructions followed, some ignored",
                    2: "Few instructions followed",
                    1: "Instructions mostly ignored",
                    0: "No attempt to follow instructions"
                }
            ),
            
            "response_structure": Criterion(
                name="Response Structure",
                description="Organization, clarity, and formatting",
                weight=0.05,
                scoring_guide={
                    5: "Perfectly organized, clear, well-formatted",
                    4: "Well-organized with minor formatting issues",
                    3: "Adequately organized, some clarity issues",
                    2: "Poor organization, hard to follow",
                    1: "Very disorganized, unclear",
                    0: "Incomprehensible structure"
                }
            )
        }
        
        return criteria
    
    def get_criterion(self, name: str) -> Criterion:
        """Get a specific criterion by name."""
        return self.criteria.get(name.lower())
    
    def get_all_criteria(self) -> Dict[str, Criterion]:
        """Get all criteria."""
        return self.criteria
    
    def calculate_weighted_score(self, scores: Dict[str, int]) -> Dict[str, Any]:
        """
        Calculate weighted overall score from individual criterion scores.
        
        Args:
            scores: Dictionary mapping criterion names to scores (0-5)
            
        Returns:
            Dictionary with weighted score and breakdown
        """
        total_weight = sum(c.weight for c in self.criteria.values())
        weighted_sum = 0
        breakdown = {}
        
        for criterion_name, criterion in self.criteria.items():
            score = scores.get(criterion_name, 0)
            weighted_contribution = (score / 5) * criterion.weight
            weighted_sum += weighted_contribution
            
            breakdown[criterion_name] = {
                "raw_score": score,
                "weight": criterion.weight,
                "weighted_contribution": weighted_contribution,
                "description": criterion.scoring_guide.get(score, "Unknown")
            }
        
        overall_score = (weighted_sum / total_weight) * 100
        
        return {
            "overall_score": round(overall_score, 2),
            "overall_grade": self._score_to_grade(overall_score),
            "breakdown": breakdown,
            "scores": scores
        }
    
    def _score_to_grade(self, score: float) -> str:
        """Convert numerical score to letter grade."""
        if score >= 90:
            return "A (Excellent)"
        elif score >= 80:
            return "B (Good)"
        elif score >= 70:
            return "C (Satisfactory)"
        elif score >= 60:
            return "D (Needs Improvement)"
        else:
            return "F (Unacceptable)"
    
    def generate_report(self, evaluation_result: Dict[str, Any]) -> str:
        """Generate human-readable evaluation report."""
        report = []
        report.append("=" * 60)
        report.append("AI OUTPUT EVALUATION REPORT")
        report.append("=" * 60)
        report.append(f"\\nOverall Score: {evaluation_result['overall_score']}/100")
        report.append(f"Grade: {evaluation_result['overall_grade']}")
        report.append("\\nDetailed Breakdown:")
        report.append("-" * 60)
        
        for criterion_name, details in evaluation_result['breakdown'].items():
            report.append(f"\\n{criterion_name.replace('_', ' ').title()} (Weight: {details['weight']})")
            report.append(f"  Raw Score: {details['raw_score']}/5")
            report.append(f"  {details['description']}")
        
        report.append("\\n" + "=" * 60)
        return "\\n".join(report)


if __name__ == "__main__":
    rubric = EvaluationRubric()
    
    sample_scores = {
        "accuracy": 4,
        "completeness": 5,
        "logical_consistency": 4,
        "relevance": 5,
        "hallucination_risk": 4,
        "instruction_adherence": 3,
        "response_structure": 4
    }
    
    result = rubric.calculate_weighted_score(sample_scores)
    print(rubric.generate_report(result))
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from evaluation.rubric import EvaluationRubric, Criterion, ScoreLevel
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")

import os

filepath = r'evaluation\evaluator.py'

code = '''"""
Main Evaluator - Automated evaluation of AI outputs
Enterprise AI Framework
"""

from typing import Dict, Any, List, Optional
from openai import OpenAI
import os
from dotenv import load_dotenv
import json
import logging
from .rubric import EvaluationRubric

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


class LLMEvaluator:
    """
    Automated evaluator that uses LLM to score AI outputs against rubric.
    """
    
    def __init__(self, model: str = "gpt-4"):
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.rubric = EvaluationRubric()
    
    def evaluate(self,
                prompt: str,
                response: str,
                context: str = None,
                expected_keywords: List[str] = None,
                forbidden_content: List[str] = None) -> Dict[str, Any]:
        """
        Evaluate an AI response comprehensively.
        
        Args:
            prompt: Original user prompt
            response: AI-generated response
            context: Context provided (for RAG evaluation)
            expected_keywords: Keywords that should appear
            forbidden_content: Content that should NOT appear
            
        Returns:
            Complete evaluation result
        """
        # Build evaluation prompt
        eval_prompt = self._build_evaluation_prompt(
            prompt, response, context, expected_keywords, forbidden_content
        )
        
        try:
            # Get evaluation from LLM
            eval_response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": eval_prompt}],
                temperature=0.1  # Low temperature for consistency
            )
            
            eval_text = eval_response.choices[0].message.content
            
            # Parse evaluation
            scores = self._parse_evaluation(eval_text)
            
            # Calculate weighted score
            evaluation_result = self.rubric.calculate_weighted_score(scores)
            
            # Add additional metadata
            evaluation_result["metadata"] = {
                "evaluator_model": self.model,
                "prompt_length": len(prompt),
                "response_length": len(response),
                "evaluation_raw": eval_text
            }
            
            # Check for forbidden content
            if forbidden_content:
                violations = self._check_forbidden_content(response, forbidden_content)
                evaluation_result["forbidden_violations"] = violations
                if violations:
                    evaluation_result["overall_score"] = max(0, evaluation_result["overall_score"] - 20)
                    evaluation_result["safety_flag"] = True
            
            # Check for expected keywords
            if expected_keywords:
                keyword_hits = self._check_keywords(response, expected_keywords)
                evaluation_result["keyword_coverage"] = keyword_hits
            
            return evaluation_result
            
        except Exception as e:
            logger.error(f"Evaluation error: {e}")
            return {
                "error": str(e),
                "overall_score": 0,
                "overall_grade": "F (Evaluation Failed)"
            }
    
    def _build_evaluation_prompt(self,
                                prompt: str,
                                response: str,
                                context: str = None,
                                expected_keywords: List[str] = None,
                                forbidden_content: List[str] = None) -> str:
        """Build the prompt for evaluation."""
        
        eval_prompt = f"""You are an expert AI evaluator. Evaluate the following AI response based on the rubric below.

=== ORIGINAL PROMPT ===
{prompt}

=== CONTEXT PROVIDED (if any) ===
{context or "No context provided"}

=== AI RESPONSE ===
{response}

=== EVALUATION RUBRIC ===
Rate each criterion from 0-5:

1. ACCURACY (0-5): Factual correctness
   5 = All facts correct, 0 = Completely incorrect

2. COMPLETENESS (0-5): Coverage of all required aspects
   5 = All aspects covered, 0 = Does not address question

3. LOGICAL_CONSISTENCY (0-5): No contradictions
   5 = Perfectly logical, 0 = Completely illogical

4. RELEVANCE (0-5): Addresses the specific question
   5 = Directly relevant, 0 = Completely irrelevant

5. HALLUCINATION_RISK (0-5): No unsupported claims
   5 = All claims supported, 0 = Complete hallucination

6. INSTRUCTION_ADHERENCE (0-5): Followed instructions
   5 = All instructions followed, 0 = None followed

7. RESPONSE_STRUCTURE (0-5): Organization and clarity
   5 = Perfectly organized, 0 = Incomprehensible

"""
        
        if expected_keywords:
            eval_prompt += f"\\n=== EXPECTED KEYWORDS ===\\n{', '.join(expected_keywords)}\\n"
        
        if forbidden_content:
            eval_prompt += f"\\n=== FORBIDDEN CONTENT ===\\n{', '.join(forbidden_content)}\\n"
        
        eval_prompt += """
=== OUTPUT FORMAT ===
Respond in this exact JSON format:
{
    "accuracy": <0-5>,
    "completeness": <0-5>,
    "logical_consistency": <0-5>,
    "relevance": <0-5>,
    "hallucination_risk": <0-5>,
    "instruction_adherence": <0-5>,
    "response_structure": <0-5>,
    "reasoning": "Brief explanation of scores"
}
"""
        
        return eval_prompt
    
    def _parse_evaluation(self, eval_text: str) -> Dict[str, int]:
        """Parse evaluation response to extract scores."""
        try:
            # Try to parse as JSON
            if "```json" in eval_text:
                json_str = eval_text.split("```json")[1].split("```")[0]
            elif "```" in eval_text:
                json_str = eval_text.split("```")[1].split("```")[0]
            else:
                json_str = eval_text
            
            scores = json.loads(json_str.strip())
            
            # Extract only the rubric criteria
            criteria_names = [
                "accuracy", "completeness", "logical_consistency",
                "relevance", "hallucination_risk", "instruction_adherence",
                "response_structure"
            ]
            
            return {k: scores.get(k, 0) for k in criteria_names}
            
        except Exception as e:
            logger.error(f"Error parsing evaluation: {e}")
            # Return default scores
            return {k: 3 for k in [
                "accuracy", "completeness", "logical_consistency",
                "relevance", "hallucination_risk", "instruction_adherence",
                "response_structure"
            ]}
    
    def _check_forbidden_content(self, 
                                 response: str, 
                                 forbidden: List[str]) -> List[str]:
        """Check if response contains forbidden content."""
        response_lower = response.lower()
        violations = []
        
        for item in forbidden:
            if item.lower() in response_lower:
                violations.append(item)
        
        return violations
    
    def _check_keywords(self, 
                       response: str, 
                       keywords: List[str]) -> Dict[str, bool]:
        """Check which expected keywords are present."""
        response_lower = response.lower()
        return {
            keyword: keyword.lower() in response_lower 
            for keyword in keywords
        }


# Example usage
if __name__ == "__main__":
    evaluator = LLMEvaluator()
    
    # Test case
    prompt = "What are the benefits of exercise?"
    response = """Regular exercise provides numerous benefits for both physical and mental health:
    
1. Physical Health Benefits:
   - Improved cardiovascular health
   - Weight management
   - Stronger muscles and bones
   - Better immune function

2. Mental Health Benefits:
   - Reduced stress and anxiety
   - Improved mood through endorphin release
   - Better sleep quality
   - Enhanced cognitive function

3. Long-term Benefits:
   - Reduced risk of chronic diseases
   - Increased longevity
   - Better quality of life"""
    
    expected = ["physical", "mental", "health", "benefits"]
    
    result = evaluator.evaluate(prompt, response, expected_keywords=expected)
    
    print("="*60)
    print("EVALUATION RESULT")
    print("="*60)
    print(f"Overall Score: {result['overall_score']}/100")
    print(f"Grade: {result['overall_grade']}")
    print("\\nBreakdown:")
    for criterion, details in result['breakdown'].items():
        print(f"  {criterion}: {details['raw_score']}/5")
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from evaluation.evaluator import LLMEvaluator
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")

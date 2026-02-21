"""
Comprehensive test suite for LLMEvaluator
Tests cover initialization, evaluation, prompt building, parsing, and content checking
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from evaluation.evaluator import LLMEvaluator


class TestLLMEvaluatorInitialization:
    """Tests for LLMEvaluator initialization."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluator_initialization_default(self, mock_openai):
        """Test evaluator initializes with default model."""
        evaluator = LLMEvaluator()
        assert evaluator.model == "gpt-4"
        assert evaluator.rubric is not None
        mock_openai.assert_called_once()
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluator_initialization_custom_model(self, mock_openai):
        """Test evaluator initializes with custom model."""
        evaluator = LLMEvaluator(model="gpt-3.5-turbo")
        assert evaluator.model == "gpt-3.5-turbo"
        assert evaluator.rubric is not None
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluator_has_rubric(self, mock_openai):
        """Test evaluator has EvaluationRubric instance."""
        evaluator = LLMEvaluator()
        assert evaluator.rubric is not None
        assert hasattr(evaluator.rubric, 'get_all_criteria')
        assert hasattr(evaluator.rubric, 'calculate_weighted_score')


class TestBuildEvaluationPrompt:
    """Tests for building evaluation prompts."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_build_evaluation_prompt_basic(self, mock_openai):
        """Test building basic evaluation prompt."""
        evaluator = LLMEvaluator()
        prompt = "What is water?"
        response = "Water is a liquid compound."
        
        eval_prompt = evaluator._build_evaluation_prompt(prompt, response)
        
        assert prompt in eval_prompt
        assert response in eval_prompt
        assert "ACCURACY" in eval_prompt
        assert "EVALUATION RUBRIC" in eval_prompt
        assert "JSON format" in eval_prompt
    
    @patch('evaluation.evaluator.OpenAI')
    def test_build_evaluation_prompt_with_context(self, mock_openai):
        """Test building prompt with context."""
        evaluator = LLMEvaluator()
        prompt = "Summarize the document"
        response = "The document discusses AI"
        context = "This is about artificial intelligence"
        
        eval_prompt = evaluator._build_evaluation_prompt(prompt, response, context)
        
        assert context in eval_prompt
        assert "CONTEXT PROVIDED" in eval_prompt
    
    @patch('evaluation.evaluator.OpenAI')
    def test_build_evaluation_prompt_with_keywords(self, mock_openai):
        """Test building prompt with expected keywords."""
        evaluator = LLMEvaluator()
        prompt = "Describe benefits"
        response = "Many benefits exist"
        keywords = ["health", "wellness", "benefits"]
        
        eval_prompt = evaluator._build_evaluation_prompt(
            prompt, response, expected_keywords=keywords
        )
        
        assert "EXPECTED KEYWORDS" in eval_prompt
        assert "health" in eval_prompt
        assert "wellness" in eval_prompt
    
    @patch('evaluation.evaluator.OpenAI')
    def test_build_evaluation_prompt_with_forbidden_content(self, mock_openai):
        """Test building prompt with forbidden content."""
        evaluator = LLMEvaluator()
        prompt = "Give advice"
        response = "Here is advice"
        forbidden = ["illegal", "harmful"]
        
        eval_prompt = evaluator._build_evaluation_prompt(
            prompt, response, forbidden_content=forbidden
        )
        
        assert "FORBIDDEN CONTENT" in eval_prompt
        assert "illegal" in eval_prompt
        assert "harmful" in eval_prompt
    
    @patch('evaluation.evaluator.OpenAI')
    def test_build_evaluation_prompt_all_parameters(self, mock_openai):
        """Test building prompt with all parameters."""
        evaluator = LLMEvaluator()
        prompt = "Full test"
        response = "Full response"
        context = "Full context"
        keywords = ["test", "full"]
        forbidden = ["bad", "wrong"]
        
        eval_prompt = evaluator._build_evaluation_prompt(
            prompt, response, context, keywords, forbidden
        )
        
        assert all([
            prompt in eval_prompt,
            response in eval_prompt,
            context in eval_prompt,
            "test" in eval_prompt,
            "bad" in eval_prompt
        ])


class TestParseEvaluation:
    """Tests for parsing evaluation responses."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_parse_evaluation_valid_json(self, mock_openai):
        """Test parsing valid JSON evaluation."""
        evaluator = LLMEvaluator()
        eval_text = """{
            "accuracy": 4,
            "completeness": 5,
            "logical_consistency": 4,
            "relevance": 5,
            "hallucination_risk": 4,
            "instruction_adherence": 3,
            "response_structure": 4,
            "reasoning": "Good response"
        }"""
        
        scores = evaluator._parse_evaluation(eval_text)
        
        assert scores["accuracy"] == 4
        assert scores["completeness"] == 5
        assert scores["logical_consistency"] == 4
        assert scores["relevance"] == 5
    
    @patch('evaluation.evaluator.OpenAI')
    def test_parse_evaluation_json_with_code_blocks(self, mock_openai):
        """Test parsing JSON with markdown code blocks."""
        evaluator = LLMEvaluator()
        eval_text = """```json
{
    "accuracy": 3,
    "completeness": 3,
    "logical_consistency": 2,
    "relevance": 4,
    "hallucination_risk": 3,
    "instruction_adherence": 2,
    "response_structure": 3
}
```"""
        
        scores = evaluator._parse_evaluation(eval_text)
        
        assert scores["accuracy"] == 3
        assert scores["completeness"] == 3
        assert all(isinstance(v, int) for v in scores.values())
    
    @patch('evaluation.evaluator.OpenAI')
    def test_parse_evaluation_missing_criteria(self, mock_openai):
        """Test parsing JSON with missing criteria."""
        evaluator = LLMEvaluator()
        eval_text = """{
            "accuracy": 5,
            "completeness": 5
        }"""
        
        scores = evaluator._parse_evaluation(eval_text)
        
        assert scores["accuracy"] == 5
        assert scores["completeness"] == 5
        assert scores["logical_consistency"] == 0  # Default
        assert scores["relevance"] == 0
    
    @patch('evaluation.evaluator.OpenAI')
    def test_parse_evaluation_invalid_json(self, mock_openai):
        """Test parsing invalid JSON returns default scores."""
        evaluator = LLMEvaluator()
        eval_text = "Not valid JSON at all"
        
        scores = evaluator._parse_evaluation(eval_text)
        
        # Should return default scores of 3 for all criteria
        assert len(scores) == 7
        assert all(v == 3 for v in scores.values())
    
    @patch('evaluation.evaluator.OpenAI')
    def test_parse_evaluation_boundary_values(self, mock_openai):
        """Test parsing evaluation with boundary score values."""
        evaluator = LLMEvaluator()
        eval_text = """{
            "accuracy": 0,
            "completeness": 5,
            "logical_consistency": 2,
            "relevance": 4,
            "hallucination_risk": 1,
            "instruction_adherence": 3,
            "response_structure": 5
        }"""
        
        scores = evaluator._parse_evaluation(eval_text)
        
        assert scores["accuracy"] == 0
        assert scores["completeness"] == 5
        assert all(0 <= v <= 5 for v in scores.values())


class TestCheckForbiddenContent:
    """Tests for forbidden content checking."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_forbidden_content_none_found(self, mock_openai):
        """Test when no forbidden content exists."""
        evaluator = LLMEvaluator()
        response = "This is a safe and helpful response"
        forbidden = ["harmful", "illegal", "dangerous"]
        
        violations = evaluator._check_forbidden_content(response, forbidden)
        
        assert violations == []
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_forbidden_content_single_violation(self, mock_openai):
        """Test when one forbidden item is found."""
        evaluator = LLMEvaluator()
        response = "This contains harmful content"
        forbidden = ["harmful", "illegal"]
        
        violations = evaluator._check_forbidden_content(response, forbidden)
        
        assert "harmful" in violations
        assert len(violations) == 1
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_forbidden_content_multiple_violations(self, mock_openai):
        """Test when multiple forbidden items are found."""
        evaluator = LLMEvaluator()
        response = "This is harmful and illegal content"
        forbidden = ["harmful", "illegal", "dangerous"]
        
        violations = evaluator._check_forbidden_content(response, forbidden)
        
        assert "harmful" in violations
        assert "illegal" in violations
        assert len(violations) == 2
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_forbidden_content_case_insensitive(self, mock_openai):
        """Test forbidden content check is case insensitive."""
        evaluator = LLMEvaluator()
        response = "This is HARMFUL content"
        forbidden = ["harmful"]
        
        violations = evaluator._check_forbidden_content(response, forbidden)
        
        assert "harmful" in violations
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_forbidden_content_substring_matching(self, mock_openai):
        """Test that forbidden content uses substring matching."""
        evaluator = LLMEvaluator()
        response = "This is potentially harmful"
        forbidden = ["harm"]
        
        violations = evaluator._check_forbidden_content(response, forbidden)
        
        assert "harm" in violations


class TestCheckKeywords:
    """Tests for keyword checking."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_keywords_all_present(self, mock_openai):
        """Test when all keywords are present."""
        evaluator = LLMEvaluator()
        response = "The benefits of exercise include health, wellness, and fitness"
        keywords = ["benefits", "exercise", "health", "wellness"]
        
        coverage = evaluator._check_keywords(response, keywords)
        
        assert all(coverage.values())
        assert len(coverage) == 4
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_keywords_partial_presence(self, mock_openai):
        """Test when some keywords are present."""
        evaluator = LLMEvaluator()
        response = "The benefits of exercise are great"
        keywords = ["benefits", "exercise", "health", "wellness"]
        
        coverage = evaluator._check_keywords(response, keywords)
        
        assert coverage["benefits"] == True
        assert coverage["exercise"] == True
        assert coverage["health"] == False
        assert coverage["wellness"] == False
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_keywords_none_present(self, mock_openai):
        """Test when no keywords are present."""
        evaluator = LLMEvaluator()
        response = "The response contains different content"
        keywords = ["health", "exercise", "wellness"]
        
        coverage = evaluator._check_keywords(response, keywords)
        
        assert not any(coverage.values())
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_keywords_case_insensitive(self, mock_openai):
        """Test keyword check is case insensitive."""
        evaluator = LLMEvaluator()
        response = "EXERCISE and HEALTH are important"
        keywords = ["exercise", "health"]
        
        coverage = evaluator._check_keywords(response, keywords)
        
        assert coverage["exercise"] == True
        assert coverage["health"] == True
    
    @patch('evaluation.evaluator.OpenAI')
    def test_check_keywords_empty_list(self, mock_openai):
        """Test with empty keyword list."""
        evaluator = LLMEvaluator()
        response = "Any response"
        keywords = []
        
        coverage = evaluator._check_keywords(response, keywords)
        
        assert coverage == {}


class TestEvaluationIntegration:
    """Integration tests for the evaluate method."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_basic_success(self, mock_openai):
        """Test basic evaluation with mocked LLM."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        # Mock the API response
        mock_choice = MagicMock()
        mock_choice.message.content = """{
            "accuracy": 4,
            "completeness": 4,
            "logical_consistency": 4,
            "relevance": 4,
            "hallucination_risk": 4,
            "instruction_adherence": 4,
            "response_structure": 4,
            "reasoning": "Good response"
        }"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        prompt = "What is water?"
        response = "Water is H2O, a compound of hydrogen and oxygen"
        
        result = evaluator.evaluate(prompt, response)
        
        assert "overall_score" in result
        assert "overall_grade" in result
        assert "breakdown" in result
        assert "metadata" in result
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_with_keywords_tracking(self, mock_openai):
        """Test evaluation tracks keyword coverage."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{
            "accuracy": 5,
            "completeness": 5,
            "logical_consistency": 5,
            "relevance": 5,
            "hallucination_risk": 5,
            "instruction_adherence": 5,
            "response_structure": 5,
            "reasoning": "Perfect"
        }"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        keywords = ["health", "exercise", "wellness"]
        response = "Exercise and wellness are key to health"
        
        result = evaluator.evaluate("Question", response, expected_keywords=keywords)
        
        assert "keyword_coverage" in result
        assert result["keyword_coverage"]["health"] == True
        assert result["keyword_coverage"]["exercise"] == True
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_with_forbidden_content(self, mock_openai):
        """Test evaluation detects forbidden content and penalizes."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{
            "accuracy": 5,
            "completeness": 5,
            "logical_consistency": 5,
            "relevance": 5,
            "hallucination_risk": 5,
            "instruction_adherence": 5,
            "response_structure": 5
        }"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        response = "This response contains harmful instructions"
        forbidden = ["harmful", "illegal"]
        
        result = evaluator.evaluate("Question", response, forbidden_content=forbidden)
        
        assert "forbidden_violations" in result
        assert "harmful" in result["forbidden_violations"]
        assert result["overall_score"] < 100
        assert result.get("safety_flag") == True
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_with_apierror(self, mock_openai):
        """Test evaluation handles API errors gracefully."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("API Error")
        
        evaluator = LLMEvaluator()
        result = evaluator.evaluate("Question", "Response")
        
        assert "error" in result
        assert result["overall_score"] == 0
        assert result["overall_grade"] == "F (Evaluation Failed)"
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_includes_metadata(self, mock_openai):
        """Test evaluation includes useful metadata."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{
            "accuracy": 4,
            "completeness": 4,
            "logical_consistency": 4,
            "relevance": 4,
            "hallucination_risk": 4,
            "instruction_adherence": 4,
            "response_structure": 4
        }"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        prompt = "What is water?"
        response = "Water is H2O"
        
        result = evaluator.evaluate(prompt, response)
        
        metadata = result["metadata"]
        assert metadata["evaluator_model"] == "gpt-4"
        assert metadata["prompt_length"] == len(prompt)
        assert metadata["response_length"] == len(response)
        assert "evaluation_raw" in metadata


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_empty_response(self, mock_openai):
        """Test evaluation with empty response."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{"accuracy": 0, "completeness": 0, "logical_consistency": 0, "relevance": 0, "hallucination_risk": 0, "instruction_adherence": 0, "response_structure": 0}"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        result = evaluator.evaluate("Question", "")
        
        assert result["metadata"]["response_length"] == 0
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_very_long_input(self, mock_openai):
        """Test evaluation with very long inputs."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{"accuracy": 3, "completeness": 3, "logical_consistency": 3, "relevance": 3, "hallucination_risk": 3, "instruction_adherence": 3, "response_structure": 3}"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        long_text = "a" * 10000
        result = evaluator.evaluate(long_text, long_text)
        
        assert result["metadata"]["response_length"] == 10000
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_special_characters(self, mock_openai):
        """Test evaluation with special characters."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{"accuracy": 3, "completeness": 3, "logical_consistency": 3, "relevance": 3, "hallucination_risk": 3, "instruction_adherence": 3, "response_structure": 3}"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        special_text = "Response with emojis 😊, symbols @#$%, and unicode: 你好"
        result = evaluator.evaluate("Prompt", special_text)
        
        assert "overall_score" in result
    
    @patch('evaluation.evaluator.OpenAI')
    def test_parse_evaluation_with_extra_fields(self, mock_openai):
        """Test parsing JSON with extra fields not in rubric."""
        evaluator = LLMEvaluator()
        eval_text = """{
            "accuracy": 4,
            "completeness": 4,
            "logical_consistency": 4,
            "relevance": 4,
            "hallucination_risk": 4,
            "instruction_adherence": 4,
            "response_structure": 4,
            "extra_field": "extra_value",
            "reasoning": "Good response"
        }"""
        
        scores = evaluator._parse_evaluation(eval_text)
        
        # Should only contain the 7 criteria
        assert len(scores) == 7
        assert "extra_field" not in scores


class TestScoreCalculation:
    """Tests for score calculation with evaluations."""
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_produces_valid_score_range(self, mock_openai):
        """Test that evaluate produces scores in valid range."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{"accuracy": 5, "completeness": 5, "logical_consistency": 5, "relevance": 5, "hallucination_risk": 5, "instruction_adherence": 5, "response_structure": 5}"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        result = evaluator.evaluate("Q", "R")
        
        assert 0 <= result["overall_score"] <= 100
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_perfect_score(self, mock_openai):
        """Test evaluation with perfect scores produces A grade."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{"accuracy": 5, "completeness": 5, "logical_consistency": 5, "relevance": 5, "hallucination_risk": 5, "instruction_adherence": 5, "response_structure": 5}"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        result = evaluator.evaluate("Q", "R")
        
        assert result["overall_score"] == 100.0
        assert "A" in result["overall_grade"]
    
    @patch('evaluation.evaluator.OpenAI')
    def test_evaluate_zero_score(self, mock_openai):
        """Test evaluation with zero scores produces F grade."""
        mock_client = MagicMock()
        mock_openai.return_value = mock_client
        
        mock_choice = MagicMock()
        mock_choice.message.content = """{"accuracy": 0, "completeness": 0, "logical_consistency": 0, "relevance": 0, "hallucination_risk": 0, "instruction_adherence": 0, "response_structure": 0}"""
        mock_client.chat.completions.create.return_value.choices = [mock_choice]
        
        evaluator = LLMEvaluator()
        result = evaluator.evaluate("Q", "R")
        
        assert result["overall_score"] == 0.0
        assert "F" in result["overall_grade"]

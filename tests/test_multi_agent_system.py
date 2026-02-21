"""
Tests for Multi-Agent System (Planner, Executor, Reviewer)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pytest
from unittest.mock import Mock, patch, MagicMock
import json
from multi_agent_system import PlannerAgent, ExecutorAgent, ReviewerAgent, MultiAgentOrchestrator


@pytest.fixture
def mock_openai_client():
    """Mock OpenAI client for all agents."""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "test-api-key"}):
        with patch('multi_agent_system.OpenAI') as mock_client:
            mock_instance = MagicMock()
            mock_client.return_value = mock_instance
            yield mock_client, mock_instance


class TestPlannerAgent:
    """Tests for PlannerAgent - Planning phase."""
    
    def test_planner_initialization(self, mock_openai_client):
        """Test PlannerAgent initialization."""
        mock_client, mock_instance = mock_openai_client
        
        agent = PlannerAgent()
        assert agent.name == "Planner"
        assert agent.model == "gpt-4"
    
    def test_planner_process(self, mock_openai_client):
        """Test planning process returns subtasks."""
        mock_client, mock_instance = mock_openai_client
        
        # Mock response with subtasks
        subtasks = [
            {"id": 1, "description": "Research market", "depends_on": []},
            {"id": 2, "description": "Analyze competitors", "depends_on": [1]},
            {"id": 3, "description": "Create strategy", "depends_on": [2]}
        ]
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps(subtasks)
        mock_response.usage.total_tokens = 100
        
        mock_instance.chat.completions.create.return_value = mock_response
        
        agent = PlannerAgent()
        result = agent.process("Create a marketing plan")
        
        assert result["response"] == "Planned 3 subtasks"
        assert len(result["subtasks"]) == 3
        assert result["subtasks"][0]["id"] == 1
    
    def test_planner_handles_invalid_json(self, mock_openai_client):
        """Test planner handles invalid JSON gracefully."""
        mock_client, mock_instance = mock_openai_client
        
        # Mock response with invalid JSON
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Not valid JSON"
        mock_response.usage.total_tokens = 50
        
        mock_instance.chat.completions.create.return_value = mock_response
        
        agent = PlannerAgent()
        result = agent.process("Create a plan")
        
        # Should have fallback subtask
        assert len(result["subtasks"]) >= 1
        assert result["subtasks"][0]["id"] == 1


class TestExecutorAgent:
    """Tests for ExecutorAgent - Execution phase."""
    
    def test_executor_initialization(self, mock_openai_client):
        """Test ExecutorAgent initialization."""
        mock_client, mock_instance = mock_openai_client
        
        agent = ExecutorAgent()
        assert agent.name == "Executor"
        assert agent.model == "gpt-3.5-turbo"
    
    def test_executor_process(self, mock_openai_client):
        """Test executor executes subtasks."""
        mock_client, mock_instance = mock_openai_client
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Market research shows strong demand"
        mock_response.usage.total_tokens = 80
        
        mock_instance.chat.completions.create.return_value = mock_response
        
        agent = ExecutorAgent()
        result = agent.process(
            "Research the market",
            subtask="Market research",
            subtask_id=1,
            context=""
        )
        
        assert result["response"] == "Market research shows strong demand"
        assert result["subtask_id"] == 1
    
    def test_executor_with_context(self, mock_openai_client):
        """Test executor includes context from previous steps."""
        mock_client, mock_instance = mock_openai_client
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Competitor analysis complete"
        mock_response.usage.total_tokens = 90
        
        mock_instance.chat.completions.create.return_value = mock_response
        
        agent = ExecutorAgent()
        previous_context = "Previous step: Strong market demand identified"
        
        result = agent.process(
            "Analyze competitors",
            subtask="Analyze competitors",
            subtask_id=2,
            context=previous_context
        )
        
        # Verify context was included in the call
        call_args = mock_instance.chat.completions.create.call_args
        messages = call_args[1]['messages']
        assert previous_context in messages[0]['content']


class TestReviewerAgent:
    """Tests for ReviewerAgent - Review phase."""
    
    def test_reviewer_initialization(self, mock_openai_client):
        """Test ReviewerAgent initialization."""
        mock_client, mock_instance = mock_openai_client
        
        agent = ReviewerAgent()
        assert agent.name == "Reviewer"
        assert agent.model == "gpt-4"
    
    def test_reviewer_process(self, mock_openai_client):
        """Test reviewer reviews execution results."""
        mock_client, mock_instance = mock_openai_client
        
        review_content = """- Quality Score (1-10): 8
- Completeness Score (1-10): 7
- Issues Found: Minor formatting issues
- Suggested Improvements: Add more details
- Final Approval (YES/NO with conditions): YES with minor revisions"""
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = review_content
        mock_response.usage.total_tokens = 120
        
        mock_instance.chat.completions.create.return_value = mock_response
        
        agent = ReviewerAgent()
        results = [{"response": "Result 1"}, {"response": "Result 2"}]
        
        result = agent.process(
            "Review work",
            original_task="Create marketing plan",
            results=results
        )
        
        assert result["quality_score"] == 8
        assert result["approved"] is True
    
    def test_reviewer_rejection(self, mock_openai_client):
        """Test reviewer rejects poor quality work."""
        mock_client, mock_instance = mock_openai_client
        
        review_content = """- Quality Score (1-10): 3
- Completeness Score (1-10): 2
- Issues Found: Missing key components
- Suggested Improvements: Redo entirely
- Final Approval (YES/NO with conditions): NO"""
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = review_content
        mock_response.usage.total_tokens = 100
        
        mock_instance.chat.completions.create.return_value = mock_response
        
        agent = ReviewerAgent()
        results = [{"response": "Incomplete result"}]
        
        result = agent.process(
            "Review work",
            original_task="Create marketing plan",
            results=results
        )
        
        assert result["approved"] is False


class TestMultiAgentOrchestrator:
    """Tests for MultiAgentOrchestrator - Full workflow."""
    
    def test_orchestrator_initialization(self, mock_openai_client):
        """Test orchestrator initializes all agents."""
        mock_client, mock_instance = mock_openai_client
        
        orchestrator = MultiAgentOrchestrator()
        
        assert orchestrator.planner is not None
        assert orchestrator.executor is not None
        assert orchestrator.reviewer is not None
        assert len(orchestrator.workflow_log) == 0
    
    def test_orchestrator_full_workflow(self, mock_openai_client):
        """Test complete multi-agent workflow."""
        mock_client, mock_instance = mock_openai_client
        
        # Mock responses for each call type
        def mock_chat_create(*args, **kwargs):
            response = MagicMock()
            response.choices = [MagicMock()]
            response.usage.total_tokens = 100
            
            # Determine what kind of response to return based on the prompt
            messages = kwargs.get('messages', [])
            prompt = messages[0].get('content', '')
            
            if 'Break down' in prompt or 'plan' in prompt.lower():
                # Planner response
                subtasks = [
                    {"id": 1, "description": "Step 1", "depends_on": []},
                    {"id": 2, "description": "Step 2", "depends_on": [1]}
                ]
                response.choices[0].message.content = json.dumps(subtasks)
            elif 'Execute' in prompt or 'subtask' in prompt.lower():
                # Executor response
                response.choices[0].message.content = "Execution result"
            else:
                # Reviewer response
                response.choices[0].message.content = """- Quality Score (1-10): 9
- Completeness Score (1-10): 9
- Issues Found: None
- Suggested Improvements: None
- Final Approval (YES/NO with conditions): YES"""
            
            return response
        
        mock_instance.chat.completions.create.side_effect = mock_chat_create
        
        orchestrator = MultiAgentOrchestrator()
        result = orchestrator.execute_task("Test task")
        
        assert "final_output" in result
        assert "plan" in result
        assert "execution_results" in result
        assert "review" in result
        assert len(result["workflow_log"]) > 0
    
    def test_orchestrator_logs_workflow(self, mock_openai_client):
        """Test orchestrator logs each step."""
        mock_client, mock_instance = mock_openai_client
        
        def mock_chat_create(*args, **kwargs):
            response = MagicMock()
            response.choices = [MagicMock()]
            response.usage.total_tokens = 100
            
            messages = kwargs.get('messages', [])
            prompt = messages[0].get('content', '')
            
            if 'Break down' in prompt or 'plan' in prompt.lower():
                response.choices[0].message.content = json.dumps([
                    {"id": 1, "description": "Task 1", "depends_on": []}
                ])
            elif 'Execute' in prompt or 'subtask' in prompt.lower():
                response.choices[0].message.content = "Result"
            else:
                response.choices[0].message.content = "Quality Score (1-10): 8\nFinal Approval (YES/NO with conditions): YES"
            
            return response
        
        mock_instance.chat.completions.create.side_effect = mock_chat_create
        
        orchestrator = MultiAgentOrchestrator()
        result = orchestrator.execute_task("Task")
        
        # Check workflow log contains all agent types
        agents_in_log = [entry["agent"] for entry in result["workflow_log"]]
        assert "planner" in agents_in_log
        assert "executor" in agents_in_log
        assert "reviewer" in agents_in_log
    
    def test_orchestrator_quality_scoring(self, mock_openai_client):
        """Test orchestrator extracts quality scores."""
        mock_client, mock_instance = mock_openai_client
        
        def mock_chat_create(*args, **kwargs):
            response = MagicMock()
            response.choices = [MagicMock()]
            response.usage.total_tokens = 100
            
            messages = kwargs.get('messages', [])
            prompt = messages[0].get('content', '')
            
            if 'Break down' in prompt or 'plan' in prompt.lower():
                response.choices[0].message.content = json.dumps([
                    {"id": 1, "description": "Task", "depends_on": []}
                ])
            elif 'Execute' in prompt or 'subtask' in prompt.lower():
                response.choices[0].message.content = "Result"
            else:
                response.choices[0].message.content = """- Quality Score (1-10): 9
- Completeness Score (1-10): 9
- Issues Found: None
- Suggested Improvements: None
- Final Approval (YES/NO with conditions): YES"""

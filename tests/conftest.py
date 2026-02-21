"""pytest Configuration - Enterprise test setup"""
import pytest
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def sample_agent():
    """Fixture providing a configured test agent."""
    from agents.simple_agent import SimpleAgent
    return SimpleAgent()


@pytest.fixture
def test_documents():
    """Fixture providing test documents."""
    return [
        {"content": "Test document 1", "source": "test1.txt"},
        {"content": "Test document 2", "source": "test2.txt"}
    ]


@pytest.fixture
def evaluation_rubric():
    """Fixture providing evaluation rubric."""
    from evaluation.rubric import EvaluationRubric
    return EvaluationRubric()

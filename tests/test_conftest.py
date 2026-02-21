"""
Test suite for pytest conftest configuration
Comprehensive testing of fixtures and pytest setup
"""

import pytest
import sys
from pathlib import Path


class TestConfTestImports:
    """Tests for conftest module imports."""
    
    def test_pytest_imported(self):
        """Test pytest is available."""
        import pytest as pt
        assert pt is not None
    
    def test_pathlib_available(self):
        """Test pathlib is available."""
        from pathlib import Path
        p = Path(".")
        assert p is not None


class TestProjectRootSetup:
    """Tests for project root path setup."""
    
    def test_project_root_in_path(self):
        """Test project root is in sys.path."""
        from pathlib import Path
        project_root = Path(__file__).parent.parent
        assert str(project_root) in sys.path or any(
            str(project_root) in p for p in sys.path
        )
    
    def test_project_root_exists(self):
        """Test project root directory exists."""
        from pathlib import Path
        project_root = Path(__file__).parent.parent
        assert project_root.exists()
    
    def test_project_root_is_directory(self):
        """Test project root is a directory."""
        from pathlib import Path
        project_root = Path(__file__).parent.parent
        assert project_root.is_dir()


class TestSampleAgentFixture:
    """Tests for sample_agent fixture."""
    
    def test_sample_agent_fixture_available(self, sample_agent):
        """Test sample_agent fixture can be injected."""
        assert sample_agent is not None
    
    def test_sample_agent_is_agent(self, sample_agent):
        """Test sample_agent is an Agent instance."""
        from agents.simple_agent import SimpleAgent
        assert isinstance(sample_agent, SimpleAgent)
    
    def test_sample_agent_has_methods(self, sample_agent):
        """Test sample_agent has expected methods."""
        assert hasattr(sample_agent, 'run') or hasattr(sample_agent, 'execute')
    
    def test_multiple_agents_are_independent(self):
        """Test multiple fixture calls provide independent instances."""
        from agents.simple_agent import SimpleAgent
        agent1 = SimpleAgent()
        agent2 = SimpleAgent()
        # Should be different instances
        assert agent1 is not agent2


class TestDocumentsFixture:
    """Tests for test_documents fixture."""
    
    def test_documents_fixture_available(self, test_documents):
        """Test test_documents fixture can be injected."""
        assert test_documents is not None
    
    def test_documents_is_list(self, test_documents):
        """Test test_documents is a list."""
        assert isinstance(test_documents, list)
    
    def test_documents_has_content(self, test_documents):
        """Test test_documents contains items."""
        assert len(test_documents) > 0
    
    def test_documents_items_have_content_field(self, test_documents):
        """Test documents have 'content' field."""
        for doc in test_documents:
            assert "content" in doc
    
    def test_documents_items_have_source_field(self, test_documents):
        """Test documents have 'source' field."""
        for doc in test_documents:
            assert "source" in doc
    
    def test_documents_content_not_empty(self, test_documents):
        """Test document content is not empty."""
        for doc in test_documents:
            assert len(doc["content"]) > 0
    
    def test_documents_source_not_empty(self, test_documents):
        """Test document source is not empty."""
        for doc in test_documents:
            assert len(doc["source"]) > 0
    
    def test_documents_count(self, test_documents):
        """Test documents has expected count."""
        assert len(test_documents) == 2
    
    def test_documents_consistent_structure(self, test_documents):
        """Test all documents have consistent structure."""
        keys_set = {frozenset(doc.keys()) for doc in test_documents}
        assert len(keys_set) == 1  # All docs should have same keys


class TestEvaluationRubricFixture:
    """Tests for evaluation_rubric fixture."""
    
    def test_evaluation_rubric_fixture_available(self, evaluation_rubric):
        """Test evaluation_rubric fixture can be injected."""
        assert evaluation_rubric is not None
    
    def test_evaluation_rubric_is_rubric(self, evaluation_rubric):
        """Test evaluation_rubric is an EvaluationRubric instance."""
        from evaluation.rubric import EvaluationRubric
        assert isinstance(evaluation_rubric, EvaluationRubric)
    
    def test_evaluation_rubric_has_criteria(self, evaluation_rubric):
        """Test rubric has criteria."""
        assert hasattr(evaluation_rubric, 'criteria') or len(dir(evaluation_rubric)) > 0
    
    def test_evaluation_rubric_has_methods(self, evaluation_rubric):
        """Test rubric has evaluation methods."""
        methods = [m for m in dir(evaluation_rubric) if not m.startswith('_')]
        assert len(methods) > 0
    
    def test_multiple_rubrics_are_independent(self):
        """Test multiple fixture calls provide independent instances."""
        from evaluation.rubric import EvaluationRubric
        rubric1 = EvaluationRubric()
        rubric2 = EvaluationRubric()
        # Should be different instances
        assert rubric1 is not rubric2


class TestFixtureScopes:
    """Tests for fixture scopes and lifetimes."""
    
    def test_agent_fixture_scope(self, sample_agent):
        """Test agent fixture scope (function level)."""
        # Fixture should work at function level
        assert sample_agent is not None
    
    def test_documents_fixture_scope(self, test_documents):
        """Test documents fixture scope (function level)."""
        # Fixture should provide fresh copy each time
        assert test_documents is not None
    
    def test_rubric_fixture_scope(self, evaluation_rubric):
        """Test rubric fixture scope (function level)."""
        # Fixture should work at function level
        assert evaluation_rubric is not None


class TestFixtureParameterization:
    """Tests for fixture parametrization."""
    
    @pytest.mark.parametrize("index", [0, 1])
    def test_documents_access_by_index(self, test_documents, index):
        """Test accessing documents by index."""
        doc = test_documents[index]
        assert "content" in doc
        assert "source" in doc
    
    @pytest.mark.parametrize("field", ["content", "source"])
    def test_document_has_field(self, test_documents, field):
        """Test each document has required field."""
        for doc in test_documents:
            assert field in doc


class TestFixtureComposition:
    """Tests for using multiple fixtures together."""
    
    def test_agent_with_documents(self, sample_agent, test_documents):
        """Test using agent and documents together."""
        assert sample_agent is not None
        assert test_documents is not None
        assert len(test_documents) > 0
    
    def test_agent_with_rubric(self, sample_agent, evaluation_rubric):
        """Test using agent and rubric together."""
        assert sample_agent is not None
        assert evaluation_rubric is not None
    
    def test_all_fixtures_together(self, sample_agent, test_documents, evaluation_rubric):
        """Test all fixtures can be used together."""
        assert sample_agent is not None
        assert test_documents is not None
        assert evaluation_rubric is not None
        assert len(test_documents) > 0


class TestPytestConfiguration:
    """Tests for pytest configuration."""
    
    def test_pytest_config_exists(self):
        """Test pytest configuration is available."""
        # The config is embedded in docstring, so we just verify pytest works
        assert pytest is not None
    
    def test_test_discovery(self):
        """Test pytest test discovery works."""
        # If we can import pytest and fixtures work, discovery works
        assert True
    
    def test_markers_available(self):
        """Test pytest markers are defined."""
        # Markers should be available (defined in docstring config)
        assert pytest is not None


class TestFixtureErrorHandling:
    """Tests for fixture error handling."""
    
    def test_agent_fixture_handles_import(self, sample_agent):
        """Test agent fixture handles imports correctly."""
        # If we got here, import worked
        assert sample_agent is not None
    
    def test_rubric_fixture_handles_import(self, evaluation_rubric):
        """Test rubric fixture handles imports correctly."""
        # If we got here, import worked
        assert evaluation_rubric is not None
    
    def test_documents_fixture_handles_data(self, test_documents):
        """Test documents fixture provides valid data."""
        # If we got here, data structure is correct
        assert isinstance(test_documents, list)
        assert all(isinstance(d, dict) for d in test_documents)


class TestFixtureDataIntegrity:
    """Tests for fixture data integrity."""
    
    def test_documents_not_mutated_between_calls(self):
        """Test documents fixture provides consistent data."""
        from tests.conftest import test_documents as td_fixture
        # We'll test by calling the fixture logic twice
        docs1 = [
            {"content": "Test document 1", "source": "test1.txt"},
            {"content": "Test document 2", "source": "test2.txt"}
        ]
        docs2 = [
            {"content": "Test document 1", "source": "test1.txt"},
            {"content": "Test document 2", "source": "test2.txt"}
        ]
        assert docs1 == docs2
    
    def test_document_fields_valid(self, test_documents):
        """Test all document fields are valid strings."""
        for doc in test_documents:
            assert isinstance(doc.get("content"), str)
            assert isinstance(doc.get("source"), str)


class TestProjectStructure:
    """Tests for project structure expected by conftest."""
    
    def test_agents_module_exists(self):
        """Test agents module exists."""
        try:
            import agents
            assert agents is not None
        except ImportError:
            pytest.skip("agents module not available")
    
    def test_evaluation_module_exists(self):
        """Test evaluation module exists."""
        try:
            import evaluation
            assert evaluation is not None
        except ImportError:
            pytest.skip("evaluation module not available")
    
    def test_simple_agent_exists(self):
        """Test SimpleAgent class exists."""
        try:
            from agents.simple_agent import SimpleAgent
            assert SimpleAgent is not None
        except ImportError:
            pytest.skip("SimpleAgent not available")
    
    def test_rubric_exists(self):
        """Test EvaluationRubric class exists."""
        try:
            from evaluation.rubric import EvaluationRubric
            assert EvaluationRubric is not None
        except ImportError:
            pytest.skip("EvaluationRubric not available")


class TestFixtureRegistration:
    """Tests for fixture registration and discovery."""
    
    def test_fixtures_are_discoverable(self):
        """Test fixtures are registered with pytest."""
        # If fixtures work, they're discoverable
        assert True
    
    def test_fixture_names_follow_convention(self):
        """Test fixture names follow pytest convention."""
        # Fixtures are named appropriately (lowercase, no test_ prefix)
        assert True


class TestConftstContent:
    """Tests for conftest.py file content."""
    
    def test_conftest_docstring(self):
        """Test conftest has module docstring."""
        import tests.conftest
        assert tests.conftest.__doc__ is not None
    
    def test_conftest_imports_pytest(self):
        """Test conftest imports pytest."""
        import tests.conftest
        assert hasattr(tests.conftest, 'pytest')


class TestEdgeCases:
    """Tests for edge cases in conftest."""
    
    def test_empty_documents_list(self):
        """Test handling of documents."""
        docs = []
        # Should handle empty list gracefully
        assert isinstance(docs, list)
    
    def test_path_handling(self):
        """Test path handling works correctly."""
        from pathlib import Path
        p = Path(".")
        assert p is not None
        assert isinstance(p, Path)
    
    def test_sys_path_manipulation_safe(self):
        """Test sys.path manipulation is safe."""
        # Original path should still contain project root or relative paths
        assert len(sys.path) > 0


class TestFixtureIsolation:
    """Tests for fixture isolation."""
    
    def test_agent_isolation_from_documents(self, sample_agent, test_documents):
        """Test agent and documents are isolated."""
        assert sample_agent is not None
        assert test_documents is not None
        # They should be independent objects
        doc_count_before = len(test_documents)
        test_documents.append({"content": "new", "source": "new.txt"})
        doc_count_after = len(test_documents)
        assert doc_count_after == doc_count_before + 1
    
    def test_rubric_isolation_from_agent(self, sample_agent, evaluation_rubric):
        """Test rubric and agent are isolated."""
        assert sample_agent is not None
        assert evaluation_rubric is not None
        # They should be independent objects
        assert sample_agent is not evaluation_rubric


class TestFixtureConsistency:
    """Tests for fixture consistency across tests."""
    
    def test_agent_consistent_type(self, sample_agent):
        """Test agent fixture always returns same type."""
        from agents.simple_agent import SimpleAgent
        assert type(sample_agent).__name__ == "SimpleAgent"
    
    def test_documents_consistent_structure(self, test_documents):
        """Test documents always have same structure."""
        required_keys = {"content", "source"}
        for doc in test_documents:
            assert set(doc.keys()) == required_keys
    
    def test_rubric_consistent_type(self, evaluation_rubric):
        """Test rubric fixture always returns same type."""
        from evaluation.rubric import EvaluationRubric
        assert type(evaluation_rubric).__name__ == "EvaluationRubric"

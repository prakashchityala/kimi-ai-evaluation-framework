"""
Database Models Test Suite
Comprehensive testing for SQLAlchemy models
"""

import pytest
from datetime import datetime
from database.models import EvaluationResult, FailureLog, ResponseCache, Base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def test_db():
    """Create an in-memory SQLite database for testing."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()


class TestEvaluationResultModel:
    """Tests for EvaluationResult model."""
    
    def test_evaluation_result_creation(self, test_db):
        """Test creating an EvaluationResult."""
        result = EvaluationResult(
            id="test-1",
            model="gpt-4",
            prompt="What is AI?",
            response="AI is artificial intelligence.",
            overall_score=85.5,
            accuracy=4,
            completeness=4,
            logical_consistency=4,
            relevance=4,
            hallucination_risk=4,
            instruction_adherence=4,
            response_structure=4
        )
        test_db.add(result)
        test_db.commit()
        
        retrieved = test_db.query(EvaluationResult).filter_by(id="test-1").first()
        assert retrieved is not None
        assert retrieved.model == "gpt-4"
        assert retrieved.prompt == "What is AI?"
    
    def test_evaluation_result_score_storage(self, test_db):
        """Test storing evaluation scores."""
        result = EvaluationResult(
            id="test-2",
            model="gpt-3.5",
            prompt="Explain quantum computing",
            response="Quantum computing uses quantum bits...",
            overall_score=78.2,
            accuracy=3,
            completeness=3,
            logical_consistency=4,
            relevance=3,
            hallucination_risk=2,
            instruction_adherence=3,
            response_structure=3
        )
        test_db.add(result)
        test_db.commit()
        
        retrieved = test_db.query(EvaluationResult).filter_by(id="test-2").first()
        assert retrieved.overall_score == 78.2
        assert retrieved.accuracy == 3
        assert retrieved.completeness == 3
    
    def test_evaluation_result_timestamp(self, test_db):
        """Test automatic timestamp creation."""
        result = EvaluationResult(
            id="test-3",
            model="claude",
            prompt="Test",
            response="Test response",
            overall_score=90.0
        )
        test_db.add(result)
        test_db.commit()
        
        retrieved = test_db.query(EvaluationResult).filter_by(id="test-3").first()
        assert retrieved.timestamp is not None
        assert isinstance(retrieved.timestamp, datetime)
    
    def test_evaluation_result_metadata(self, test_db):
        """Test storing JSON metadata."""
        metadata = {"model_version": "1.0", "tags": ["test", "evaluation"]}
        result = EvaluationResult(
            id="test-4",
            model="gpt-4",
            prompt="Test prompt",
            response="Test response",
            overall_score=85.0,
            metadata_json=metadata
        )
        test_db.add(result)
        test_db.commit()
        
        retrieved = test_db.query(EvaluationResult).filter_by(id="test-4").first()
        assert retrieved.metadata_json == metadata
        assert retrieved.metadata_json["model_version"] == "1.0"
    
    def test_evaluation_result_multiple_entries(self, test_db):
        """Test storing multiple evaluation results."""
        for i in range(5):
            result = EvaluationResult(
                id=f"test-{i}",
                model=f"model-{i}",
                prompt=f"Prompt {i}",
                response=f"Response {i}",
                overall_score=80.0 + i
            )
            test_db.add(result)
        test_db.commit()
        
        results = test_db.query(EvaluationResult).all()
        assert len(results) == 5
    
    def test_evaluation_result_query_by_model(self, test_db):
        """Test querying results by model."""
        for i in range(3):
            result = EvaluationResult(
                id=f"gpt-4-{i}",
                model="gpt-4",
                prompt=f"Prompt {i}",
                response=f"Response {i}",
                overall_score=85.0
            )
            test_db.add(result)
        test_db.commit()
        
        gpt4_results = test_db.query(EvaluationResult).filter_by(model="gpt-4").all()
        assert len(gpt4_results) == 3
    
    def test_evaluation_result_score_range(self, test_db):
        """Test storing scores at different ranges."""
        scores = [0.0, 50.5, 100.0]
        for i, score in enumerate(scores):
            result = EvaluationResult(
                id=f"score-{i}",
                model="test",
                prompt="Test",
                response="Test",
                overall_score=score
            )
            test_db.add(result)
        test_db.commit()
        
        results = test_db.query(EvaluationResult).all()
        stored_scores = sorted([r.overall_score for r in results])
        assert stored_scores == scores
    
    def test_evaluation_result_integer_ratings(self, test_db):
        """Test storing integer rating values (1-5)."""
        result = EvaluationResult(
            id="rating-test",
            model="test",
            prompt="Test",
            response="Test",
            overall_score=75.0,
            accuracy=1,
            completeness=2,
            logical_consistency=3,
            relevance=4,
            hallucination_risk=5,
            instruction_adherence=1,
            response_structure=5
        )
        test_db.add(result)
        test_db.commit()
        
        retrieved = test_db.query(EvaluationResult).filter_by(id="rating-test").first()
        assert 1 <= retrieved.accuracy <= 5
        assert 1 <= retrieved.hallucination_risk <= 5


class TestFailureLogModel:
    """Tests for FailureLog model."""
    
    def test_failure_log_creation(self, test_db):
        """Test creating a FailureLog."""
        log = FailureLog(
            id="failure-1",
            pattern_type="hallucination",
            severity="high",
            description="Model hallucinated facts",
            prompt="What is the capital of Mars?",
            response="The capital of Mars is New Olympus.",
            resolution="Use vector database for fact checking"
        )
        test_db.add(log)
        test_db.commit()
        
        retrieved = test_db.query(FailureLog).filter_by(id="failure-1").first()
        assert retrieved is not None
        assert retrieved.pattern_type == "hallucination"
    
    def test_failure_log_severity_levels(self, test_db):
        """Test different severity levels."""
        severities = ["low", "medium", "high", "critical"]
        for i, severity in enumerate(severities):
            log = FailureLog(
                id=f"failure-severity-{i}",
                pattern_type="test",
                severity=severity,
                description="Test failure",
                prompt="Test",
                response="Test"
            )
            test_db.add(log)
        test_db.commit()
        
        logs = test_db.query(FailureLog).all()
        assert len(logs) == 4
    
    def test_failure_log_pattern_types(self, test_db):
        """Test different pattern types."""
        patterns = ["hallucination", "truncation", "instruction_ignore", "format_error"]
        for i, pattern in enumerate(patterns):
            log = FailureLog(
                id=f"failure-pattern-{i}",
                pattern_type=pattern,
                severity="medium",
                description=f"Pattern: {pattern}",
                prompt="Test",
                response="Test"
            )
            test_db.add(log)
        test_db.commit()
        
        logs = test_db.query(FailureLog).all()
        assert len(logs) == 4
        
        hallucination_logs = test_db.query(FailureLog).filter_by(pattern_type="hallucination").all()
        assert len(hallucination_logs) == 1
    
    def test_failure_log_timestamp(self, test_db):
        """Test automatic timestamp creation."""
        log = FailureLog(
            id="failure-timestamp",
            pattern_type="error",
            severity="high",
            description="Test",
            prompt="Test",
            response="Test"
        )
        test_db.add(log)
        test_db.commit()
        
        retrieved = test_db.query(FailureLog).filter_by(id="failure-timestamp").first()
        assert retrieved.timestamp is not None
        assert isinstance(retrieved.timestamp, datetime)
    
    def test_failure_log_resolution(self, test_db):
        """Test storing resolution information."""
        resolution_text = "Implement retry logic with temperature adjustment"
        log = FailureLog(
            id="failure-resolution",
            pattern_type="truncation",
            severity="medium",
            description="Response was truncated",
            prompt="Long prompt",
            response="Truncated...",
            resolution=resolution_text
        )
        test_db.add(log)
        test_db.commit()
        
        retrieved = test_db.query(FailureLog).filter_by(id="failure-resolution").first()
        assert retrieved.resolution == resolution_text
    
    def test_failure_log_long_text_fields(self, test_db):
        """Test storing large text content."""
        long_prompt = "Question: " + "X" * 1000
        long_response = "Answer: " + "Y" * 1000
        long_description = "Description: " + "Z" * 1000
        
        log = FailureLog(
            id="failure-long-text",
            pattern_type="test",
            severity="low",
            description=long_description,
            prompt=long_prompt,
            response=long_response
        )
        test_db.add(log)
        test_db.commit()
        
        retrieved = test_db.query(FailureLog).filter_by(id="failure-long-text").first()
        assert len(retrieved.prompt) > 1000
        assert len(retrieved.response) > 1000
    
    def test_failure_log_multiple_entries(self, test_db):
        """Test storing multiple failure logs."""
        for i in range(10):
            log = FailureLog(
                id=f"failure-multi-{i}",
                pattern_type=f"pattern-{i % 4}",
                severity=["low", "medium", "high"][i % 3],
                description=f"Failure {i}",
                prompt=f"Prompt {i}",
                response=f"Response {i}"
            )
            test_db.add(log)
        test_db.commit()
        
        logs = test_db.query(FailureLog).all()
        assert len(logs) == 10


class TestDatabaseOperations:
    """Tests for database operations."""
    
    def test_combined_query(self, test_db):
        """Test querying both models together."""
        # Add evaluation result
        result = EvaluationResult(
            id="combined-1",
            model="gpt-4",
            prompt="Test",
            response="Response",
            overall_score=85.0
        )
        test_db.add(result)
        
        # Add failure log
        log = FailureLog(
            id="combined-1",
            pattern_type="none",
            severity="low",
            description="No failures",
            prompt="Test",
            response="Response"
        )
        test_db.add(log)
        test_db.commit()
        
        results = test_db.query(EvaluationResult).all()
        logs = test_db.query(FailureLog).all()
        
        assert len(results) == 1
        assert len(logs) == 1
    
    def test_update_evaluation_result(self, test_db):
        """Test updating an existing evaluation result."""
        result = EvaluationResult(
            id="update-1",
            model="gpt-4",
            prompt="Test",
            response="Initial response",
            overall_score=75.0
        )
        test_db.add(result)
        test_db.commit()
        
        # Update the result
        retrieved = test_db.query(EvaluationResult).filter_by(id="update-1").first()
        retrieved.overall_score = 95.0
        retrieved.response = "Updated response"
        test_db.commit()
        
        updated = test_db.query(EvaluationResult).filter_by(id="update-1").first()
        assert updated.overall_score == 95.0
        assert updated.response == "Updated response"
    
    def test_delete_evaluation_result(self, test_db):
        """Test deleting an evaluation result."""
        result = EvaluationResult(
            id="delete-1",
            model="test",
            prompt="Test",
            response="Test",
            overall_score=50.0
        )
        test_db.add(result)
        test_db.commit()
        
        # Delete the result
        test_db.query(EvaluationResult).filter_by(id="delete-1").delete()
        test_db.commit()
        
        deleted = test_db.query(EvaluationResult).filter_by(id="delete-1").first()
        assert deleted is None
    
    def test_count_records(self, test_db):
        """Test counting records."""
        for i in range(5):
            result = EvaluationResult(
                id=f"count-{i}",
                model="test",
                prompt="Test",
                response="Test",
                overall_score=80.0
            )
            test_db.add(result)
        test_db.commit()
        
        count = test_db.query(EvaluationResult).count()
        assert count == 5


class TestModelValidation:
    """Tests for model field validation."""
    
    def test_evaluation_result_required_fields(self, test_db):
        """Test that required fields are handled."""
        result = EvaluationResult(
            id="validation-1",
            model="test",
            prompt="Test prompt",
            response="Test response"
        )
        test_db.add(result)
        test_db.commit()
        
        retrieved = test_db.query(EvaluationResult).filter_by(id="validation-1").first()
        assert retrieved.id == "validation-1"
        assert retrieved.model == "test"
    
    def test_failure_log_required_fields(self, test_db):
        """Test failure log required fields."""
        log = FailureLog(
            id="failure-validation",
            pattern_type="test",
            severity="low",
            description="Test failure"
        )
        test_db.add(log)
        test_db.commit()
        
        retrieved = test_db.query(FailureLog).filter_by(id="failure-validation").first()
        assert retrieved.id == "failure-validation"
        assert retrieved.pattern_type == "test"
    
    def test_null_optional_fields(self, test_db):
        """Test that optional fields can be null."""
        result = EvaluationResult(
            id="null-test",
            model="test",
            prompt="Test"
        )
        test_db.add(result)
        test_db.commit()
        
        retrieved = test_db.query(EvaluationResult).filter_by(id="null-test").first()
        assert retrieved.response is None
        assert retrieved.overall_score is None


class TestResponseCacheModel:
    """Tests for ResponseCache model."""
    
    def test_cache_entry_creation(self, test_db):
        """Test creating a cache entry."""
        cache = ResponseCache(
            id="cache-1",
            prompt_hash="hash123",
            prompt="What is AI?",
            response="AI is artificial intelligence.",
            model="gpt-4",
            ttl=3600
        )
        test_db.add(cache)
        test_db.commit()
        
        retrieved = test_db.query(ResponseCache).filter_by(id="cache-1").first()
        assert retrieved is not None
        assert retrieved.prompt_hash == "hash123"
        assert retrieved.response == "AI is artificial intelligence."
    
    def test_cache_ttl_storage(self, test_db):
        """Test storing cache TTL (time to live)."""
        ttl_values = [60, 300, 3600, 86400]  # 1 min, 5 min, 1 hour, 1 day
        for i, ttl in enumerate(ttl_values):
            cache = ResponseCache(
                id=f"cache-ttl-{i}",
                prompt_hash=f"hash-{i}",
                prompt="Test",
                response="Response",
                model="test",
                ttl=ttl
            )
            test_db.add(cache)
        test_db.commit()
        
        retrieved = test_db.query(ResponseCache).filter_by(id="cache-ttl-0").first()
        assert retrieved.ttl in ttl_values
    
    def test_cache_prompt_hash_indexing(self, test_db):
        """Test querying by prompt hash."""
        for i in range(5):
            cache = ResponseCache(
                id=f"cache-hash-{i}",
                prompt_hash="same-hash",
                prompt=f"Prompt {i}",
                response=f"Response {i}",
                model="test"
            )
            test_db.add(cache)
        test_db.commit()
        
        cached = test_db.query(ResponseCache).filter_by(prompt_hash="same-hash").all()
        assert len(cached) == 5
    
    def test_cache_model_filtering(self, test_db):
        """Test filtering cache by model."""
        models = ["gpt-4", "gpt-3.5", "claude", "llama"]
        for i, model in enumerate(models):
            cache = ResponseCache(
                id=f"cache-model-{i}",
                prompt_hash=f"hash-{i}",
                prompt="Test",
                response="Response",
                model=model
            )
            test_db.add(cache)
        test_db.commit()
        
        gpt4_cache = test_db.query(ResponseCache).filter_by(model="gpt-4").first()
        assert gpt4_cache is not None
        assert gpt4_cache.model == "gpt-4"
    
    def test_cache_timestamp(self, test_db):
        """Test automatic cache timestamp."""
        cache = ResponseCache(
            id="cache-timestamp",
            prompt_hash="hash",
            prompt="Test",
            response="Response",
            model="test"
        )
        test_db.add(cache)
        test_db.commit()
        
        retrieved = test_db.query(ResponseCache).filter_by(id="cache-timestamp").first()
        assert retrieved.timestamp is not None
        assert isinstance(retrieved.timestamp, datetime)
    
    def test_cache_multiple_entries(self, test_db):
        """Test storing multiple cache entries."""
        for i in range(10):
            cache = ResponseCache(
                id=f"cache-multi-{i}",
                prompt_hash=f"hash-{i}",
                prompt=f"Prompt {i}",
                response=f"Response {i}",
                model=f"model-{i % 3}",
                ttl=3600
            )
            test_db.add(cache)
        test_db.commit()
        
        caches = test_db.query(ResponseCache).all()
        assert len(caches) == 10
    
    def test_cache_long_content(self, test_db):
        """Test caching long prompts and responses."""
        long_prompt = "Question: " + "X" * 5000
        long_response = "Answer: " + "Y" * 5000
        
        cache = ResponseCache(
            id="cache-long",
            prompt_hash="long-hash",
            prompt=long_prompt,
            response=long_response,
            model="gpt-4"
        )
        test_db.add(cache)
        test_db.commit()
        
        retrieved = test_db.query(ResponseCache).filter_by(id="cache-long").first()
        assert len(retrieved.prompt) > 5000
        assert len(retrieved.response) > 5000
    
    def test_cache_update(self, test_db):
        """Test updating cache entries."""
        cache = ResponseCache(
            id="cache-update",
            prompt_hash="hash",
            prompt="Original",
            response="Original response",
            model="gpt-4",
            ttl=3600
        )
        test_db.add(cache)
        test_db.commit()
        
        retrieved = test_db.query(ResponseCache).filter_by(id="cache-update").first()
        retrieved.response = "Updated response"
        retrieved.ttl = 7200
        test_db.commit()
        
        updated = test_db.query(ResponseCache).filter_by(id="cache-update").first()
        assert updated.response == "Updated response"
        assert updated.ttl == 7200
    
    def test_cache_delete(self, test_db):
        """Test deleting cache entries."""
        cache = ResponseCache(
            id="cache-delete",
            prompt_hash="hash",
            prompt="Test",
            response="Response",
            model="test"
        )
        test_db.add(cache)
        test_db.commit()
        
        test_db.query(ResponseCache).filter_by(id="cache-delete").delete()
        test_db.commit()
        
        deleted = test_db.query(ResponseCache).filter_by(id="cache-delete").first()
        assert deleted is None

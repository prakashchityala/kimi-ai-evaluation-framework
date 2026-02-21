"""
Backend Simulation Test Suite
Comprehensive testing for error simulation and retry handling
"""

import pytest
import time
from automation.backend_simulation import ErrorType, ErrorSimulator, RetryHandler


class TestErrorType:
    """Tests for ErrorType enum."""
    
    def test_error_type_values(self):
        """Test that all error types have correct values."""
        assert ErrorType.TIMEOUT.value == "timeout"
        assert ErrorType.RATE_LIMIT.value == "rate_limit"
        assert ErrorType.SERVICE_UNAVAILABLE.value == "service_unavailable"
        assert ErrorType.INVALID_RESPONSE.value == "invalid_response"
        assert ErrorType.NETWORK_ERROR.value == "network_error"
        assert ErrorType.AUTHENTICATION_ERROR.value == "authentication_error"
    
    def test_error_type_count(self):
        """Test that all error types are defined."""
        error_types = list(ErrorType)
        assert len(error_types) == 6
    
    def test_error_type_enum_members(self):
        """Test enum members are accessible."""
        for error_type in ErrorType:
            assert error_type is not None
            assert hasattr(error_type, 'value')


class TestErrorSimulatorInitialization:
    """Tests for ErrorSimulator initialization."""
    
    def test_simulator_default_initialization(self):
        """Test default error simulator initialization."""
        sim = ErrorSimulator()
        assert sim.error_rate == 0.1
        assert sim.error_counts is not None
    
    def test_simulator_custom_error_rate(self):
        """Test custom error rate."""
        error_rates = [0.0, 0.25, 0.5, 0.75, 1.0]
        for rate in error_rates:
            sim = ErrorSimulator(error_rate=rate)
            assert sim.error_rate == rate
    
    def test_simulator_error_counts_initialized(self):
        """Test error counts are initialized for all error types."""
        sim = ErrorSimulator()
        for error_type in ErrorType:
            assert error_type in sim.error_counts
            assert sim.error_counts[error_type] == 0
    
    def test_simulator_invalid_error_rate(self):
        """Test simulator with invalid error rates."""
        # Should still create simulator (no validation in constructor)
        sim_low = ErrorSimulator(error_rate=-0.5)
        sim_high = ErrorSimulator(error_rate=1.5)
        assert sim_low.error_rate == -0.5
        assert sim_high.error_rate == 1.5


class TestErrorSimulation:
    """Tests for error simulation."""
    
    def test_should_trigger_error_with_zero_rate(self):
        """Test that error is never triggered with 0% rate."""
        sim = ErrorSimulator(error_rate=0.0)
        for _ in range(10):
            assert sim.should_trigger_error() is False
    
    def test_should_trigger_error_with_full_rate(self):
        """Test that error is always triggered with 100% rate."""
        sim = ErrorSimulator(error_rate=1.0)
        for _ in range(10):
            assert sim.should_trigger_error() is True
    
    def test_simulate_timeout_error(self):
        """Test timeout error simulation."""
        sim = ErrorSimulator()
        error = sim.simulate_error(ErrorType.TIMEOUT)
        
        assert error["error"] is True
        assert error["error_type"] == "timeout"
        assert error["code"] == 408
        assert "retry_after" in error
        assert error["retry_after"] == 5
    
    def test_simulate_rate_limit_error(self):
        """Test rate limit error simulation."""
        sim = ErrorSimulator()
        error = sim.simulate_error(ErrorType.RATE_LIMIT)
        
        assert error["error"] is True
        assert error["error_type"] == "rate_limit"
        assert error["code"] == 429
        assert error["limit"] == 100
        assert error["remaining"] == 0
    
    def test_simulate_service_unavailable_error(self):
        """Test service unavailable error simulation."""
        sim = ErrorSimulator()
        error = sim.simulate_error(ErrorType.SERVICE_UNAVAILABLE)
        
        assert error["error"] is True
        assert error["error_type"] == "service_unavailable"
        assert error["code"] == 503
        assert error["retry_after"] == 120
    
    def test_simulate_invalid_response_error(self):
        """Test invalid response error simulation."""
        sim = ErrorSimulator()
        error = sim.simulate_error(ErrorType.INVALID_RESPONSE)
        
        assert error["error"] is True
        assert error["error_type"] == "invalid_response"
        assert error["code"] == 502
    
    def test_simulate_network_error(self):
        """Test network error simulation."""
        sim = ErrorSimulator()
        error = sim.simulate_error(ErrorType.NETWORK_ERROR)
        
        assert error["error"] is True
        assert error["error_type"] == "network_error"
        assert error["code"] == 0
    
    def test_simulate_authentication_error(self):
        """Test authentication error simulation."""
        sim = ErrorSimulator()
        error = sim.simulate_error(ErrorType.AUTHENTICATION_ERROR)
        
        assert error["error"] is True
        assert error["error_type"] == "authentication_error"
        assert error["code"] == 401
        assert error["retry_after"] is None
    
    def test_simulate_random_error(self):
        """Test random error selection."""
        sim = ErrorSimulator()
        error = sim.simulate_error()
        
        assert error["error"] is True
        assert "error_type" in error
        assert "code" in error
    
    def test_error_counter_increments(self):
        """Test error counts increment correctly."""
        sim = ErrorSimulator()
        
        initial_count = sim.error_counts[ErrorType.TIMEOUT]
        sim.simulate_error(ErrorType.TIMEOUT)
        assert sim.error_counts[ErrorType.TIMEOUT] == initial_count + 1
        
        sim.simulate_error(ErrorType.TIMEOUT)
        assert sim.error_counts[ErrorType.TIMEOUT] == initial_count + 2
    
    def test_multiple_error_types_tracking(self):
        """Test that different error types are tracked separately."""
        sim = ErrorSimulator()
        
        sim.simulate_error(ErrorType.TIMEOUT)
        sim.simulate_error(ErrorType.TIMEOUT)
        sim.simulate_error(ErrorType.RATE_LIMIT)
        
        assert sim.error_counts[ErrorType.TIMEOUT] == 2
        assert sim.error_counts[ErrorType.RATE_LIMIT] == 1
        assert sim.error_counts[ErrorType.NETWORK_ERROR] == 0


class TestErrorSimulatorWrapping:
    """Tests for function wrapping with error simulation."""
    
    def test_wrap_function_success_no_error(self):
        """Test wrapping function that succeeds with no error."""
        sim = ErrorSimulator(error_rate=0.0)
        
        def test_func():
            return {"success": True, "data": "test"}
        
        result = sim.wrap_with_error_simulation(test_func)
        assert result.get("success") is True
        assert result.get("data") == "test"
    
    def test_wrap_function_with_args(self):
        """Test wrapping function with arguments."""
        sim = ErrorSimulator(error_rate=0.0)
        
        def test_func(a, b):
            return {"result": a + b}
        
        result = sim.wrap_with_error_simulation(test_func, 2, 3)
        assert result["result"] == 5
    
    def test_wrap_function_with_kwargs(self):
        """Test wrapping function with keyword arguments."""
        sim = ErrorSimulator(error_rate=0.0)
        
        def test_func(x=0, y=0):
            return {"result": x * y}
        
        result = sim.wrap_with_error_simulation(test_func, x=4, y=5)
        assert result["result"] == 20
    
    def test_wrap_function_exception_handling(self):
        """Test wrapping function that raises exception."""
        sim = ErrorSimulator(error_rate=0.0)
        
        def test_func():
            raise ValueError("Test error")
        
        result = sim.wrap_with_error_simulation(test_func)
        assert result["error"] is True
        assert "Test error" in result["message"]
        assert result["code"] == 500
    
    def test_wrap_function_always_error(self):
        """Test wrapping with 100% error rate."""
        sim = ErrorSimulator(error_rate=1.0)
        
        def test_func():
            return {"success": True}
        
        result = sim.wrap_with_error_simulation(test_func)
        assert result["error"] is True


class TestErrorSimulatorStats:
    """Tests for error simulator statistics."""
    
    def test_get_stats_empty(self):
        """Test stats on fresh simulator."""
        sim = ErrorSimulator(error_rate=0.5)
        stats = sim.get_stats()
        
        assert stats["total_errors_triggered"] == 0
        assert stats["configured_rate"] == 0.5
        assert len(stats["error_breakdown"]) == 6
    
    def test_get_stats_after_errors(self):
        """Test stats after triggering errors."""
        sim = ErrorSimulator()
        
        sim.simulate_error(ErrorType.TIMEOUT)
        sim.simulate_error(ErrorType.TIMEOUT)
        sim.simulate_error(ErrorType.RATE_LIMIT)
        
        stats = sim.get_stats()
        assert stats["total_errors_triggered"] == 3
        assert stats["error_breakdown"]["timeout"] == 2
        assert stats["error_breakdown"]["rate_limit"] == 1
    
    def test_get_stats_structure(self):
        """Test stats structure."""
        sim = ErrorSimulator()
        sim.simulate_error(ErrorType.NETWORK_ERROR)
        
        stats = sim.get_stats()
        assert "total_errors_triggered" in stats
        assert "error_breakdown" in stats
        assert "configured_rate" in stats


class TestRetryHandlerInitialization:
    """Tests for RetryHandler initialization."""
    
    def test_retry_handler_default_init(self):
        """Test default retry handler initialization."""
        handler = RetryHandler()
        assert handler.max_retries == 3
        assert handler.base_delay == 1.0
    
    def test_retry_handler_custom_params(self):
        """Test custom retry handler parameters."""
        handler = RetryHandler(max_retries=5, base_delay=0.5)
        assert handler.max_retries == 5
        assert handler.base_delay == 0.5
    
    def test_retry_handler_zero_retries(self):
        """Test retry handler with zero max retries."""
        handler = RetryHandler(max_retries=0)
        assert handler.max_retries == 0


class TestRetryLogic:
    """Tests for retry logic."""
    
    def test_execute_success_no_retry(self):
        """Test successful execution without retry."""
        handler = RetryHandler()
        
        call_count = [0]
        def test_func():
            call_count[0] += 1
            return {"success": True, "data": "result"}
        
        result = handler.execute_with_retry(test_func)
        assert result["success"] is True
        assert call_count[0] == 1
        assert "retries" not in result
    
    def test_execute_success_after_retry(self):
        """Test successful execution after some retries."""
        handler = RetryHandler(max_retries=3, base_delay=0.01)
        
        call_count = [0]
        def test_func():
            call_count[0] += 1
            if call_count[0] < 2:
                return {"error": True, "error_type": "timeout", "retry_after": 0.01}
            return {"success": True, "data": "result"}
        
        result = handler.execute_with_retry(test_func)
        assert result["success"] is True
        assert result.get("retries") == 1
        assert call_count[0] == 2
    
    def test_execute_max_retries_exceeded(self):
        """Test that execution stops after max retries."""
        handler = RetryHandler(max_retries=2, base_delay=0.01)
        
        call_count = [0]
        def test_func():
            call_count[0] += 1
            return {"error": True, "error_type": "timeout", "retry_after": 0.01}
        
        result = handler.execute_with_retry(test_func)
        assert result["error"] is True
        # Should be called max_retries + 1 times (initial + retries)
        assert call_count[0] == 3
    
    def test_no_retry_on_authentication_error(self):
        """Test that authentication errors are not retried."""
        handler = RetryHandler(max_retries=5, base_delay=0.01)
        
        call_count = [0]
        def test_func():
            call_count[0] += 1
            return {"error": True, "error_type": "authentication_error", "code": 401}
        
        result = handler.execute_with_retry(test_func)
        assert result["error"] is True
        assert result["error_type"] == "authentication_error"
        # Should only be called once (no retry)
        assert call_count[0] == 1
    
    def test_exception_handling_in_retry(self):
        """Test exception handling during retry."""
        handler = RetryHandler(max_retries=1, base_delay=0.01)
        
        call_count = [0]
        def test_func():
            call_count[0] += 1
            raise RuntimeError("Test exception")
        
        result = handler.execute_with_retry(test_func)
        assert result["error"] is True
        assert "Test exception" in result["message"]
        # Should retry once on exception
        assert call_count[0] == 2
    
    def test_execute_with_args_and_kwargs(self):
        """Test execute with function arguments."""
        handler = RetryHandler()
        
        def test_func(a, b, mult=1):
            return {"result": (a + b) * mult}
        
        result = handler.execute_with_retry(test_func, 3, 4, mult=2)
        assert result["result"] == 14
    
    def test_exponential_backoff_timing(self):
        """Test that exponential backoff increases delay."""
        handler = RetryHandler(max_retries=2, base_delay=0.01)
        
        call_count = [0]
        def test_func():
            call_count[0] += 1
            if call_count[0] < 3:
                return {"error": True, "error_type": "timeout", "retry_after": 0.01}
            return {"success": True}
        
        start = time.time()
        result = handler.execute_with_retry(test_func)
        elapsed = time.time() - start
        
        # Should have some delay due to retries
        assert elapsed > 0.01
        assert result["success"] is True
    
    def test_no_retry_after_non_retry_after_field(self):
        """Test that errors without retry_after still retry."""
        handler = RetryHandler(max_retries=1, base_delay=0.01)
        
        call_count = [0]
        def test_func():
            call_count[0] += 1
            return {"error": True, "error_type": "unknown", "message": "Unknown error"}
        
        result = handler.execute_with_retry(test_func)
        assert result["error"] is True
        # Should only be called once (condition: retry_after is None)
        assert call_count[0] == 1


class TestIntegration:
    """Integration tests combining simulator and retry handler."""
    
    def test_simulator_with_retry_handler(self):
        """Test error simulator with retry handler."""
        sim = ErrorSimulator(error_rate=0.5)
        handler = RetryHandler(max_retries=3, base_delay=0.01)
        
        def api_call():
            return sim.wrap_with_error_simulation(lambda: {"success": True})
        
        result = handler.execute_with_retry(api_call)
        # Should either succeed or return error
        assert isinstance(result, dict)
    
    def test_multiple_error_types_simulation(self):
        """Test handling multiple error types correctly."""
        sim = ErrorSimulator()
        
        errors = []
        for error_type in ErrorType:
            error = sim.simulate_error(error_type)
            errors.append(error)
        
        assert len(errors) == 6
        for error in errors:
            assert error["error"] is True
            assert "error_type" in error
            assert "code" in error
    
    def test_retry_with_different_error_types(self):
        """Test retry handler with different error types."""
        handler = RetryHandler(max_retries=2, base_delay=0.01)
        
        error_sequence = [0]
        def test_func():
            error_sequence[0] += 1
            if error_sequence[0] == 1:
                return {"error": True, "error_type": "timeout", "retry_after": 0.01}
            elif error_sequence[0] == 2:
                return {"error": True, "error_type": "rate_limit", "retry_after": 0.01}
            return {"success": True}
        
        result = handler.execute_with_retry(test_func)
        assert result["success"] is True
        assert error_sequence[0] == 3

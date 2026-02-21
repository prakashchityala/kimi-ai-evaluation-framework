"""
Comprehensive test suite for ReasoningTrace workflow tracking
Tests cover step management, validation, reporting, and edge cases
"""

import pytest
from datetime import datetime, timedelta
from time import sleep
from workflows.reasoning_trace import ReasoningTrace, ReasoningStep, StepStatus


class TestStepStatusEnum:
    """Tests for StepStatus enumeration."""
    
    def test_step_status_values(self):
        """Test all StepStatus enum values exist."""
        assert StepStatus.PENDING.value == "pending"
        assert StepStatus.IN_PROGRESS.value == "in_progress"
        assert StepStatus.COMPLETED.value == "completed"
        assert StepStatus.FAILED.value == "failed"
        assert StepStatus.SKIPPED.value == "skipped"
    
    def test_step_status_count(self):
        """Test correct number of status types."""
        statuses = [e for e in StepStatus]
        assert len(statuses) == 5


class TestReasoningStepDataclass:
    """Tests for ReasoningStep dataclass."""
    
    def test_reasoning_step_creation(self):
        """Test creating a ReasoningStep."""
        step = ReasoningStep(
            step_number=1,
            description="Test step",
            input_data="Input data",
            output_data="Output data",
            reasoning="Test reasoning",
            status=StepStatus.COMPLETED
        )
        
        assert step.step_number == 1
        assert step.description == "Test step"
        assert step.input_data == "Input data"
        assert step.output_data == "Output data"
        assert step.reasoning == "Test reasoning"
        assert step.status == StepStatus.COMPLETED
    
    def test_reasoning_step_has_timestamp(self):
        """Test that ReasoningStep automatically gets timestamp."""
        step = ReasoningStep(
            step_number=1,
            description="Test",
            input_data="In",
            output_data="Out",
            reasoning="",
            status=StepStatus.COMPLETED
        )
        
        assert step.timestamp is not None
        # Should be ISO format
        assert "T" in step.timestamp
    
    def test_reasoning_step_metadata_defaults_empty(self):
        """Test that metadata defaults to empty dict."""
        step = ReasoningStep(
            step_number=1,
            description="Test",
            input_data="In",
            output_data="Out",
            reasoning="",
            status=StepStatus.COMPLETED
        )
        
        assert step.metadata == {}
    
    def test_reasoning_step_errors_defaults_empty(self):
        """Test that errors defaults to empty list."""
        step = ReasoningStep(
            step_number=1,
            description="Test",
            input_data="In",
            output_data="Out",
            reasoning="",
            status=StepStatus.COMPLETED
        )
        
        assert step.errors == []


class TestReasoningTraceInitialization:
    """Tests for ReasoningTrace initialization."""
    
    def test_trace_initialization(self):
        """Test creating a ReasoningTrace."""
        trace = ReasoningTrace("Test Workflow")
        
        assert trace.workflow_name == "Test Workflow"
        assert trace.steps == []
        assert trace.status == "running"
        assert trace.start_time is not None
        assert trace.end_time is None
    
    def test_trace_start_time_set(self):
        """Test that start_time is set on initialization."""
        before = datetime.now()
        trace = ReasoningTrace("Test")
        after = datetime.now()
        
        assert before <= trace.start_time <= after
    
    def test_multiple_traces_independent(self):
        """Test that multiple traces are independent."""
        trace1 = ReasoningTrace("Workflow 1")
        trace2 = ReasoningTrace("Workflow 2")
        
        trace1.add_step("Step 1", "Input 1", "Output 1")
        
        assert len(trace1.steps) == 1
        assert len(trace2.steps) == 0


class TestAddingSteps:
    """Tests for adding steps to trace."""
    
    def test_add_single_step(self):
        """Test adding a single step."""
        trace = ReasoningTrace("Test")
        step = trace.add_step(
            description="Step 1",
            input_data="Input",
            output_data="Output"
        )
        
        assert len(trace.steps) == 1
        assert step.step_number == 1
        assert step.description == "Step 1"
    
    def test_add_multiple_steps(self):
        """Test adding multiple steps."""
        trace = ReasoningTrace("Test")
        
        for i in range(5):
            trace.add_step(
                description=f"Step {i+1}",
                input_data=f"Input {i+1}",
                output_data=f"Output {i+1}"
            )
        
        assert len(trace.steps) == 5
        # Steps should be numbered correctly
        for i, step in enumerate(trace.steps):
            assert step.step_number == i + 1
    
    def test_add_step_with_reasoning(self):
        """Test adding step with reasoning."""
        trace = ReasoningTrace("Test")
        step = trace.add_step(
            description="Classify",
            input_data="Data",
            output_data="Classification",
            reasoning="Based on pattern matching"
        )
        
        assert step.reasoning == "Based on pattern matching"
    
    def test_add_step_with_metadata(self):
        """Test adding step with metadata."""
        trace = ReasoningTrace("Test")
        metadata = {"confidence": 0.95, "source": "model-v2"}
        step = trace.add_step(
            description="Step",
            input_data="In",
            output_data="Out",
            metadata=metadata
        )
        
        assert step.metadata == metadata
    
    def test_add_step_with_different_status(self):
        """Test adding step with different status."""
        trace = ReasoningTrace("Test")
        
        step_completed = trace.add_step(
            description="Completed",
            input_data="In",
            output_data="Out",
            status=StepStatus.COMPLETED
        )
        
        step_pending = trace.add_step(
            description="Pending",
            input_data="In",
            output_data="Out",
            status=StepStatus.PENDING
        )
        
        assert step_completed.status == StepStatus.COMPLETED
        assert step_pending.status == StepStatus.PENDING


class TestErrorHandling:
    """Tests for error handling."""
    
    def test_add_error_to_step(self):
        """Test adding error to a step."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        
        trace.add_error(1, "Processing failed")
        
        assert len(trace.steps[0].errors) == 1
        assert "Processing failed" in trace.steps[0].errors
    
    def test_add_multiple_errors(self):
        """Test adding multiple errors to same step."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        
        trace.add_error(1, "Error 1")
        trace.add_error(1, "Error 2")
        trace.add_error(1, "Error 3")
        
        assert len(trace.steps[0].errors) == 3
    
    def test_add_error_changes_status(self):
        """Test that adding error changes step status to FAILED."""
        trace = ReasoningTrace("Test")
        step = trace.add_step("Step 1", "In", "Out", status=StepStatus.COMPLETED)
        
        assert step.status == StepStatus.COMPLETED
        
        trace.add_error(1, "Something went wrong")
        
        assert trace.steps[0].status == StepStatus.FAILED
    
    def test_add_error_to_nonexistent_step(self):
        """Test adding error to nonexistent step does nothing."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        
        # Should not raise error
        trace.add_error(99, "Error")


class TestFinalization:
    """Tests for workflow finalization."""
    
    def test_finalize_workflow(self):
        """Test finalizing workflow."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        
        assert trace.status == "running"
        assert trace.end_time is None
        
        trace.finalize()
        
        assert trace.status == "completed"
        assert trace.end_time is not None
    
    def test_finalize_with_status(self):
        """Test finalizing with custom status."""
        trace = ReasoningTrace("Test")
        trace.finalize(status="failed")
        
        assert trace.status == "failed"
    
    def test_finalize_end_time_set(self):
        """Test that end_time is set after finalize."""
        trace = ReasoningTrace("Test")
        before = datetime.now()
        trace.finalize()
        after = datetime.now()
        
        assert before <= trace.end_time <= after


class TestDurationCalculation:
    """Tests for workflow duration calculation."""
    
    def test_get_duration_while_running(self):
        """Test getting duration while workflow running."""
        trace = ReasoningTrace("Test")
        duration = trace.get_duration_seconds()
        
        assert duration >= 0
        assert duration < 1  # Should be near zero
    
    def test_get_duration_after_finalize(self):
        """Test duration calculation after finalize."""
        trace = ReasoningTrace("Test")
        sleep(0.1)  # Wait 100ms
        trace.finalize()
        
        duration = trace.get_duration_seconds()
        
        assert duration >= 0.1  # Should be at least 100ms
        assert duration < 1  # Should be less than 1 second
    
    def test_duration_includes_step_processing(self):
        """Test that duration includes time for all steps."""
        trace = ReasoningTrace("Test")
        sleep(0.05)
        trace.add_step("Step 1", "In", "Out")
        sleep(0.05)
        trace.finalize()
        
        duration = trace.get_duration_seconds()
        
        assert duration >= 0.1  # At least 100ms total


class TestValidation:
    """Tests for workflow validation."""
    
    def test_validate_successful_workflow(self):
        """Test validating a successful workflow."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "A", "B")
        trace.add_step("Step 2", "B", "C")
        trace.finalize()
        
        validation = trace.validate()
        
        assert validation["is_valid"] == True
        assert len(validation["issues"]) == 0
    
    def test_validate_detects_incomplete_steps(self):
        """Test validation detects incomplete steps."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out", status=StepStatus.PENDING)
        trace.finalize()
        
        validation = trace.validate()
        
        assert validation["is_valid"] == False
        assert not validation["checks"]["all_steps_completed"]
    
    def test_validate_detects_errors(self):
        """Test validation detects step errors."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        trace.add_error(1, "Processing failed")
        trace.finalize()
        
        validation = trace.validate()
        
        assert validation["is_valid"] == False
        assert not validation["checks"]["no_errors"]
    
    def test_validate_logical_flow(self):
        """Test validation checks logical flow."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        trace.add_step("Step 2", "In", "Out")
        trace.finalize()
        
        validation = trace.validate()
        
        assert validation["checks"]["logical_flow"] == True
    
    def test_validate_context_passing(self):
        """Test validation checks context passing."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "Input A", "Output B")
        trace.add_step("Step 2", "B C D", "Output E")  # B is in input
        trace.finalize()
        
        validation = trace.validate()
        
        # Should detect context passing (B appears in both)
        assert validation["checks"]["context_preserved"] == True
    
    def test_validate_context_not_passed(self):
        """Test validation detects missing context."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "Input A", "Output B")
        trace.add_step("Step 2", "Completely different input X", "Output Y")
        trace.finalize()
        
        validation = trace.validate()
        
        # Should detect context not passed
        assert validation["checks"]["context_preserved"] == False


class TestReportGeneration:
    """Tests for report generation."""
    
    def test_generate_report_basic(self):
        """Test generating basic report."""
        trace = ReasoningTrace("Test Workflow")
        trace.add_step("Step 1", "Input", "Output")
        trace.finalize()
        
        report = trace.generate_report()
        
        assert "Test Workflow" in report
        assert "Step 1" in report
        assert "REASONING TRACE" in report
    
    def test_report_includes_status(self):
        """Test report includes workflow status."""
        trace = ReasoningTrace("Test")
        trace.finalize(status="completed")
        
        report = trace.generate_report()
        
        assert "completed" in report
    
    def test_report_includes_step_details(self):
        """Test report includes step details."""
        trace = ReasoningTrace("Test")
        trace.add_step(
            "Classify",
            "Customer: 'I need help'",
            "Classification: SUPPORT_REQUEST",
            reasoning="Keyword matching"
        )
        trace.finalize()
        
        report = trace.generate_report()
        
        assert "Classify" in report
        assert "Customer: 'I need help'" in report
        assert "Classification: SUPPORT_REQUEST" in report
    
    def test_report_includes_errors(self):
        """Test report includes errors."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        trace.add_error(1, "Timeout error")
        trace.finalize()
        
        report = trace.generate_report()
        
        assert "Timeout error" in report
        assert "Errors:" in report
    
    def test_report_includes_validation(self):
        """Test report includes validation results."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "In", "Out")
        trace.finalize()
        
        report = trace.generate_report()
        
        assert "VALIDATION RESULTS" in report
        assert "Valid: YES" in report
    
    def test_report_format_readable(self):
        """Test report is well-formatted and readable."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step", "In", "Out")
        trace.finalize()
        
        report = trace.generate_report()
        
        # Should have clear sections
        assert "=" * 70 in report
        assert "-" * 70 in report


class TestDictionaryConversion:
    """Tests for dictionary conversion."""
    
    def test_to_dict_basic(self):
        """Test basic conversion to dictionary."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step 1", "Input", "Output")
        trace.finalize()
        
        result = trace.to_dict()
        
        assert result["workflow_name"] == "Test"
        assert result["status"] == "completed"
        assert len(result["steps"]) == 1
    
    def test_to_dict_includes_timestamps(self):
        """Test dictionary includes ISO timestamps."""
        trace = ReasoningTrace("Test")
        trace.finalize()
        
        result = trace.to_dict()
        
        assert "start_time" in result
        assert "end_time" in result
        assert "T" in result["start_time"]  # ISO format
    
    def test_to_dict_includes_duration(self):
        """Test dictionary includes duration."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step", "In", "Out")
        trace.finalize()
        
        result = trace.to_dict()
        
        assert "duration_seconds" in result
        assert result["duration_seconds"] >= 0
    
    def test_to_dict_step_details(self):
        """Test dictionary includes step details."""
        trace = ReasoningTrace("Test")
        trace.add_step(
            "Classify",
            "Input data",
            "Output data",
            reasoning="Test reasoning",
            metadata={"confidence": 0.95}
        )
        trace.finalize()
        
        result = trace.to_dict()
        step = result["steps"][0]
        
        assert step["step_number"] == 1
        assert step["description"] == "Classify"
        assert step["input"] == "Input data"
        assert step["output"] == "Output data"
        assert step["reasoning"] == "Test reasoning"
        assert step["metadata"]["confidence"] == 0.95
    
    def test_to_dict_with_errors(self):
        """Test dictionary includes errors."""
        trace = ReasoningTrace("Test")
        trace.add_step("Step", "In", "Out")
        trace.add_error(1, "Error 1")
        trace.finalize()
        
        result = trace.to_dict()
        step = result["steps"][0]
        
        assert "Error 1" in step["errors"]


class TestComplexScenarios:
    """Tests for complex real-world scenarios."""
    
    def test_customer_support_workflow(self):
        """Test simulating customer support workflow."""
        trace = ReasoningTrace("Customer Support Resolution")
        
        trace.add_step(
            description="Classify ticket type",
            input_data="Customer: 'I can't log into my account'",
            output_data="Classification: LOGIN_ISSUE",
            reasoning="Keywords 'can't log' indicate auth problem",
            metadata={"confidence": 0.95}
        )
        
        trace.add_step(
            description="Retrieve solution",
            input_data="LOGIN_ISSUE category",
            output_data="Solution: Password reset, clear cache",
            reasoning="Matched with KB #1234"
        )
        
        trace.add_step(
            description="Generate response",
            input_data="Solution steps",
            output_data="Dear customer, please try...",
            reasoning="Personalized template"
        )
        
        trace.finalize()
        
        validation = trace.validate()
        assert validation["is_valid"] == True
    
    def test_multi_step_reasoning_with_branch(self):
        """Test workflow with branching logic."""
        trace = ReasoningTrace("Decision Tree Processing")
        
        trace.add_step("Input", "User query", "Query parsed")
        trace.add_step("Decision", "Parsed query", "Route to Model A")
        trace.add_step("Process Model A", "Query", "Result A")
        
        trace.finalize()
        
        report = trace.generate_report()
        assert "Decision Tree Processing" in report
    
    def test_workflow_with_failures_and_recovery(self):
        """Test workflow with errors and recovery."""
        trace = ReasoningTrace("Recovery Workflow")
        
        trace.add_step("Step 1", "In", "Out", status=StepStatus.COMPLETED)
        trace.add_step("Step 2", "In", "Out", status=StepStatus.COMPLETED)
        trace.add_step("Step 3", "In", "Out", status=StepStatus.COMPLETED)
        
        trace.add_error(2, "Timeout occurred")
        
        trace.add_step("Recovery", "After error", "Recovered", status=StepStatus.COMPLETED)
        
        trace.finalize(status="completed_with_issues")
        
        validation = trace.validate()
        assert validation["is_valid"] == False
        assert trace.steps[1].status.value == "failed"


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    def test_empty_trace(self):
        """Test trace with no steps."""
        trace = ReasoningTrace("Empty")
        trace.finalize()
        
        validation = trace.validate()
        assert validation["is_valid"] == True
        
        report = trace.generate_report()
        assert "Empty" in report
    
    def test_very_long_input_output(self):
        """Test trace with very long text."""
        trace = ReasoningTrace("Large Data")
        large_text = "A" * 10000
        
        trace.add_step("Step", large_text, large_text)
        trace.finalize()
        
        result = trace.to_dict()
        assert len(result["steps"][0]["input"]) == 10000
    
    def test_special_characters_in_content(self):
        """Test trace with special characters."""
        trace = ReasoningTrace("Special Chars")
        
        trace.add_step(
            "Unicode Test",
            "Input: 你好 🌍 <script>",
            "Output: Filtered",
            reasoning="Contains unicode and HTML"
        )
        trace.finalize()
        
        report = trace.generate_report()
        assert "Unicode" in report
    
    def test_many_steps_workflow(self):
        """Test workflow with many steps."""
        trace = ReasoningTrace("Many Steps")
        
        for i in range(100):
            trace.add_step(
                f"Step {i+1}",
                f"Input {i}",
                f"Output {i}"
            )
        
        assert len(trace.steps) == 100
        
        validation = trace.validate()
        assert validation["is_valid"] == True
    
    def test_rapid_finalize_multiple_times(self):
        """Test finalizing workflow multiple times."""
        trace = ReasoningTrace("Test")
        trace.finalize("first")
        first_end = trace.end_time
        
        sleep(0.01)
        trace.finalize("second")
        second_end = trace.end_time
        
        # End time should update
        assert second_end >= first_end

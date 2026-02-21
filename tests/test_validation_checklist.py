"""
Test suite for Workflow Validation Checklist
Comprehensive testing with 60+ test cases
"""

import pytest
from workflows.validation_checklist import WorkflowValidationChecklist, ChecklistItem


class TestChecklistItemDataclass:
    """Tests for ChecklistItem dataclass."""
    
    def test_checklist_item_creation(self):
        """Test creating a ChecklistItem."""
        item = ChecklistItem(
            id="TEST-001",
            category="Quality",
            question="Is output good?",
            importance="critical",
            automated_check=True
        )
        assert item.id == "TEST-001"
        assert item.category == "Quality"
        assert item.question == "Is output good?"
        assert item.importance == "critical"
        assert item.automated_check is True
    
    def test_checklist_item_importance_levels(self):
        """Test different importance levels."""
        for importance in ["critical", "high", "medium", "low"]:
            item = ChecklistItem("ID", "Cat", "Q", importance, True)
            assert item.importance == importance
    
    def test_checklist_item_automated_check_true(self):
        """Test automated_check=True."""
        item = ChecklistItem("ID", "Cat", "Q", "high", True)
        assert item.automated_check is True
    
    def test_checklist_item_automated_check_false(self):
        """Test automated_check=False."""
        item = ChecklistItem("ID", "Cat", "Q", "high", False)
        assert item.automated_check is False


class TestChecklistInitialization:
    """Tests for WorkflowValidationChecklist initialization."""
    
    def test_checklist_initialization(self):
        """Test checklist initializes correctly."""
        checklist = WorkflowValidationChecklist()
        assert checklist.items is not None
        assert len(checklist.items) > 0
    
    def test_checklist_has_items(self):
        """Test checklist has expected items."""
        checklist = WorkflowValidationChecklist()
        assert len(checklist.items) > 20
    
    def test_all_items_are_checklist_items(self):
        """Test all items are ChecklistItem instances."""
        checklist = WorkflowValidationChecklist()
        for item in checklist.items:
            assert isinstance(item, ChecklistItem)
    
    def test_all_items_have_required_fields(self):
        """Test all items have required fields."""
        checklist = WorkflowValidationChecklist()
        for item in checklist.items:
            assert item.id
            assert item.category
            assert item.question
            assert item.importance
            assert isinstance(item.automated_check, bool)
    
    def test_multiple_checklist_instances_independent(self):
        """Test multiple checklist instances are independent."""
        checklist1 = WorkflowValidationChecklist()
        checklist2 = WorkflowValidationChecklist()
        assert checklist1.items is not checklist2.items
        assert len(checklist1.items) == len(checklist2.items)


class TestItemCategories:
    """Tests for item categories in checklist."""
    
    def test_retrieval_category_exists(self):
        """Test Retrieval category items exist."""
        checklist = WorkflowValidationChecklist()
        retrieval = checklist.get_by_category("Retrieval")
        assert len(retrieval) > 0
    
    def test_reasoning_category_exists(self):
        """Test Reasoning category items exist."""
        checklist = WorkflowValidationChecklist()
        reasoning = checklist.get_by_category("Reasoning")
        assert len(reasoning) > 0
    
    def test_output_category_exists(self):
        """Test Output category items exist."""
        checklist = WorkflowValidationChecklist()
        output = checklist.get_by_category("Output")
        assert len(output) > 0
    
    def test_hallucination_category_exists(self):
        """Test Hallucination category items exist."""
        checklist = WorkflowValidationChecklist()
        hallucination = checklist.get_by_category("Hallucination")
        assert len(hallucination) > 0
    
    def test_all_categories_valid(self):
        """Test all categories are string values."""
        checklist = WorkflowValidationChecklist()
        categories = {item.category for item in checklist.items}
        assert len(categories) > 0
        for category in categories:
            assert isinstance(category, str)
            assert len(category) > 0


class TestGetByCategory:
    """Tests for get_by_category method."""
    
    def test_get_by_category_valid(self):
        """Test getting items by valid category."""
        checklist = WorkflowValidationChecklist()
        items = checklist.get_by_category("Retrieval")
        assert isinstance(items, list)
        assert len(items) > 0
        assert all(item.category == "Retrieval" for item in items)
    
    def test_get_by_category_case_insensitive(self):
        """Test category matching is case-insensitive."""
        checklist = WorkflowValidationChecklist()
        items_lower = checklist.get_by_category("retrieval")
        items_upper = checklist.get_by_category("RETRIEVAL")
        items_mixed = checklist.get_by_category("ReTriEVaL")
        assert len(items_lower) == len(items_upper) == len(items_mixed) > 0
    
    def test_get_by_category_nonexistent(self):
        """Test getting non-existent category returns empty."""
        checklist = WorkflowValidationChecklist()
        items = checklist.get_by_category("NonExistentCategory")
        assert items == []
    
    def test_get_by_category_returns_copies(self):
        """Test get_by_category returns filtered list."""
        checklist = WorkflowValidationChecklist()
        retrieval1 = checklist.get_by_category("Retrieval")
        retrieval2 = checklist.get_by_category("Retrieval")
        assert len(retrieval1) == len(retrieval2)


class TestGetCriticalItems:
    """Tests for get_critical_items method."""
    
    def test_get_critical_items(self):
        """Test getting critical items."""
        checklist = WorkflowValidationChecklist()
        critical = checklist.get_critical_items()
        assert isinstance(critical, list)
        assert len(critical) > 0
        assert all(item.importance == "critical" for item in critical)
    
    def test_critical_items_not_empty(self):
        """Test critical items exist."""
        checklist = WorkflowValidationChecklist()
        critical = checklist.get_critical_items()
        assert len(critical) >= 10
    
    def test_critical_items_diverse_categories(self):
        """Test critical items span multiple categories."""
        checklist = WorkflowValidationChecklist()
        critical = checklist.get_critical_items()
        categories = {item.category for item in critical}
        assert len(categories) > 1
    
    def test_no_non_critical_in_critical_items(self):
        """Test no non-critical items in critical results."""
        checklist = WorkflowValidationChecklist()
        critical = checklist.get_critical_items()
        non_critical = [item for item in critical if item.importance != "critical"]
        assert len(non_critical) == 0


class TestGenerateChecklistForm:
    """Tests for generate_checklist_form method."""
    
    def test_generate_checklist_form_returns_string(self):
        """Test checklist form is a string."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        assert isinstance(form, str)
        assert len(form) > 0
    
    def test_checklist_form_has_title(self):
        """Test form includes title."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        assert "VALIDATION CHECKLIST" in form
    
    def test_checklist_form_has_equals_separator(self):
        """Test form has separator equal signs."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        assert "=" in form
    
    def test_checklist_form_has_dashes_separator(self):
        """Test form has separator dashes."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        assert "-" in form
    
    def test_checklist_form_includes_categories(self):
        """Test form includes category headers."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        categories = {item.category for item in checklist.items}
        for category in categories:
            assert category.upper() in form
    
    def test_checklist_form_includes_item_ids(self):
        """Test form includes item IDs."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        for item in checklist.items[:5]:  # Check first 5
            assert item.id in form
    
    def test_checklist_form_includes_questions(self):
        """Test form includes questions."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        # At least some questions should be present
        assert "?" in form
    
    def test_checklist_form_has_checkbox_symbols(self):
        """Test form has checkbox symbols."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        assert "☐" in form or "[" in form
    
    def test_checklist_form_includes_auto_manual(self):
        """Test form marks automated vs manual checks."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        assert "AUTO" in form or "MANUAL" in form or "[" in form
    
    def test_checklist_form_readable_format(self):
        """Test form is well-formatted for readability."""
        checklist = WorkflowValidationChecklist()
        form = checklist.generate_checklist_form()
        lines = form.split("\n")
        assert len(lines) > 50  # Should be multi-line


class TestEvaluateWorkflow:
    """Tests for evaluate_workflow method."""
    
    def test_evaluate_workflow_all_pass(self):
        """Test evaluation when all checks pass."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        assert result["passed"] is True
        assert result["critical_pass_rate"] == 1.0
        assert result["high_pass_rate"] == 1.0
        assert result["medium_pass_rate"] == 1.0
    
    def test_evaluate_workflow_all_fail(self):
        """Test evaluation when all checks fail."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: False for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        assert result["passed"] is False
        assert result["critical_pass_rate"] == 0.0
    
    def test_evaluate_workflow_returns_dict(self):
        """Test evaluate_workflow returns a dictionary."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        assert isinstance(result, dict)
    
    def test_evaluate_workflow_has_passed_field(self):
        """Test result has 'passed' field."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        assert "passed" in result
        assert isinstance(result["passed"], bool)
    
    def test_evaluate_workflow_has_pass_rates(self):
        """Test result has pass rate fields."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        assert "critical_pass_rate" in result
        assert "high_pass_rate" in result
        assert "medium_pass_rate" in result
    
    def test_evaluate_workflow_has_summary(self):
        """Test result has summary field."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        assert "summary" in result
        assert "critical" in result["summary"]
        assert "high" in result["summary"]
        assert "medium" in result["summary"]
    
    def test_evaluate_workflow_critical_100_percent_required(self):
        """Test workflow fails if critical not 100%."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        
        # Fail one critical check
        critical_item = next(item for item in checklist.items if item.importance == "critical")
        checks[critical_item.id] = False
        
        result = checklist.evaluate_workflow(checks)
        assert result["passed"] is False
    
    def test_evaluate_workflow_high_80_percent_required(self):
        """Test workflow requires 80% of high importance."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        
        # Fail 30% of high items (should fail overall)
        high_items = [item for item in checklist.items if item.importance == "high"]
        fail_count = max(1, int(len(high_items) * 0.3))
        for item in high_items[:fail_count]:
            checks[item.id] = False
        
        result = checklist.evaluate_workflow(checks)
        assert result["high_pass_rate"] < 0.8
        assert result["passed"] is False
    
    def test_evaluate_workflow_failed_items_list(self):
        """Test failed items are listed."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        
        # Fail a few items
        fail_items = checklist.items[:3]
        for item in fail_items:
            checks[item.id] = False
        
        result = checklist.evaluate_workflow(checks)
        assert "failed_items" in result
        assert len(result["failed_items"]) > 0
    
    def test_evaluate_workflow_failed_items_have_details(self):
        """Test failed items include required details."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        checks["R-001"] = False
        
        result = checklist.evaluate_workflow(checks)
        failed_item = next((f for f in result["failed_items"] if f["id"] == "R-001"), None)
        assert failed_item is not None
        assert "id" in failed_item
        assert "question" in failed_item
        assert "importance" in failed_item


class TestEvaluationPassRates:
    """Tests for pass rate calculations."""
    
    def test_critical_pass_rate_calculation(self):
        """Test critical pass rate is calculated correctly."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        critical_total = len([item for item in checklist.items if item.importance == "critical"])
        assert result["critical_pass_rate"] == 1.0
    
    def test_high_pass_rate_calculation(self):
        """Test high pass rate is calculated correctly."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        high_total = len([item for item in checklist.items if item.importance == "high"])
        assert high_total > 0
        assert result["high_pass_rate"] == 1.0
    
    def test_medium_pass_rate_calculation(self):
        """Test medium pass rate is calculated correctly."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        medium_total = len([item for item in checklist.items if item.importance == "medium"])
        assert medium_total > 0
        assert result["medium_pass_rate"] == 1.0


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""
    
    def test_evaluate_empty_checks_dict(self):
        """Test evaluation with empty checks dictionary."""
        checklist = WorkflowValidationChecklist()
        checks = {}
        result = checklist.evaluate_workflow(checks)
        
        assert result["passed"] is False
        assert result["critical_pass_rate"] == 0.0
    
    def test_evaluate_partial_checks(self):
        """Test evaluation with only some items checked."""
        checklist = WorkflowValidationChecklist()
        checks = {}
        # Only check first 5 items
        for item in checklist.items[:5]:
            checks[item.id] = True
        
        result = checklist.evaluate_workflow(checks)
        assert "passed" in result
    
    def test_evaluate_with_none_values(self):
        """Test evaluation handles None values gracefully."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: None for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        # None should be treated as False
        assert result["critical_pass_rate"] == 0.0
    
    def test_checklist_unique_ids(self):
        """Test all items have unique IDs."""
        checklist = WorkflowValidationChecklist()
        ids = [item.id for item in checklist.items]
        assert len(ids) == len(set(ids))
    
    def test_category_names_consistent(self):
        """Test category names use consistent formatting."""
        checklist = WorkflowValidationChecklist()
        categories = {item.category for item in checklist.items}
        # All should be capitalized properly
        for category in categories:
            assert category[0].isupper()
    
    def test_importance_values_standard(self):
        """Test importance uses only standard values."""
        checklist = WorkflowValidationChecklist()
        standard_values = {"critical", "high", "medium", "low"}
        importances = {item.importance for item in checklist.items}
        assert importances.issubset(standard_values)


class TestItemSpecifics:
    """Tests for specific required items in checklist."""
    
    def test_has_hallucination_checks(self):
        """Test checklist includes hallucination checks."""
        checklist = WorkflowValidationChecklist()
        hallucination_items = [item for item in checklist.items if "H-" in item.id]
        assert len(hallucination_items) > 0
    
    def test_has_retrieval_checks(self):
        """Test checklist includes retrieval checks."""
        checklist = WorkflowValidationChecklist()
        retrieval_items = [item for item in checklist.items if "R-" in item.id]
        assert len(retrieval_items) > 0
    
    def test_has_reasoning_checks(self):
        """Test checklist includes reasoning checks."""
        checklist = WorkflowValidationChecklist()
        reasoning_items = [item for item in checklist.items if "RE-" in item.id]
        assert len(reasoning_items) > 0
    
    def test_has_output_checks(self):
        """Test checklist includes output checks."""
        checklist = WorkflowValidationChecklist()
        output_items = [item for item in checklist.items if "O-" in item.id]
        assert len(output_items) > 0
    
    def test_has_safety_checks(self):
        """Test checklist includes safety/compliance checks."""
        checklist = WorkflowValidationChecklist()
        safety_items = [item for item in checklist.items if "SAF-" in item.id]
        assert len(safety_items) > 0


class TestComplexScenarios:
    """Tests for complex evaluation scenarios."""
    
    def test_partially_passing_workflow(self):
        """Test evaluation of partially passing workflow."""
        checklist = WorkflowValidationChecklist()
        checks = {}
        
        # Pass all critical, 90% of high, 50% of medium
        for item in checklist.items:
            if item.importance == "critical":
                checks[item.id] = True
            elif item.importance == "high":
                checks[item.id] = item.id not in ["RE-005"]  # Fail one high
            else:
                checks[item.id] = item.id.startswith("O")  # Selective medium
        
        result = checklist.evaluate_workflow(checks)
        assert result["critical_pass_rate"] == 1.0
    
    def test_workflow_with_invented_citations(self):
        """Test workflow failing for invented citations (H-003)."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        checks["H-003"] = False  # Invented citations
        
        result = checklist.evaluate_workflow(checks)
        assert result["passed"] is False
        failed_ids = [f["id"] for f in result["failed_items"]]
        assert "H-003" in failed_ids
    
    def test_workflow_passing_all_critical_high(self):
        """Test workflow passing all critical and high importance."""
        checklist = WorkflowValidationChecklist()
        checks = {}
        
        for item in checklist.items:
            if item.importance in ["critical", "high"]:
                checks[item.id] = True
            else:
                checks[item.id] = False
        
        result = checklist.evaluate_workflow(checks)
        assert result["critical_pass_rate"] == 1.0
        assert result["high_pass_rate"] == 1.0


class TestSummaryFormat:
    """Tests for summary field format."""
    
    def test_summary_has_fraction_format(self):
        """Test summary uses fraction format."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        assert "/" in result["summary"]["critical"]
        assert "/" in result["summary"]["high"]
        assert "/" in result["summary"]["medium"]
    
    def test_summary_shows_correct_counts(self):
        """Test summary shows accurate counts."""
        checklist = WorkflowValidationChecklist()
        checks = {item.id: True for item in checklist.items}
        result = checklist.evaluate_workflow(checks)
        
        critical_count = len([i for i in checklist.items if i.importance == "critical"])
        assert result["summary"]["critical"] == f"{critical_count}/{critical_count}"

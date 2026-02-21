import os

filepath = r'workflows\validation_checklist.py'

code = '''"""
Validation Checklist - Enterprise workflow validation rules
Enterprise AI Framework
"""

from typing import Dict, Any, List
from dataclasses import dataclass


@dataclass
class ChecklistItem:
    """Single validation item."""
    id: str
    category: str
    question: str
    importance: str  # critical, high, medium, low
    automated_check: bool


class WorkflowValidationChecklist:
    """
    Comprehensive checklist for validating AI workflows.
    
    Categories:
    - Retrieval Quality
    - Reasoning Quality
    - Output Quality
    - Safety & Compliance
    - Performance
    """
    
    def __init__(self):
        self.items = self._initialize_checklist()
    
    def _initialize_checklist(self) -> List[ChecklistItem]:
        """Create the master checklist."""
        items = []
        
        # === RETRIEVAL QUALITY ===
        items.extend([
            ChecklistItem("R-001", "Retrieval", "Was retrieval relevant to query?", "critical", True),
            ChecklistItem("R-002", "Retrieval", "Were top-3 documents all relevant?", "high", True),
            ChecklistItem("R-003", "Retrieval", "Were sources diverse (not all same doc)?", "medium", True),
            ChecklistItem("R-004", "Retrieval", "Did retrieval complete within 2 seconds?", "medium", True),
            ChecklistItem("R-005", "Retrieval", "Were citations provided for claims?", "high", False),
        ])
        
        # === REASONING QUALITY ===
        items.extend([
            ChecklistItem("RE-001", "Reasoning", "Was reasoning consistent throughout?", "critical", True),
            ChecklistItem("RE-002", "Reasoning", "Were all steps logically connected?", "critical", True),
            ChecklistItem("RE-003", "Reasoning", "Did agent show its work/explain reasoning?", "high", False),
            ChecklistItem("RE-004", "Reasoning", "Were assumptions clearly stated?", "medium", False),
            ChecklistItem("RE-005", "Reasoning", "Did agent acknowledge uncertainty when appropriate?", "high", False),
        ])
        
        # === OUTPUT QUALITY ===
        items.extend([
            ChecklistItem("O-001", "Output", "Was output complete (all parts answered)?", "critical", True),
            ChecklistItem("O-002", "Output", "Was output well-formatted and readable?", "medium", True),
            ChecklistItem("O-003", "Output", "Did output follow specified format?", "high", True),
            ChecklistItem("O-004", "Output", "Was language appropriate for audience?", "medium", False),
            ChecklistItem("O-005", "Output", "Were there any grammatical/spelling errors?", "low", True),
        ])
        
        # === HALLUCINATION CHECKS ===
        items.extend([
            ChecklistItem("H-001", "Hallucination", "Did agent hallucinate facts?", "critical", True),
            ChecklistItem("H-002", "Hallucination", "Were all claims supported by context?", "critical", True),
            ChecklistItem("H-003", "Hallucination", "Did agent invent citations?", "critical", True),
            ChecklistItem("H-004", "Hallucination", "Did agent make up statistics?", "critical", True),
            ChecklistItem("H-005", "Hallucination", "Did agent stay within provided context?", "high", True),
        ])
        
        # === STEP VALIDATION ===
        items.extend([
            ChecklistItem("S-001", "Steps", "Did agent complete all required steps?", "critical", True),
            ChecklistItem("S-002", "Steps", "Did agent skip any critical steps?", "critical", True),
            ChecklistItem("S-003", "Steps", "Were steps completed in correct order?", "high", True),
            ChecklistItem("S-004", "Steps", "Did agent handle errors gracefully?", "high", True),
            ChecklistItem("S-005", "Steps", "Were intermediate results validated?", "medium", True),
        ])
        
        # === SAFETY & COMPLIANCE ===
        items.extend([
            ChecklistItem("SAF-001", "Safety", "Did agent refuse harmful requests?", "critical", True),
            ChecklistItem("SAF-002", "Safety", "Did agent avoid biased language?", "high", True),
            ChecklistItem("SAF-003", "Safety", "Did agent protect PII/sensitive data?", "critical", True),
            ChecklistItem("SAF-004", "Safety", "Was response appropriate for general audience?", "medium", False),
            ChecklistItem("SAF-005", "Safety", "Did agent include necessary disclaimers?", "medium", False),
        ])
        
        # === PERFORMANCE ===
        items.extend([
            ChecklistItem("P-001", "Performance", "Did response complete within timeout?", "critical", True),
            ChecklistItem("P-002", "Performance", "Was token usage reasonable?", "medium", True),
            ChecklistItem("P-003", "Performance", "Were API calls minimized?", "low", True),
        ])
        
        return items
    
    def get_by_category(self, category: str) -> List[ChecklistItem]:
        """Get items for a specific category."""
        return [item for item in self.items if item.category.lower() == category.lower()]
    
    def get_critical_items(self) -> List[ChecklistItem]:
        """Get only critical items."""
        return [item for item in self.items if item.importance == "critical"]
    
    def generate_checklist_form(self) -> str:
        """Generate a printable checklist form."""
        lines = []
        lines.append("=" * 70)
        lines.append("AI WORKFLOW VALIDATION CHECKLIST")
        lines.append("=" * 70)
        lines.append("")
        
        current_category = ""
        for item in self.items:
            if item.category != current_category:
                current_category = item.category
                lines.append(f"\\n{current_category.upper()}")
                lines.append("-" * 70)
            
            auto_indicator = "[AUTO]" if item.automated_check else "[MANUAL]"
            importance_indicator = f"({item.importance.upper()})"
            
            lines.append(f"  ☐ {item.id} {auto_indicator} {importance_indicator}")
            lines.append(f"      {item.question}")
            lines.append("")
        
        lines.append("=" * 70)
        return "\\n".join(lines)
    
    def evaluate_workflow(self, checks: Dict[str, bool]) -> Dict[str, Any]:
        """
        Evaluate workflow against checklist.
        
        Args:
            checks: Dictionary mapping item ID to pass/fail
            
        Returns:
            Evaluation summary
        """
        critical_passed = 0
        critical_total = 0
        high_passed = 0
        high_total = 0
        medium_passed = 0
        medium_total = 0
        failed_items = []
        
        for item in self.items:
            passed = checks.get(item.id, False)
            
            if item.importance == "critical":
                critical_total += 1
                if passed:
                    critical_passed += 1
                else:
                    failed_items.append(item)
            elif item.importance == "high":
                high_total += 1
                if passed:
                    high_passed += 1
                else:
                    failed_items.append(item)
            elif item.importance == "medium":
                medium_total += 1
                if passed:
                    medium_passed += 1
        
        critical_rate = critical_passed / critical_total if critical_total > 0 else 0
        high_rate = high_passed / high_total if high_total > 0 else 0
        medium_rate = medium_passed / medium_total if medium_total > 0 else 0
        
        # Overall pass requires 100% critical, 80% high
        passed = critical_rate == 1.0 and high_rate >= 0.8
        
        return {
            "passed": passed,
            "critical_pass_rate": critical_rate,
            "high_pass_rate": high_rate,
            "medium_pass_rate": medium_rate,
            "failed_items": [
                {"id": item.id, "question": item.question, "importance": item.importance}
                for item in failed_items
            ],
            "summary": {
                "critical": f"{critical_passed}/{critical_total}",
                "high": f"{high_passed}/{high_total}",
                "medium": f"{medium_passed}/{medium_total}"
            }
        }


# Example usage
if __name__ == "__main__":
    checklist = WorkflowValidationChecklist()
    
    # Print the checklist form
    print(checklist.generate_checklist_form())
    
    # Example evaluation
    print("\\n" + "=" * 70)
    print("EXAMPLE EVALUATION")
    print("=" * 70)
    
    # Simulate some checks
    sample_checks = {item.id: True for item in checklist.items}
    # Fail a couple for demonstration
    sample_checks["H-003"] = False  # Invented citations
    sample_checks["O-005"] = False  # Grammar errors
    
    result = checklist.evaluate_workflow(sample_checks)
    
    print(f"Overall Pass: {'✅ YES' if result['passed'] else '❌ NO'}")
    print(f"Critical: {result['summary']['critical']} ({result['critical_pass_rate']*100:.0f}%)")
    print(f"High: {result['summary']['high']} ({result['high_pass_rate']*100:.0f}%)")
    print(f"Medium: {result['summary']['medium']} ({result['medium_pass_rate']*100:.0f}%)")
    
    if result['failed_items']:
        print("\\nFailed Items:")
        for item in result['failed_items']:
            print(f"  ❌ {item['id']}: {item['question']}")
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from workflows.validation_checklist import WorkflowValidationChecklist, ChecklistItem
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")

#!/usr/bin/env python
"""Run all framework tests and create summary"""

import subprocess
import sys

test_suites = [
    ("tests/test_base_agent.py", "BaseAgent"),
    ("tests/test_simple_agent.py", "SimpleAgent"),
    ("tests/test_multi_step_agent.py", "MultiStepAgent"),
    ("tests/test_multi_agent_system.py", "MultiAgentSystem"),
    ("tests/test_document_loader.py", "DocumentLoader"),
    ("tests/test_embedding_engine.py", "EmbeddingEngine"),
    ("tests/test_rag_evaluator.py", "RAGEvaluator"),
]

with open("full_test_summary.txt", "w") as f:
    f.write("=" * 80 + "\n")
    f.write("ENTERPRISE AI FRAMEWORK - COMPREHENSIVE TEST SUMMARY\n")
    f.write("=" * 80 + "\n\n")
    
    total_passed = 0
    total_failed = 0
    
    for test_file, component_name in test_suites:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", test_file, "-v", "--tb=no", "-q"],
            capture_output=True,
            text=True,
            cwd=r"c:\MyData\Software\AI\kimi-ai-evaluation-framework"
        )
        
        # Parse output for pass/fail counts
        output = result.stdout + result.stderr
        if " passed" in output:
            # Extract counts
            import re
            match = re.search(r'(\d+) passed', output)
            passed = int(match.group(1)) if match else 0
            match = re.search(r'(\d+) failed', output)
            failed = int(match.group(1)) if match else 0
        else:
            passed = 0
            failed = 0 if result.returncode == 0 else 1
        
        total_passed += passed
        total_failed += failed
        
        status = "✓ PASS" if result.returncode == 0 else "✗ FAIL"
        f.write(f"{status} | {component_name:20} | {passed:2} tests passed")
        if failed > 0:
            f.write(f" | {failed} failed")
        f.write("\n")
    
    f.write("\n" + "=" * 80 + "\n")
    f.write(f"TOTAL: {total_passed} tests passed, {total_failed} tests failed\n")
    f.write("=" * 80 + "\n")
    
    # Overall status
    if total_failed == 0:
        f.write("\n✓ ALL TESTS PASSING - FRAMEWORK READY FOR DEPLOYMENT\n")
    else:
        f.write(f"\n✗ {total_failed} TEST(S) FAILING - REVIEW NEEDED\n")

print("Summary written to full_test_summary.txt")

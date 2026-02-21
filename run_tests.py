#!/usr/bin/env python
"""Run tests programmatically"""

import subprocess
import sys

# Run RAG evaluator tests
print("=" * 70)
print("Running RAG Evaluator Tests...")
print("=" * 70)

result = subprocess.run(
    [sys.executable, "-m", "pytest", "tests/test_rag_evaluator.py", "-v", "--tb=short"],
    cwd=r"c:\MyData\Software\AI\kimi-ai-evaluation-framework"
)

sys.exit(result.returncode)

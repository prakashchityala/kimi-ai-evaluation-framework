#!/usr/bin/env python
"""Test runner that outputs results to file"""

import subprocess
import sys
import os

os.chdir(r"c:\MyData\Software\AI\kimi-ai-evaluation-framework")

# Run the tests and capture output
with open("test_results.txt", "w") as f:
    f.write("Running RAG Evaluator Tests...\n")
    f.write("=" * 70 + "\n\n")
    
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_rag_evaluator.py", "-v"],
        capture_output=True,
        text=True
    )
    
    f.write("STDOUT:\n")
    f.write(result.stdout)
    f.write("\n\nSTDERR:\n")
    f.write(result.stderr)
    f.write(f"\n\nReturn Code: {result.returncode}\n")

print("Test results written to test_results.txt")

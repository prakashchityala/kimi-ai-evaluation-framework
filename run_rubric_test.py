#!/usr/bin/env python
"""Run rubric tests"""

import subprocess
import sys

with open("rubric_test_output.txt", "w") as f:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_rubric.py", "-v", "--tb=short"],
        capture_output=True,
        text=True,
        cwd=r"c:\MyData\Software\AI\kimi-ai-evaluation-framework"
    )
    
    f.write(result.stdout)
    if result.stderr:
        f.write("\nSTDERR:\n")
        f.write(result.stderr)

print("Test output written to rubric_test_output.txt")

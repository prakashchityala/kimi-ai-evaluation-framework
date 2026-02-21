#!/usr/bin/env python
"""Run all tests"""

import subprocess
import sys

with open("all_tests.txt", "w") as f:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        capture_output=True,
        text=True,
        cwd=r"c:\MyData\Software\AI\kimi-ai-evaluation-framework"
    )
    
    f.write(result.stdout)
    if result.stderr:
        f.write("\nSTDERR:\n")
        f.write(result.stderr)

print("Test output written to all_tests.txt")

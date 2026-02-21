#!/usr/bin/env python
"""Run test_prompts tests"""

import subprocess
import sys

with open("prompts_test_output.txt", "w") as f:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_test_prompts.py", "-v", "--tb=short"],
        capture_output=True,
        text=True,
        cwd=r"c:\MyData\Software\AI\kimi-ai-evaluation-framework"
    )
    
    f.write(result.stdout)
    if result.stderr:
        f.write("\nSTDERR:\n")
        f.write(result.stderr)

print("Test output written to prompts_test_output.txt")

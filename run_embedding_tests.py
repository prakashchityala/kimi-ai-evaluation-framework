#!/usr/bin/env python
"""Run pytest for embedding engine tests"""

import subprocess
import sys

with open("embedding_test_output.txt", "w") as f:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_embedding_engine.py", "-v", "--tb=short"],
        capture_output=True,
        text=True,
        cwd=r"c:\MyData\Software\AI\kimi-ai-evaluation-framework"
    )
    
    f.write("COMMAND: python -m pytest tests/test_embedding_engine.py -v --tb=short\n")
    f.write("=" * 80 + "\n\n")
    f.write(f"RETURN CODE: {result.returncode}\n\n")
    f.write("STDOUT:\n")
    f.write(result.stdout)
    f.write("\n\nSTDERR:\n")
    f.write(result.stderr)

print("Results written to embedding_test_output.txt")

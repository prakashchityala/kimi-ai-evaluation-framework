import subprocess
import os

os.chdir(r"c:\MyData\Software\AI\kimi-ai-evaluation-framework")
result = subprocess.run(
    ["python", "-m", "pytest", "tests/test_rag_evaluator.py", "-q"],
    capture_output=True,
    text=True
)
with open("output.txt", "w") as f:
    f.write(result.stdout + result.stderr)

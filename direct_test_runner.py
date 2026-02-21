import sys
import os

# Add paths
sys.path.insert(0, r"c:\MyData\Software\AI\kimi-ai-evaluation-framework")
os.chdir(r"c:\MyData\Software\AI\kimi-ai-evaluation-framework")

# Try importing pytest and running tests
try:
    import subprocess
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_rag_evaluator.py", "-v", "--tb=line"],
        capture_output=True,
        text=True,
        timeout=30
    )
    
    print("PYTEST OUTPUT:")
    print("=" * 70)
    print(result.stdout)
    if result.stderr:
        print("\nSTDERR:")
        print(result.stderr)
    print("=" * 70)
    print(f"Exit Code: {result.returncode}")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

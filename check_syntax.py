#!/usr/bin/env python
"""Check for syntax errors in rag_evaluator.py"""

import py_compile
import sys

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\rag\rag_evaluator.py"

try:
    py_compile.compile(path, doraise=True)
    print("No syntax errors found")
except py_compile.PyCompileError as e:
    print(f"SYNTAX ERROR: {e}")
    sys.exit(1)

# Try to import directly
try:
    import importlib.util
    spec = importlib.util.spec_from_file_location("rag_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    
    # Before executing, let's read the content to see if there are issues
    with open(path, 'r') as f:
        content = f.read()
        if '```' in content:
            print("WARNING: File contains markdown triple backticks")
            print(f"Length: {len(content)}")
            print(f"First 500 chars:\n{content[:500]}")
        else:
            print("File appears to be clean (no markdown detected)")
    
    spec.loader.exec_module(module)
    print("Module executed successfully")
    print(f"Available classes: {[item for item in dir(module) if not item.startswith('_')]}")
    
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()

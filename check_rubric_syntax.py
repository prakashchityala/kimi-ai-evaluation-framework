#!/usr/bin/env python
"""Check rubric file syntax"""

import py_compile
import sys

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\evaluation\rubric.py"

try:
    py_compile.compile(path, doraise=True)
    print("No syntax errors found")
    
    # Try to import directly
    import importlib.util
    spec = importlib.util.spec_from_file_location("rubric_module", path)
    module = importlib.util.module_from_spec(spec)
    
    # Read and check content
    with open(path, 'r') as f:
        content = f.read()
        print(f"File size: {len(content)} bytes")
        print(f"Contains 'class EvaluationRubric': {'class EvaluationRubric' in content}")
        print(f"Contains 'class Criterion': {'class Criterion' in content}")
        print(f"Contains 'class ScoreLevel': {'class ScoreLevel' in content}")
        
    # Try to execute module
    spec.loader.exec_module(module)
    print("Module executed successfully")
    print(f"Available classes: {[x for x in dir(module) if not x.startswith('_') and x[0].isupper()]}")
    
except py_compile.PyCompileError as e:
    print(f"SYNTAX ERROR: {e}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()

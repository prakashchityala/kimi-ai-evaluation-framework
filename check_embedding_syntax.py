#!/usr/bin/env python
"""Check embedding_engine.py syntax"""

import ast
import sys

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\rag\embedding_engine.py"

try:
    with open(path, 'r', encoding='utf-8') as f:
        code = f.read()
    
    # Try to parse it
    ast.parse(code)
    print(f"✓ File is valid Python ({len(code)} bytes)")
    
    # Check for class definition
    tree = ast.parse(code)
    classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    print(f"Classes found: {classes}")
    
    functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    print(f"Functions found: {len(functions)}")
    
except SyntaxError as e:
    print(f"✗ Syntax Error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

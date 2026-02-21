import sys
import os
sys.path.insert(0, os.getcwd())

try:
    with open('rag/embedding_engine.py', 'r') as f:
        code = f.read()
    
    # Try to compile
    compile(code, 'rag/embedding_engine.py', 'exec')
    print("Code compiles successfully")
    
    # Try to exec
    namespace = {}
    exec(code, namespace)
    print("Code executes successfully")
    print("Available classes:", [k for k in namespace.keys() if not k.startswith('_')])
    
except SyntaxError as e:
    print(f"Syntax Error: {e}")
    import traceback
    traceback.print_exc()
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

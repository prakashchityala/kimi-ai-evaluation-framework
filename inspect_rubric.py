import os
import sys

filepath = r'evaluation\rubric.py'
print(f"File size: {os.path.getsize(filepath)} bytes")
print(f"File exists: {os.path.exists(filepath)}")

with open(filepath, 'r', encoding='utf-8') as f:
    content = f.read()
    print(f"Content length: {len(content)} characters")
    print(f"\nFirst 1000 chars:\n{content[:1000]}")
    print(f"\n'EvaluationRubric' in file: {'EvaluationRubric' in content}")
    print(f"'class EvaluationRubric' in file: {'class EvaluationRubric' in content}")
    
    # Try to import
    import importlib.util
    spec = importlib.util.spec_from_file_location("rubric", filepath)
    rubric_module = importlib.util.module_from_spec(spec)
    
    try:
        spec.loader.exec_module(rubric_module)
        print("\nModule loaded successfully")
        print(f"Module contents: {dir(rubric_module)}")
        print(f"Has EvaluationRubric: {hasattr(rubric_module, 'EvaluationRubric')}")
    except Exception as e:
        print(f"\nError loading module: {e}")

#!/usr/bin/env python
"""Test if RAGEvaluator can be imported"""

import sys
import os

sys.path.insert(0, r"c:\MyData\Software\AI\kimi-ai-evaluation-framework")

try:
    from rag.rag_evaluator import RAGEvaluator
    print("SUCCESS: RAGEvaluator imported successfully")
    print(f"RAGEvaluator class: {RAGEvaluator}")
    print(f"Methods: {[m for m in dir(RAGEvaluator) if not m.startswith('_')]}")
except ImportError as e:
    print(f"IMPORT ERROR: {e}")
    import traceback
    traceback.print_exc()
    
    # Try to check what's in the module
    try:
        import rag.rag_evaluator as evaluator_module
        print(f"Module contents: {dir(evaluator_module)}")
    except Exception as e2:
        print(f"Cannot even import module: {e2}")

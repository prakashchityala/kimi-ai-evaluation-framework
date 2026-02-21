#!/usr/bin/env python
"""Test if rubric can be imported"""

import sys
import os

sys.path.insert(0, r"c:\MyData\Software\AI\kimi-ai-evaluation-framework")

try:
    from evaluation.rubric import EvaluationRubric, Criterion, ScoreLevel
    print("SUCCESS: All imports successful")
    print(f"EvaluationRubric: {EvaluationRubric}")
    print(f"Criterion: {Criterion}")
    print(f"ScoreLevel: {ScoreLevel}")
except ImportError as e:
    print(f"IMPORT ERROR: {e}")
    import traceback
    traceback.print_exc()
    
    # Try alternative approaches
    try:
        import evaluation.rubric
        print(f"Module contents: {dir(evaluation.rubric)}")
    except Exception as e2:
        print(f"Cannot import module: {e2}")

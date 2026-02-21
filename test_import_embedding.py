#!/usr/bin/env python
"""Test if EmbeddingEngine can be imported"""

import sys
import os

sys.path.insert(0, r"c:\MyData\Software\AI\kimi-ai-evaluation-framework")

try:
    from rag.embedding_engine import EmbeddingEngine
    print("SUCCESS: EmbeddingEngine imported successfully")
    print(f"EmbeddingEngine class: {EmbeddingEngine}")
    print(f"Methods: {[m for m in dir(EmbeddingEngine) if not m.startswith('_')]}")
except ImportError as e:
    print(f"IMPORT ERROR: {e}")
    import traceback
    traceback.print_exc()
    
    # Check what's in the module
    try:
        import rag.embedding_engine as eng_module
        print(f"Module type: {type(eng_module)}")
        print(f"Module contents: {[x for x in dir(eng_module) if not x.startswith('_')]}")
    except Exception as e2:
        print(f"Cannot even import module: {e2}")

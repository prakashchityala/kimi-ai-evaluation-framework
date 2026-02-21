#!/usr/bin/env python
"""Diagnostic script to check file content"""

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\rag\rag_evaluator.py"

with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

with open("diagnostic.txt", "w", encoding='utf-8') as out:
    out.write(f"File size: {len(content)} bytes\n")
    out.write(f"Contains backticks: {'```' in content}\n")
    out.write(f"Contains 'class RAGEvaluator': {'class RAGEvaluator' in content}\n")
    out.write(f"\nFirst 1000 chars:\n{content[:1000]}\n")
    out.write(f"\nLast 1000 chars:\n{content[-1000:]}\n")

print("Diagnostic written to diagnostic.txt")

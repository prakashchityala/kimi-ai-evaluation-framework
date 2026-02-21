#!/usr/bin/env python
"""Dump file content to understand issue"""

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\rag\embedding_engine.py"

with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

print(f"File size: {len(content)} bytes")
print(f"First 500 chars:\n{content[:500]}\n")
print(f"Has 'class EmbeddingEngine': {'class EmbeddingEngine' in content}")
print(f"Line count: {len(content.split(chr(10)))}")

# Check if there are any code blocks
if '```' in content:
    print("⚠️  File contains markdown code fences")
    
# Write diagnostic
with open("embedding_diagnostic.txt", "w") as out:
    out.write(f"Total size: {len(content)} bytes\n")
    out.write(f"Contains markdown: {'```' in content}\n")
    out.write(f"Line count: {len(content.splitlines())}\n")
    out.write(f"Has 'class EmbeddingEngine': {'class EmbeddingEngine' in content}\n")
    out.write(f"\nFirst 1000 chars:\n{content[:1000]}\n")
    out.write(f"\nLast 200 chars:\n{content[-200:]}\n")

print("Diagnostic written to embedding_diagnostic.txt")

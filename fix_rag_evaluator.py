#!/usr/bin/env python
"""Fix rag_evaluator.py by removing markdown wrappers"""

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\rag\rag_evaluator.py"

# Read the file
with open(path, 'r', encoding='utf-8') as f:
    content = f.read()

# Remove markdown code fence markers
if content.startswith('```'):
    content = content[3:].lstrip('\n')
    if content.startswith('python\n'):
        content = content[7:]

if content.endswith('```'):
    content = content[:-3].rstrip('\n')

# Write back
with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

print(f"File fixed: {path}")
print(f"First 100 chars: {content[:100]}")

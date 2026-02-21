#!/usr/bin/env python
"""Recreate embedding_engine.py with complete content"""

import os

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\rag\embedding_engine.py"

# Remove old file if exists
if os.path.exists(path):
    os.remove(path)

# Full content
content = '''"""
Embedding Engine - Convert text to vector embeddings
Enterprise AI Framework
"""

from typing import List, Dict, Any
import numpy as np
from openai import OpenAI
import os
from dotenv import load_dotenv
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


class EmbeddingEngine:
    """
    Creates vector embeddings from text using OpenAI's embedding API.
    
    Embeddings are numerical representations of text that capture semantic meaning.
    Similar texts have similar vectors (close together in vector space).
    """
    
    def __init__(self, model: str = "text-embedding-ada-002"):
        """
        Initialize embedding engine.
        
        Args:
            model: OpenAI embedding model to use
        """
        self.model = model
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.embedding_cache = {}
        
        self.dimensions = {
            "text-embedding-ada-002": 1536,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072
        }
    
    def create_embedding(self, text: str) -> List[float]:
        """Create embedding for a single text."""
        if text in self.embedding_cache:
            return self.embedding_cache[text]
        
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            embedding = response.data[0].embedding
            self.embedding_cache[text] = embedding
            return embedding
        except Exception as e:
            logger.error(f"Error creating embedding: {e}")
            return [0.0] * self.dimensions.get(self.model, 1536)
    
    def create_embeddings_batch(self, 
                                texts: List[str], 
                                batch_size: int = 100) -> List[List[float]]:
        """Create embeddings for multiple texts efficiently."""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(f"Processing batch {i//batch_size + 1}")
            
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch
                )
                
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
                for text, emb in zip(batch, batch_embeddings):
                    self.embedding_cache[text] = emb
                    
            except Exception as e:
                logger.error(f"Error in batch {i}: {e}")
                all_embeddings.extend([[0.0] * self.dimensions.get(self.model, 1536)] * len(batch))
        
        return all_embeddings
    
    def add_embeddings_to_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add embeddings to document chunks."""
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.create_embeddings_batch(texts)
        
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding
            chunk["embedding_model"] = self.model
        
        logger.info(f"Added embeddings to {len(chunks)} chunks")
        return chunks
    
    def compute_similarity(self, 
                          embedding1: List[float], 
                          embedding2: List[float]) -> float:
        """Compute cosine similarity between two embeddings."""
        vec1 = np.array(embedding1)
        vec2 = np.array(embedding2)
        
        dot_product = np.dot(vec1, vec2)
        magnitude1 = np.linalg.norm(vec1)
        magnitude2 = np.linalg.norm(vec2)
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)


if __name__ == "__main__":
    engine = EmbeddingEngine()
    
    text = "Artificial Intelligence is transforming businesses worldwide."
    embedding = engine.create_embedding(text)
    
    print(f"Text: {text}")
    print(f"Embedding dimensions: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")
'''

# Write to file
with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

print(f"✓ Created: {path}")
print(f"✓ Size: {len(content)} bytes")
print(f"✓ Contains 'class EmbeddingEngine': {'class EmbeddingEngine' in content}")

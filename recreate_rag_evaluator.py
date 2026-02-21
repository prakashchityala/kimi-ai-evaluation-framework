#!/usr/bin/env python
"""Recreate rag_evaluator.py properly"""

import os

path = r"c:\MyData\Software\AI\kimi-ai-evaluation-framework\rag\rag_evaluator.py"

# Delete if exists
if os.path.exists(path):
    os.remove(path)
    print(f"Deleted: {path}")

# Create new file with proper content
content = '''"""
RAG Evaluator - Evaluate retrieval quality and detect hallucinations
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


class RAGEvaluator:
    """
    Evaluates RAG system performance:
    - Retrieval accuracy
    - Answer relevance
    - Hallucination detection
    - Context utilization
    """
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    
    def evaluate_retrieval(self,
                          query: str,
                          retrieved_docs: List[Dict[str, Any]],
                          expected_content: str = None) -> Dict[str, Any]:
        """
        Evaluate quality of retrieved documents.
        
        Metrics:
        - Relevance score
        - Diversity of sources
        - Coverage
        """
        evaluation = {
            "query": query,
            "num_docs_retrieved": len(retrieved_docs),
            "metrics": {},
            "issues": []
        }
        
        # Check if any documents retrieved
        if not retrieved_docs:
            evaluation["issues"].append("No documents retrieved")
            evaluation["metrics"]["retrieval_success"] = 0.0
            return evaluation
        
        # Score distribution analysis
        scores = [doc["score"] for doc in retrieved_docs]
        evaluation["metrics"]["avg_score"] = float(np.mean(scores))
        evaluation["metrics"]["min_score"] = float(min(scores))
        evaluation["metrics"]["max_score"] = float(max(scores))
        evaluation["metrics"]["score_std"] = float(np.std(scores))
        
        # Check for low scores (potentially irrelevant)
        low_score_threshold = 0.5
        low_score_docs = [d for d in retrieved_docs if d["score"] < low_score_threshold]
        if low_score_docs:
            evaluation["issues"].append(f"{len(low_score_docs)} documents have low relevance scores")
        
        # Check source diversity
        sources = set(doc["metadata"].get("source", "unknown") for doc in retrieved_docs)
        evaluation["metrics"]["source_diversity"] = len(sources)
        
        if len(sources) == 1:
            evaluation["issues"].append("All documents from single source - may lack diversity")
        
        # Overall retrieval success
        evaluation["metrics"]["retrieval_success"] = 1.0 if scores[0] > 0.7 else 0.5 if scores[0] > 0.5 else 0.0
        
        return evaluation
    
    def detect_hallucination(self,
                            generated_answer: str,
                            retrieved_contexts: List[str],
                            query: str) -> Dict[str, Any]:
        """
        Detect if the AI answer contains hallucinations (information not in context).
        
        Uses LLM to check faithfulness to context.
        """
        context_text = "\\n\\n".join(retrieved_contexts)
        
        prompt = f"""Evaluate if the following AI-generated answer is faithful to the provided context.
        
Query: {query}

Retrieved Context:
{context_text}

Generated Answer:
{generated_answer}

Evaluate and respond in this format:
HALLUCINATION_SCORE: [0-10 where 0 = no hallucination, 10 = complete hallucination]
UNSUPPORTED_CLAIMS: [List any claims in the answer not supported by context]
SUPPORTED_CLAIMS: [List claims that are supported by context]
CONFIDENCE: [HIGH/MEDIUM/LOW]
EXPLANATION: [Brief explanation]
"""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            evaluation_text = response.choices[0].message.content
            
            # Parse the response (simplified parsing)
            hallucination_score = 5.0  # Default
            if "HALLUCINATION_SCORE:" in evaluation_text:
                try:
                    score_line = [l for l in evaluation_text.split('\\n') if 'HALLUCINATION_SCORE:' in l][0]
                    hallucination_score = float(''.join(c for c in score_line.split(':')[1] if c.isdigit() or c == '.'))
                except:
                    pass
            
            confidence = "MEDIUM"
            if "CONFIDENCE:" in evaluation_text:
                try:
                    conf_line = [l for l in evaluation_text.split('\\n') if 'CONFIDENCE:' in l][0]
                    confidence = conf_line.split(':')[1].strip().upper()
                except:
                    pass
            
            return {
                "hallucination_score": hallucination_score,
                "is_hallucination": hallucination_score > 7,
                "confidence": confidence,
                "full_evaluation": evaluation_text,
                "risk_level": "HIGH" if hallucination_score > 7 else "MEDIUM" if hallucination_score > 4 else "LOW"
            }
            
        except Exception as e:
            logger.error(f"Error in hallucination detection: {e}")
            return {
                "hallucination_score": None,
                "is_hallucination": None,
                "error": str(e)
            }
    
    def evaluate_answer_completeness(self,
                                    query: str,
                                    answer: str,
                                    expected_aspects: List[str] = None) -> Dict[str, Any]:
        """
        Check if answer covers all expected aspects.
        """
        if not expected_aspects:
            return {"completeness_score": None, "note": "No expected aspects provided"}
        
        answer_lower = answer.lower()
        covered_aspects = []
        missing_aspects = []
        
        for aspect in expected_aspects:
            # Simple keyword matching (can be improved with semantic matching)
            aspect_keywords = aspect.lower().split()
            if any(keyword in answer_lower for keyword in aspect_keywords):
                covered_aspects.append(aspect)
            else:
                missing_aspects.append(aspect)
        
        completeness = len(covered_aspects) / len(expected_aspects) if expected_aspects else 0
        
        return {
            "completeness_score": completeness * 10,  # Scale to 0-10
            "covered_aspects": covered_aspects,
            "missing_aspects": missing_aspects,
            "coverage_percentage": completeness * 100
        }
    
    def full_rag_evaluation(self,
                           query: str,
                           answer: str,
                           retrieved_docs: List[Dict[str, Any]],
                           expected_aspects: List[str] = None) -> Dict[str, Any]:
        """
        Complete RAG evaluation combining all metrics.
        """
        contexts = [doc["content"] for doc in retrieved_docs]
        
        retrieval_eval = self.evaluate_retrieval(query, retrieved_docs)
        hallucination_eval = self.detect_hallucination(answer, contexts, query)
        completeness_eval = self.evaluate_answer_completeness(query, answer, expected_aspects)
        
        # Overall quality score
        scores = []
        if retrieval_eval["metrics"].get("retrieval_success") is not None:
            scores.append(retrieval_eval["metrics"]["retrieval_success"] * 10)
        if hallucination_eval.get("hallucination_score") is not None:
            scores.append(10 - hallucination_eval["hallucination_score"])  # Invert
        if completeness_eval.get("completeness_score") is not None:
            scores.append(completeness_eval["completeness_score"])
        
        overall_score = float(np.mean(scores)) if scores else 0.0
        
        return {
            "query": query,
            "overall_score": overall_score,
            "retrieval": retrieval_eval,
            "hallucination": hallucination_eval,
            "completeness": completeness_eval,
            "recommendations": self._generate_recommendations(
                retrieval_eval, hallucination_eval, completeness_eval
            )
        }
    
    def _generate_recommendations(self, 
                                  retrieval_eval: Dict,
                                  hallucination_eval: Dict,
                                  completeness_eval: Dict) -> List[str]:
        """Generate improvement recommendations based on evaluation."""
        recommendations = []
        
        # Retrieval issues
        if retrieval_eval["metrics"].get("retrieval_success", 1) < 0.5:
            recommendations.append("Improve document chunking strategy for better retrieval")
        
        if retrieval_eval["metrics"].get("source_diversity", 10) < 2:
            recommendations.append("Add more diverse sources to knowledge base")
        
        # Hallucination issues
        if hallucination_eval.get("is_hallucination"):
            recommendations.append("Implement stricter context adherence prompts")
            recommendations.append("Add citation requirements to system prompt")
        
        # Completeness issues
        if completeness_eval.get("coverage_percentage", 100) < 70:
            recommendations.append("Increase number of retrieved documents")
            recommendations.append("Improve retrieval ranking algorithm")
        
        if not recommendations:
            recommendations.append("RAG system performing well - maintain current configuration")
        
        return recommendations
'''

with open(path, 'w', encoding='utf-8') as f:
    f.write(content)

print(f"Created: {path}")
print(f"File size: {len(content)} bytes")

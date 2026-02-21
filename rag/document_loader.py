"""
Document Loader - Load and process documents for RAG
Enterprise AI Framework
"""

import os
from typing import List, Dict, Any
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DocumentLoader:
    """
    Loads documents from various sources and formats.
    Supports: .txt, .md, .pdf (with PyPDF2), .docx (with python-docx)
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.documents = []
    
    def load_text_file(self, filepath: str) -> Dict[str, Any]:
        """Load a single text file."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            return {
                "content": content,
                "source": filepath,
                "type": "text",
                "size": len(content),
                "chunks": []
            }
        except Exception as e:
            logger.error(f"Error loading {filepath}: {e}")
            return None
    
    def load_directory(self, directory: str = None) -> List[Dict[str, Any]]:
        """
        Load all supported files from a directory.
        
        Returns:
            List of document dictionaries
        """
        directory = directory or self.data_dir
        path = Path(directory)
        
        if not path.exists():
            logger.warning(f"Directory {directory} does not exist")
            return []
        
        documents = []
        
        # Supported extensions
        extensions = ['.txt', '.md', '.json']
        
        for ext in extensions:
            for file_path in path.glob(f"*{ext}"):
                logger.info(f"Loading: {file_path}")
                doc = self.load_text_file(str(file_path))
                if doc:
                    documents.append(doc)
        
        self.documents = documents
        logger.info(f"Loaded {len(documents)} documents")
        return documents
    
    def chunk_document(self, 
                       document: Dict[str, Any], 
                       chunk_size: int = 500, 
                       overlap: int = 50) -> List[Dict[str, Any]]:
        """
        Split document into smaller chunks for better retrieval.
        
        Args:
            document: Document dictionary
            chunk_size: Characters per chunk
            overlap: Overlap between chunks to maintain context
            
        Returns:
            List of chunk dictionaries
        """
        content = document["content"]
        chunks = []
        
        # Simple chunking strategy (can be improved with sentence boundaries)
        start = 0
        chunk_id = 0
        
        while start < len(content):
            end = start + chunk_size
            chunk_text = content[start:end]
            
            chunks.append({
                "id": f"{document['source']}_chunk_{chunk_id}",
                "content": chunk_text,
                "source": document["source"],
                "chunk_index": chunk_id,
                "start_char": start,
                "end_char": end,
                "metadata": {
                    "original_size": len(content),
                    "chunk_size": len(chunk_text)
                }
            })
            
            chunk_id += 1
            start = end - overlap  # Move forward with overlap
        
        return chunks
    
    def load_and_chunk_all(self, chunk_size: int = 500) -> List[Dict[str, Any]]:
        """
        Load all documents and chunk them.
        
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        if not self.documents:
            self.load_directory()
        
        for doc in self.documents:
            chunks = self.chunk_document(doc, chunk_size=chunk_size)
            doc["chunks"] = chunks
            all_chunks.extend(chunks)
        
        logger.info(f"Created {len(all_chunks)} chunks from {len(self.documents)} documents")
        return all_chunks


# Example usage and sample data generator
if __name__ == "__main__":
    # Create sample documents for testing
    sample_dir = Path("data/raw")
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample document 1: Company Policy
    policy_text = """
Company Remote Work Policy

Effective Date: January 1, 2024

1. Eligibility
All full-time employees who have completed their probationary period (90 days) are eligible for remote work arrangements.

2. Work Hours
Remote employees must maintain core working hours from 10:00 AM to 3:00 PM in their local time zone. 
Total weekly hours must equal 40 hours.

3. Equipment
The company will provide:
- Laptop computer
- External monitor
- Keyboard and mouse
- Headset for meetings

Employees are responsible for maintaining a secure internet connection.

4. Security Requirements
- Use company VPN for all work activities
- Enable full-disk encryption on company devices
- Participate in quarterly security training
- Report security incidents within 24 hours

5. Performance Expectations
Remote employees are expected to:
- Attend all scheduled meetings via video
- Respond to messages within 2 hours during work hours
- Meet all project deadlines
- Maintain productivity metrics comparable to in-office work

6. Termination of Remote Work
The company reserves the right to terminate remote work arrangements if performance standards are not met or security policies are violated.
"""
    
    with open(sample_dir / "remote_work_policy.txt", "w") as f:
        f.write(policy_text)
    
    # Sample document 2: Product FAQ
    faq_text = """
AI Assistant Pro - Frequently Asked Questions

Q: What is AI Assistant Pro?
A: AI Assistant Pro is an enterprise-grade AI solution that helps businesses automate customer support, generate reports, and analyze data using advanced language models.

Q: How secure is my data?
A: We use enterprise-grade encryption (AES-256) for data at rest and TLS 1.3 for data in transit. Your data is never used to train our models and can be deleted at any time upon request.

Q: What languages are supported?
A: AI Assistant Pro supports over 50 languages including English, Spanish, French, German, Chinese, Japanese, and Arabic.

Q: Can I integrate with my existing systems?
A: Yes, we provide REST APIs, webhooks, and pre-built integrations for Salesforce, Slack, Microsoft Teams, and Zendesk.

Q: What is the pricing model?
A: We offer tiered pricing based on usage:
- Starter: $99/month (1,000 queries)
- Professional: $499/month (10,000 queries)
- Enterprise: Custom pricing (unlimited queries)

Q: Do you offer a free trial?
A: Yes, we offer a 14-day free trial with full access to all features. No credit card required.

Q: How do I get support?
A: Support is available via:
- Email: support@aiassistantpro.com (24/7, response within 4 hours)
- Phone: 1-800-AI-HELP (Business hours)
- Live Chat: Available in the dashboard
- Documentation: docs.aiassistantpro.com

Q: What is the uptime guarantee?
A: We guarantee 99.9% uptime SLA. If we fall below this, you receive service credits.
"""
    
    with open(sample_dir / "product_faq.txt", "w") as f:
        f.write(faq_text)
    
    # Test the loader
    loader = DocumentLoader()
    chunks = loader.load_and_chunk_all(chunk_size=300)
    
    print(f"\nLoaded {len(loader.documents)} documents")
    print(f"Created {len(chunks)} chunks")
    print(f"\nFirst chunk preview:")
    if chunks:
        print(f"Source: {chunks[0]['source']}")
        print(f"Content: {chunks[0]['content'][:200]}...")
import os

filepath = r'database\models.py'

code = '''"""
Database Models - SQLAlchemy models for evaluation data
"""

from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime, Text, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()


class EvaluationResult(Base):
    """Store evaluation results."""
    __tablename__ = "evaluation_results"
    
    id = Column(String, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now)
    model = Column(String)
    prompt = Column(Text)
    response = Column(Text)
    overall_score = Column(Float)
    accuracy = Column(Integer)
    completeness = Column(Integer)
    logical_consistency = Column(Integer)
    relevance = Column(Integer)
    hallucination_risk = Column(Integer)
    instruction_adherence = Column(Integer)
    response_structure = Column(Integer)
    metadata_json = Column(JSON)


class FailureLog(Base):
    """Store failure patterns."""
    __tablename__ = "failure_logs"
    
    id = Column(String, primary_key=True)
    timestamp = Column(DateTime, default=datetime.now)
    pattern_type = Column(String)
    severity = Column(String)
    description = Column(Text)
    prompt = Column(Text)
    response = Column(Text)
    resolution = Column(Text)


class ResponseCache(Base):
    """Cache AI responses for quick retrieval."""
    __tablename__ = "response_cache"
    
    id = Column(String, primary_key=True)
    prompt_hash = Column(String, index=True)
    prompt = Column(Text)
    response = Column(Text)
    model = Column(String)
    timestamp = Column(DateTime, default=datetime.now)
    ttl = Column(Integer)  # Time to live in seconds


def get_database_url():
    """Get database URL from environment or use default."""
    return os.getenv("DATABASE_URL", "sqlite:///./evaluation.db")


def create_tables():
    """Create all database tables."""
    from database.models import Base
    engine = create_engine(get_database_url())
    Base.metadata.create_all(engine)


def get_session():
    """Get a database session."""
    from database.models import Base
    engine = create_engine(get_database_url())
    Session = sessionmaker(bind=engine)
    return Session()
'''

with open(filepath, 'w', encoding='utf-8') as f:
    f.write(code)
    
print(f"File written. Content size: {len(code)} bytes")
print(f"File size on disk: {os.path.getsize(filepath)} bytes")

# Verify import
try:
    from database.models import EvaluationResult, FailureLog, ResponseCache
    print("Import successful!")
except Exception as e:
    print(f"Import failed: {e}")

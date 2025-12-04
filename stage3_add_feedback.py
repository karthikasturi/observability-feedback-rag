"""
Stage 3: Add Structured Feedback to Vector Store

This stage demonstrates:
- Defining a structured feedback schema (JSON format)
- Creating sample feedback from past incident resolutions
- Adding feedback as knowledge chunks to the vector store
- Linking feedback to original incidents
"""

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from stage1_setup_data import create_sample_incidents
import json
import os
from typing import List, Dict
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# STAGE 3: STRUCTURED FEEDBACK SCHEMA AND STORAGE
# ============================================================================

def create_feedback_schema() -> Dict:
    """
    Define the structured feedback schema.
    This captures the resolution knowledge from past incidents.
    """
    schema = {
        "alert_id": "string - ID of the original incident",
        "severity": "string - critical|high|medium|low",
        "cause": "string - Root cause analysis",
        "action": "string - Action taken to resolve",
        "tags": "list - Categorization tags",
        "resolution_time_minutes": "number - Time to resolve",
        "resolved_by": "string - Team/person who resolved",
        "preventive_measures": "string - How to prevent in future"
    }
    return schema


def create_sample_feedback() -> List[Dict]:
    """
    Create structured feedback for past incidents.
    This represents the organizational knowledge about how issues were resolved.
    """
    feedback_entries = [
        {
            "alert_id": "INC-001",
            "severity": "high",
            "cause": "Memory leak in payment processing service due to unclosed database connections",
            "action": "Restarted service and deployed hotfix to properly close DB connections in finally blocks",
            "tags": ["memory-leak", "database", "connection-pooling", "payment-api"],
            "resolution_time_minutes": 45,
            "resolved_by": "Platform Team",
            "preventive_measures": "Added connection pool monitoring and auto-restart on high memory threshold"
        },
        {
            "alert_id": "INC-002",
            "severity": "critical",
            "cause": "Connection pool exhausted due to long-running queries and no timeout configuration",
            "action": "Killed long-running queries, increased pool size from 100 to 150, added query timeouts",
            "tags": ["database", "connection-pool", "performance", "query-optimization"],
            "resolution_time_minutes": 30,
            "resolved_by": "Database Team",
            "preventive_measures": "Set query timeout to 30s, implemented slow query monitoring and alerting"
        },
        {
            "alert_id": "INC-003",
            "severity": "medium",
            "cause": "JWT token validation failing due to clock skew between auth service and user service",
            "action": "Synchronized system clocks using NTP and added clock skew tolerance of 5 minutes",
            "tags": ["authentication", "jwt", "clock-skew", "user-service"],
            "resolution_time_minutes": 60,
            "resolved_by": "Security Team",
            "preventive_measures": "Enabled NTP sync monitoring and added clock drift alerts"
        },
        {
            "alert_id": "INC-004",
            "severity": "high",
            "cause": "Redis cache miss rate high due to cache key pattern change in recent deployment",
            "action": "Rolled back deployment, updated cache warming strategy to use new key pattern",
            "tags": ["cache", "redis", "deployment", "cache-invalidation"],
            "resolution_time_minutes": 25,
            "resolved_by": "Backend Team",
            "preventive_measures": "Added cache hit rate validation in pre-production environment"
        },
        {
            "alert_id": "INC-005",
            "severity": "critical",
            "cause": "Payment API latency spike caused by database query N+1 problem after ORM upgrade",
            "action": "Implemented eager loading for related entities, added database query caching",
            "tags": ["performance", "database", "n+1-query", "payment-api", "orm"],
            "resolution_time_minutes": 90,
            "resolved_by": "Backend Team",
            "preventive_measures": "Added SQL query analyzer in CI/CD, set up APM query performance monitoring"
        }
    ]
    
    return feedback_entries


def insert_feedback_to_vectorstore(collection, embedding_model, feedback_entries):
    """
    Insert structured feedback into vector store as searchable knowledge chunks.
    Each feedback entry becomes a rich, searchable document.
    """
    print(f"💾 Inserting {len(feedback_entries)} feedback entries into vector store...")
    
    documents = []
    metadatas = []
    ids = []
    
    for feedback in feedback_entries:
        # Create a comprehensive text representation for embedding
        # This combines all the key information for semantic search
        doc_text = (
            f"Incident {feedback['alert_id']} Resolution: "
            f"Cause: {feedback['cause']} "
            f"Action: {feedback['action']} "
            f"Preventive measures: {feedback['preventive_measures']} "
            f"Tags: {', '.join(feedback['tags'])}"
        )
        
        documents.append(doc_text)
        
        # Store full structured feedback as metadata
        metadatas.append({
            "type": "feedback",  # Mark this as feedback (vs original incident)
            "alert_id": feedback['alert_id'],
            "severity": feedback['severity'],
            "cause": feedback['cause'],
            "action": feedback['action'],
            "tags": json.dumps(feedback['tags']),
            "resolution_time_minutes": str(feedback['resolution_time_minutes']),
            "resolved_by": feedback['resolved_by'],
            "preventive_measures": feedback['preventive_measures']
        })
        
        # Use unique ID for feedback (different from incident ID)
        ids.append(f"FEEDBACK-{feedback['alert_id']}")
    
    # Generate embeddings using OpenAI
    response = embedding_model.embeddings.create(
        input=documents,
        model="text-embedding-3-small"
    )
    embeddings = [item.embedding for item in response.data]
    
    # Add to ChromaDB
    collection.add(
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    
    print(f"✅ Inserted {len(feedback_entries)} feedback entries successfully\n")


def display_feedback(feedback_entries):
    """Display feedback entries in a readable format."""
    print("\n" + "="*80)
    print("STRUCTURED FEEDBACK ENTRIES")
    print("="*80 + "\n")
    
    for fb in feedback_entries:
        print(f"Feedback for: {fb['alert_id']} [{fb['severity'].upper()}]")
        print(f"Cause: {fb['cause']}")
        print(f"Action: {fb['action']}")
        print(f"Tags: {', '.join(fb['tags'])}")
        print(f"Resolution Time: {fb['resolution_time_minutes']} minutes")
        print(f"Resolved By: {fb['resolved_by']}")
        print(f"Prevention: {fb['preventive_measures']}")
        print("-" * 80)


if __name__ == "__main__":
    print("\n🔧 Stage 3: Add Structured Feedback to Vector Store\n")
    print("="*80 + "\n")
    
    # Step 1: Show the feedback schema
    print("📋 Feedback Schema:")
    schema = create_feedback_schema()
    print(json.dumps(schema, indent=2))
    print()
    
    # Step 2: Load embedding model and vector store
    print("📦 Initializing OpenAI client...")
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Please set it in .env file")
    embedding_model = OpenAI(api_key=api_key)
    
    print("🗄️  Initializing vector store...")
    client = chromadb.Client(Settings(is_persistent=False, anonymized_telemetry=False))
    collection = client.get_or_create_collection(name="observability_incidents")
    
    # Step 3: Add baseline incidents (from stage 2)
    print("💾 Adding baseline incidents...")
    from stage2_vector_store import insert_incidents_to_vectorstore
    incidents = create_sample_incidents()
    insert_incidents_to_vectorstore(collection, embedding_model, incidents)
    
    # Step 4: Create and display feedback
    feedback_entries = create_sample_feedback()
    display_feedback(feedback_entries)
    
    # Step 5: Insert feedback into vector store
    insert_feedback_to_vectorstore(collection, embedding_model, feedback_entries)
    
    # Step 6: Verify total count
    total_count = collection.count()
    print(f"\n✅ Stage 3 Complete!")
    print(f"📊 Vector store now contains {total_count} documents:")
    print(f"   - {len(incidents)} baseline incidents")
    print(f"   - {len(feedback_entries)} feedback entries")
    print("📝 Ready for retrieval queries!\n")

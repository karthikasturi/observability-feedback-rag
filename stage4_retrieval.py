"""
Stage 4: Build Retrieval Pipeline

This stage demonstrates:
- Creating a retrieval pipeline that queries the vector store
- Filtering results by type (incidents vs feedback)
- Ranking and displaying relevant matches
- Understanding semantic similarity in the context of observability
"""

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from stage1_setup_data import create_sample_incidents
from stage2_vector_store import insert_incidents_to_vectorstore
from stage3_add_feedback import create_sample_feedback, insert_feedback_to_vectorstore
import json
import os
from typing import List, Dict, Tuple
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# STAGE 4: RETRIEVAL PIPELINE
# ============================================================================

class ObservabilityRAGRetriever:
    """
    A simple RAG retriever for observability incidents and feedback.
    Handles semantic search and result formatting.
    """
    
    def __init__(self, collection, embedding_model):
        self.collection = collection
        self.embedding_model = embedding_model
    
    def retrieve(self, query: str, n_results: int = 5, 
                 result_type: str = None) -> List[Dict]:
        """
        Retrieve relevant documents from the vector store.
        
        Args:
            query: Natural language query about an incident or issue
            n_results: Number of results to return
            result_type: Filter by 'feedback' or 'incident', or None for all
        
        Returns:
            List of matching documents with metadata
        """
        # Generate query embedding using OpenAI
        response = self.embedding_model.embeddings.create(
            input=[query],
            model="text-embedding-3-small"
        )
        query_embedding = [response.data[0].embedding]
        
        # Build filter if needed
        where_filter = None
        if result_type == "feedback":
            where_filter = {"type": "feedback"}
        elif result_type == "incident":
            where_filter = {"type": {"$ne": "feedback"}}  # Not feedback = incident
        
        # Query vector store
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=where_filter if where_filter else None
        )
        
        # Format results
        formatted_results = []
        for doc, metadata, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            formatted_results.append({
                'document': doc,
                'metadata': metadata,
                'similarity_score': 1 - distance,  # Convert distance to similarity
                'distance': distance
            })
        
        return formatted_results
    
    def display_results(self, results: List[Dict], title: str = "Search Results"):
        """Pretty print retrieval results."""
        print("\n" + "="*80)
        print(f"{title}")
        print("="*80 + "\n")
        
        if not results:
            print("No results found.")
            return
        
        for i, result in enumerate(results, 1):
            metadata = result['metadata']
            is_feedback = metadata.get('type') == 'feedback'
            
            print(f"{i}. {'[FEEDBACK]' if is_feedback else '[INCIDENT]'} "
                  f"Alert ID: {metadata.get('alert_id', 'N/A')}")
            print(f"   Similarity: {result['similarity_score']:.3f}")
            print(f"   Severity: {metadata.get('severity', 'N/A').upper()}")
            
            if is_feedback:
                print(f"   Cause: {metadata.get('cause', 'N/A')}")
                print(f"   Action: {metadata.get('action', 'N/A')}")
                print(f"   Resolution Time: {metadata.get('resolution_time_minutes', 'N/A')} min")
                print(f"   Resolved By: {metadata.get('resolved_by', 'N/A')}")
            else:
                print(f"   Service: {metadata.get('service', 'N/A')}")
                print(f"   Description: {result['document'][:100]}...")
            
            print("-" * 80)


def run_sample_queries(retriever: ObservabilityRAGRetriever):
    """Run several sample queries to demonstrate the retrieval pipeline."""
    
    queries = [
        {
            "query": "database connection issues",
            "description": "Looking for database connection problems",
            "filter_type": None
        },
        {
            "query": "memory leak in payment service",
            "description": "Searching for memory-related issues in payment systems",
            "filter_type": "feedback"  # Only want feedback/resolutions
        },
        {
            "query": "high latency and slow performance",
            "description": "Performance degradation issues",
            "filter_type": None
        },
        {
            "query": "authentication failures",
            "description": "Auth-related problems",
            "filter_type": "feedback"
        }
    ]
    
    for i, query_info in enumerate(queries, 1):
        print(f"\n{'='*80}")
        print(f"QUERY {i}: {query_info['description']}")
        print(f"Query Text: '{query_info['query']}'")
        print(f"Filter: {query_info['filter_type'] or 'All types'}")
        print(f"{'='*80}")
        
        results = retriever.retrieve(
            query=query_info['query'],
            n_results=3,
            result_type=query_info['filter_type']
        )
        
        retriever.display_results(
            results,
            title=f"Top 3 Results for: {query_info['query']}"
        )
        
        print("\n")


if __name__ == "__main__":
    print("\n🔧 Stage 4: Build Retrieval Pipeline\n")
    print("="*80 + "\n")
    
    # Step 1: Setup vector store with data
    print("📦 Setting up OpenAI client and vector store...")
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Please set it in .env file")
    embedding_model = OpenAI(api_key=api_key)
    client = chromadb.Client(Settings(is_persistent=False, anonymized_telemetry=False))
    collection = client.get_or_create_collection(name="observability_incidents")
    
    # Step 2: Load incidents and feedback
    print("💾 Loading incidents and feedback...")
    incidents = create_sample_incidents()
    insert_incidents_to_vectorstore(collection, embedding_model, incidents)
    
    feedback_entries = create_sample_feedback()
    insert_feedback_to_vectorstore(collection, embedding_model, feedback_entries)
    
    print(f"✅ Loaded {collection.count()} total documents\n")
    
    # Step 3: Create retriever
    print("🔍 Creating RAG retriever...")
    retriever = ObservabilityRAGRetriever(collection, embedding_model)
    print("✅ Retriever ready\n")
    
    # Step 4: Run sample queries
    print("🚀 Running sample queries...")
    run_sample_queries(retriever)
    
    print("\n✅ Stage 4 Complete!")
    print("📝 Retrieval pipeline is working - ready for end-to-end RAG!\n")

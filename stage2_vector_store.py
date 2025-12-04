"""
Stage 2: Create Embedding Model and Vector Store

This stage demonstrates:
- Using OpenAI's text-embedding-3-small model for embeddings
- Setting up ChromaDB as a vector store
- Inserting baseline incidents into the vector store
- Querying to verify data is stored correctly
"""

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from stage1_setup_data import create_sample_incidents
import json
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# STAGE 2: SETUP EMBEDDING MODEL AND VECTOR STORE
# ============================================================================

def initialize_embedding_model():
    """
    Initialize OpenAI client for generating embeddings.
    Using 'text-embedding-3-small' - cost-effective and high-quality embeddings.
    """
    print("📦 Initializing OpenAI client for embeddings...")
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables. Please set it in .env file")
    
    client = OpenAI(api_key=api_key)
    print("✅ OpenAI client initialized\n")
    return client


def initialize_vector_store():
    """
    Initialize ChromaDB as an in-memory vector store.
    Creates a collection for storing observability incidents.
    """
    print("🗄️  Initializing ChromaDB vector store...")
    
    # Create in-memory ChromaDB client
    client = chromadb.Client(Settings(
        is_persistent=False,  # In-memory for this demo
        anonymized_telemetry=False
    ))
    
    # Create or get collection for incidents
    collection = client.get_or_create_collection(
        name="observability_incidents",
        metadata={"description": "Observability incidents and alerts"}
    )
    
    print("✅ Vector store initialized\n")
    return client, collection


def insert_incidents_to_vectorstore(collection, embedding_model, incidents):
    """
    Convert incidents to text, generate embeddings, and store in vector DB.
    Each incident becomes a searchable document.
    """
    print(f"💾 Inserting {len(incidents)} incidents into vector store...")
    
    documents = []
    metadatas = []
    ids = []
    
    for incident in incidents:
        # Create a text representation of the incident for embedding
        doc_text = (
            f"Alert {incident['alert_id']}: {incident['description']} "
            f"Service: {incident['service']}. Severity: {incident['severity']}."
        )
        
        documents.append(doc_text)
        
        # Store metadata for retrieval
        metadatas.append({
            "alert_id": incident['alert_id'],
            "service": incident['service'],
            "severity": incident['severity'],
            "timestamp": incident['timestamp'],
            "metrics": json.dumps(incident['metrics'])
        })
        
        ids.append(incident['alert_id'])
    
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
    
    print(f"✅ Inserted {len(incidents)} incidents successfully\n")


def test_basic_query(collection, embedding_model, query_text):
    """
    Test the vector store by running a simple semantic search query.
    """
    print(f"🔍 Testing query: '{query_text}'\n")
    
    # Generate embedding for the query
    response = embedding_model.embeddings.create(
        input=[query_text],
        model="text-embedding-3-small"
    )
    query_embedding = [response.data[0].embedding]
    
    # Search in vector store
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )
    
    print("Top 3 matching incidents:")
    print("-" * 80)
    
    for i, (doc, metadata, distance) in enumerate(zip(
        results['documents'][0],
        results['metadatas'][0],
        results['distances'][0]
    )):
        print(f"\n{i+1}. Alert ID: {metadata['alert_id']}")
        print(f"   Service: {metadata['service']}")
        print(f"   Severity: {metadata['severity']}")
        print(f"   Description: {doc}")
        print(f"   Similarity Score: {1 - distance:.3f}")  # Convert distance to similarity
    
    print("\n" + "-" * 80)


if __name__ == "__main__":
    print("\n🔧 Stage 2: Setup Vector Store and Insert Baseline Incidents\n")
    print("="*80 + "\n")
    
    # Step 1: Load embedding model
    embedding_model = initialize_embedding_model()
    
    # Step 2: Initialize vector store
    client, collection = initialize_vector_store()
    
    # Step 3: Get sample incidents from Stage 1
    incidents = create_sample_incidents()
    
    # Step 4: Insert incidents into vector store
    insert_incidents_to_vectorstore(collection, embedding_model, incidents)
    
    # Step 5: Test with a sample query
    test_query = "memory issues in payment service"
    test_basic_query(collection, embedding_model, test_query)
    
    print("\n✅ Stage 2 Complete!")
    print("📝 Vector store is ready with baseline incidents\n")

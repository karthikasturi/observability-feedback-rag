"""
Stage 5: Complete RAG Pipeline with New Alert Handling

This stage demonstrates:
- End-to-end RAG pipeline for observability
- Handling a NEW incoming alert
- Retrieving relevant past feedback from the knowledge base
- Generating a grounded response with context from past resolutions
- Showing how RAG helps reduce MTTR (Mean Time To Resolution)
"""

import chromadb
from chromadb.config import Settings
from openai import OpenAI
from stage1_setup_data import create_sample_incidents
from stage2_vector_store import insert_incidents_to_vectorstore
from stage3_add_feedback import create_sample_feedback, insert_feedback_to_vectorstore
from stage4_retrieval import ObservabilityRAGRetriever
import json
import os
from typing import List, Dict
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# STAGE 5: COMPLETE RAG PIPELINE - GROUNDED RESPONSE GENERATION
# ============================================================================

class ObservabilityRAGSystem:
    """
    Complete RAG system for observability alerts.
    Combines retrieval with response generation.
    """
    
    def __init__(self, collection, embedding_model):
        self.retriever = ObservabilityRAGRetriever(collection, embedding_model)
    
    def handle_new_alert(self, new_alert: Dict) -> Dict:
        """
        Process a new incoming alert using RAG.
        
        Args:
            new_alert: Dictionary containing alert information
            
        Returns:
            Dictionary with retrieved context and suggested actions
        """
        # Create search query from the alert
        query = (
            f"{new_alert['description']} "
            f"Service: {new_alert['service']} "
            f"Severity: {new_alert['severity']}"
        )
        
        print(f"\n{'='*80}")
        print("🚨 NEW ALERT RECEIVED")
        print(f"{'='*80}")
        print(f"Alert ID: {new_alert['alert_id']}")
        print(f"Service: {new_alert['service']}")
        print(f"Severity: {new_alert['severity'].upper()}")
        print(f"Description: {new_alert['description']}")
        print(f"Timestamp: {new_alert['timestamp']}")
        print(f"{'='*80}\n")
        
        # Retrieve relevant past incidents and feedback
        print("🔍 Searching knowledge base for similar incidents...")
        all_results = self.retriever.retrieve(query, n_results=5)
        
        # Separate incidents and feedback
        past_incidents = [r for r in all_results if r['metadata'].get('type') != 'feedback']
        past_feedback = [r for r in all_results if r['metadata'].get('type') == 'feedback']
        
        # Display what we found
        print(f"\n📊 Found {len(past_incidents)} similar incidents and {len(past_feedback)} resolution feedback entries\n")
        
        # Generate grounded response
        response = self._generate_grounded_response(
            new_alert, 
            past_incidents, 
            past_feedback
        )
        
        return response
    
    def _generate_grounded_response(self, alert: Dict, 
                                   past_incidents: List[Dict],
                                   past_feedback: List[Dict]) -> Dict:
        """
        Generate a response grounded in past knowledge.
        In a real system, this would call an LLM with the retrieved context.
        For this demo, we extract and format the knowledge.
        """
        print(f"\n{'='*80}")
        print("📋 KNOWLEDGE-GROUNDED RESPONSE")
        print(f"{'='*80}\n")
        
        response = {
            "alert_id": alert['alert_id'],
            "timestamp": datetime.now().isoformat(),
            "similar_past_incidents": [],
            "recommended_actions": [],
            "relevant_tags": set(),
            "estimated_resolution_time": None,
            "similar_resolutions": []
        }
        
        # Extract insights from past feedback
        if past_feedback:
            print("✅ FOUND RELEVANT PAST RESOLUTIONS:\n")
            
            for i, fb in enumerate(past_feedback[:3], 1):
                meta = fb['metadata']
                similarity = fb['similarity_score']
                
                print(f"{i}. Similar incident: {meta['alert_id']} (Similarity: {similarity:.3f})")
                print(f"   Root Cause: {meta['cause']}")
                print(f"   Action Taken: {meta['action']}")
                print(f"   Resolution Time: {meta['resolution_time_minutes']} minutes")
                print(f"   Resolved By: {meta['resolved_by']}")
                print(f"   Prevention: {meta['preventive_measures']}")
                print()
                
                # Add to response
                response['similar_resolutions'].append({
                    "alert_id": meta['alert_id'],
                    "similarity": similarity,
                    "cause": meta['cause'],
                    "action": meta['action'],
                    "resolution_time": meta['resolution_time_minutes']
                })
                
                response['recommended_actions'].append(meta['action'])
                
                # Extract tags
                tags = json.loads(meta.get('tags', '[]'))
                response['relevant_tags'].update(tags)
                
                # Estimate resolution time (average of similar incidents)
                if response['estimated_resolution_time'] is None:
                    response['estimated_resolution_time'] = 0
                response['estimated_resolution_time'] += int(meta['resolution_time_minutes'])
        
        if response['estimated_resolution_time']:
            response['estimated_resolution_time'] = response['estimated_resolution_time'] // len(past_feedback[:3])
        
        # Summary recommendation
        print("-" * 80)
        print("\n🎯 RECOMMENDED ACTIONS (Based on Past Resolutions):\n")
        
        if response['recommended_actions']:
            for i, action in enumerate(response['recommended_actions'][:3], 1):
                print(f"{i}. {action}")
        else:
            print("⚠️  No exact matches found. Consider manual investigation.")
        
        print(f"\n⏱️  Estimated Resolution Time: {response['estimated_resolution_time'] or 'Unknown'} minutes")
        print(f"🏷️  Relevant Tags: {', '.join(list(response['relevant_tags'])[:5])}")
        
        print(f"\n{'='*80}\n")
        
        return response


def create_new_alert_scenarios() -> List[Dict]:
    """
    Create new alert scenarios to test the RAG system.
    These are "unseen" alerts that the system hasn't encountered before.
    """
    scenarios = [
        {
            "alert_id": "INC-NEW-001",
            "timestamp": datetime.now().isoformat(),
            "severity": "high",
            "service": "payment-api",
            "description": "Payment API experiencing high memory consumption. Memory at 89% and climbing.",
            "metrics": {"memory_percent": 89, "cpu_percent": 52}
        },
        {
            "alert_id": "INC-NEW-002",
            "timestamp": datetime.now().isoformat(),
            "severity": "critical",
            "service": "order-service",
            "description": "Database connection pool exhausted in order service. Unable to process orders.",
            "metrics": {"active_connections": 150, "max_connections": 150}
        },
        {
            "alert_id": "INC-NEW-003",
            "timestamp": datetime.now().isoformat(),
            "severity": "medium",
            "service": "api-gateway",
            "description": "JWT token validation errors increasing. 8% of authentication requests failing.",
            "metrics": {"error_rate": 8.1, "request_count": 5000}
        }
    ]
    
    return scenarios


if __name__ == "__main__":
    print("\n🔧 Stage 5: Complete RAG Pipeline - Handle New Alerts\n")
    print("="*80 + "\n")
    
    # Step 1: Setup the complete system
    print("📦 Setting up RAG system...")
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Please set it in .env file")
    embedding_model = OpenAI(api_key=api_key)
    client = chromadb.Client(Settings(is_persistent=False, anonymized_telemetry=False))
    collection = client.get_or_create_collection(name="observability_incidents")
    
    # Step 2: Populate knowledge base
    print("💾 Populating knowledge base with historical data...")
    incidents = create_sample_incidents()
    insert_incidents_to_vectorstore(collection, embedding_model, incidents)
    
    feedback_entries = create_sample_feedback()
    insert_feedback_to_vectorstore(collection, embedding_model, feedback_entries)
    
    print(f"✅ Knowledge base ready with {collection.count()} documents\n")
    
    # Step 3: Initialize RAG system
    print("🤖 Initializing RAG system...")
    rag_system = ObservabilityRAGSystem(collection, embedding_model)
    print("✅ RAG system ready\n")
    
    # Step 4: Process new alerts
    print("🚀 Processing new incoming alerts...\n")
    new_alerts = create_new_alert_scenarios()
    
    for i, alert in enumerate(new_alerts, 1):
        print(f"\n{'#'*80}")
        print(f"# SCENARIO {i} of {len(new_alerts)}")
        print(f"{'#'*80}\n")
        
        # Process alert through RAG
        response = rag_system.handle_new_alert(alert)
        
        # Show the power of RAG
        print("💡 RAG IMPACT:")
        print(f"   - Retrieved {len(response['similar_resolutions'])} similar past resolutions")
        print(f"   - Provided {len(response['recommended_actions'])} actionable recommendations")
        print(f"   - Estimated resolution time based on historical data")
        print(f"   - Reduced time to find solution from manual search\n")
        
        if i < len(new_alerts):
            input("Press Enter to continue to next scenario...")
    
    print("\n" + "="*80)
    print("✅ Stage 5 Complete - Full RAG Pipeline Demonstrated!")
    print("="*80)
    print("\n📊 SUMMARY:")
    print("   ✓ RAG system retrieves relevant past incidents")
    print("   ✓ Structured feedback provides actionable resolution steps")
    print("   ✓ Knowledge base reduces Mean Time To Resolution (MTTR)")
    print("   ✓ Teams benefit from organizational learning and past experiences")
    print("\n🎓 This demonstrates how RAG transforms observability data into actionable knowledge!\n")

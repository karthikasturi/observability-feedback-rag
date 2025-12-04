"""
Stage 1: Setup Imports and Create Dummy Observability Incident Data

This stage demonstrates:
- Basic imports needed for the RAG pipeline
- Creating sample observability incidents (alerts, errors, outages)
- Defining the data structure for incidents
"""

import json
from datetime import datetime
from typing import List, Dict

# ============================================================================
# STAGE 1: CREATE DUMMY OBSERVABILITY INCIDENT DATA
# ============================================================================

def create_sample_incidents() -> List[Dict]:
    """
    Create sample observability incidents that would typically come from
    monitoring systems, APM tools, or log aggregators.
    """
    incidents = [
        {
            "alert_id": "INC-001",
            "timestamp": "2024-12-01T10:30:00Z",
            "severity": "high",
            "service": "payment-api",
            "description": "High memory usage detected in payment-api service. Memory consumption at 92%.",
            "metrics": {"memory_percent": 92, "cpu_percent": 45}
        },
        {
            "alert_id": "INC-002",
            "timestamp": "2024-12-01T11:15:00Z",
            "severity": "critical",
            "service": "database",
            "description": "Database connection pool exhausted. Max connections reached (100/100).",
            "metrics": {"active_connections": 100, "max_connections": 100}
        },
        {
            "alert_id": "INC-003",
            "timestamp": "2024-12-01T14:20:00Z",
            "severity": "medium",
            "service": "user-service",
            "description": "Elevated error rate in user authentication endpoint. 5% of requests failing.",
            "metrics": {"error_rate": 5.2, "request_count": 1000}
        },
        {
            "alert_id": "INC-004",
            "timestamp": "2024-12-02T09:00:00Z",
            "severity": "high",
            "service": "cache-service",
            "description": "Redis cache hit rate dropped below threshold. Currently at 45%.",
            "metrics": {"cache_hit_rate": 45, "cache_miss_rate": 55}
        },
        {
            "alert_id": "INC-005",
            "timestamp": "2024-12-02T16:45:00Z",
            "severity": "critical",
            "service": "payment-api",
            "description": "Payment API response time degraded. P95 latency at 3.5 seconds.",
            "metrics": {"p95_latency_ms": 3500, "p99_latency_ms": 5200}
        }
    ]
    
    return incidents


def print_incidents(incidents: List[Dict]):
    """Pretty print the incidents for review."""
    print("\n" + "="*80)
    print("OBSERVABILITY INCIDENTS")
    print("="*80 + "\n")
    
    for incident in incidents:
        print(f"Alert ID: {incident['alert_id']}")
        print(f"Severity: {incident['severity'].upper()}")
        print(f"Service: {incident['service']}")
        print(f"Description: {incident['description']}")
        print(f"Metrics: {json.dumps(incident['metrics'], indent=2)}")
        print("-" * 80)


if __name__ == "__main__":
    print("\n🔧 Stage 1: Setup and Create Dummy Observability Data\n")
    
    # Create sample incidents
    incidents = create_sample_incidents()
    
    # Display them
    print_incidents(incidents)
    
    print(f"\n✅ Created {len(incidents)} sample incidents")
    print("📝 These incidents will be used to build our RAG knowledge base\n")

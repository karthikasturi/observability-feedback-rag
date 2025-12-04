# Observability Feedback RAG Pipeline

A step-by-step Python tutorial demonstrating how to capture and retrieve structured feedback using RAG (Retrieval-Augmented Generation) pipelines for observability and incident management.

## 🎯 What This Example Demonstrates

This tutorial shows how to build a RAG system that:
- Stores observability incidents and their resolutions in a vector database
- Uses semantic search to find similar past incidents when new alerts occur
- Provides actionable recommendations based on structured feedback from past resolutions
- Reduces Mean Time To Resolution (MTTR) by leveraging organizational knowledge

## 🏗️ Architecture

```
New Alert → Embedding → Vector Store Query → Retrieve Similar Incidents → 
Extract Feedback → Generate Grounded Response → Recommended Actions
```

**Components:**
- **Vector Store**: ChromaDB (in-memory)
- **Embeddings**: OpenAI (`text-embedding-3-small`)
- **Feedback Schema**: Structured JSON (alert_id, severity, cause, action, tags, resolution_time)
- **Retrieval**: Semantic similarity search

## 📋 Prerequisites

- Python 3.8+
- pip package manager
- OpenAI API Key ([Get one here](https://platform.openai.com/api-keys))

## 🚀 Setup

1. **Clone or navigate to this directory:**
   ```bash
   cd observability-feedback-rag
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up your OpenAI API Key:**
   
   Create a `.env` file in this directory:
   ```bash
   cp .env.example .env
   ```
   
   Then edit `.env` and add your OpenAI API key:
   ```
   OPENAI_API_KEY=your_actual_api_key_here
   ```
   
   **Important:** Never commit your `.env` file to version control!

## 📚 Learning Path - 5 Stages

Each stage is a standalone, runnable Python script that builds upon the previous concepts.

### Stage 1: Setup and Create Dummy Data
**File:** `stage1_setup_data.py`

Learn how to:
- Structure observability incident data
- Create sample alerts from monitoring systems
- Define the data model

```bash
python stage1_setup_data.py
```

**Output:** Displays 5 sample observability incidents with different severity levels.

---

### Stage 2: Vector Store and Embeddings
**File:** `stage2_vector_store.py`

Learn how to:
- Initialize ChromaDB vector store
- Use OpenAI's text-embedding-3-small model for embeddings
- Convert incidents to embeddings
- Store and query the vector database

```bash
python stage2_vector_store.py
```

**Output:** Creates vector store, inserts incidents, and runs a test query showing semantic search in action.

---

### Stage 3: Add Structured Feedback
**File:** `stage3_add_feedback.py`

Learn how to:
- Define a structured feedback schema
- Create resolution knowledge from past incidents
- Store feedback as searchable knowledge chunks
- Link feedback to original incidents

```bash
python stage3_add_feedback.py
```

**Output:** Displays the feedback schema and inserts structured resolution data into the vector store.

**Key Schema Fields:**
- `alert_id`: Original incident reference
- `severity`: Incident severity level
- `cause`: Root cause analysis
- `action`: Resolution steps taken
- `tags`: Categorization (e.g., database, memory-leak, performance)
- `resolution_time_minutes`: Time taken to resolve
- `preventive_measures`: How to prevent recurrence

---

### Stage 4: Retrieval Pipeline
**File:** `stage4_retrieval.py`

Learn how to:
- Build a retrieval pipeline
- Query the knowledge base with natural language
- Filter results by type (incidents vs feedback)
- Rank results by semantic similarity

```bash
python stage4_retrieval.py
```

**Output:** Runs multiple sample queries demonstrating semantic search for database issues, memory leaks, performance problems, and authentication failures.

---

### Stage 5: Complete RAG System
**File:** `stage5_complete_rag.py`

Learn how to:
- Handle new incoming alerts
- Retrieve relevant past resolutions
- Generate grounded responses with context
- Provide actionable recommendations
- Estimate resolution time based on history

```bash
python stage5_complete_rag.py
```

**Output:** Processes 3 new alert scenarios, retrieves similar past incidents, and provides knowledge-grounded recommendations for each.

**This is the complete end-to-end RAG pipeline!**

---

## 🎓 Key Concepts

### 1. **Semantic Search**
Unlike keyword matching, semantic search understands meaning. The query "database issues" will match incidents about "connection pool exhausted" even without the word "database."

### 2. **Structured Feedback**
By storing resolutions in a structured format, we can extract actionable insights:
- What was the root cause?
- What action resolved it?
- How long did it take?
- How can we prevent it?

### 3. **RAG for Observability**
RAG bridges the gap between raw alerts and actionable knowledge:
- **Traditional**: Alert fires → Engineer searches docs/Slack → Tries solutions → Eventually resolves
- **With RAG**: Alert fires → System retrieves similar past incidents → Shows proven solutions → Faster resolution

### 4. **Knowledge Accumulation**
Every resolved incident becomes future knowledge. The system gets smarter over time as the team captures more feedback.

## 📊 Example Use Cases

1. **On-Call Support**: Engineers can query past incidents when triaging new alerts
2. **Runbook Generation**: Automatically suggest runbook steps based on past resolutions
3. **Post-Mortem Search**: Find similar incidents for root cause analysis
4. **Training**: New team members can learn from past incident resolutions
5. **Capacity Planning**: Identify recurring patterns and prevent incidents

## 🔧 Customization

### Using Different OpenAI Embedding Models
You can switch to other OpenAI embedding models:
```python
# Larger, more accurate model (higher cost)
response = client.embeddings.create(
    input=text,
    model="text-embedding-3-large"
)

# Legacy model (compatible with older code)
response = client.embeddings.create(
    input=text,
    model="text-embedding-ada-002"
)
```

### Using Local Embeddings (Sentence Transformers)
If you prefer to avoid API costs, you can switch back to local embeddings:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(documents).tolist()
```

### Persistent Storage
Change ChromaDB to persistent mode:
```python
client = chromadb.Client(Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="./chroma_db"
))
```

### Adding More Feedback Fields
Extend the schema in `stage3_add_feedback.py`:
```python
feedback = {
    "alert_id": "...",
    "cost_impact": "$5000",
    "affected_customers": 150,
    "sla_breach": True,
    # ... existing fields
}
```

## 🚧 Production Considerations

For production use, consider:

1. **Persistent Storage**: Use persistent ChromaDB or production vector DBs (Pinecone, Weaviate, Qdrant)
2. **Authentication**: Add auth to protect sensitive incident data
3. **Data Privacy**: Anonymize or redact sensitive information before sending to OpenAI
4. **Scaling**: Implement batch processing for large incident volumes
5. **Cost Management**: Monitor OpenAI API usage and implement caching strategies
6. **Rate Limiting**: Handle OpenAI rate limits with retry logic and exponential backoff
7. **LLM Integration**: Add an LLM (GPT-4, Claude) to generate natural language responses
8. **Monitoring**: Track retrieval quality and user feedback
9. **Version Control**: Version your embeddings and feedback schema
10. **CI/CD Integration**: Automatically ingest incidents from your monitoring tools

## 📖 Further Reading

- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [RAG Overview](https://arxiv.org/abs/2005.11401)
- [Vector Databases Explained](https://www.pinecone.io/learn/vector-database/)
- [OpenAI Best Practices](https://platform.openai.com/docs/guides/embeddings/best-practices)

## 🤝 Contributing

This is a learning example. Feel free to:
- Add more stages (e.g., LLM integration, web UI)
- Extend the feedback schema
- Add evaluation metrics
- Create real-world datasets

## 📝 License

This example is for educational purposes. Use freely for learning and experimentation.

## 💡 Tips for Learners

1. **Run each stage independently** to understand the building blocks
2. **Modify the sample data** to match your domain (e.g., security alerts, application errors)
3. **Experiment with queries** in Stage 4 to see how semantic search works
4. **Add your own feedback** in Stage 3 to build domain-specific knowledge
5. **Compare results** with and without RAG to see the value

---

**Happy Learning! 🎉**

If you have questions or want to extend this example, consider:
- Adding more sophisticated filtering (by date, service, severity)
- Implementing feedback loops (track which recommendations were helpful)
- Building a simple web UI with Streamlit or Gradio
- Integrating with real monitoring tools (Datadog, New Relic, Prometheus)

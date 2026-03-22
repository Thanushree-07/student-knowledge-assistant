# Student Knowledge Assistant (RAG)

A Retrieval-Augmented Generation (RAG) system that answers student queries 
using official college documents like handbooks, placement policies, and library rules.

## Features
- Multi-format document support (PDF, DOCX, TXT)
- Semantic search using sentence transformers
- Metadata filtering by document type, year, and department
- Access control for restricted documents
- Conversation memory across chat turns
- Source citations for every answer

## Tech Stack
- LangChain
- ChromaDB
- HuggingFace Embeddings (all-MiniLM-L6-v2)
- Ollama (phi model)
- Streamlit

## Setup

### 1. Install dependencies
pip install -r requirements.txt

### 2. Start Ollama
ollama run phi

### 3. Add documents to data/ folder
Follow the naming convention:
<doc_type>_<department>_<year>_v<version>_<access>.<ext>

Example: placement_general_2025_v1_public.pdf

### 4. Run ingestion
python ingest.py

### 5. Start the app
streamlit run rag.py

## Project Structure
student-knowledge-assistant/
├── data/              # College documents
├── vector_db/         # Auto-generated, do not push
├── ingest.py          # Document ingestion pipeline
├── rag.py             # Streamlit chat application
└── requirements.txt

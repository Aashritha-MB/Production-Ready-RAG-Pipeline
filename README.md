# Production-Ready RAG Pipeline

This project demonstrates a simple Retrieval-Augmented Generation (RAG) pipeline built using Python, LangChain, and ChromaDB. The system loads company documents, converts them into vector embeddings, stores them in a vector database, and retrieves relevant information to answer user queries.

## Features

- Semantic document chunking using RecursiveCharacterTextSplitter
- Vector database storage with ChromaDB
- Retrieval-based question answering
- Source document tracing
- Logging and basic error handling

## Tech Stack

- Python
- LangChain
- ChromaDB
- OpenAI / FakeEmbeddings

## Project Files

- `appp.py` → Main pipeline code
- `company_docs.txt` → Sample company document
- `requirements.txt` → Required dependencies
- `README.md` → Project documentation

## Installation

Install required packages:

```bash
pip install -r requirements.txt
# Sanskrit-Document-Retrieval-Augmented-Generation-RAG-System

This project implements a **Retrieval Augmented Generation (RAG)** based Question-Answering system for Sanskrit text.  
It takes a Sanskrit `.docx` document as input, processes it, retrieves relevant information using vector search, and generates Sanskrit answers locally using an LLaMA model.
Embedding Model: sentence-transformers (`all-MiniLM-L6-v2`)
Vector DB: FAISS
Inference: llama-cpp-python
Document reading: python-docx
Development: Python, VS Code
Environment: Virtual environment (venv)


Activate environment : .\venv\Scripts\activate
Install requirements : pip install -r requirements.txt
Run the code: python .\code\main.py

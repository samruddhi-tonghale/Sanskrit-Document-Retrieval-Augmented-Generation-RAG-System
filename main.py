# ----------------- LOAD LIBRARIES -----------------
from docx import Document
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from llama_cpp import Llama

# ----------------- LOAD DOCX -----------------

def load_docx(path):
    doc = Document(path)
    text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return text

if __name__ == "__main__":
    file_path = "D:\ImmverseAI\RAG_Sanskrit_Samruddhi_Tonghale\data\Rag-docs.docx"
    text = load_docx(file_path)
    print("Document Loaded Successfully!\n")
    print(text[:1000])

# ----------------- CHUNKING -----------------

def chunk_text(text, chunk_size=1200, overlap=100):
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        chunks.append(chunk)

        # move ahead
        if end == text_length:
            break  # stop at end of text

        start = end - overlap

    return chunks


# Run chunking
chunks = chunk_text(text)
print("\nTotal Chunks Created:", len(chunks))
print("\nSample Chunk:\n")
print(chunks[0])

print("\nCreating Embeddings...")

# ----------------- EMBEDDING & FAISS INDEXING -----------------

# Load embedding model
embedder = SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')

# Convert chunks to embeddings
embeddings = embedder.encode(chunks, convert_to_numpy=True, show_progress_bar=True)

# Normalize embeddings for cosine similarity
embeddings = embeddings.astype('float32')
faiss.normalize_L2(embeddings)

# Create FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

print("Embeddings & FAISS index created successfully!")

# ----------------- RETRIEVAL FUNCTION -----------------

def retrieve(query, top_k=2):
    q_emb = embedder.encode([query], convert_to_numpy=True)
    q_emb = q_emb.astype('float32')
    faiss.normalize_L2(q_emb)

    distances, indices = index.search(q_emb, top_k)

    print("\nRetrieved Chunks:\n")
    for i, idx in enumerate(indices[0]):
        print(f"Chunk {idx} (Score: {distances[0][i]:.4f})")
        print(chunks[idx][:500], "\n")

    return indices

# Example query
#query = "कृष्ण"   # ask something related to Krishna in Sanskrit
#query = "कृष्णस्य वर्णनं कथम् अस्ति?"
query = input("किं पृच्छसि? (Enter your question in Sanskrit): ")    #For example कृष्णस्य वर्णनं कथम् अस्ति?, कालीदासः कः?, भोजराजः किं अवदत?
indices = retrieve(query)

# ----------------- LLaMA INFERENCE -----------------

# Load LLaMA model
llm = Llama(
    model_path="D:/ImmverseAI/RAG_Sanskrit_Samruddhi_Tonghale/models/llama-2-7b-chat.Q4_0.gguf",
    n_ctx=4096,   # context window
    n_threads=6   # CPU threads (change to match CPU cores)
)

# Combine retrieved chunks
context = "\n".join([chunks[i] for i in indices[0]])


#Prompt format for Sanskrit answering
prompt = f"""
You are a knowledgeable Sanskrit scholar. Read the following context and answer the question in pure Sanskrit only.

Context:
{context}

Question: {query}

Answer:
"""

# ----Generate answer in Sanskrit and ensure no English is used----
# prompt = f"""
# You are a highly knowledgeable Sanskrit scholar and language expert.
# You must answer ONLY in pure classical Sanskrit (संस्कृतम्) without using English.

# Context (ग्रन्थांशः):
# {context}

# Question (प्रश्नः): {query}

# उत्तरम् (Answer in Sanskrit only):
# """

# print("\nGenerating Answer...\n")

output = llm(prompt, max_tokens=300)
print(output["choices"][0]["text"])

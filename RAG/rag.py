import anthropic
from dotenv import load_dotenv
import os
import re
import numpy as np
import voyageai

load_dotenv()

api_key = os.getenv("ANTHROPIC_API_KEY")
voyage_api_key = os.getenv("VOYAGE_API_KEY")

print("API Key loaded:", api_key[:10] if api_key else "NOT FOUND")
print("Voyage Key loaded:", voyage_api_key[:10] if voyage_api_key else "NOT FOUND")

client = anthropic.Anthropic(api_key=api_key)
voyage_client = voyageai.Client(api_key=voyage_api_key)

model = "claude-sonnet-4-6"


def add_user_message(messages, text):
    user_message = {"role": "user", "content": text}
    messages.append(user_message)


def chat(messages, system=None, temperature=1.0):
    params = {
        "model": model,
        "max_tokens": 1000,
        "messages": messages,
        "temperature": temperature
    }
    if system:
        params["system"] = system
    response = client.messages.create(**params)
    return response.content[0].text


def chunk_by_char(text, chunk_size=150, chunk_overlap=20):
    chunks = []
    start_idx = 0
    while start_idx < len(text):
        end_idx = min(start_idx + chunk_size, len(text))
        chunks.append(text[start_idx:end_idx])
        start_idx = end_idx - chunk_overlap if end_idx < len(text) else len(text)
    return chunks


def chunk_by_section(document_text):
    return re.split(r"\n## ", document_text)


def chunk_by_sentence(text, max_sentences_per_chunk=5, overlap_sentences=1):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks = []
    start_idx = 0
    while start_idx < len(sentences):
        end_idx = min(start_idx + max_sentences_per_chunk, len(sentences))
        chunks.append(" ".join(sentences[start_idx:end_idx]))
        start_idx += max_sentences_per_chunk - overlap_sentences
        if start_idx < 0:
            start_idx = 0
    return chunks


def generate_embedding(text):
    """
    Generate embeddings using Voyage AI (Anthropic's embedding partner).
    Accepts a single string or a list of strings.
    Returns a single embedding or list of embeddings accordingly.
    """
    if isinstance(text, str):
        result = voyage_client.embed([text], model="voyage-3")
        return result.embeddings[0]   # single embedding vector
    else:
        result = voyage_client.embed(text, model="voyage-3")
        return result.embeddings      # list of embedding vectors


class VectorIndex:
    """Simple in-memory vector store with cosine similarity search."""

    def __init__(self):
        self.vectors = []
        self.docs = []

    def add_vector(self, embedding, doc):
        self.vectors.append(np.array(embedding))
        self.docs.append(doc)

    def _cosine_similarity(self, a, b):
        a, b = np.array(a), np.array(b)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / norm) if norm > 0 else 0.0

    def search(self, query_embedding, top_k=2):
        if not self.vectors:
            return []
        query = np.array(query_embedding)
        scores = [self._cosine_similarity(query, v) for v in self.vectors]
        ranked = sorted(zip(self.docs, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ── Part 1: Sentence chunking + summarisation ────────────────────────────────

sample_text = """
Bitcoin is a decentralized digital currency. It was invented in 2008 by an unknown person
using the name Satoshi Nakamoto. Transactions are verified by network nodes through cryptography.
Bitcoin is unique in that there are a finite number of them: 21 million.
It has become the world's most popular cryptocurrency. Many investors see it as digital gold.
"""

chunks = chunk_by_sentence(sample_text)
print(f"Total chunks: {len(chunks)}\n")

for i, chunk in enumerate(chunks):
    messages = []
    add_user_message(messages, f"Summarise this text in one sentence:\n\n{chunk}")
    response = chat(messages)
    print(f"Chunk {i + 1}: {chunk.strip()}")
    print(f"Summary : {response}\n")


# ── Part 2: Section chunking + vector search ─────────────────────────────────

sample_report = """# Annual Report 2024

## Executive Summary
This year was transformative for the organisation across all departments.

## Software Engineering
The software engineering department delivered 3 major product releases.
They migrated the core platform to AWS, reducing infrastructure costs by 40%.
The team grew from 12 to 18 engineers and adopted Agile across all squads.

## Table of Contents
1. Executive Summary
2. Software Engineering
3. Finance
4. HR

## Finance
Revenue grew 25% year-on-year reaching $5M ARR.
Operating costs were reduced through cloud optimisation.

## HR
The company hired 30 new employees across all departments.
Employee satisfaction scores improved to 87%.
"""

report_path = "./report.md"

if not os.path.exists(report_path):
    with open(report_path, "w") as f:
        f.write(sample_report)
    print("Created sample report.md\n")

with open(report_path, "r") as f:
    text = f.read()

chunks = chunk_by_section(text)
print(f"Total sections: {len(chunks)}")

if len(chunks) > 2:
    print(f"\nSection [2] preview:\n{chunks[2][:200]}\n")

# Batch embed all chunks
print("Generating embeddings for all chunks...")
embeddings = generate_embedding(chunks)

store = VectorIndex()
for embedding, chunk in zip(embeddings, chunks):
    store.add_vector(embedding, {"content": chunk})

print("Vector store built.\n")

# Query
query = "What did the software engineering dept do last year?"
print(f"Query: {query}\n")

user_embedding = generate_embedding(query)
results = store.search(user_embedding, top_k=2)

print("Top results:")
for doc, score in results:
    print(f"Similarity: {score:.4f}")
    print(f"Content   : {doc['content'][:200]}\n")
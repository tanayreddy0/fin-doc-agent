from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
from data.sample_docs import SAMPLE_DOCUMENTS


def chunk_text(text, chunk_size=200, overlap=40):
    """
    Splits text into overlapping word chunks.
    Overlap matters: it prevents cutting a sentence's meaning in half
    right at a chunk boundary, which would hurt retrieval quality.
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_index():
    print("Loading embedding model (real Sentence-BERT, downloads once then caches)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    all_chunks = []       # the actual text
    chunk_metadata = []   # which doc + title each chunk came from

    for doc in SAMPLE_DOCUMENTS:
        chunks = chunk_text(doc["text"])
        for c in chunks:
            all_chunks.append(c)
            chunk_metadata.append({"doc_id": doc["id"], "title": doc["title"]})

    print(f"Created {len(all_chunks)} chunks from {len(SAMPLE_DOCUMENTS)} documents.")

    print("Generating embeddings for each chunk...")
    embeddings = model.encode(all_chunks, show_progress_bar=False)
    embeddings = np.array(embeddings).astype("float32")

    # FAISS index: this is our free/local vector database (Qdrant equivalent)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)  # L2 = straight-line distance between vectors
    index.add(embeddings)

    print(f"Built FAISS index with {index.ntotal} vectors, dimension {dimension}.")

    # Save everything so we don't have to re-embed every time
    faiss.write_index(index, "vector_store.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump({"chunks": all_chunks, "metadata": chunk_metadata}, f)

    print("Saved vector_store.index and chunks.pkl")


if __name__ == "__main__":
    build_index()
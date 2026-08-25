from sentence_transformers import SentenceTransformer
import faiss
import pickle


def load_index():
    index = faiss.read_index("vector_store.index")
    with open("chunks.pkl", "rb") as f:
        data = pickle.load(f)
    return index, data["chunks"], data["metadata"]


def retrieve(query, top_k=2):
    index, chunks, metadata = load_index()
    model = SentenceTransformer("all-MiniLM-L6-v2")

    query_vector = model.encode([query]).astype("float32")

    distances, indices = index.search(query_vector, top_k)

    results = []
    for rank, idx in enumerate(indices[0]):
        results.append({
            "rank": rank + 1,
            "distance": float(distances[0][rank]),
            "title": metadata[idx]["title"],
            "text": chunks[idx],
        })
    return results


if __name__ == "__main__":
    test_query = "Were there any irregular supplier transactions?"
    print(f"Query: {test_query}\n")
    results = retrieve(test_query, top_k=2)
    for r in results:
        print(f"Rank {r['rank']} (distance={r['distance']:.3f}) — {r['title']}")
        print(f"  {r['text'][:150]}...\n")
        
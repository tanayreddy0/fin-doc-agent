from dotenv import load_dotenv
import os
from groq import Groq
from retrieve import retrieve

load_dotenv()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def build_prompt(query, chunks):
    context = "\n\n".join([c["text"] for c in chunks])
    prompt = f"""Answer the question using ONLY the context below. If the context doesn't contain the answer, say so clearly.

Context:
{context}

Question: {query}"""
    return prompt


def generate_answer(query, top_k=2):
    chunks = retrieve(query, top_k=top_k)
    prompt = build_prompt(query, chunks)

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
    )

    return response.choices[0].message.content, chunks



if __name__ == "__main__":
    query = "Were there any irregular supplier transactions?"
    answer, sources = generate_answer(query)

    print(f"Question: {query}\n")
    print(f"Answer: {answer}\n")
    print("Sources used:")
    for s in sources:
        print(f"  - {s['title']}")
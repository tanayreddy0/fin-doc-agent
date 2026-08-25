from fastapi import FastAPI
from pydantic import BaseModel
from agent import build_agent

app = FastAPI()
agent = build_agent()


class QuestionRequest(BaseModel):
    query: str


@app.post("/ask")
def ask_question(request: QuestionRequest):
    result = agent.invoke({"query": request.query})

    return {
        "query": request.query,
        "answer": result["answer"],
        "confident": result["confident"],
        "sources": [c["title"] for c in result["chunks"]],
    }
from langgraph.graph import StateGraph, END
from typing import TypedDict
from retrieve import retrieve
from generate import build_prompt, client


class AgentState(TypedDict):
    query: str
    chunks: list
    answer: str
    confident: bool


def retrieve_and_generate(state: AgentState) -> AgentState:
    chunks = retrieve(state["query"], top_k=2)
    prompt = build_prompt(state["query"], chunks)

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
    )

    state["chunks"] = chunks
    state["answer"] = response.choices[0].message.content
    return state


def check_confidence(state: AgentState) -> AgentState:
    best_distance = state["chunks"][0]["distance"] if state["chunks"] else 999
    state["confident"] = best_distance < 1.3   # threshold, tunable
    return state


def return_answer(state: AgentState) -> AgentState:
    print(f"\n[CONFIDENT] Answer: {state['answer']}")
    return state


def escalate_to_human(state: AgentState) -> AgentState:
    print(f"\n[ESCALATED] Low confidence — routing to human review.")
    print(f"Query: {state['query']}")
    print(f"Best match found (weak): {state['chunks'][0]['title'] if state['chunks'] else 'none'}")
    return state


def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("retrieve_and_generate", retrieve_and_generate)
    graph.add_node("check_confidence", check_confidence)
    graph.add_node("return_answer", return_answer)
    graph.add_node("escalate_to_human", escalate_to_human)

    graph.set_entry_point("retrieve_and_generate")

    graph.add_edge("retrieve_and_generate", "check_confidence")

    graph.add_conditional_edges(
        "check_confidence",
        lambda state: "confident" if state["confident"] else "not_confident",
        {
            "confident": "return_answer",
            "not_confident": "escalate_to_human",
        },
    )

    graph.add_edge("return_answer", END)
    graph.add_edge("escalate_to_human", END)

    return graph.compile()


if __name__ == "__main__":
    agent = build_agent()

    print("=== Test 1: Question with strong document coverage ===")
    result1 = agent.invoke({"query": "Were there any irregular supplier transactions?"})

    print("\n=== Test 2: Question with weak/no document coverage ===")
    result2 = agent.invoke({"query": "What is the CEO's favorite color?"})

    print("\n=== Test 3: Question about inventory levels ===")
    result3 = agent.invoke({"query": "What are the inventory levels?"})
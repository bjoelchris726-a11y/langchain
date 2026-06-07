# level2_multi_agent.py — Multi-Agent with Supervisor (Gemini, structured output)
#
# Install:
#   pip install langchain langchain-google-genai langchain-core python-dotenv
#
# .env file:
#   GOOGLE_API_KEY=your-key-here

from typing import Literal
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from pydantic import BaseModel
from langchain.agents import create_agent
from langgraph.graph import StateGraph, START, END, MessagesState

load_dotenv()

# ── 1. LLM ───────────────────────────────────────────────────────────────────
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# ── 2. Tools (one per agent) ─────────────────────────────────────────────────
@tool
def add_numbers(a: float, b: float) -> float:
    """Adds two numbers together."""
    return a + b

@tool
def count_words(text: str) -> int:
    """Counts the number of words in a text."""
    return len(text.split())

# ── 3. Specialized Agents ────────────────────────────────────────────────────
math_agent = create_agent(llm, tools=[add_numbers],
                          system_prompt="You are a math assistant. Use tools to answer math questions.")

writer_agent = create_agent(llm, tools=[count_words],
                            system_prompt="You are a writing assistant. Use tools to analyze text.")

# ── 4. Supervisor with structured output ──────────────────────────────────────
class RouteDecision(BaseModel):
    next: Literal["math_agent", "writer_agent", "FINISH"]

SUPERVISOR_PROMPT = """You are a supervisor deciding which agent should handle the user's request.
- math_agent   → numbers, calculations, arithmetic
- writer_agent → text analysis, writing, word counting
- FINISH        → the task is already complete and an agent has provided a final answer"""

supervisor_llm = llm.with_structured_output(RouteDecision)

def supervisor_node(state: MessagesState) -> dict:
    messages = [{"role": "system", "content": SUPERVISOR_PROMPT}] + state["messages"]
    decision: RouteDecision = supervisor_llm.invoke(messages)
    print(f"[supervisor decision]: {decision.next!r}")
    return {"messages": [AIMessage(content=decision.next)]}

# ── 5. Routing Function ───────────────────────────────────────────────────────
def route(state: MessagesState) -> str:
    decision = state["messages"][-1].content
    if decision == "math_agent":
        return "math_agent"
    elif decision == "writer_agent":
        return "writer_agent"
    else:
        return END

# ── 6. Agent Wrapper Nodes ────────────────────────────────────────────────────
def math_node(state: MessagesState) -> dict:
    result = math_agent.invoke(state)
    return {"messages": result["messages"]}

def writer_node(state: MessagesState) -> dict:
    result = writer_agent.invoke(state)
    return {"messages": result["messages"]}

# ── 7. Build the Graph ────────────────────────────────────────────────────────
builder = StateGraph(MessagesState)

builder.add_node("supervisor", supervisor_node)
builder.add_node("math_agent", math_node)
builder.add_node("writer_agent", writer_node)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route)
builder.add_edge("math_agent", "supervisor")
builder.add_edge("writer_agent", "supervisor")

graph = builder.compile()

# ── 8. Helper to find the last real answer (not a routing decision) ───────────
def get_final_answer(messages: list) -> str:
    # Walk backwards through messages, skip any that are just routing words
    routing_words = {"math_agent", "writer_agent", "FINISH"}
    for msg in reversed(messages):
        content = msg.content
        if isinstance(content, str) and content.strip() not in routing_words:
            return content
    return "No answer found."

# ── 9. Run ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Math Task ===")
    result = graph.invoke({"messages": [HumanMessage(content="What is 42 + 58?")]})
    print(get_final_answer(result["messages"]))

    print("\n=== Writing Task ===")
    result = graph.invoke({"messages": [HumanMessage(content="How many words are in 'the quick brown fox'?")]})
    print(get_final_answer(result["messages"]))
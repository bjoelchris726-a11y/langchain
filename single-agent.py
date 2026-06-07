# create virtual environment:
#   python -m venv .venv
#
# activate virtual environment:
#   source .venv/bin/activate
#
# Install:
#   pip install langchain langchain-google-genai langchain-core python-dotenv
#
# .env file:
#   GOOGLE_API_KEY=your-key-here
 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain.agents import create_agent

load_dotenv()

# ── 1. LLM ───────────────────────────────────────────────────────────────────
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# ── 2. Tool ──────────────────────────────────────────────────────────────────
@tool
def get_word_length(word: str) -> int:
    """Returns the number of characters in a word."""
    return len(word)

# ── 3. Agent ─────────────────────────────────────────────────────────────────
agent = create_agent(
    llm,
    tools=[get_word_length],
    system_prompt="You are a helpful assistant. Use tools when they help answer the question.",
)

# # ── 4. Run ───────────────────────────────────────────────────────────────────
# if __name__ == "__main__":
#     result = agent.invoke({"messages": [{"role": "user", "content": "How many letters are in the word 'elephant'?"}]})
#     print(result["messages"][-1].content)

if __name__ == "__main__":
    for step in agent.stream(
        {"messages": [{"role": "user", "content": "How many letters are in the word 'elephant'?"}]},
        stream_mode="updates"
    ):
        print(step)
        print("---")    
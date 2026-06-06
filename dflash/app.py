from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from bs4 import BeautifulSoup
import requests
import asyncio
import time
import os

from dflash.model_mlx import load, load_draft, stream_generate

# ── Models ────────────────────────────────────────────────────────────────────
model, tokenizer = load("mlx-community/Qwen3-4B-4bit")
draft = load_draft("z-lab/Qwen3-4B-DFlash-b16")

# ── Proxy config ──────────────────────────────────────────────────────────────
PROXY_HOST = "gw.dataimpulse.com"
PROXY_PORT = 823
PROXY_LOGIN = os.environ.get("PROXY_LOGIN", "")
PROXY_PASSWORD = os.environ.get("PROXY_PASSWORD", "")
PROXIES = {
    "http": f"http://{PROXY_LOGIN}:{PROXY_PASSWORD}@{PROXY_HOST}:{PROXY_PORT}",
    "https": f"http://{PROXY_LOGIN}:{PROXY_PASSWORD}@{PROXY_HOST}:{PROXY_PORT}",
}

# ── Scraper ───────────────────────────────────────────────────────────────────
def scrape_url(url: str) -> str | None:
    try:
        response = requests.get(url, proxies=PROXIES, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            # strip scripts/styles, return clean text
            for tag in soup(["script", "style", "nav", "footer"]):
                tag.decompose()
            return soup.get_text(separator="\n", strip=True)
        else:
            print(f"❌ Failed {url}: status {response.status_code}")
            return None
    except Exception as e:
        print(f"❌ Error scraping {url}: {e}")
        return None

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

def scrape_and_index(urls: list[str]):
    """Scrape URLs, chunk text, store in Chroma."""
    all_docs = []
    for url in urls:
        print(f"🌐 Scraping {url}...")
        text = scrape_url(url)
        if text:
            chunks = chunk_text(text)
            for i, chunk in enumerate(chunks):
                all_docs.append(Document(
                    page_content=chunk,
                    metadata={"source": url, "chunk": i},
                ))
            print(f"  ✅ {len(chunks)} chunks indexed from {url}")

    if all_docs:
        return Chroma.from_documents(all_docs, embeddings, persist_directory="./chroma_db")
    return None

# ── Vector store ──────────────────────────────────────────────────────────────
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=os.environ["OPENAI_API_KEY"],
)

# URLs to scrape — replace with your targets
URLS = [
    "https://www.example.com",
]

if not os.path.exists("./chroma_db"):
    vector_store = scrape_and_index(URLS)
    if not vector_store:
        raise RuntimeError("No documents scraped — check URLs or proxy credentials")
else:
    vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    print("✅ Vector store loaded")

# ── State ─────────────────────────────────────────────────────────────────────
class RAGState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    retrieved_docs: list[str]
    answer: str
    retry_count: int

# ── Nodes ─────────────────────────────────────────────────────────────────────
async def retrieve_node(state: RAGState) -> dict:
    query = state["messages"][-1].content
    queries = [query, f"{query} details", f"{query} example"]
    tasks = [vector_store.asimilarity_search(q, k=3) for q in queries]
    results = await asyncio.gather(*tasks)

    seen = set()
    merged_docs = []
    for docs in results:
        for doc in docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                merged_docs.append(doc.page_content)

    return {
        "retrieved_docs": merged_docs,
        "retry_count": state["retry_count"] + 1,
    }

def generate_node(state: RAGState) -> dict:
    query = state["messages"][-1].content
    context = "\n\n".join(state["retrieved_docs"])

    prompt_messages = [{"role": "user", "content": f"Answer the question using only the context below.\n\nContext:\n{context}\n\nQuestion: {query}"}]
    prompt = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    print("\n🚀 Generating with DFlash...\n")
    tokens = 0
    t0 = time.perf_counter()
    full_answer = []

    for r in stream_generate(
        model,
        draft,
        tokenizer,
        prompt,
        block_size=16,
        max_tokens=512,
        temperature=0.7,
    ):
        print(r.text, end="", flush=True)
        full_answer.append(r.text)
        tokens += 1

    elapsed = time.perf_counter() - t0
    print(f"\n\n⚡ {tokens / elapsed:.1f} tok/s")

    answer = "".join(full_answer)
    return {
        "answer": answer,
        "messages": [AIMessage(content=answer)],
    }

# ── Conditional edge ──────────────────────────────────────────────────────────
def should_retry(state: RAGState) -> str:
    if len(state["retrieved_docs"]) < 2 and state["retry_count"] < 2:
        return "retry"
    return "generate"

# ── Graph ─────────────────────────────────────────────────────────────────────
graph = StateGraph(RAGState)
graph.add_node("retrieve", retrieve_node)
graph.add_node("generate", generate_node)

graph.set_entry_point("retrieve")
graph.add_conditional_edges(
    "retrieve",
    should_retry,
    {"retry": "retrieve", "generate": "generate"},
)
graph.add_edge("generate", END)

app = graph.compile()

# ── Run ───────────────────────────────────────────────────────────────────────
async def main():
    result = await app.ainvoke({
        "messages": [HumanMessage(content="What is this site about?")],
        "retrieved_docs": [],
        "answer": "",
        "retry_count": 0,
    })
    print("\n📄 Final answer:\n", result["answer"])

asyncio.run(main())
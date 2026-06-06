from llm_dflash import invoke
from state import ResearchState

MAX_LOOP = 3

def evaluator_node(state: ResearchState) -> dict:
    print("\n🔍 [Evaluator] Checking if gathered data is sufficient...")
    loop_count = state.get("loop_count", 1)
    if loop_count >= MAX_LOOP:
        print(f" -> Reached max loop count ({MAX_LOOP}). Marking as sufficient.")
        return {"is_sufficient": True}

    scraped = state.get("scraped_pages", [])
    useful_pages = [p for p in scraped if p.get("content")]
    if not useful_pages:
        print(" -> No useful content found.")
        return {"is_sufficient": False}

    content_summary = ""
    for page in useful_pages:
        content_summary += f"URL: {page['url']}\nContent:\n{page['content'][:800]}\n\n"

    messages = [
        {"role": "system", "content": """You are a research evaluator. Given a question and some scraped web content,
decide if there is ENOUGH information to write a comprehensive answer.
Reply with ONLY one word: YES or NO."""},
        {"role": "user", "content": f"Question: {state['question']}\n\nScraped content so far:\n{content_summary}"}
    ]

    verdict = invoke(messages, temperature=0).strip().upper()
    is_sufficient = verdict.startswith("YES")
    print(f"  → Verdict: {'✅ Sufficient' if is_sufficient else '🔄 Need more data'}")
    return {"is_sufficient": is_sufficient}
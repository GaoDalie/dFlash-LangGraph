from llm_dflash import invoke
from state import ResearchState

def planner_node(state: ResearchState) -> dict:
    print("[Planner] Planning which URLs to scrape...")
    loop = state.get("loop_count", 0)
    already_scraped = [p["url"] for p in state.get("scraped_pages", [])]

    already_str = (
        f"\nAlready scraped (do not repeat):\n" + "\n".join(already_scraped)
        if already_scraped else ""
    )
    loop_hint = f"\nThis is retry #{loop}. Try different or more specific sources." if loop > 0 else ""

    messages = [
        {"role": "system", "content": """You are a research planner. Given a research question,
return a list of 3-4 real, publicly accessible URLs that would contain useful information.
Return ONLY a plain list of URLs, one per line. No numbering, no explanation."""},
        {"role": "user", "content": f"Research question: {state['question']}{already_str}{loop_hint}"}
    ]

    raw = invoke(messages, temperature=0.7).strip()
    urls = [line.strip() for line in raw.splitlines() if line.strip().startswith("http") and "< " not in line]
    print(f" -> Found {len(urls)} URLs to scrape.")
    for url in urls:
        print(f"    - {url}")

    return {"urls_to_scrape": urls, "loop_count": loop + 1}
from llm_dflash import invoke
from state import ResearchState

def summarizer_node(state: ResearchState) -> dict:
    print("\n✍️  [Summarizer] Writing final research report...")
    useful_pages = [p for p in state.get("scraped_pages", []) if p.get("content")]

    content_block = ""
    for page in useful_pages:
        content_block += f"\n-- Source: {page['url']} --\n{page['content']}\n"

    messages = [
        {"role": "system", "content": """You are a research analyst. Using the scraped web content provided,
write a clear, well-structured answer to the research question.
Format your report as:
## Summary
## Key Findings
## Details
## Sources"""},
        {"role": "user", "content": f"Research question: {state['question']}\n\nScraped content:\n{content_block}"}
    ]

    report = invoke(messages, temperature=0, max_tokens=2000).strip()
    print("  ✅ Report generated!")
    return {"final_report": report}
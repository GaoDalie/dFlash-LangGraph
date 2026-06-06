from dflash.model_mlx import load, load_draft, stream_generate
import re

model, tokenizer = load("your model")
draft = load_draft("your model")

def _clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|.*?\|>", "", text)
    return text.strip()

def invoke(messages: list[dict], temperature=0.7, max_tokens=1000) -> str:
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    output = ""
    for r in stream_generate(
        model, draft, tokenizer, prompt,
        block_size=16, max_tokens=max_tokens, temperature=temperature,
    ):
        output += r.text
    return _clean(output)
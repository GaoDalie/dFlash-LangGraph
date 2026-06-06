from dflash.model_mlx import load, load_draft, stream_generate
 
# ── Target model (already cached) ────────────────────────────────────────────
model, tokenizer = load("mlx-community/Qwen3-4B-4bit")
 
# ── Draft model ───────────────────────────────────────────────────────────────
# Use the one that already downloaded successfully during your benchmark.
# For best acceptance rates, target+draft must be the same model family.
# Qwen3.5-4B-DFlash works with Qwen3-4B but expect ~50% acceptance.
# Once you finish `hf auth login`, swap in:
#   draft = load_draft("z-lab/Qwen3-4B-DFlash-b16")   ← best match
draft = load_draft("z-lab/Qwen3.5-4B-DFlash")
 
# ── Prompt ────────────────────────────────────────────────────────────────────
messages = [{"role": "user", "content": "Write a short story about AI"}]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
 
# ── Generate ──────────────────────────────────────────────────────────────────
print("\n🚀 Generating with DFlash...\n")
tps = 0.0
for r in stream_generate(
    model,
    draft,
    tokenizer,
    prompt,
    block_size=16,
    max_tokens=300,
    temperature=0.7,
):
    print(r.text, end="", flush=True)
    tps = r.generation_tps
 
print(f"\n\n⚡ {tps:.1f} tok/s")


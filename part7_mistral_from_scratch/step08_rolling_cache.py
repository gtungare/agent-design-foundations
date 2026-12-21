"""Step 8: the rolling buffer cache. Run:  python -m part7_mistral_from_scratch.step08_rolling_cache"""

import time

from part7_mistral_from_scratch.data import decode, encode
from part7_mistral_from_scratch.model import generate
from part7_mistral_from_scratch.train import load_or_train


def main():
    model = load_or_train()
    w = model.args.window_size
    prompt = encode("the cat sat on the mat.\nthe robot")

    print(f"1. Generate 400 bytes, window W = {w}:")
    t = time.time()
    slow = generate(model, prompt, 400, use_cache=False)
    t_slow = time.time() - t
    t = time.time()
    fast = generate(model, prompt, 400, use_cache=True)
    t_fast = time.time() - t
    print(f"   no cache (recompute everything each step): {t_slow:5.2f}s")
    print(f"   rolling cache:                             {t_fast:5.2f}s   ({t_slow / t_fast:.0f}x faster)")
    print(f"   identical output: {slow == fast}\n")

    cache = model.make_cache()
    print("2. Cache memory:")
    print(f"   slots per layer: {cache[0].k.shape[1]} (= W), however long the text gets")
    print(f"   a plain cache would need {len(prompt) + 400} slots for this text, and keep growing\n")

    print("3. The paper's numbers (Mistral 7B, Section 2): with W = 4,096, a 32K-token sequence")
    print(f"   needs 4,096 cache slots instead of 32,768: {32768 // 4096}x less memory.\n")

    print("4. What it wrote (greedy: always the top token, so it falls into a loop;")
    print("   Step 7 samples with temperature 0.8 instead, which gives variety):")
    print("   " + decode(prompt + fast).replace("\n", "\n   ")[:400])


if __name__ == "__main__":
    main()

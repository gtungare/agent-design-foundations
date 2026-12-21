"""Step 7: train the tiny model and generate text. Run:  python -m part7_mistral_from_scratch.step07_train

Takes about 1-2 minutes on a laptop CPU. Saves checkpoints/tiny.pt for Step 8.
"""

from part7_mistral_from_scratch.data import decode, encode, is_valid_sentence, make_corpus
from part7_mistral_from_scratch.model import Transformer, generate
from part7_mistral_from_scratch.train import CHECKPOINT, save, train
from part7_mistral_from_scratch.config import tiny


def sample(model, n=300):
    return decode(generate(model, encode("\n"), n, temperature=0.8, seed=1))


def main():
    corpus = make_corpus()
    print("1. Training text (first 3 of 3,000 sentences):")
    for line in corpus.split("\n")[:3]:
        print("   ", line)

    print("\n2. Untrained model writes:")
    print("   ", sample(Transformer(tiny()), 60).replace("\n", " | ")[:80])

    print("\n3. Training (loss = how surprised the model is by the real next byte; a blind guess is 5.55):")
    model, losses = train()
    print("   the lowest possible is about 0.19: each sentence is a random pick of words,")
    print("   so some surprise can never be removed.")
    save(model)
    print(f"   saved {CHECKPOINT.relative_to(CHECKPOINT.parents[2])}")

    print("\n4. Trained model writes:")
    text = sample(model)
    lines = [l for l in text.split("\n")[:-1] if l]
    seen = set(corpus.split("\n"))
    for l in lines:
        tag = "new sentence" if l not in seen else "seen in training"
        print(f"    {l:<55} {'ok' if is_valid_sentence(l) else 'X '} {tag}")
    good = sum(map(is_valid_sentence, lines))
    print(f"   {good}/{len(lines)} grammatical. It learned the pattern, not just the examples.")


if __name__ == "__main__":
    main()

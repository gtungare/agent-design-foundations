"""Step 7a: the byte tokenizer and the training text.

Tokenizer: one token per byte, so IDs are 0..255 and nothing needs to be
downloaded. The real Mistral uses a 32,000-piece SentencePiece tokenizer
instead (Step 9).

Training text: short sentences built from word lists. The model has to
learn spelling, spaces, and which kinds of words follow which. Because
there are many more possible sentences than we train on, a model that
writes new, well-formed sentences has learned the pattern, not memorized.
"""

import random
from typing import List

SUBJECTS = ["the cat", "a small dog", "the old farmer", "my sister", "the robot",
            "a tired student", "the baker", "our teacher"]
VERBS = ["sat on", "looked at", "walked to", "painted", "found", "jumped over",
         "cleaned", "waited by"]
OBJECTS = ["the mat", "a red box", "the green door", "the river", "a quiet garden",
           "the tall tree", "an empty chair", "the window"]
ENDINGS = [".", " today.", " again.", " at night.", " in the rain."]


def encode(text: str) -> List[int]:
    return list(text.encode("utf-8"))


def decode(ids: List[int]) -> str:
    return bytes(ids).decode("utf-8", errors="replace")


def make_corpus(n_sentences: int = 3000, seed: int = 0) -> str:
    rng = random.Random(seed)
    lines = [f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)}{rng.choice(ENDINGS)}"
             for _ in range(n_sentences)]
    return "\n".join(lines) + "\n"


def is_valid_sentence(line: str) -> bool:
    """True if a line follows the grammar: subject + verb + object + ending."""
    for s in SUBJECTS:
        for v in VERBS:
            for o in OBJECTS:
                for e in ENDINGS:
                    if line == f"{s} {v} {o}{e}":
                        return True
    return False

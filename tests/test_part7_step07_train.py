import pytest

torch = pytest.importorskip("torch")  # Part 7 needs PyTorch: pip install -r part7_mistral_from_scratch/requirements.txt

from part7_mistral_from_scratch.data import decode, encode, is_valid_sentence, make_corpus
from part7_mistral_from_scratch.model import generate
from part7_mistral_from_scratch.train import train


def test_byte_tokenizer_round_trip():
    text = "the cat sat. café 猫"
    assert decode(encode(text)) == text
    assert encode("The") == [84, 104, 101]


def test_corpus_is_grammatical_and_repeatable():
    lines = make_corpus(n_sentences=50).strip().split("\n")
    assert all(is_valid_sentence(line) for line in lines)
    assert make_corpus(seed=3) == make_corpus(seed=3)


@pytest.fixture(scope="module")
def trained():
    return train(steps=150, verbose=False)


def test_loss_falls_from_a_blind_guess(trained):
    _, losses = trained
    assert losses[0] > 5.0                      # starts near ln(256) = 5.55
    assert sum(losses[-10:]) / 10 < 0.5         # ends well below 1


def test_model_writes_grammatical_sentences(trained):
    model, _ = trained
    text = decode(generate(model, encode("\n"), 300, temperature=0.8, seed=1))
    lines = [line for line in text.split("\n")[:-1] if line]
    good = sum(is_valid_sentence(line) for line in lines)
    assert len(lines) >= 4 and good / len(lines) >= 0.75

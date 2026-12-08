"""Splitting of segments that run into ``max_mel_tokens``.

Pure CPU, no checkpoints needed, so these run in the ``not gpu`` CI job.
"""
import pytest

pytest.importorskip("torch")

from indextts.utils.common import (  # noqa: E402
    MIN_SPLIT_CHARS, MIN_SPLIT_TOKENS, split_text_in_half, split_tokens_in_half,
)


def test_text_prefers_punctuation_near_the_middle():
    assert split_text_in_half("She ran to the door, but it was already locked.") == (
        "She ran to the door,", "but it was already locked.")


def test_text_falls_back_to_a_space():
    first, second = split_text_in_half("one two three four five six seven eight")
    assert f"{first} {second}" == "one two three four five six seven eight"


@pytest.mark.parametrize("text", [
    "a" * MIN_SPLIT_CHARS,
    "她跑到门口，但是门已经锁上了，没有人回答她的呼喊声。",
    "word " * 200,
])
def test_text_split_always_shrinks_and_keeps_everything(text):
    first, second = split_text_in_half(text)
    assert first and second
    assert max(len(first), len(second)) < len(text)
    assert (first + second).replace(" ", "") == text.replace(" ", "")


def test_tokens_keep_punctuation_with_the_first_half():
    tokens = ["▁a"] * 6 + [","] + ["▁b"] * 5
    assert split_tokens_in_half(tokens) == (tokens[:7], tokens[7:])


@pytest.mark.parametrize("n", [MIN_SPLIT_TOKENS, 9, 120, 601])
def test_token_split_always_shrinks_and_keeps_everything(n):
    tokens = [f"t{i}" for i in range(n)]
    first, second = split_tokens_in_half(tokens)
    assert first and second and first + second == tokens

"""Approximate CLIP token counting and SDXL 75-token chunking.

SDXL CLIP text encoders take 75 tokens per chunk (77 including BOS/EOS). This
module is dependency-free: it approximates CLIP BPE by separating words,
numbers and punctuation, which is accurate enough to warn about prompts that
spill into a second/third chunk. It is not a replacement for the real tokenizer.
"""

import re

SDXL_CHUNK_SIZE = 75
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*|[^\sA-Za-z0-9]")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text or "")


def count_tokens(text: str) -> int:
    return len(tokenize(text))


def split_chunks(text: str, chunk_size: int = SDXL_CHUNK_SIZE) -> list[str]:
    """Split text into chunks of at most `chunk_size` approximate tokens."""
    tokens = tokenize(text)
    if not tokens:
        return []
    return [
        " ".join(tokens[i:i + chunk_size])
        for i in range(0, len(tokens), chunk_size)
    ]


def token_stats(text: str, chunk_size: int = SDXL_CHUNK_SIZE) -> dict:
    chunks = split_chunks(text, chunk_size)
    return {
        "tokens": sum(len(chunk.split()) for chunk in chunks),
        "chunks": len(chunks),
        "chunk_texts": chunks,
    }

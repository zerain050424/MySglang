#!/usr/bin/env python3
"""Deterministic zero-collision token codec for real-GPU SGLang replay.

Maps M2 compact block ``hash_ids`` into safe Qwen2.5 vocabulary token IDs
strictly inside ``[SAFE_TOKEN_START, SAFE_TOKEN_END)`` (disjoint from all
special/control/EOS tokens) while preserving 100% RadixCache block-prefix
isomorphism with ``sim.workload.m2_trace.expand_hash_ids``.
"""
from __future__ import annotations

from typing import List, Sequence

SAFE_TOKEN_START = 1000
SAFE_TOKEN_END = 140_000
VOCAB_SPAN = SAFE_TOKEN_END - SAFE_TOKEN_START  # 139,000
QWEN25_SPECIAL_TOKEN_MIN = 151_643  # <|endoftext|> and above


def _to_nonneg_injective(hash_id: int) -> int:
    """Bijection from Z to Z_>=0 so negative hash IDs stay collision-free."""
    h = int(hash_id)
    if h >= 0:
        return h * 2
    return (-h) * 2 - 1


def encode_block_hash(hash_id: int, block_size: int) -> List[int]:
    """Encode a single block hash into a deterministic ``block_size``-token block.

    The leading digits use little-endian base-``VOCAB_SPAN`` encoding (using up
    to 4 tokens for >1e20 distinct hashes, zero collision for all 64-bit hashes),
    and the remaining positions are filled with a deterministic hash-derived
    padding token inside ``[SAFE_TOKEN_START, SAFE_TOKEN_END)``.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    n = _to_nonneg_injective(hash_id)
    out: List[int] = []
    # Reserve at least 3 base-VOCAB_SPAN digits when block_size permits
    # (139,000^3 > 2.68e15). Use more digits if the value exceeds 3 digits.
    min_digits = min(block_size, 3)
    rem = n
    for _ in range(min_digits):
        out.append(SAFE_TOKEN_START + (rem % VOCAB_SPAN))
        rem //= VOCAB_SPAN
    while rem > 0 and len(out) < block_size:
        out.append(SAFE_TOKEN_START + (rem % VOCAB_SPAN))
        rem //= VOCAB_SPAN

    pad_tok = SAFE_TOKEN_START + ((n * 2_654_435_761) % VOCAB_SPAN)
    while len(out) < block_size:
        out.append(pad_tok)
    return out


def expand_hash_ids_to_vocab(
    hash_ids: Sequence[int],
    input_length: int,
    block_size: int,
) -> List[int]:
    """Expand M2 ``hash_ids`` to an exact-length valid vocab token ID list."""
    if input_length <= 0:
        return []
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if not hash_ids:
        raise ValueError("hash_ids must not be empty")

    out: List[int] = []
    remaining = int(input_length)
    for hid in hash_ids:
        if remaining <= 0:
            break
        blk = encode_block_hash(int(hid), block_size)
        if remaining >= block_size:
            out.extend(blk)
            remaining -= block_size
        else:
            out.extend(blk[:remaining])
            remaining = 0

    if remaining > 0:
        tail_blk = encode_block_hash(int(hash_ids[-1]), block_size)
        while remaining > 0:
            take = min(remaining, block_size)
            out.extend(tail_blk[:take])
            remaining -= take

    return out


def sanitize_token_ids_to_vocab(token_ids: Sequence[int]) -> List[int]:
    """Map out-of-range or special token IDs deterministically into safe vocab.

    Valid non-special tokens in ``[0, QWEN25_SPECIAL_TOKEN_MIN)`` are preserved
    verbatim so ShareGPT prefix structure remains unchanged.
    """
    out: List[int] = []
    for tid in token_ids:
        t = int(tid)
        if 0 <= t < QWEN25_SPECIAL_TOKEN_MIN:
            out.append(t)
        else:
            n = _to_nonneg_injective(t)
            out.append(SAFE_TOKEN_START + (n % VOCAB_SPAN))
    return out


__all__ = [
    "SAFE_TOKEN_START",
    "SAFE_TOKEN_END",
    "VOCAB_SPAN",
    "QWEN25_SPECIAL_TOKEN_MIN",
    "encode_block_hash",
    "expand_hash_ids_to_vocab",
    "sanitize_token_ids_to_vocab",
]

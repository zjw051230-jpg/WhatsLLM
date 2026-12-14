"""Aligned punctuation-event maps and compact frozen-LM token statistics for R07 CT.

The module is safe to import offline. Model and tokenizer loading happens only
inside the CLI modes, and every persisted array is numeric (never object/pickle).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from whatsllm.experiments.r06a.m7b_uid_features import (
    LOGIT_POSITION_CHUNK,
    token_surprisal_rank_entropy as m7b_token_surprisal_rank_entropy,
    token_surprisal_rank_entropy_torch,
)


SEED = 20261207
MAX_TOKENS = 512
MODEL_IDS: dict[str, str] = {
    "qwen3-1.7b-base": "Qwen/Qwen3-1.7B-Base",
    "qwen3-8b-base": "Qwen/Qwen3-8B-Base",
    "qwen3-14b-base": "Qwen/Qwen3-14B-Base",
    "smollm2-1.7b": "HuggingFaceTB/SmolLM2-1.7B",
}
EVENT_TYPE_NAMES: tuple[str, ...] = (
    "ordinary_word",
    "after_comma",
    "after_colon_semi",
    "after_sent_end",
    "after_quote_dash",
)
EVENT_TYPE_TO_ID = {name: idx for idx, name in enumerate(EVENT_TYPE_NAMES)}
PUNCTUATION_EVENT_IDS = frozenset(range(1, len(EVENT_TYPE_NAMES)))
WORD_RE = re.compile(r"\w+(?:['’]\w+)*", flags=re.UNICODE)
_CLOSING_QUOTE_MARKS = frozenset("\"'”’」』〉》»")
_CLOSING_BRACKET_MARKS = frozenset(")]}）】")
_CLOSING_MARKS = _CLOSING_QUOTE_MARKS | _CLOSING_BRACKET_MARKS
_PROBE_TEXTS = (
    "Wait, don't—really?",
    "“Curly quotes,” she said.",
    "Emoji 🙂, café and 中文.",
    "A - spaced dash; colon: semicolon; end.",
)


def sha256_bytes(data: bytes) -> str:
    """Small offline-safe digest helper; shared data loading stays lazy."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _scope_metadata() -> dict[str, str]:
    try:
        from whatsllm.experiments.r07.common import scope_metadata

        return scope_metadata()
    except ModuleNotFoundError as exc:
        # Pure-kernel tests may run in a minimal NumPy-only environment. These
        # are the frozen values defined by common.py, not runtime data inputs.
        if exc.name != "pandas":
            raise
        return {
            "training_scope": "LOCAL_RESEARCH_ONLY",
            "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
            "r06_split_sha256": "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00",
        }


@dataclass(frozen=True)
class TokenOffsets:
    token_ids: tuple[int, ...]
    byte_offsets: tuple[tuple[int, int], ...]
    special_mask: tuple[bool, ...]
    start_token_id: int | None
    decoded_exactly: bool | None


@dataclass(frozen=True)
class TokenScores:
    token_indices: np.ndarray
    token_ids: np.ndarray
    surprisal: np.ndarray
    rank: np.ndarray
    entropy: np.ndarray
    vocab_size: int


def _to_python(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _plain_sequence(value: Any) -> list[Any]:
    value = _to_python(value)
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        raise TypeError("tokenizer outputs must be list-like")
    # Batched token IDs and masks have shape (1, sequence); offset mappings
    # have shape (1, sequence, 2) and are normalized separately below.
    if len(value) == 1 and isinstance(value[0], list) and (not value[0] or not isinstance(value[0][0], (list, tuple))):
        value = value[0]
    return list(value)


def _plain_offsets(value: Any) -> list[Any]:
    value = _to_python(value)
    if isinstance(value, tuple):
        value = list(value)
    if not isinstance(value, list):
        raise TypeError("tokenizer offsets must be list-like")
    if (
        len(value) == 1
        and isinstance(value[0], list)
        and value[0]
        and isinstance(value[0][0], (list, tuple))
    ):
        value = value[0]
    return list(value)


def _declared_start_token(tokenizer: Any) -> int | None:
    value = getattr(tokenizer, "bos_token_id", None)
    if value is None:
        return None
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _char_to_byte_offsets(text: str) -> list[int]:
    result = [0]
    total = 0
    for char in text:
        total += len(char.encode("utf-8"))
        result.append(total)
    return result


def _tokenizer_encoding(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]], list[bool]]:
    """Return native no-special IDs and exact character offsets from a fast tokenizer."""
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=False,
        )
    except (TypeError, NotImplementedError, ValueError) as exc:
        raise ValueError(
            "R07 event alignment requires a tokenizer with native fast offset_mapping support"
        ) from exc
    if "offset_mapping" not in encoded:
        raise ValueError("tokenizer did not return offset_mapping; byte alignment is unsafe")
    token_ids = [int(x) for x in _plain_sequence(encoded["input_ids"])]
    offsets_raw = _plain_offsets(encoded["offset_mapping"])
    offsets = [(int(pair[0]), int(pair[1])) for pair in offsets_raw]
    if len(token_ids) != len(offsets):
        raise ValueError("token IDs and native offsets are not aligned")
    special_raw = encoded.get("special_tokens_mask")
    if special_raw is None:
        all_special = {int(x) for x in getattr(tokenizer, "all_special_ids", ()) if x is not None}
        special = [token_id in all_special for token_id in token_ids]
    else:
        special = [bool(x) for x in _plain_sequence(special_raw)]
    if len(special) != len(token_ids):
        raise ValueError("special-token mask and token IDs are not aligned")
    return token_ids, offsets, special


def _encode_offsets(tokenizer: Any, text: str) -> TokenOffsets:
    ids, char_offsets, special = _tokenizer_encoding(tokenizer, text)
    char_to_byte = _char_to_byte_offsets(text)
    byte_offsets: list[tuple[int, int]] = []
    for start, end in char_offsets:
        if start < 0 or end < start or end > len(text):
            raise ValueError(f"invalid tokenizer character offset {(start, end)} for {len(text)} chars")
        byte_offsets.append((char_to_byte[start], char_to_byte[end]))
    decoded_exactly: bool | None = None
    decode = getattr(tokenizer, "decode", None)
    if callable(decode):
        try:
            decoded = decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except TypeError:
            decoded = decode(ids)
        decoded_exactly = decoded == text
    return TokenOffsets(
        token_ids=tuple(ids),
        byte_offsets=tuple(byte_offsets),
        special_mask=tuple(special),
        start_token_id=_declared_start_token(tokenizer),
        decoded_exactly=decoded_exactly,
    )


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    merged: list[list[int]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(a, b) for a, b in merged]


def _intersect_interval_sets(
    left: Sequence[tuple[int, int]], right: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    a = _merge_intervals(left)
    b = _merge_intervals(right)
    result: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        start, end = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if end > start:
            result.append((start, end))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return _merge_intervals(result)


def _coverage_for_tokenizer(offsets: TokenOffsets) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    first_text_token = True
    for (start, end), special in zip(offsets.byte_offsets, offsets.special_mask):
        if special:
            continue
        if offsets.start_token_id is None and first_text_token:
            first_text_token = False
            continue
        first_text_token = False
        if end > start:
            spans.append((start, end))
    return _merge_intervals(spans)


def audit_tokenizer_offsets(tokenizer: Any, probes: Sequence[str] = _PROBE_TEXTS) -> dict[str, Any]:
    """Audit native offsets on punctuation, contractions and non-ASCII UTF-8 text."""
    results = []
    for text in probes:
        offsets = _encode_offsets(tokenizer, text)
        covered = _merge_intervals(
            [span for span, special in zip(offsets.byte_offsets, offsets.special_mask) if not special]
        )
        active_offsets = [
            span for span, special in zip(offsets.byte_offsets, offsets.special_mask)
            if not special and span[1] > span[0]
        ]
        offsets_monotone = all(
            active_offsets[idx][0] >= active_offsets[idx - 1][0]
            and active_offsets[idx][1] >= active_offsets[idx - 1][1]
            for idx in range(1, len(active_offsets))
        )
        raw = text.encode("utf-8")
        missing_nonspace = 0
        char_to_byte = _char_to_byte_offsets(text)
        for idx, char in enumerate(text):
            if char.isspace():
                continue
            start, end = char_to_byte[idx], char_to_byte[idx + 1]
            if not any(a <= start and b >= end for a, b in covered):
                missing_nonspace += 1
        results.append({
            "text_sha256": sha256_bytes(raw),
            "offsets_valid": True,
            "offsets_monotone": offsets_monotone,
            "missing_nonspace_characters": missing_nonspace,
            "decoded_exactly": offsets.decoded_exactly,
        })
    valid = all(
        item["offsets_valid"]
        and item["offsets_monotone"]
        and item["missing_nonspace_characters"] == 0
        and item["decoded_exactly"] is True
        for item in results
    )
    if not valid:
        raise ValueError("tokenizer offset audit found an uncovered or non-reversible probe")
    return {"passed": valid, "probe_count": len(results), "probes": results}


def _token_count(tokenizer: Any, text: str) -> int:
    ids, _, _ = _tokenizer_encoding(tokenizer, text)
    return len(ids) + int(_declared_start_token(tokenizer) is not None)


def _prefix_cut_from_full_encoding(tokenizer: Any, text: str, max_tokens: int) -> int:
    """Estimate a maximal codepoint boundary from the full native offset stream."""
    ids, offsets, _ = _tokenizer_encoding(tokenizer, text)
    capacity = max_tokens - int(_declared_start_token(tokenizer) is not None)
    if capacity < 0:
        raise ValueError("max_tokens cannot fit the declared start token")
    if len(ids) <= capacity:
        return len(text)
    if capacity == 0:
        return 0
    # The first token that would exceed the context gives the largest safe
    # native boundary. Re-encoding the shared cut below handles cross-tokenizer
    # changes at the edge and a short Unicode-boundary refinement catches BPE
    # merges that make a later codepoint fit again inside the boundary word.
    overflow_start = offsets[capacity][0]
    return max(0, min(len(text), int(overflow_start)))


def _next_local_tokenization_boundary(text: str, cut: int) -> int:
    """End at the next whitespace-delimited piece so edge merges are audited."""
    if cut >= len(text):
        return len(text)
    end = cut
    while end < len(text) and not text[end].isspace():
        end += 1
    if end == cut:
        while end < len(text) and text[end].isspace():
            end += 1
        while end < len(text) and not text[end].isspace():
            end += 1
    while end < len(text) and text[end].isspace():
        end += 1
    return end


def longest_common_prefix(
    text: str, tokenizers: Mapping[str, Any], *, max_tokens: int = MAX_TOKENS
) -> tuple[int, dict[str, TokenOffsets]]:
    """Choose a shared Unicode prefix fitting every tokenizer and start context."""
    if not isinstance(text, str):
        raise TypeError("passage text must be str")
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if not tokenizers:
        raise ValueError("at least one tokenizer is required")
    estimates = [
        _prefix_cut_from_full_encoding(tokenizer, text, max_tokens)
        for tokenizer in tokenizers.values()
    ]
    cut = min(estimates, default=len(text))
    # Ensure the common cut fits, stepping only over boundary codepoints if a
    # tokenizer's prefix segmentation differs from its full-text segmentation.
    while cut > 0 and any(_token_count(tok, text[:cut]) > max_tokens for tok in tokenizers.values()):
        cut -= 1
        while cut > 0 and (0xD800 <= ord(text[cut]) <= 0xDFFF):
            cut -= 1
    # Find the longest fitting cut through the next lexical piece. This is where
    # byte-BPE and SentencePiece can revise the final token split at a prefix.
    local_end = _next_local_tokenization_boundary(text, cut)
    if local_end > cut:
        byte_boundaries = range(cut + 1, local_end + 1)
        best = cut
        for candidate in byte_boundaries:
            if all(_token_count(tok, text[:candidate]) <= max_tokens for tok in tokenizers.values()):
                best = candidate
        cut = best
    prefix = text[:cut]
    final = {name: _encode_offsets(tokenizer, prefix) for name, tokenizer in tokenizers.items()}
    for name, offsets in final.items():
        total = len(offsets.token_ids) + int(offsets.start_token_id is not None)
        if total > max_tokens:
            raise AssertionError(f"prefix token count overflow for {name}: {total}>{max_tokens}")
    return cut, final


def _previous_punctuation_type(text: str, word_start: int) -> int:
    idx = word_start - 1
    while idx >= 0 and text[idx].isspace():
        idx -= 1
    # Preserve a sentence-end label through any immediately attached closing
    # quotes/brackets: ."] Next remains after_sent_end.
    skipped_closers: list[str] = []
    while idx >= 0 and text[idx] in _CLOSING_MARKS:
        skipped_closers.append(text[idx])
        idx -= 1
    if idx >= 0 and text[idx] in ".!?":
        return EVENT_TYPE_TO_ID["after_sent_end"]
    if any(mark in _CLOSING_QUOTE_MARKS for mark in skipped_closers):
        return EVENT_TYPE_TO_ID["after_quote_dash"]
    if idx >= 0:
        mark = text[idx]
        if mark == ",":
            return EVENT_TYPE_TO_ID["after_comma"]
        if mark in ":;":
            return EVENT_TYPE_TO_ID["after_colon_semi"]
        if mark in ".!?":
            return EVENT_TYPE_TO_ID["after_sent_end"]
        if mark in "\"'“”‘’—–":
            return EVENT_TYPE_TO_ID["after_quote_dash"]
        if mark == "-" and idx > 0 and text[idx - 1].isspace():
            return EVENT_TYPE_TO_ID["after_quote_dash"]
    return EVENT_TYPE_TO_ID["ordinary_word"]


def mark_word_events(text: str) -> list[dict[str, int]]:
    """Return disjoint lexical byte spans with punctuation class and frozen bins."""
    char_to_byte = _char_to_byte_offsets(text)
    matches = list(WORD_RE.finditer(text))
    n_words = len(matches)
    events: list[dict[str, int]] = []
    for word_index, match in enumerate(matches):
        start, end = match.span()
        length = end - start
        len_bin = 0 if length <= 3 else 1 if length <= 6 else 2 if length <= 10 else 3
        pos_bin = min(3, (word_index * 4) // max(n_words, 1))
        events.append({
            "byte_start": char_to_byte[start],
            "byte_end": char_to_byte[end],
            "event_type_id": _previous_punctuation_type(text, start),
            "pos_bin": pos_bin,
            "len_bin": len_bin,
        })
    return events


def event_counts(events: Sequence[Mapping[str, int]]) -> dict[str, int]:
    counts = {name: 0 for name in EVENT_TYPE_NAMES}
    for event in events:
        counts[EVENT_TYPE_NAMES[int(event["event_type_id"])]] += 1
    return counts


def _event_is_fully_covered(event: Mapping[str, int], intervals: Sequence[tuple[int, int]]) -> bool:
    start, end = int(event["byte_start"]), int(event["byte_end"])
    return any(a <= start and b >= end for a, b in intervals)


def build_passage_event_record(
    row: Mapping[str, Any], tokenizers: Mapping[str, Any], *, max_tokens: int = MAX_TOKENS
) -> dict[str, Any]:
    text = str(row["text"])
    char_end, tokenizer_offsets = longest_common_prefix(text, tokenizers, max_tokens=max_tokens)
    prefix = text[:char_end]
    coverage_sets = [_coverage_for_tokenizer(offsets) for offsets in tokenizer_offsets.values()]
    common = coverage_sets[0] if coverage_sets else []
    for intervals in coverage_sets[1:]:
        common = _intersect_interval_sets(common, intervals)
    prefix_bytes = len(prefix.encode("utf-8"))
    common_bytes = sum(end - start for start, end in common)
    spans = mark_word_events(prefix)
    eligible = [event for event in spans if _event_is_fully_covered(event, common)]
    counts = event_counts(spans)
    common_counts = event_counts(eligible)
    return {
        "id": str(row["id"]),
        "source_group": str(row.get("source_group", "p1")),
        "text_sha256": sha256_bytes(text.encode("utf-8")),
        "common_prefix_char_end": int(char_end),
        "prefix_utf8_bytes": int(prefix_bytes),
        "common_byte_start": int(common[0][0]) if common else 0,
        "common_byte_end": int(common[-1][1]) if common else 0,
        "common_byte_intervals": [[int(a), int(b)] for a, b in common],
        "common_byte_coverage_ratio": float(common_bytes / prefix_bytes) if prefix_bytes else 0.0,
        "event_spans": spans,
        "event_counts": counts,
        "common_event_counts": common_counts,
        "eligible_event_count": len(eligible),
        "offset_decode_exact_by_tokenizer": {
            name: offsets.decoded_exactly for name, offsets in tokenizer_offsets.items()
        },
    }


def _stable_shift(seed: int, key: str, length_bin: int, position_bin: int, max_shift: int) -> int:
    if max_shift <= 0:
        return 0
    digest = hashlib.sha256(f"{seed}:{key}:{length_bin}:{position_bin}".encode()).digest()
    return 1 + int.from_bytes(digest[:8], "big") % max_shift


def _best_cyclic_move(labels: Sequence[int], eligible_count: int, tie_shift: int = 1) -> tuple[int, int]:
    n = len(labels)
    if n < 2:
        return 0, 0
    best_shift, best_moved = 0, 0
    tie_start = (tie_shift - 1) % (n - 1) + 1
    for offset in range(n - 1):
        shift = ((tie_start - 1 + offset) % (n - 1)) + 1
        moved = sum(
            1 for idx, label in enumerate(labels)
            if label in PUNCTUATION_EVENT_IDS and label != labels[(idx - shift) % n]
        )
        if moved > best_moved:
            best_shift, best_moved = shift, moved
    return best_shift, min(best_moved, eligible_count)


def permutation_move_counts(
    record: Mapping[str, Any], *, position_merge_width: int, seed: int = SEED
) -> tuple[int, int]:
    """Count punctuation labels changed by deterministic within-passage rotations."""
    if position_merge_width not in (1, 2, 4):
        raise ValueError("position_merge_width must be one of 1, 2, or 4")
    # Only words fully inside the shared byte support can enter the control.
    common = [tuple(x) for x in record.get("common_byte_intervals", ())]
    all_events = list(record["event_spans"])
    eligible_indices = [
        idx for idx, event in enumerate(all_events)
        if _event_is_fully_covered(event, common)
    ]
    total_eligible = sum(int(all_events[idx]["event_type_id"] in PUNCTUATION_EVENT_IDS) for idx in eligible_indices)
    moved_labels = permute_event_type_ids(record, position_merge_width=position_merge_width, seed=seed)
    moved = sum(
        int(
            int(all_events[idx]["event_type_id"]) in PUNCTUATION_EVENT_IDS
            and moved_labels[idx] != int(all_events[idx]["event_type_id"])
        )
        for idx in eligible_indices
    )
    return moved, total_eligible


def permute_event_type_ids(
    record: Mapping[str, Any], *, position_merge_width: int, seed: int = SEED
) -> list[int]:
    """Apply the frozen deterministic within-passage label permutation.

    Only fully common-covered lexical events participate. Returned labels keep
    the original event order; uncovered events retain their original labels.
    """
    if position_merge_width not in (1, 2, 4):
        raise ValueError("position_merge_width must be one of 1, 2, or 4")
    all_events = list(record["event_spans"])
    labels = [int(event["event_type_id"]) for event in all_events]
    common = [tuple(x) for x in record.get("common_byte_intervals", ())]
    eligible_indices = [idx for idx, event in enumerate(all_events) if _event_is_fully_covered(event, common)]
    groups: dict[tuple[int, int], list[int]] = {}
    for idx in eligible_indices:
        event = all_events[idx]
        position_group = int(event["pos_bin"]) // position_merge_width
        groups.setdefault((int(event["len_bin"]), position_group), []).append(idx)
    permuted = labels.copy()
    for (length_bin, position_group), indices in groups.items():
        donor_labels = [labels[idx] for idx in indices]
        eligible = sum(label in PUNCTUATION_EVENT_IDS for label in donor_labels)
        shift, _ = _best_cyclic_move(
            donor_labels,
            eligible,
            _stable_shift(seed, str(record.get("id", "")), length_bin, position_group, len(indices) - 1),
        )
        if shift:
            for local_idx, event_idx in enumerate(indices):
                permuted[event_idx] = donor_labels[(local_idx - shift) % len(indices)]
    return permuted


def freeze_permutation_rule(records: Sequence[Mapping[str, Any]], *, seed: int = SEED) -> dict[str, Any]:
    """Choose the smallest adjacent position-bin merge reaching 50% label movement."""
    observations = []
    for width in (1, 2, 4):
        moved = total = 0
        for record in records:
            m, n = permutation_move_counts(record, position_merge_width=width, seed=seed)
            moved += m
            total += n
        fraction = moved / total if total else 0.0
        observations.append({"position_merge_width": width, "moved": moved, "eligible": total, "fraction": fraction})
        if fraction >= 0.50:
            return {
                "algorithm": "within_passage_best_cyclic_rotation_v1",
                "seed": seed,
                "length_bins": {"0": "1-3", "1": "4-6", "2": "7-10", "3": "11+"},
                "length_measure": "Unicode_codepoint_count",
                "position_bins": 4,
                "position_measure": "lexical_word_quartile",
                "position_merge_width": width,
                "merge_direction": "adjacent_position_bins_low_to_high",
                "observations": observations,
                "movement_fraction": fraction,
                "movement_gate_pass": True,
            }
    final = observations[-1]
    return {
        "algorithm": "within_passage_best_cyclic_rotation_v1",
        "seed": seed,
        "length_bins": {"0": "1-3", "1": "4-6", "2": "7-10", "3": "11+"},
        "length_measure": "Unicode_codepoint_count",
        "position_bins": 4,
        "position_measure": "lexical_word_quartile",
        "position_merge_width": 4,
        "merge_direction": "adjacent_position_bins_low_to_high",
        "observations": observations,
        "movement_fraction": final["fraction"],
        "movement_gate_pass": False,
    }


def compute_pilot_gate_report(
    records: Sequence[Mapping[str, Any]],
    *,
    selected_prompt_ids: Sequence[str],
    seed: int = SEED,
) -> dict[str, Any]:
    """Compute the P1 coverage, event-density and permutation-pilot gates."""
    coverage = [float(row["common_byte_coverage_ratio"]) for row in records]
    mean_coverage = float(np.mean(coverage)) if coverage else 0.0
    rich = 0
    for row in records:
        counts = row.get("common_event_counts", {})
        populated_punctuation_bins = sum(int(counts.get(name, 0)) >= 2 for name in EVENT_TYPE_NAMES[1:])
        rich += int(populated_punctuation_bins >= 2)
    rich_fraction = rich / len(records) if records else 0.0
    permutation_rule = freeze_permutation_rule(records, seed=seed)
    movement_fraction = float(permutation_rule["movement_fraction"])
    checks = {
        "mean_common_byte_coverage_ge_0_95": mean_coverage >= 0.95,
        "frac_passages_ge2_events_in_ge2_punct_bins_ge_0_50": rich_fraction >= 0.50,
        "permutation_movement_ge_0_50": movement_fraction >= 0.50,
    }
    return {
        "schema": "r07_astra_p1_pilot_gate_v1",
        "seed": int(seed),
        "selected_prompt_ids": [str(x) for x in selected_prompt_ids],
        "selected_prompt_count": len(selected_prompt_ids),
        "selected_passage_count": len(records),
        "dev_rows": 0,
        "mean_common_byte_coverage": mean_coverage,
        "frac_passages_ge2_events_in_ge2_punct_bins": rich_fraction,
        "eligible_punctuation_event_count": int(sum(
            sum(int(row.get("common_event_counts", {}).get(name, 0)) for name in EVENT_TYPE_NAMES[1:])
            for row in records
        )),
        "permutation_rule": permutation_rule,
        "permutation_moved_fraction": movement_fraction,
        "gate_checks": checks,
        "gate_pass": bool(all(checks.values())),
    }


def select_fixed_p1_prompt_ids(prompt_ids: Sequence[Any], *, n: int = 20, seed: int = SEED) -> list[str]:
    unique = sorted({str(value) for value in prompt_ids})
    if n < 1 or len(unique) < n:
        raise ValueError(f"P1 pilot requires at least {n} distinct prompt IDs; found {len(unique)}")
    rng = np.random.default_rng(seed)
    selected = rng.choice(np.asarray(unique, dtype=object), size=n, replace=False).tolist()
    return sorted(str(x) for x in selected)


def token_surprisal_rank_entropy_numpy(logits: Any, target_ids: Any) -> dict[str, np.ndarray]:
    """Small CPU adapter around the read-only M7B FP32 strict-tie kernel."""
    stats = m7b_token_surprisal_rank_entropy(logits, target_ids)
    return {
        "surprisal": np.asarray(stats.surprisal, dtype=np.float64),
        "rank": np.asarray(stats.rank, dtype=np.int64),
        "entropy": np.asarray(stats.entropy, dtype=np.float64),
    }


def _model_device(model: Any, torch: Any) -> Any:
    parameters = getattr(model, "parameters", None)
    if callable(parameters):
        try:
            return next(parameters()).device
        except (StopIteration, TypeError):
            pass
    return torch.device("cpu")


def _score_mock_causal_tokens(
    model: Any,
    stream: np.ndarray,
    target_indices: Sequence[int],
    *,
    has_start: bool,
    position_chunk: int,
    max_context: int,
) -> TokenScores:
    """NumPy adapter for tiny CPU mock models used by the fast unit tests."""
    model.eval()
    out_indices: list[int] = []
    out_ids: list[int] = []
    all_s: list[np.ndarray] = []
    all_r: list[np.ndarray] = []
    all_h: list[np.ndarray] = []
    vocab_size = 0
    for chunk_start in range(0, len(target_indices), position_chunk):
        chosen = list(target_indices[chunk_start : chunk_start + position_chunk])
        target_last = chosen[-1]
        context_start = 0
        input_array = stream[context_start:target_last][None, :]
        if input_array.shape[1] == 0 or input_array.shape[1] > max_context:
            raise AssertionError("invalid mock causal context window")
        output = model(input_ids=input_array, use_cache=False)
        logits = np.asarray(output.logits, dtype=np.float32)
        if logits.ndim != 3 or logits.shape[0] != 1:
            raise ValueError("mock causal LM must return batch_size=1 logits")
        local_positions = [idx - 1 - context_start for idx in chosen]
        if min(local_positions) < 0 or max(local_positions) >= logits.shape[1]:
            raise AssertionError("shift-by-one predictor position is outside mock logits")
        selected = logits[0, local_positions, :]
        targets = stream[chosen]
        stats = token_surprisal_rank_entropy_numpy(selected, targets)
        vocab_size = int(selected.shape[1])
        out_indices.extend(idx - int(has_start) for idx in chosen)
        out_ids.extend(int(stream[idx]) for idx in chosen)
        all_s.append(stats["surprisal"])
        all_r.append(stats["rank"])
        all_h.append(stats["entropy"])
    return TokenScores(
        token_indices=np.asarray(out_indices, dtype=np.int64),
        token_ids=np.asarray(out_ids, dtype=np.int64),
        surprisal=np.concatenate(all_s),
        rank=np.concatenate(all_r),
        entropy=np.concatenate(all_h),
        vocab_size=vocab_size,
    )


def score_causal_tokens(
    model: Any,
    token_ids: Sequence[int],
    *,
    start_token_id: int | None,
    special_token_ids: Sequence[int] = (),
    max_context: int = MAX_TOKENS,
    position_chunk: int = LOGIT_POSITION_CHUNK,
) -> TokenScores:
    """Score observed tokens at logits[t-1], retaining only token-level scalars."""
    ids = np.asarray(token_ids, dtype=np.int64)
    if ids.ndim != 1:
        raise ValueError("token_ids must be one-dimensional")
    if max_context < 1 or position_chunk < 1:
        raise ValueError("context and position chunk sizes must be positive")
    has_start = start_token_id is not None
    stream = np.concatenate((np.asarray([int(start_token_id)], dtype=np.int64), ids)) if has_start else ids
    if len(stream) > max_context:
        raise ValueError(f"token stream length {len(stream)} exceeds the no-padding context limit {max_context}")
    # With no trained start context, target index 0 has no causal predictor.
    first_target = 1 if has_start else 1
    excluded = {int(x) for x in special_token_ids}
    target_indices = [idx for idx in range(first_target, len(stream)) if int(stream[idx]) not in excluded]
    if not target_indices:
        empty = np.empty(0, dtype=np.float64)
        return TokenScores(np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), empty, np.empty(0, dtype=np.int64), empty, 0)
    if not callable(getattr(model, "parameters", None)):
        return _score_mock_causal_tokens(
            model,
            stream,
            target_indices,
            has_start=has_start,
            position_chunk=position_chunk,
            max_context=max_context,
        )
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for a real causal-LM extraction") from exc
    device = _model_device(model, torch)
    model.eval()
    out_indices: list[int] = []
    out_ids: list[int] = []
    all_s: list[np.ndarray] = []
    all_r: list[np.ndarray] = []
    all_h: list[np.ndarray] = []
    vocab_size: int | None = None
    with torch.inference_mode():
        for chunk_start in range(0, len(target_indices), position_chunk):
            chosen = target_indices[chunk_start : chunk_start + position_chunk]
            # Keep the full available causal context, bounded by max_context,
            # and include exactly the inputs that predict the selected targets.
            target_last = chosen[-1]
            # Event-map construction guarantees at most max_context total
            # native tokens including the optional start token, so keeping the
            # complete prefix preserves every available predecessor.
            context_start = 0
            input_end = target_last  # exclusive; last predictor is target_last - 1
            input_ids = stream[context_start:input_end]
            if not len(input_ids) or len(input_ids) > max_context:
                raise AssertionError("invalid causal context window")
            input_tensor = torch.as_tensor(input_ids, dtype=torch.long, device=device).unsqueeze(0)
            output = model(input_ids=input_tensor, use_cache=False)
            logits_tensor = output.logits
            if logits_tensor.ndim != 3 or logits_tensor.shape[0] != 1:
                raise ValueError("causal LM must return batch_size=1 logits")
            local_positions = [idx - 1 - context_start for idx in chosen]
            if min(local_positions) < 0 or max(local_positions) >= logits_tensor.shape[1]:
                raise AssertionError("shift-by-one predictor position is outside returned logits")
            positions_tensor = torch.as_tensor(local_positions, dtype=torch.long, device=logits_tensor.device)
            logits = logits_tensor[0].index_select(0, positions_tensor).to(dtype=torch.float32)
            targets = torch.as_tensor(stream[chosen], dtype=torch.long, device=logits.device)
            stats = token_surprisal_rank_entropy_torch(logits, targets)
            vocab_size = int(logits.shape[1])
            out_indices.extend(idx - int(has_start) for idx in chosen)
            out_ids.extend(int(stream[idx]) for idx in chosen)
            all_s.append(stats.surprisal.detach().cpu().numpy().astype(np.float64, copy=False))
            all_r.append(stats.rank.detach().cpu().numpy().astype(np.int64, copy=False))
            all_h.append(stats.entropy.detach().cpu().numpy().astype(np.float64, copy=False))
            del output, logits_tensor, logits, targets, positions_tensor, stats, input_tensor
    return TokenScores(
        token_indices=np.asarray(out_indices, dtype=np.int64),
        token_ids=np.asarray(out_ids, dtype=np.int64),
        surprisal=np.concatenate(all_s),
        rank=np.concatenate(all_r),
        entropy=np.concatenate(all_h),
        vocab_size=int(vocab_size or 0),
    )


def _intersection_length(start: int, end: int, intervals: Sequence[tuple[int, int]]) -> int:
    return sum(max(0, min(end, right) - max(start, left)) for left, right in intervals)


def _restricted_intervals(start: int, end: int, intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    return _merge_intervals([(max(start, a), min(end, b)) for a, b in intervals if min(end, b) > max(start, a)])


def allocate_token_statistics_to_events(
    token_offsets: Sequence[tuple[int, int]],
    token_scores: TokenScores,
    events: Sequence[Mapping[str, int]],
    common_intervals: Sequence[tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fractionally allocate NLL and byte-weight normalized entropy/rank to events."""
    n_events = len(events)
    event_u = np.full(n_events, np.nan, dtype=np.float64)
    event_h = np.full(n_events, np.nan, dtype=np.float64)
    event_logr = np.full(n_events, np.nan, dtype=np.float64)
    event_cov = np.zeros(n_events, dtype=np.float64)
    event_covered_bytes = np.zeros(n_events, dtype=np.int64)
    if token_scores.vocab_size <= 1:
        return event_u, event_h, event_logr, event_cov, event_covered_bytes
    log_vocab = math.log(token_scores.vocab_size)
    lookup = {int(idx): k for k, idx in enumerate(token_scores.token_indices)}
    for e_idx, event in enumerate(events):
        e_start, e_end = int(event["byte_start"]), int(event["byte_end"])
        event_regions = _restricted_intervals(e_start, e_end, common_intervals)
        if not event_regions:
            continue
        nll_mass = 0.0
        h_mass = 0.0
        rank_mass = 0.0
        byte_weight = 0
        covered: list[tuple[int, int]] = []
        for token_index, (t_start, t_end) in enumerate(token_offsets):
            score_index = lookup.get(token_index)
            token_bytes = t_end - t_start
            if score_index is None or token_bytes <= 0:
                continue
            overlap = sum(_intersection_length(t_start, t_end, [region]) for region in event_regions)
            if overlap <= 0:
                continue
            covered.extend(_restricted_intervals(t_start, t_end, event_regions))
            share = overlap / token_bytes
            nll_mass += float(token_scores.surprisal[score_index]) * share
            normalized_h = float(token_scores.entropy[score_index]) / log_vocab
            normalized_rank = math.log(int(token_scores.rank[score_index])) / log_vocab
            h_mass += normalized_h * overlap
            rank_mass += normalized_rank * overlap
            byte_weight += overlap
        covered_bytes = sum(b - a for a, b in _merge_intervals(covered))
        event_covered_bytes[e_idx] = covered_bytes
        event_cov[e_idx] = min(1.0, covered_bytes / max(e_end - e_start, 1))
        if covered_bytes > 0:
            event_u[e_idx] = nll_mass / covered_bytes
        if byte_weight > 0:
            event_h[e_idx] = h_mass / byte_weight
            event_logr[e_idx] = rank_mass / byte_weight
    return event_u, event_h, event_logr, event_cov, event_covered_bytes


def compute_global_statistics(
    token_offsets: Sequence[tuple[int, int]],
    token_scores: TokenScores,
    common_intervals: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Return global passage ``[u, H_norm, log_rank_norm]`` over common bytes."""
    if token_scores.vocab_size <= 1:
        return np.full(3, np.nan, dtype=np.float64)
    log_vocab = math.log(token_scores.vocab_size)
    lookup = {int(idx): k for k, idx in enumerate(token_scores.token_indices)}
    nll_mass = h_mass = rank_mass = 0.0
    byte_weight = 0
    covered: list[tuple[int, int]] = []
    for token_index, (start, end) in enumerate(token_offsets):
        score_idx = lookup.get(token_index)
        token_bytes = end - start
        if score_idx is None or token_bytes <= 0:
            continue
        overlap = _intersection_length(start, end, common_intervals)
        if overlap <= 0:
            continue
        covered.extend(_restricted_intervals(start, end, common_intervals))
        nll_mass += float(token_scores.surprisal[score_idx]) * overlap / token_bytes
        h_mass += float(token_scores.entropy[score_idx]) / log_vocab * overlap
        rank_mass += math.log(int(token_scores.rank[score_idx])) / log_vocab * overlap
        byte_weight += overlap
    covered_bytes = sum(b - a for a, b in _merge_intervals(covered))
    if covered_bytes <= 0 or byte_weight <= 0:
        return np.full(3, np.nan, dtype=np.float64)
    return np.asarray([nll_mass / covered_bytes, h_mass / byte_weight, rank_mass / byte_weight], dtype=np.float64)


def build_backbone_arrays(
    passage_records: Sequence[Mapping[str, Any]],
    passage_texts: Mapping[str, str],
    tokenizer: Any,
    model: Any,
    *,
    position_chunk: int = LOGIT_POSITION_CHUNK,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Score all mapped passages and build only compact event/global arrays."""
    event_u: list[float] = []
    event_h: list[float] = []
    event_logr: list[float] = []
    event_cov: list[float] = []
    event_offsets = [0]
    global_stats: list[np.ndarray] = []
    repeats: list[dict[str, Any]] = []
    for passage_index, record in enumerate(passage_records):
        row_id = str(record["id"])
        text = passage_texts[row_id]
        if sha256_bytes(text.encode("utf-8")) != record["text_sha256"]:
            raise ValueError(f"text digest mismatch for event-map row {row_id}")
        char_end = int(record["common_prefix_char_end"])
        prefix = text[:char_end]
        offsets = _encode_offsets(tokenizer, prefix)
        if len(offsets.token_ids) + int(offsets.start_token_id is not None) > MAX_TOKENS:
            raise ValueError(f"backbone tokenizer exceeds event-map context for row {row_id}")
        special_ids = tuple(int(x) for x in getattr(tokenizer, "all_special_ids", ()) if x is not None)
        scores = score_causal_tokens(
            model,
            offsets.token_ids,
            start_token_id=offsets.start_token_id,
            special_token_ids=special_ids,
            max_context=MAX_TOKENS,
            position_chunk=position_chunk,
        )
        event_u_row, event_h_row, event_logr_row, event_cov_row, _ = allocate_token_statistics_to_events(
            offsets.byte_offsets,
            scores,
            record["event_spans"],
            [tuple(x) for x in record["common_byte_intervals"]],
        )
        event_u.extend(event_u_row.tolist())
        event_h.extend(event_h_row.tolist())
        event_logr.extend(event_logr_row.tolist())
        event_cov.extend(event_cov_row.tolist())
        event_offsets.append(len(event_u))
        global_stats.append(compute_global_statistics(
            offsets.byte_offsets, scores, [tuple(x) for x in record["common_byte_intervals"]]
        ))
        if passage_index < 8:
            repeats.append({"record": record, "text": text, "expected": (event_u_row, event_h_row, event_logr_row, event_cov_row, global_stats[-1])})
    arrays = {
        "event_u": np.asarray(event_u, dtype=np.float32),
        "event_H": np.asarray(event_h, dtype=np.float32),
        "event_logr": np.asarray(event_logr, dtype=np.float32),
        "event_cov_frac": np.asarray(event_cov, dtype=np.float32),
        "global_stats": np.asarray(global_stats, dtype=np.float32).reshape((-1, 3)),
        "event_offsets": np.asarray(event_offsets, dtype=np.int64),
    }
    return arrays, repeats


def repeat_parity_check(
    repeat_rows: Sequence[Mapping[str, Any]], tokenizer: Any, model: Any, *, position_chunk: int = LOGIT_POSITION_CHUNK
) -> float:
    max_diff = 0.0
    for item in repeat_rows:
        record, text = item["record"], item["text"]
        offsets = _encode_offsets(tokenizer, text[: int(record["common_prefix_char_end"])])
        scores = score_causal_tokens(
            model,
            offsets.token_ids,
            start_token_id=offsets.start_token_id,
            special_token_ids=tuple(int(x) for x in getattr(tokenizer, "all_special_ids", ()) if x is not None),
            max_context=MAX_TOKENS,
            position_chunk=position_chunk,
        )
        computed = allocate_token_statistics_to_events(
            offsets.byte_offsets,
            scores,
            record["event_spans"],
            [tuple(x) for x in record["common_byte_intervals"]],
        )[:4]
        global_row = compute_global_statistics(offsets.byte_offsets, scores, [tuple(x) for x in record["common_byte_intervals"]])
        observed = (*computed, global_row)
        for expected, actual in zip(item["expected"], observed):
            a, b = np.asarray(expected), np.asarray(actual)
            finite = np.isfinite(a) & np.isfinite(b)
            if finite.any():
                max_diff = max(max_diff, float(np.max(np.abs(a[finite] - b[finite]))))
            if np.any(np.isfinite(a) != np.isfinite(b)):
                return float("inf")
    return max_diff


def save_backbone_cache(
    output_path: pathlib.Path,
    arrays: Mapping[str, np.ndarray],
    *,
    manifest_fields: Mapping[str, Any],
    repeat_parity_max_abs_diff: float,
) -> dict[str, Any]:
    """Write six numeric NPZ arrays and an adjacent SHA-256 JSON manifest."""
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    required = {"event_u", "event_H", "event_logr", "event_cov_frac", "global_stats", "event_offsets"}
    if set(arrays) != required:
        raise ValueError(f"cache arrays must be exactly {sorted(required)}")
    normalized = {name: np.asarray(value) for name, value in arrays.items()}
    if any(value.dtype.hasobject for value in normalized.values()):
        raise ValueError("object arrays are forbidden")
    if any(name.lower() in {"logits", "probs", "probabilities"} for name in normalized):
        raise ValueError("vocabulary-sized arrays must never be persisted")
    event_n = len(normalized["event_u"])
    if any(len(normalized[name]) != event_n for name in ("event_H", "event_logr", "event_cov_frac")):
        raise ValueError("event arrays must have the same compact event dimension")
    if normalized["global_stats"].ndim != 2 or normalized["global_stats"].shape[1] != 3:
        raise ValueError("global_stats must have shape passages x 3")
    if normalized["event_offsets"].ndim != 1 or len(normalized["event_offsets"]) != len(normalized["global_stats"]) + 1:
        raise ValueError("event_offsets must have one boundary per passage plus the final boundary")
    if int(normalized["event_offsets"][0]) != 0 or int(normalized["event_offsets"][-1]) != event_n:
        raise ValueError("event_offsets do not bracket the flattened event arrays")
    np.savez_compressed(output_path, **normalized)
    file_sha = sha256_file(output_path)
    parity_pass = bool(np.isfinite(repeat_parity_max_abs_diff) and repeat_parity_max_abs_diff <= 1e-4)
    manifest = {
        "schema": "r07_astra_backbone_cache_v1",
        **dict(manifest_fields),
        "file": output_path.name,
        "file_sha256": file_sha,
        "array_shapes": {name: list(value.shape) for name, value in normalized.items()},
        "array_dtypes": {name: str(value.dtype) for name, value in normalized.items()},
        "vocabulary_logits_persisted": False,
        "repeat_parity_max_abs_diff": float(repeat_parity_max_abs_diff),
        "repeat_parity_pass": parity_pass,
        "scope_metadata": _scope_metadata(),
    }
    manifest_path = output_path.with_name("backbone_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def verify_backbone_cache(output_path: pathlib.Path, manifest_path: pathlib.Path | None = None) -> dict[str, Any]:
    output_path = pathlib.Path(output_path)
    manifest_path = pathlib.Path(manifest_path or output_path.with_name("backbone_manifest.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(output_path)
    if actual_sha != manifest.get("file_sha256"):
        raise ValueError("backbone cache SHA-256 mismatch")
    with np.load(output_path, allow_pickle=False) as data:
        expected = {"event_u", "event_H", "event_logr", "event_cov_frac", "global_stats", "event_offsets"}
        if set(data.files) != expected:
            raise ValueError("backbone cache contains unexpected arrays")
        for name in data.files:
            if data[name].dtype.hasobject:
                raise ValueError("object array found in backbone cache")
            if list(data[name].shape) != manifest["array_shapes"].get(name):
                raise ValueError(f"manifest shape mismatch for {name}")
    return manifest


def tokenizer_fingerprint(tokenizer: Any) -> str:
    backend = getattr(tokenizer, "backend_tokenizer", None)
    serialize_backend = getattr(backend, "to_str", None)
    special_map = getattr(tokenizer, "special_tokens_map", {})
    identity: dict[str, Any] = {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "bos_token_id": _declared_start_token(tokenizer),
        "special_ids": [int(x) for x in getattr(tokenizer, "all_special_ids", ()) if x is not None],
        "special_tokens_map": {str(key): str(value) for key, value in special_map.items()},
    }
    if callable(serialize_backend):
        identity["backend_tokenizer_json"] = serialize_backend()
    else:
        vocab_getter = getattr(tokenizer, "get_vocab", None)
        if callable(vocab_getter):
            vocab = vocab_getter()
            identity["vocab"] = sorted((str(token), int(idx)) for token, idx in vocab.items())
        else:
            identity["special_tokens_map"]["offset_tokenizer_class"] = identity["class"]
    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def code_fingerprint() -> str:
    base = pathlib.Path(__file__).resolve()
    paths = [base, base.parents[0] / "common.py", base.parents[1] / "r06a" / "m7b_uid_features.py"]
    h = hashlib.sha256()
    for path in paths:
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


def _hash_model_snapshot(model_ref: str, cache_dir: str | None) -> str:
    path = pathlib.Path(model_ref)
    if not path.is_dir():
        try:
            from huggingface_hub import snapshot_download

            path = pathlib.Path(snapshot_download(repo_id=model_ref, cache_dir=cache_dir, local_files_only=True))
        except Exception as exc:
            raise RuntimeError(f"could not resolve local-only model snapshot for SHA-256: {model_ref}") from exc
    h = hashlib.sha256()
    files = sorted(file for file in path.rglob("*") if file.is_file() and ".lock" not in file.name)
    if not files:
        raise RuntimeError(f"empty model snapshot at {path}")
    for file in files:
        rel = file.relative_to(path).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(bytes.fromhex(sha256_file(file)))
    return h.hexdigest()


def _load_authorized_rows(root: pathlib.Path, *, p1_only: bool = False) -> list[dict[str, Any]]:
    import pandas as pd

    if p1_only:
        frame = pd.read_parquet(root / "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet")
        frame = frame[["id", "prompt_id", "text"]].copy()
        frame["source_group"] = "p1"
        rows = frame.to_dict(orient="records")
        rows.sort(key=lambda row: str(row["id"]))
    else:
        from whatsllm.experiments.r07.common import verify_r06_split_and_load_datasets

        datasets = verify_r06_split_and_load_datasets(root)
        rows = []
        for key in ("dev", "p1", "p2"):
            frame = datasets[key]
            columns = ["id", "prompt_id", "text", "source_group"]
            rows.extend(frame[columns].to_dict(orient="records"))
        rows.sort(key=lambda row: (str(row["source_group"]), str(row["id"])))
        if len(rows) != 4133:
            raise ValueError(f"expected 4,133 authorized rows, found {len(rows)}")
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate row IDs in authorized event-cache inputs")
    return rows


def _resolve_model_ref(
    backbone: str,
    *,
    models_root: pathlib.Path | str | None = None,
    model_path: pathlib.Path | str | None = None,
) -> str:
    """Resolve an optional local models root, retaining the extract override."""
    if model_path is not None:
        return str(model_path)
    if models_root is not None:
        return str(pathlib.Path(models_root).expanduser() / backbone)
    return MODEL_IDS[backbone]


def _load_tokenizers(
    cache_dir: str | None = None,
    models_root: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    loaded = {}
    for name in MODEL_IDS:
        model_ref = _resolve_model_ref(name, models_root=models_root)
        tokenizer = AutoTokenizer.from_pretrained(
            model_ref,
            cache_dir=cache_dir,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        if not getattr(tokenizer, "is_fast", True):
            raise ValueError(f"{name} did not load a fast tokenizer with reversible native offsets")
        audit = audit_tokenizer_offsets(tokenizer)
        setattr(tokenizer, "_r07_offset_audit", audit)
        loaded[name] = tokenizer
    return loaded


def build_events_cli(args: argparse.Namespace) -> None:
    if args.max_tokens > MAX_TOKENS:
        raise ValueError(f"R07 event maps are capped at {MAX_TOKENS} tokens")
    root = pathlib.Path(args.root).resolve()
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizers = _load_tokenizers(args.cache_dir, args.models_root)
    if args.pilot_p1_20:
        rows = _load_authorized_rows(root, p1_only=True)
        prompt_ids = select_fixed_p1_prompt_ids([row["prompt_id"] for row in rows], n=20, seed=SEED)
        selected = set(prompt_ids)
        rows = [row for row in rows if str(row["prompt_id"]) in selected]
    else:
        rows = _load_authorized_rows(root)
        p1_rows = [row for row in rows if str(row["source_group"]) == "p1"]
        prompt_ids = select_fixed_p1_prompt_ids([row["prompt_id"] for row in p1_rows], n=20, seed=SEED)
    records = [build_passage_event_record(row, tokenizers, max_tokens=args.max_tokens) for row in rows]
    if args.pilot_p1_20:
        pilot_records = records
    else:
        by_id = {record["id"]: record for record in records}
        pilot_ids = {str(row["id"]) for row in rows if str(row["source_group"]) == "p1" and str(row["prompt_id"]) in set(prompt_ids)}
        pilot_records = [by_id[row_id] for row_id in sorted(pilot_ids)]
    gate = compute_pilot_gate_report(pilot_records, selected_prompt_ids=prompt_ids, seed=SEED)
    (output_dir / "pilot_gate_report.json").write_text(
        json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    event_map = {
        "schema": "r07_astra_event_map_v1",
        "max_tokens": int(args.max_tokens),
        "seed": SEED,
        "event_type_names": list(EVENT_TYPE_NAMES),
        "pilot_gate_pass": bool(gate["gate_pass"]),
        "rows": records,
    }
    event_path = output_dir / "event_map.json"
    event_path.write_text(json.dumps(event_map, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    manifest = {
        "schema": "r07_astra_event_map_manifest_v1",
        "event_map_sha256": sha256_file(event_path),
        "row_count": len(records),
        "pilot_only": bool(args.pilot_p1_20),
        "pilot_gate_pass": bool(gate["gate_pass"]),
        "tokenizer_sha256": {name: tokenizer_fingerprint(tokenizer) for name, tokenizer in tokenizers.items()},
        "offset_audit": {name: getattr(tokenizer, "_r07_offset_audit") for name, tokenizer in tokenizers.items()},
        "code_sha256": code_fingerprint(),
        "scope_metadata": _scope_metadata(),
    }
    (output_dir / "event_map_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not gate["gate_pass"]:
        print("P1 pilot gate failed; the event map is saved, but extract-backbone must stop.")
    print(json.dumps({"rows": len(records), "pilot_gate_pass": gate["gate_pass"], "event_map": str(event_path)}))


def _load_backbone(
    backbone: str,
    model_ref: str,
    cache_dir: str | None,
    *,
    expected_tokenizer_sha256: str | None = None,
) -> tuple[Any, Any, dict[str, Any], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("extract-backbone requires a CUDA L40; local CPU/MPS extraction is prohibited")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one verified L40 via CUDA_VISIBLE_DEVICES before extraction")
    tokenizer = AutoTokenizer.from_pretrained(
        model_ref,
        cache_dir=cache_dir,
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    if not getattr(tokenizer, "is_fast", True):
        raise ValueError("extract-backbone requires native fast tokenizer offsets")
    audit = audit_tokenizer_offsets(tokenizer)
    tokenizer_sha = tokenizer_fingerprint(tokenizer)
    if expected_tokenizer_sha256 is not None and tokenizer_sha != expected_tokenizer_sha256:
        raise ValueError(f"tokenizer fingerprint mismatch for {backbone}")
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        cache_dir=cache_dir,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        device_map={"": torch.cuda.current_device()},
    )
    model.eval()
    return tokenizer, model, audit, tokenizer_sha


def _preflight_l40_device(torch: Any) -> None:
    """Enforce the R07 physical-GPU allowlist and idle-card launch gate."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    visible_ids = [item.strip() for item in visible.split(",") if item.strip()]
    if len(visible_ids) != 1:
        raise RuntimeError("bind exactly one physical GPU through CUDA_VISIBLE_DEVICES before extraction")
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("nvidia-smi preflight is required before any R07 GPU allocation") from exc
    gpu_rows = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) != 4:
            continue
        gpu_rows.append([part.strip() for part in row])
    selected = None
    selector = visible_ids[0]
    for row in gpu_rows:
        index, uuid, name, memory_used = row
        if selector == index or selector == uuid:
            selected = (index, uuid, name, memory_used)
            break
    if selected is None:
        raise RuntimeError("CUDA_VISIBLE_DEVICES did not resolve to a physical nvidia-smi GPU")
    index, uuid, name, memory_used = selected
    if index not in {"0", "1", "2", "4"}:
        raise RuntimeError(f"physical GPU {index} is outside the R07 L40 allowlist")
    if "L40" not in name.upper() or "L40S" in name.upper():
        raise RuntimeError(f"selected physical GPU {index} is not an L40: {name}")
    try:
        used_mib = int(memory_used)
    except ValueError as exc:
        raise RuntimeError("nvidia-smi returned an invalid selected-GPU memory value") from exc
    if used_mib >= 2000:
        raise RuntimeError(f"selected L40 has {used_mib} MiB already allocated; idle-card gate requires <2000 MiB")
    try:
        processes = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("could not verify selected-GPU process occupancy") from exc
    for row in csv.reader(processes.stdout.splitlines()):
        fields = [part.strip() for part in row]
        if len(fields) >= 3 and fields[0] == uuid and fields[1] not in {"", "N/A"}:
            try:
                process_memory_mib = int(fields[2])
            except ValueError as exc:
                raise RuntimeError(
                    f"could not verify memory for selected L40 process PID {fields[1]}"
                ) from exc
            if process_memory_mib >= 500:
                raise RuntimeError(
                    f"selected L40 {index} has competing compute process PID {fields[1]} "
                    f"using {process_memory_mib} MiB (threshold 500 MiB)"
                )
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one CUDA-visible L40 must be available for extraction")


def extract_backbone_cli(args: argparse.Namespace) -> None:
    import torch

    event_path = pathlib.Path(args.event_map or (pathlib.Path(args.output_dir) / "event_map.json"))
    event_manifest_path = event_path.with_name("event_map_manifest.json")
    event_manifest = json.loads(event_manifest_path.read_text(encoding="utf-8"))
    if sha256_file(event_path) != event_manifest.get("event_map_sha256"):
        raise ValueError("event_map.json SHA-256 mismatch")
    if event_manifest.get("code_sha256") != code_fingerprint():
        raise ValueError("event-map code SHA-256 does not match the current frozen implementation")
    gate = json.loads(event_path.with_name("pilot_gate_report.json").read_text(encoding="utf-8"))
    if not gate.get("gate_pass", False):
        raise RuntimeError("P1 coverage/permutation pilot gate failed; backbone sweep is blocked")
    event_map = json.loads(event_path.read_text(encoding="utf-8"))
    row_records = list(event_map["rows"])
    root = pathlib.Path(args.root).resolve()
    rows = _load_authorized_rows(root)
    text_by_id = {str(row["id"]): str(row["text"]) for row in rows}
    group_by_id = {str(row["id"]): str(row["source_group"]) for row in rows}
    for record in row_records:
        if record["id"] not in text_by_id:
            raise ValueError(f"event-map row missing from authorized data: {record['id']}")
        record["source_group"] = group_by_id[record["id"]]
    if args.pilot_n is not None:
        if args.pilot_n < 8:
            raise ValueError("--pilot-n must be at least 8 to retain the repeat-parity audit")
        row_records = [record for record in row_records if group_by_id[record["id"]] == "p1"]
        row_records = row_records[: args.pilot_n]
        if not row_records:
            raise ValueError("event map has no P1 rows for timing preflight")
    text_by_id = {row_id: text_by_id[row_id] for row_id in (str(r["id"]) for r in row_records)}
    model_ref = _resolve_model_ref(
        args.backbone,
        models_root=args.models_root,
        model_path=args.model_path,
    )
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_started = time.perf_counter()
    model_sha = _hash_model_snapshot(model_ref, args.cache_dir)
    _preflight_l40_device(torch)
    torch.cuda.reset_peak_memory_stats()
    model_load_started = time.perf_counter()
    expected_tokenizer_sha = event_manifest.get("tokenizer_sha256", {}).get(args.backbone)
    tokenizer, model, offset_audit, tokenizer_sha = _load_backbone(
        args.backbone,
        model_ref,
        args.cache_dir,
        expected_tokenizer_sha256=expected_tokenizer_sha,
    )
    model_load_seconds = time.perf_counter() - model_load_started
    extraction_started = time.perf_counter()
    arrays, repeats = build_backbone_arrays(row_records, text_by_id, tokenizer, model)
    parity = repeat_parity_check(repeats, tokenizer, model)
    extraction_seconds = time.perf_counter() - extraction_started
    wall_seconds = time.perf_counter() - run_started
    peak_allocated = int(torch.cuda.max_memory_allocated() / (1024**2))
    peak_reserved = int(torch.cuda.max_memory_reserved() / (1024**2))
    backbone_dir = output_dir / args.backbone
    backbone_dir.mkdir(parents=True, exist_ok=True)
    output_path = backbone_dir / "events.npz"
    manifest = save_backbone_cache(
        output_path,
        arrays,
        manifest_fields={
            "backbone": args.backbone,
            "model_id": str(model_ref),
            "model_sha256": model_sha,
            "tokenizer_sha256": tokenizer_sha,
            "code_sha256": code_fingerprint(),
            "event_map_sha256": event_manifest["event_map_sha256"],
            "row_count": len(row_records),
            "max_context_tokens": MAX_TOKENS,
            "position_chunk": LOGIT_POSITION_CHUNK,
            "batch_size": 1,
            "padding": False,
            "weight_dtype": "bfloat16",
            "statistics_dtype": "float32",
            "peak_vram_allocated_mib": peak_allocated,
            "peak_vram_reserved_mib": peak_reserved,
            "vram_limit_mib": 42 * 1024,
            "vram_limit_pass": peak_reserved <= 42 * 1024,
            "model_load_seconds": float(model_load_seconds),
            "statistics_extraction_seconds": float(extraction_seconds),
            "wall_time_seconds": float(wall_seconds),
            "global_stats_columns": ["global_u", "global_H_norm", "global_log_rank_norm"],
            "pilot_n": args.pilot_n,
            "tokenizer_offset_audit": offset_audit,
        },
        repeat_parity_max_abs_diff=parity,
    )
    verify_backbone_cache(output_path)
    if not manifest["vram_limit_pass"]:
        raise RuntimeError(f"peak reserved VRAM exceeded 42 GiB: {peak_reserved} MiB")
    if not manifest["repeat_parity_pass"]:
        raise RuntimeError(f"8-passage repeat parity failed: {parity}")
    print(json.dumps({"file": str(output_path), "rows": len(row_records), "repeat_parity": parity, "peak_reserved_mib": peak_reserved}))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("build-events", "extract-backbone"), required=True)
    parser.add_argument("--root", default=".", help="WhatsLLM repository root")
    parser.add_argument("--output-dir", default="runs/NTL-R07/astra_event_cache")
    parser.add_argument("--cache-dir", default=None, help="local Hugging Face cache directory")
    parser.add_argument(
        "--models-root",
        type=pathlib.Path,
        default=None,
        help="local root containing one directory per registered backbone",
    )
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--pilot-p1-20", action="store_true", help="build only the fixed 20-prompt P1 pilot")
    parser.add_argument("--backbone", choices=tuple(MODEL_IDS), help="single frozen LM for extract-backbone")
    parser.add_argument("--event-map", default=None, help="event map; defaults to <output-dir>/event_map.json")
    parser.add_argument("--model-path", default=None, help="override the local-only HF model ID/path")
    parser.add_argument("--pilot-n", type=int, default=None, help="score at most N P1 rows for timing/VRAM preflight")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.mode == "build-events":
        build_events_cli(args)
    else:
        if not args.backbone:
            raise SystemExit("--backbone is required with --mode extract-backbone")
        extract_backbone_cli(args)


if __name__ == "__main__":
    main()

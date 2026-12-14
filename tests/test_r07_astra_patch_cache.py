"""Fast CPU-only contract tests for the R07 Astra patch cache."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from whatsllm.experiments.r07.astra_patch_cache import (
    _stratified_p1_pilot_rows,
    build_patch_cache,
    extract_passage_features,
    make_orthonormal_projection,
    passage_permutation,
    segment_text_to_token_spans,
)


_TOKEN_RE = re.compile(r"\S+")


def _offsets(text: str, *, visible_token_limit: int | None = None) -> tuple[list[tuple[int, int]], list[int]]:
    found = [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
    if visible_token_limit is not None:
        found = found[:visible_token_limit]
    # Model-facing sequence includes explicit leading/trailing special tokens.
    return [(0, 0), *found, (0, 0)], [1, *([0] * len(found)), 1]


class MockTokenizer:
    """Whitespace tokenizer with character offsets and a small fixed vocabulary."""

    is_fast = True

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    @staticmethod
    def _token_id(surface: str) -> int:
        return 1 + sum(ord(ch) for ch in surface) % 997

    def __call__(self, text: str, **kwargs: object) -> dict[str, torch.Tensor]:
        self.calls.append(dict(kwargs))
        tokens = list(_TOKEN_RE.finditer(text))
        surfaces = [match.group() for match in tokens]
        offsets = [(match.start(), match.end()) for match in tokens]
        ids = [2, *[self._token_id(token) for token in surfaces], 3]
        offsets_with_special = [(0, 0), *offsets, (0, 0)]
        special = [1, *([0] * len(offsets)), 1]
        limit = kwargs.get("max_length") if kwargs.get("truncation") else None
        if limit is not None and len(ids) > int(limit):
            limit = int(limit)
            if limit == 1:
                ids, offsets_with_special, special = ids[:1], offsets_with_special[:1], special[:1]
            else:
                # Keep the terminal special token after truncation.
                ids = ids[: limit - 1] + [ids[-1]]
                offsets_with_special = offsets_with_special[: limit - 1] + [offsets_with_special[-1]]
                special = special[: limit - 1] + [special[-1]]
        attention = [1] * len(ids)
        result = {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([attention], dtype=torch.long),
        }
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = torch.tensor([offsets_with_special], dtype=torch.long)
        if kwargs.get("return_special_tokens_mask"):
            result["special_tokens_mask"] = torch.tensor([special], dtype=torch.long)
        return result


class MockPenultimateModel:
    """Small contextual mock whose token vectors vary by identity and position."""

    def __init__(self, hidden_size: int = 12) -> None:
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.n_forwards = 0
        self.last_penultimate: torch.Tensor | None = None

    def eval(self) -> "MockPenultimateModel":
        return self

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, *, output_hidden_states: bool) -> object:
        assert output_hidden_states is True
        self.n_forwards += 1
        batch, n_tokens = input_ids.shape
        hidden_size = self.config.hidden_size
        coord = torch.arange(1, hidden_size + 1, dtype=torch.float32).view(1, 1, -1)
        position = torch.arange(n_tokens, dtype=torch.float32).view(1, -1, 1)
        token = input_ids.to(torch.float32).unsqueeze(-1)
        contextual = token * coord + position * (coord * 0.17 + 0.31)
        self.last_penultimate = contextual.detach().clone()
        embedding = contextual * 0.25
        final = contextual * 1.7 + position
        return SimpleNamespace(hidden_states=(embedding, contextual, final))


def _visible_token_count(segmentation: object) -> int:
    return len(segmentation.visible_token_indices)


def test_sentence_pair_and_clause_segmentation_edge_cases() -> None:
    text = "First sentence. Second sentence? Third sentence!"
    offsets, special = _offsets(text)
    seg = segment_text_to_token_spans(text, offsets, special, max_spans=8)
    assert seg.visible_char_end == len(text)
    assert seg.n_raw_sent_windows == 2
    assert seg.sent_spans == ((0, 1, 2, 3), (2, 3, 4, 5))

    clause_text = "Opening clause, next clause: then final clause; last clause—dash ending–end - spaced"
    clause_offsets, clause_special = _offsets(clause_text)
    clause_seg = segment_text_to_token_spans(clause_text, clause_offsets, clause_special)
    assert clause_seg.n_raw_clause_spans == 7
    assert clause_seg.clause_spans == (
        (0, 1), (2, 3), (4, 5, 6), (7, 8), (8, 9), (9,), (11,),
    )

    single = "Only one complete sentence."
    single_offsets, single_special = _offsets(single)
    single_seg = segment_text_to_token_spans(single, single_offsets, single_special)
    assert single_seg.n_raw_sent_windows == 0
    assert single_seg.sent_spans == (tuple(range(_visible_token_count(single_seg))),)

    punctuation_free = "plain text with no punctuation"
    plain_offsets, plain_special = _offsets(punctuation_free)
    plain_seg = segment_text_to_token_spans(punctuation_free, plain_offsets, plain_special)
    assert plain_seg.sent_spans == (tuple(range(_visible_token_count(plain_seg))),)
    assert plain_seg.clause_spans == (tuple(range(_visible_token_count(plain_seg))),)

    empty_offsets, empty_special = _offsets("")
    empty_seg = segment_text_to_token_spans("", empty_offsets, empty_special)
    assert empty_seg.visible_char_end == 0
    assert empty_seg.visible_token_indices == ()
    assert empty_seg.sent_spans == ((),)
    assert empty_seg.clause_spans == ((),)


def test_truncated_offsets_bound_visible_text_and_drop_special_tokens() -> None:
    text = "Alpha. Beta. Gamma. Delta."
    truncated_offsets, truncated_special = _offsets(text, visible_token_limit=2)
    seg = segment_text_to_token_spans(text, truncated_offsets, truncated_special)
    assert len(seg.visible_token_indices) == 2
    assert seg.visible_char_end == len("Alpha. Beta.")
    assert seg.n_raw_sent_windows == 0  # visible prefix has only two sentences
    assert seg.sent_spans == ((0, 1),)

    # Character offsets stay Unicode-codepoint based (emoji occupies one position).
    unicode_text = "Café 🧵 ends. Next line. Third line."
    unicode_offsets, unicode_special = _offsets(unicode_text)
    unicode_seg = segment_text_to_token_spans(unicode_text, unicode_offsets, unicode_special)
    assert unicode_seg.visible_char_end == len(unicode_text)
    assert len(unicode_seg.sent_spans) == 2


def test_sentence_pair_max_spans_uses_equally_spaced_indices() -> None:
    text = " ".join(f"S{i}." for i in range(12))
    offsets, special = _offsets(text)
    seg = segment_text_to_token_spans(text, offsets, special, max_spans=8)
    expected = np.linspace(0, 10, 8).round().astype(int).tolist()
    assert seg.n_raw_sent_windows == 11
    assert len(seg.sent_spans) == 8
    assert [span[0] for span in seg.sent_spans] == expected


def test_orthonormal_projection_is_seeded_and_column_orthonormal() -> None:
    first = make_orthonormal_projection(32, 8, seed=713)
    second = make_orthonormal_projection(32, 8, seed=713)
    assert first.dtype == np.float32
    assert first.shape == (32, 8)
    assert np.array_equal(first, second)
    assert np.max(np.abs(first.T @ first - np.eye(8, dtype=np.float32))) < 1e-5


def test_scrambled_control_keeps_masks_counts_lengths_and_whole_mean() -> None:
    text = "Alpha beta. Gamma delta. Epsilon zeta. Eta theta, iota kappa; lambda mu."
    tokenizer = MockTokenizer()
    model = MockPenultimateModel()
    projection = make_orthonormal_projection(model.config.hidden_size, 5, seed=123)
    row_id = next(
        f"scramble-{i}"
        for i in range(100)
        if not np.array_equal(passage_permutation(12, seed=17, row_id=f"scramble-{i}"), np.arange(12))
    )
    features = extract_passage_features(
        text, row_id, tokenizer, model, projection, max_length=32, max_spans=8, seed=17
    )
    offsets, special = _offsets(text)
    segmentation = segment_text_to_token_spans(text, offsets, special)
    assert features.sent_count == len(segmentation.sent_spans)
    assert features.clause_count == len(segmentation.clause_spans)
    sent_lengths = [len(span) for span in segmentation.sent_spans]
    clause_lengths = [len(span) for span in segmentation.clause_spans]
    assert len(sent_lengths) == features.sent_count
    assert len(clause_lengths) == features.clause_count
    assert np.array_equal(features.sent_pairs[features.sent_count:], np.zeros_like(features.sent_pairs[features.sent_count:]))
    assert np.array_equal(features.clauses[features.clause_count:], np.zeros_like(features.clauses[features.clause_count:]))
    assert np.max(np.abs(features.sent_pairs[: features.sent_count] - features.sent_pairs_scrambled[: features.sent_count])) > 1e-6
    assert np.max(np.abs(features.clauses[: features.clause_count] - features.clauses_scrambled[: features.clause_count])) > 1e-6

    assert model.last_penultimate is not None
    visible_hidden = model.last_penultimate[0, list(segmentation.visible_token_indices)].numpy()
    hidden = visible_hidden @ projection
    perm = passage_permutation(len(hidden), seed=17, row_id=row_id)
    scrambled = hidden[perm]
    assert sorted(map(tuple, hidden.tolist())) == sorted(map(tuple, scrambled.tolist()))
    whole_real = hidden.mean(axis=0, dtype=np.float64).astype(np.float32)
    whole_scrambled = scrambled.mean(axis=0, dtype=np.float64).astype(np.float32)
    np.testing.assert_array_equal(whole_real, whole_scrambled)
    np.testing.assert_array_equal(features.whole, whole_real)
    for i, (span, length) in enumerate(zip(segmentation.sent_spans, sent_lengths)):
        assert len(hidden[list(span)]) == len(scrambled[list(span)]) == length
        np.testing.assert_array_equal(features.sent_pairs[i], hidden[list(span)].mean(axis=0, dtype=np.float64).astype(np.float32))
        np.testing.assert_array_equal(features.sent_pairs_scrambled[i], scrambled[list(span)].mean(axis=0, dtype=np.float64).astype(np.float32))
    for i, (span, length) in enumerate(zip(segmentation.clause_spans, clause_lengths)):
        assert len(hidden[list(span)]) == len(scrambled[list(span)]) == length
        np.testing.assert_array_equal(features.clauses[i], hidden[list(span)].mean(axis=0, dtype=np.float64).astype(np.float32))
        np.testing.assert_array_equal(features.clauses_scrambled[i], scrambled[list(span)].mean(axis=0, dtype=np.float64).astype(np.float32))
    assert model.n_forwards == 1


def _read_cache_by_id(out_dir: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    index = pd.read_parquet(out_dir / "row_index.parquet")
    with np.load(out_dir / "patch_features.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    return index, arrays


def test_row_order_invariance_nonpickle_reload_and_file_hashes(tmp_path: Path) -> None:
    rows = [
        {"id": "z-row", "source_group": "p1", "text": "A first sentence. A second sentence. A final sentence."},
        {"id": "a-row", "source_group": "official", "text": "A clause, another clause; and another."},
        {"id": "m-row", "source_group": "p2", "text": "Punctuation free passage text."},
    ]
    first_dir = tmp_path / "cache_first"
    second_dir = tmp_path / "cache_reordered"
    manifest_a = build_patch_cache(
        rows, MockTokenizer(), MockPenultimateModel(), first_dir,
        backbone="mock", max_length=32, max_spans=4, proj_dim=5, seed=20261207,
    )
    manifest_b = build_patch_cache(
        list(reversed(rows)), MockTokenizer(), MockPenultimateModel(), second_dir,
        backbone="mock", max_length=32, max_spans=4, proj_dim=5, seed=20261207,
    )
    index_a, arrays_a = _read_cache_by_id(first_dir)
    index_b, arrays_b = _read_cache_by_id(second_dir)
    pos_a = {row_id: i for i, row_id in enumerate(index_a["id"].astype(str))}
    pos_b = {row_id: i for i, row_id in enumerate(index_b["id"].astype(str))}
    assert set(pos_a) == set(pos_b)

    feature_keys = (
        "whole", "sent_pairs", "clauses", "sent_pairs_scrambled", "clauses_scrambled",
        "sent_counts", "clause_counts",
    )
    for row_id in pos_a:
        for key in feature_keys:
            assert np.array_equal(arrays_a[key][pos_a[row_id]], arrays_b[key][pos_b[row_id]])
    assert manifest_a["parity"]["order_permutation"]["max_abs_diff"] == 0.0
    assert manifest_b["parity"]["order_permutation"]["max_abs_diff"] == 0.0
    assert manifest_a["parity"]["single_pass_repeat"]["max_abs_diff"] == 0.0

    projection = np.load(first_dir / "proj_Q.npy", allow_pickle=False)
    assert np.array_equal(projection, arrays_a["proj_Q"])
    manifest = json.loads((first_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    for record in manifest["files"]:
        file_path = first_dir / record["path"]
        assert file_path.stat().st_size == record["size_bytes"]
        assert hashlib.sha256(file_path.read_bytes()).hexdigest() == record["sha256"]


def test_cache_refuses_nonempty_output_without_explicit_flag(tmp_path: Path) -> None:
    out_dir = tmp_path / "already_used"
    out_dir.mkdir()
    (out_dir / "marker").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_patch_cache(
            [{"id": "1", "source_group": "p1", "text": "One short sentence."}],
            MockTokenizer(), MockPenultimateModel(), out_dir,
            backbone="mock", max_length=16, max_spans=2, proj_dim=4,
        )


def test_pilot_selection_is_stratified_and_p1_only() -> None:
    p1 = pd.DataFrame({
        "id": [f"p1-{i:03d}" for i in range(30)],
        "text": ["x" * (i + 1) for i in range(30)],
        "source_group": ["p1"] * 30,
    })
    selected, metadata = _stratified_p1_pilot_rows(p1, 8)
    assert len(selected) == 8
    assert selected["source_group"].eq("p1").all()
    assert metadata["selected_n"] == 8
    assert sum(metadata["stratum_counts"].values()) == 8
    assert all(metadata["stratum_counts"][part] > 0 for part in ("short", "median", "long"))

"""Fast CPU-only tests for the R07 Astra event cache and aligned LM kernel."""

from __future__ import annotations

import json
import math
import os
import pathlib
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from whatsllm.experiments.r07.astra_event_cache import (
    EVENT_TYPE_TO_ID,
    EVENT_TYPE_NAMES,
    TokenScores,
    _preflight_l40_device,
    _resolve_model_ref,
    allocate_token_statistics_to_events,
    audit_tokenizer_offsets,
    build_backbone_arrays,
    build_passage_event_record,
    compute_pilot_gate_report,
    mark_word_events,
    permute_event_type_ids,
    repeat_parity_check,
    save_backbone_cache,
    score_causal_tokens,
    sha256_bytes,
    select_fixed_p1_prompt_ids,
    token_surprisal_rank_entropy_numpy,
    verify_backbone_cache,
)


class CharTokenizer:
    """Tiny native-offset tokenizer; one ID per Unicode codepoint."""

    is_fast = True

    def __init__(self, *, bos_token_id: int | None = None):
        self.bos_token_id = bos_token_id
        self.all_special_ids = [] if bos_token_id is None else [bos_token_id]

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [ord(char) for char in text],
            "offset_mapping": [(idx, idx + 1) for idx in range(len(text))],
            "special_tokens_mask": [0] * len(text),
        }

    def decode(self, ids, **kwargs):
        return "".join(chr(int(token)) for token in ids)

    def get_vocab(self):
        return {"char": 1}


class SpaceTokenizer:
    """Native tokenizer covering both non-space spans and whitespace spans."""

    is_fast = True

    def __init__(self, *, bos_token_id: int | None = None):
        self.bos_token_id = bos_token_id
        self.all_special_ids = [] if bos_token_id is None else [bos_token_id]
        self._pieces: dict[int, str] = {}

    def __call__(self, text, **kwargs):
        import re

        matches = list(re.finditer(r"\S+|\s+", text))
        ids = list(range(10, 10 + len(matches)))
        self._pieces = {token_id: match.group(0) for token_id, match in zip(ids, matches)}
        return {
            "input_ids": ids,
            "offset_mapping": [match.span() for match in matches],
            "special_tokens_mask": [0] * len(ids),
        }

    def decode(self, ids, **kwargs):
        return "".join(self._pieces[int(token_id)] for token_id in ids)

    def get_vocab(self):
        return {"piece": 1}


class MockOutput:
    def __init__(self, logits):
        self.logits = logits


class MockCausalLM:
    """A deterministic causal LM whose logits depend on the current input ID."""

    def __init__(self):
        self.by_token = {
            9: np.asarray([2.0, 2.0, 0.0], dtype=np.float32),
            0: np.asarray([3.0, 2.0, 2.0], dtype=np.float32),
            1: np.asarray([1.0, 0.0, 1.0], dtype=np.float32),
            2: np.asarray([0.0, 1.0, 2.0], dtype=np.float32),
        }
        self.calls = []

    def eval(self):
        return self

    def __call__(self, *, input_ids, use_cache=False):
        rows = np.asarray(input_ids)[0].astype(int)
        self.calls.append(rows.tolist())
        logits = np.stack([self.by_token.get(token, self.by_token[2]) for token in rows])
        return MockOutput(logits[None, :, :])


class TinyIndexTokenizer:
    """Assigns small stable IDs so the mock LM can score text tokens."""

    is_fast = True
    bos_token_id = None
    all_special_ids: list[int] = []

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [idx % 3 for idx, _ in enumerate(text)],
            "offset_mapping": [(idx, idx + 1) for idx in range(len(text))],
            "special_tokens_mask": [0] * len(text),
        }

    def decode(self, ids, **kwargs):
        return ""


class MockTorchCuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def device_count():
        return 1


class MockTorch:
    cuda = MockTorchCuda()


def assert_close(actual: float, expected: float, *, abs_tol: float = 1e-12, rel_tol: float = 1e-6) -> None:
    assert math.isclose(float(actual), float(expected), abs_tol=abs_tol, rel_tol=rel_tol)


def _synthetic_gate_record(row_id: str) -> dict:
    labels = [1, 0, 2, 0] * 4
    events = []
    counts = {name: 0 for name in EVENT_TYPE_NAMES}
    for idx, label in enumerate(labels):
        events.append({
            "byte_start": idx * 2,
            "byte_end": idx * 2 + 1,
            "event_type_id": label,
            "pos_bin": 0,
            "len_bin": 1,
        })
        counts[EVENT_TYPE_NAMES[label]] += 1
    return {
        "id": row_id,
        "common_byte_coverage_ratio": 1.0,
        "common_byte_intervals": [[0, 64]],
        "event_spans": events,
        "common_event_counts": counts,
    }


def test_golden_shift_alignment_fp32_entropy_and_strict_tie_rank():
    model = MockCausalLM()
    result = score_causal_tokens(
        model,
        [0, 1, 2],
        start_token_id=9,
        position_chunk=2,
    )

    expected_logits = np.asarray([[2, 2, 0], [3, 2, 2], [1, 0, 1]], dtype=np.float32)
    expected = token_surprisal_rank_entropy_numpy(expected_logits, np.asarray([0, 1, 2]))
    assert result.token_indices.tolist() == [0, 1, 2]
    assert result.token_ids.tolist() == [0, 1, 2]
    # y_0 is predicted by the BOS row; y_1 by the row after token 0; y_2 by token 1.
    assert model.calls == [[9, 0], [9, 0, 1]]
    assert result.rank.tolist() == [1, 2, 1]  # equal logits do not increase strict-greater rank
    np.testing.assert_array_equal(result.rank, expected["rank"])
    np.testing.assert_allclose(result.surprisal, expected["surprisal"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(result.entropy, expected["entropy"], rtol=0, atol=1e-7)


def test_fractional_byte_allocation_conserves_covered_token_surprisal():
    scores = TokenScores(
        token_indices=np.asarray([0, 1]),
        token_ids=np.asarray([3, 4]),
        surprisal=np.asarray([4.0, 2.0]),
        rank=np.asarray([2, 1]),
        entropy=np.asarray([1.0, 0.5]),
        vocab_size=5,
    )
    events = [
        {"byte_start": 0, "byte_end": 1},
        {"byte_start": 1, "byte_end": 3},
        {"byte_start": 3, "byte_end": 5},
    ]
    event_u, _, _, event_cov, covered_bytes = allocate_token_statistics_to_events(
        [(0, 3), (3, 5)], scores, events, [(0, 5)]
    )
    assert event_cov.tolist() == [1.0, 1.0, 1.0]
    assert covered_bytes.tolist() == [1, 2, 2]
    allocated_mass = float(np.sum(event_u * covered_bytes))
    assert_close(allocated_mass, 6.0, abs_tol=1e-12)
    assert_close(allocated_mass, float(scores.surprisal.sum()), abs_tol=1e-12)


def test_punctuation_precedence_contractions_quotes_dashes_and_utf8_spans():
    text = 'Alpha, beta: gamma; delta.\"] Next “quoted” don’t — café - naïve'
    events = mark_word_events(text)
    by_word = {
        text.encode("utf-8")[event["byte_start"] : event["byte_end"]].decode("utf-8"): event
        for event in events
    }
    expected = {
        "Alpha": "ordinary_word",
        "beta": "after_comma",
        "gamma": "after_colon_semi",
        "delta": "after_colon_semi",
        "Next": "after_sent_end",
        "quoted": "after_quote_dash",
        "don’t": "after_quote_dash",
        "café": "after_quote_dash",
        "naïve": "after_quote_dash",
    }
    for word, kind in expected.items():
        assert by_word[word]["event_type_id"] == EVENT_TYPE_TO_ID[kind]
    cafe = by_word["café"]
    assert cafe["byte_end"] - cafe["byte_start"] == len("café".encode("utf-8"))
    assert len(by_word) == len(expected)  # the apostrophe in don’t did not split a contraction
    audit = audit_tokenizer_offsets(SpaceTokenizer(bos_token_id=901))
    assert audit["passed"] is True
    assert audit["probe_count"] == 4


def test_heterogeneous_common_byte_coverage_and_p1_pilot_gate(tmp_path):
    text = "é Café, next."
    tokenizers = {
        "char_bos": CharTokenizer(bos_token_id=900),
        "space_bos": SpaceTokenizer(bos_token_id=901),
        "char_no_bos": CharTokenizer(),
        "space_no_bos": SpaceTokenizer(),
    }
    record = build_passage_event_record({"id": "heterogeneous", "text": text, "source_group": "p1"}, tokenizers, max_tokens=32)
    assert record["common_byte_start"] == len("é".encode("utf-8"))
    assert record["common_byte_end"] == len(text.encode("utf-8"))
    expected_coverage = (
        (len(text.encode("utf-8")) - len("é".encode("utf-8"))) / len(text.encode("utf-8"))
    )
    assert_close(record["common_byte_coverage_ratio"], expected_coverage)
    assert record["event_spans"][0]["byte_start"] == 0
    assert record["common_event_counts"]["ordinary_word"] == 1
    assert record["common_event_counts"]["after_comma"] == 1

    pilot_rows = [_synthetic_gate_record("p1-row-a"), _synthetic_gate_record("p1-row-b")]
    report = compute_pilot_gate_report(pilot_rows, selected_prompt_ids=["p1-a", "p1-b"])
    assert report["dev_rows"] == 0
    assert report["mean_common_byte_coverage"] == 1.0
    assert report["frac_passages_ge2_events_in_ge2_punct_bins"] == 1.0
    assert report["permutation_moved_fraction"] >= 0.5
    assert report["permutation_rule"]["movement_gate_pass"] is True
    assert report["gate_pass"] is True
    fixed_subset = select_fixed_p1_prompt_ids([f"p{i:03d}" for i in range(40)])
    assert len(fixed_subset) == 20
    assert fixed_subset == select_fixed_p1_prompt_ids([f"p{i:03d}" for i in range(40)])
    shuffled = permute_event_type_ids(
        pilot_rows[0], position_merge_width=report["permutation_rule"]["position_merge_width"]
    )
    assert shuffled == permute_event_type_ids(
        pilot_rows[0], position_merge_width=report["permutation_rule"]["position_merge_width"]
    )
    assert sum(
        label != event["event_type_id"]
        for label, event in zip(shuffled, pilot_rows[0]["event_spans"])
        if event["event_type_id"] in range(1, len(EVENT_TYPE_NAMES))
    ) >= 8


def test_npz_allow_pickle_false_repeat_parity_and_sha_manifest(tmp_path):
    tokenizer = TinyIndexTokenizer()
    model = MockCausalLM()
    text = "ab"
    record = {
        "id": "row-1",
        "text_sha256": sha256_bytes(text.encode("utf-8")),
        "common_prefix_char_end": len(text),
        "common_byte_intervals": [[0, 2]],
        "event_spans": [{"byte_start": 0, "byte_end": 2, "event_type_id": 0, "pos_bin": 0, "len_bin": 0}],
    }
    arrays, repeats = build_backbone_arrays([record], {"row-1": text}, tokenizer, model, position_chunk=8)
    parity = repeat_parity_check(repeats, tokenizer, model, position_chunk=8)
    assert parity == 0.0

    cache_path = pathlib.Path(tmp_path) / "mock_events.npz"
    manifest = save_backbone_cache(
        cache_path,
        arrays,
        manifest_fields={"backbone": "mock", "model_sha256": "a" * 64, "tokenizer_sha256": "b" * 64},
        repeat_parity_max_abs_diff=parity,
    )
    assert manifest["repeat_parity_pass"] is True
    assert manifest["vocabulary_logits_persisted"] is False
    with np.load(cache_path, allow_pickle=False) as saved:
        assert set(saved.files) == {
            "event_u", "event_H", "event_logr", "event_cov_frac", "global_stats", "event_offsets"
        }
        assert all(not saved[name].dtype.hasobject for name in saved.files)
        assert saved["global_stats"].shape == (1, 3)
        assert saved["event_offsets"].tolist() == [0, 1]
    verified = verify_backbone_cache(cache_path)
    assert verified["file_sha256"] == manifest["file_sha256"]

    # Recalculated digest agrees with the manifest; a modified shard is rejected.
    assert sha256_bytes(cache_path.read_bytes()) == manifest["file_sha256"]
    with cache_path.open("ab") as handle:
        handle.write(b"tamper")
    with unittest.TestCase().assertRaisesRegex(ValueError, "SHA-256"):
        verify_backbone_cache(cache_path)


def test_models_root_paths_and_extract_model_path_override(tmp_path):
    backbone = "qwen3-14b-base"
    assert _resolve_model_ref(backbone, models_root=tmp_path) == str(tmp_path / backbone)
    assert _resolve_model_ref(backbone, models_root=tmp_path, model_path="/override/model") == "/override/model"
    assert _resolve_model_ref(backbone) == "Qwen/Qwen3-14B-Base"


def test_l40_preflight_allows_426_mib_stub_but_rejects_500_mib_process():
    def run_with(gpu_row: str, process_row: str):
        def fake_run(command, **kwargs):
            if any("query-compute-apps" in arg for arg in command):
                assert "used_memory" in " ".join(command)
                return SimpleNamespace(stdout=process_row)
            return SimpleNamespace(stdout=gpu_row)

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), mock.patch(
            "whatsllm.experiments.r07.astra_event_cache.subprocess.run", side_effect=fake_run
        ):
            return _preflight_l40_device(MockTorch)

    # The host's permanent 426 MiB runtime stub is allowed while total GPU use is 448 MiB.
    assert run_with("0, GPU-0, NVIDIA L40, 448\n", "GPU-0, 123, 426\n") is None
    assert run_with("0, GPU-0, NVIDIA L40, 448\n", "GPU-0, 123, 499\n") is None
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "threshold 500 MiB"):
        run_with("0, GPU-0, NVIDIA L40, 448\n", "GPU-0, 123, 500\n")
    with unittest.TestCase().assertRaisesRegex(RuntimeError, "<2000 MiB"):
        run_with("0, GPU-0, NVIDIA L40, 2000\n", "")
    with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}), mock.patch(
        "whatsllm.experiments.r07.astra_event_cache.subprocess.run",
        return_value=SimpleNamespace(stdout="3, GPU-3, NVIDIA L40, 448\n"),
    ):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "outside the R07 L40 allowlist"):
            _preflight_l40_device(MockTorch)


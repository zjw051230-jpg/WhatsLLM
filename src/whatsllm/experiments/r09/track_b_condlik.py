"""Fold-safe reference-conditioned likelihood diagnostics for NTL-R09.

This module only scores caller-supplied rows and caller-supplied model objects.
It never opens datasets or loads a model at import time. Reference passages stay
in memory for scoring; audit records contain IDs and slot lengths only.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import math
import re
import time
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from whatsllm.experiments.r09 import contracts


SKELETON_LIMIT_WORDS = 32
TARGET_TOKEN_LIMIT = 384
ANCHOR_TOKEN_LIMIT = 64
SCORE_SCALE = 16.0
PILOT_TARGET_GROUPS = 2
OUTER_STAGE_CAP_SECONDS = 30.0 * 60.0
PANEL_STAGE_CAP_SECONDS = 90.0 * 60.0
PILOT_P95_TARGET_CAP_SECONDS = 2.0
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", flags=re.UNICODE)
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_FUNCTION_WORDS = frozenset(
    """
    a an the and or but nor so yet if then else as than that which who whom whose what when where why how
    in on at to of for from with by about into over under through between upon out up down off before after
    is am are was were be been being have has had do does did can could may might must shall should will would
    I me my mine we us our ours you your yours he him his she her hers it its they them their theirs
    this these those there here all any some no not none each every both either neither such very also just
    """.split()
)


@dataclass(frozen=True)
class TokenScore:
    """Target-only causal score and the exact token contributions."""

    mean_logprob: float
    logprob_sum: float
    n_scored_tokens: int
    target_logprobs: tuple[float, ...]


@dataclass(frozen=True)
class ConditionedTokenIds:
    """Separately encoded prefix and standalone target with shifted-label masks."""

    prefix_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    attention_mask: tuple[bool, ...]
    target_mask: tuple[bool, ...]
    reference_prefix_ids: tuple[int, ...]
    target_prefix_suffix_ids: tuple[int, ...]
    valid: bool = True
    invalid_reason: str | None = None
    direct_reference: bool = False


@dataclass(frozen=True)
class ReferenceEntry:
    """One in-memory reference and its non-reversible audit identifiers."""

    reference_id: str
    prompt_id: str
    prompt_key: str
    label: str
    source_group: str
    text: str = field(repr=False)
    token_length: int = 0
    anchor_token_length: int = 0
    body_slot_length: int = 0
    anchor_slot_length: int = 0
    format_flag: bool = False
    prompt_fingerprint: str = ""
    fold: int | None = None

    def audit_record(self) -> dict[str, Any]:
        return {
            "reference_id": self.reference_id,
            "prompt_id": self.prompt_id,
            "prompt_key": self.prompt_key,
            "label": self.label,
            "source_group": self.source_group,
            "token_length": int(self.token_length),
            "anchor_token_length": int(self.anchor_token_length),
            "body_slot_length": int(self.body_slot_length),
            "anchor_slot_length": int(self.anchor_slot_length),
            "format_flag": bool(self.format_flag),
            "prompt_fingerprint": self.prompt_fingerprint,
            "fold": self.fold,
        }


@dataclass(frozen=True)
class ReferenceBank:
    """Target-matched, fold-safe reference roster; empty banks mean fallback."""

    entries: tuple[ReferenceEntry, ...]
    target_id: str
    target_prompt_key: str
    source_group: str | None
    body_slot_length: int
    anchor_slot_length: int
    eligible: bool
    reason: str | None = None
    excluded_prompt_keys: tuple[str, ...] = ()

    @property
    def by_class(self) -> dict[str, ReferenceEntry]:
        return {entry.label: entry for entry in self.entries}

    @property
    def reference_ids(self) -> tuple[str, ...]:
        return tuple(self.by_class[label].reference_id for label in contracts.LABELS if label in self.by_class)

    def audit_manifest(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "target_prompt_key": self.target_prompt_key,
            "eligible": bool(self.eligible),
            "reason": self.reason,
            "source_group": self.source_group,
            "body_slot_length": int(self.body_slot_length),
            "anchor_slot_length": int(self.anchor_slot_length),
            "excluded_prompt_keys": list(self.excluded_prompt_keys),
            "references": [entry.audit_record() for entry in self.entries],
        }


@dataclass(frozen=True)
class DerangementResult:
    scores: np.ndarray
    permutations: np.ndarray


@dataclass
class _PrefixState:
    past_key_values: Any
    next_logits: Any


class PrefixKVCache:
    """In-memory cache for exact target-independent reference prefixes."""

    def __init__(self, max_entries: int = 36) -> None:
        if int(max_entries) < 1:
            raise ValueError("max_entries must be at least one")
        self.max_entries = int(max_entries)
        self._states: OrderedDict[tuple[Any, ...], _PrefixState] = OrderedDict()
        self.prefix_computations = 0
        self.reuse_count = 0
        self.reused_prefix_tokens = 0
        self.distinct_prefix_keys = 0

    @property
    def entry_count(self) -> int:
        return len(self._states)

    def _key(
        self,
        *,
        snapshot_id: str,
        dtype: str,
        prefix_ids: Sequence[int],
        position_convention: str = "absolute-left-to-right-attention-v1",
    ) -> tuple[Any, ...]:
        return (str(snapshot_id), str(dtype), tuple(int(v) for v in prefix_ids), position_convention)

    def get(self, key: tuple[Any, ...]) -> _PrefixState | None:
        state = self._states.get(key)
        if state is not None:
            self._states.move_to_end(key)
            self.reuse_count += 1
            self.reused_prefix_tokens += len(key[2])
            return _PrefixState(_clone_tree(state.past_key_values), _clone_tree(state.next_logits))
        return None

    def put(self, key: tuple[Any, ...], state: _PrefixState) -> None:
        if key not in self._states:
            self._states[key] = _PrefixState(_clone_tree(state.past_key_values), _clone_tree(state.next_logits))
            self.prefix_computations += 1
            self.distinct_prefix_keys = len(self._states)
        else:
            self._states.move_to_end(key)
        while len(self._states) > self.max_entries:
            self._states.popitem(last=False)

    def key_for(
        self, *, snapshot_id: str, dtype: str, prefix_ids: Sequence[int]
    ) -> tuple[Any, ...]:
        return self._key(snapshot_id=snapshot_id, dtype=dtype, prefix_ids=prefix_ids)


def _clone_tree(value: Any) -> Any:
    if value is None:
        return None
    legacy_reader = getattr(value, "to_legacy_cache", None)
    legacy_constructor = getattr(type(value), "from_legacy_cache", None)
    if callable(legacy_reader) and callable(legacy_constructor):
        try:
            return legacy_constructor(_clone_tree(legacy_reader()))
        except Exception:
            pass
    if hasattr(value, "clone") and callable(value.clone):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_tree(part) for part in value)
    if isinstance(value, list):
        return [_clone_tree(part) for part in value]
    if isinstance(value, dict):
        return {key: _clone_tree(part) for key, part in value.items()}
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


def _normalize_anchor_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return normalized.translate(str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "＇": "'"}))


def _word_tokens(text: str) -> list[str]:
    normalized = _normalize_anchor_text(text)
    return [match.group(0) for match in _WORD_RE.finditer(normalized)]


def build_content_skeleton(text: str) -> str:
    """Return the frozen Unicode-safe, first-32-content-word skeleton A(t)."""
    selected: list[str] = []
    seen: set[str] = set()
    for word in _word_tokens(text):
        if word in _FUNCTION_WORDS or word.split("'", 1)[0] in _FUNCTION_WORDS:
            continue
        if len(word) == 1 and word.isalpha():
            continue
        if word not in seen:
            seen.add(word)
            selected.append(word)
            if len(selected) == SKELETON_LIMIT_WORDS:
                break
    if not selected:
        return "none"
    return " ".join(sorted(selected))


anchor = build_content_skeleton


def _encode(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(str(text), add_special_tokens=False)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError("Tokenizer returned more than one sequence for a single text field")
        encoded = encoded[0]
    return [int(value) for value in encoded]


def _bos_token_id(tokenizer: Any) -> int:
    value = getattr(tokenizer, "bos_token_id", None)
    if value is None:
        value = getattr(tokenizer, "eos_token_id", None)
    if value is None:
        raise ValueError("Tokenizer must expose BOS or EOS for a causal scoring prefix")
    return int(value)


def _special_ids(tokenizer: Any) -> set[int]:
    values = set(int(value) for value in (getattr(tokenizer, "all_special_ids", None) or ()))
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is not None:
        values.add(int(pad_id))
    return values


def build_conditioned_token_ids(
    tokenizer: Any,
    target_text: str,
    reference_text: str | None = None,
    *,
    include_reference: bool = True,
    direct_reference: bool = False,
    include_target_anchor: bool = True,
    target_anchor_override: str | None = None,
    target_anchor_mode: str = "skeleton",
    reference_anchor: str | None = None,
    target_budget: int = TARGET_TOKEN_LIMIT,
    anchor_budget: int = ANCHOR_TOKEN_LIMIT,
    reference_body_budget: int | None = None,
    reference_anchor_budget: int | None = None,
) -> ConditionedTokenIds:
    """Encode fields independently, then concatenate IDs without a BPE boundary merge.

    ``target_ids`` is always the standalone encoding of ``target_text`` (cropped
    only by ``target_budget``). The label mask is aligned with ``input_ids``;
    causal scoring shifts it by one position so the final prefix logit predicts
    the first target token.
    """
    target_ids = _encode(tokenizer, target_text)[: max(0, int(target_budget))]
    prefix_parts: list[int] = [_bos_token_id(tokenizer)]
    reference_prefix: list[int] = [_bos_token_id(tokenizer)]
    suffix: list[int] = []
    invalid_reason: str | None = None
    special = _special_ids(tokenizer)

    if direct_reference:
        if include_reference and reference_text is not None:
            direct_reference_ids = _encode(tokenizer, reference_text)[
                : max(0, int(reference_body_budget if reference_body_budget is not None else TARGET_TOKEN_LIMIT))
            ]
            if any(value in special for value in direct_reference_ids):
                invalid_reason = "direct reference body contains a special/padding token"
            reference_prefix.extend(
                direct_reference_ids
            )
        reference_prefix.extend(_encode(tokenizer, "\n\n"))
        prefix_parts = list(reference_prefix)
    elif include_reference and reference_text is not None:
        ref_anchor = reference_anchor if reference_anchor is not None else build_content_skeleton(reference_text)
        body_ids = _encode(tokenizer, reference_text)[: max(0, int(reference_body_budget if reference_body_budget is not None else TARGET_TOKEN_LIMIT))]
        anchor_ids = _encode(tokenizer, ref_anchor)[: max(0, int(reference_anchor_budget if reference_anchor_budget is not None else ANCHOR_TOKEN_LIMIT))]
        if any(value in special for value in body_ids + anchor_ids):
            invalid_reason = "reference body or anchor contains a special/padding token"
        reference_prefix.extend(_encode(tokenizer, "Content:\n"))
        reference_prefix.extend(anchor_ids)
        reference_prefix.extend(_encode(tokenizer, "\nPassage:\n"))
        reference_prefix.extend(body_ids)
        reference_prefix.extend(_encode(tokenizer, "\n\nContent:\n"))
        prefix_parts = list(reference_prefix)
        suffix = []
    else:
        prefix_parts.extend(_encode(tokenizer, "Content:\n"))
        reference_prefix = list(prefix_parts[:1])
        suffix = _encode(tokenizer, "Content:\n")

    if not direct_reference:
        if include_target_anchor:
            anchor_text = target_anchor_override
            if target_anchor_mode == "none":
                original_anchor = _encode(tokenizer, build_content_skeleton(target_text))[: max(0, int(anchor_budget))]
                none_piece = _encode(tokenizer, " none")
                if none_piece and original_anchor:
                    repetitions = (len(original_anchor) + len(none_piece) - 1) // len(none_piece)
                    anchor_ids = (none_piece * repetitions)[: len(original_anchor)]
                else:
                    anchor_ids = []
            else:
                if anchor_text is None:
                    anchor_text = build_content_skeleton(target_text)
                anchor_ids = _encode(tokenizer, anchor_text)[: max(0, int(anchor_budget))]
            if any(value in special for value in anchor_ids):
                invalid_reason = "target anchor contains a special/padding token"
            suffix.extend(anchor_ids)
        suffix.extend(_encode(tokenizer, "\nPassage:\n"))
        if include_reference and reference_text is not None:
            prefix_parts = list(reference_prefix) + suffix
        else:
            prefix_parts = list(reference_prefix) + suffix
    elif reference_text is None or not include_reference:
        # The matching direct-conditioning baseline uses BOS + delimiter + x.
        reference_prefix = [_bos_token_id(tokenizer), *_encode(tokenizer, "\n\n")]
        prefix_parts = list(reference_prefix)

    if any(value in special for value in target_ids):
        target_mask = [value not in special for value in target_ids]
        invalid_reason = "target body contains a special/padding token"
    else:
        target_mask = [True] * len(target_ids)
    prefix_ids = tuple(int(value) for value in prefix_parts)
    input_ids = prefix_ids + tuple(target_ids)
    labels = tuple([-100] * len(prefix_ids) + [int(value) if is_valid else -100 for value, is_valid in zip(target_ids, target_mask)])
    return ConditionedTokenIds(
        prefix_ids=prefix_ids,
        target_ids=tuple(target_ids),
        input_ids=input_ids,
        labels=labels,
        attention_mask=tuple([True] * len(input_ids)),
        target_mask=tuple([False] * len(prefix_ids) + target_mask),
        reference_prefix_ids=tuple(int(value) for value in reference_prefix),
        target_prefix_suffix_ids=tuple(int(value) for value in suffix),
        valid=invalid_reason is None,
        invalid_reason=invalid_reason,
        direct_reference=bool(direct_reference),
    )


def pad_conditioned_token_ids(
    examples: Sequence[ConditionedTokenIds], pad_token_id: int
) -> dict[str, np.ndarray]:
    """Right-pad examples with masked labels and false attention/target masks."""
    width = max((len(example.input_ids) for example in examples), default=0)
    batch = len(examples)
    input_ids = np.full((batch, width), int(pad_token_id), dtype=np.int64)
    labels = np.full((batch, width), -100, dtype=np.int64)
    attention_mask = np.zeros((batch, width), dtype=np.bool_)
    target_mask = np.zeros((batch, width), dtype=np.bool_)
    for index, example in enumerate(examples):
        length = len(example.input_ids)
        input_ids[index, :length] = example.input_ids
        labels[index, :length] = example.labels
        attention_mask[index, :length] = example.attention_mask
        target_mask[index, :length] = example.target_mask
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "target_mask": target_mask,
    }


def _as_logits_rows(logits: Any) -> Any:
    if getattr(logits, "ndim", None) == 3:
        if int(logits.shape[0]) != 1:
            raise ValueError("Target scorer accepts one passage at a time")
        return logits[0]
    if getattr(logits, "ndim", None) != 2:
        raise ValueError("Logits must have shape [sequence, vocabulary] or [1, sequence, vocabulary]")
    return logits


def _logprob_for_token(row: Any, token_id: int) -> float:
    try:
        import torch

        if isinstance(row, torch.Tensor):
            values = row.to(dtype=torch.float32)
            normalizer = torch.logsumexp(values, dim=-1)
            result = values[int(token_id)] - normalizer
            scalar = float(result.detach().cpu().item())
            if not math.isfinite(scalar):
                raise ValueError("Nonfinite target log-probability")
            return scalar
    except ImportError:
        pass
    values = np.asarray(row, dtype=np.float32)
    maximum = np.max(values)
    normalizer = np.float32(maximum + np.log(np.exp(values - maximum, dtype=np.float32).sum(dtype=np.float32)))
    result = float(np.float32(values[int(token_id)] - normalizer))
    if not math.isfinite(result):
        raise ValueError("Nonfinite target log-probability")
    return result


def score_target_logprob_from_logits(
    logits: Any,
    conditioned: ConditionedTokenIds | Sequence[int],
    *,
    prefix_length: int | None = None,
    target_mask: Sequence[bool] | None = None,
    return_details: bool = False,
) -> float | TokenScore:
    """Score only standalone target IDs using shifted FP32 log-sum-exp.

    The first target token is predicted by the final prefix position, and the
    last target token is predicted one position before the end of the target.
    Prefix and right-padding positions never enter the denominator.
    """
    rows = _as_logits_rows(logits)
    if isinstance(conditioned, ConditionedTokenIds):
        target_ids = conditioned.target_ids
        length = len(conditioned.prefix_ids)
        valid_mask = tuple(conditioned.target_mask[length : length + len(target_ids)])
    else:
        target_ids = tuple(int(value) for value in conditioned)
        if prefix_length is None:
            raise ValueError("prefix_length is required when scoring a raw target ID sequence")
        length = int(prefix_length)
        valid_mask = tuple(bool(value) for value in target_mask) if target_mask is not None else tuple(True for _ in target_ids)
    if len(valid_mask) != len(target_ids):
        raise ValueError("Target mask length does not match standalone target IDs")
    contributions: list[float] = []
    for index, (token_id, is_valid) in enumerate(zip(target_ids, valid_mask)):
        if not is_valid:
            continue
        logit_position = length - 1 + index
        if logit_position < 0 or logit_position >= int(rows.shape[-2]):
            raise ValueError("Logits do not cover the first-through-final shifted target positions")
        contributions.append(_logprob_for_token(rows[logit_position], int(token_id)))
    total = float(math.fsum(contributions))
    mean = total / len(contributions) if contributions else 0.0
    details = TokenScore(mean, total, len(contributions), tuple(contributions))
    return details if return_details else mean


def _extract_output(output: Any) -> tuple[Any, Any]:
    if isinstance(output, Mapping):
        return output["logits"], output.get("past_key_values")
    logits = getattr(output, "logits", None)
    past = getattr(output, "past_key_values", None)
    if logits is None and isinstance(output, (tuple, list)) and output:
        logits = output[0]
        if len(output) > 1:
            past = output[1]
    if logits is None:
        raise ValueError("Model output has no logits")
    return logits, past


def _model_device(model: Any) -> Any:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        try:
            import torch

            return torch.device("cpu")
        except ImportError:
            return "cpu"


def _make_tensor(ids: Sequence[int], model: Any) -> Any:
    import torch

    return torch.tensor([list(ids)], dtype=torch.long, device=_model_device(model))


def _call_model(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    *,
    use_cache: bool,
    past_key_values: Any = None,
) -> tuple[Any, Any]:
    kwargs: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": use_cache}
    if past_key_values is not None:
        kwargs["past_key_values"] = past_key_values
    try:
        output = model(**kwargs)
    except TypeError as exc:
        # Some tiny test doubles accept positional input_ids and a reduced kwarg set.
        try:
            kwargs.pop("use_cache", None)
            kwargs.pop("input_ids", None)
            output = model(input_ids, **kwargs)
        except TypeError:
            try:
                output = model(input_ids)
            except TypeError:
                raise exc
    return _extract_output(output)


def _model_dtype_name(model: Any, explicit: Any = None) -> str:
    if explicit is not None:
        return str(explicit)
    try:
        return str(next(model.parameters()).dtype)
    except (AttributeError, StopIteration, TypeError):
        return "unknown"


def _sum_target_token_scores(
    token_ids: Sequence[int],
    valid_mask: Sequence[bool],
    next_logits: Sequence[Any],
) -> TokenScore:
    contributions = [
        _logprob_for_token(row, int(token_id))
        for token_id, is_valid, row in zip(token_ids, valid_mask, next_logits)
        if is_valid
    ]
    total = float(math.fsum(contributions))
    count = len(contributions)
    return TokenScore(total / count if count else 0.0, total, count, tuple(contributions))


def score_conditional_likelihood_kv(
    model: Any,
    tokenizer: Any,
    reference_text: str | None,
    target_text: str,
    *,
    include_reference: bool = True,
    direct_reference: bool = False,
    include_target_anchor: bool = True,
    target_anchor_mode: str = "skeleton",
    target_anchor_override: str | None = None,
    reference_body_budget: int | None = None,
    reference_anchor_budget: int | None = None,
    target_budget: int = TARGET_TOKEN_LIMIT,
    anchor_budget: int = ANCHOR_TOKEN_LIMIT,
    snapshot_id: str = "unspecified-snapshot",
    model_dtype: Any = None,
    kv_cache: PrefixKVCache | None = None,
    return_details: bool = False,
) -> float | TokenScore:
    """Score one passage, reusing an exact reference-prefix KV state when supplied."""
    conditioned = build_conditioned_token_ids(
        tokenizer,
        target_text,
        reference_text,
        include_reference=include_reference,
        direct_reference=direct_reference,
        include_target_anchor=include_target_anchor,
        target_anchor_mode=target_anchor_mode,
        target_anchor_override=target_anchor_override,
        target_budget=target_budget,
        anchor_budget=anchor_budget,
        reference_body_budget=reference_body_budget,
        reference_anchor_budget=reference_anchor_budget,
    )
    if not conditioned.valid:
        raise ValueError(conditioned.invalid_reason or "Invalid conditioned example")
    target_ids = conditioned.target_ids
    target_valid = conditioned.target_mask[len(conditioned.prefix_ids) :]
    if not target_ids or not any(target_valid):
        empty = TokenScore(0.0, 0.0, 0, ())
        return empty if return_details else empty.mean_logprob

    import torch

    dtype_name = _model_dtype_name(model, model_dtype)
    with torch.inference_mode():
        if kv_cache is None:
            ids_tensor = _make_tensor(conditioned.input_ids, model)
            mask_tensor = torch.ones_like(ids_tensor, dtype=torch.long)
            logits, _ = _call_model(model, ids_tensor, mask_tensor, use_cache=False)
            return score_target_logprob_from_logits(logits, conditioned, return_details=return_details)

        reference_prefix = conditioned.reference_prefix_ids
        key = kv_cache.key_for(snapshot_id=snapshot_id, dtype=dtype_name, prefix_ids=reference_prefix)
        state = kv_cache.get(key)
        if state is None:
            base_ids = _make_tensor(reference_prefix, model)
            base_mask = torch.ones_like(base_ids, dtype=torch.long)
            base_logits, base_past = _call_model(model, base_ids, base_mask, use_cache=True)
            if base_past is None:
                raise ValueError("Model did not return past_key_values for exact prefix sharing")
            base_logits = base_logits[0, -1]
            kv_cache.put(key, _PrefixState(base_past, base_logits))
            state = _PrefixState(_clone_tree(base_past), _clone_tree(base_logits))

        suffix_ids = conditioned.target_prefix_suffix_ids
        current_past = _clone_tree(state.past_key_values)
        if suffix_ids:
            suffix_tensor = _make_tensor(suffix_ids, model)
            full_length = len(reference_prefix) + len(suffix_ids)
            suffix_mask = torch.ones((1, full_length), dtype=torch.long, device=suffix_tensor.device)
            suffix_logits, current_past = _call_model(
                model,
                suffix_tensor,
                suffix_mask,
                use_cache=True,
                past_key_values=current_past,
            )
            if current_past is None:
                raise ValueError("Model did not retain past_key_values while scoring the suffix")
            current_logits = suffix_logits[0, -1]
        else:
            current_logits = state.next_logits

        token_logits: list[Any] = [current_logits]
        if len(target_ids) > 1:
            target_context = target_ids[:-1]
            target_tensor = _make_tensor(target_context, model)
            total_length = len(reference_prefix) + len(suffix_ids) + len(target_context)
            target_mask = torch.ones((1, total_length), dtype=torch.long, device=target_tensor.device)
            # Fork the target branch: cache implementations may mutate in place
            # even when callers do not request a replacement cache.
            target_past = _clone_tree(current_past)
            remaining_logits, _ = _call_model(
                model,
                target_tensor,
                target_mask,
                use_cache=False,
                past_key_values=target_past,
            )
            token_logits.extend(remaining_logits[0, index] for index in range(len(target_context)))
        details = _sum_target_token_scores(target_ids, target_valid, token_logits)
    return details if return_details else details.mean_logprob


class ConditionalLikelihoodScorer:
    """Small callable adapter around a caller-provided causal model/tokenizer."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        snapshot_id: str,
        kv_cache: PrefixKVCache | None = None,
        model_dtype: Any = None,
        **scoring_options: Any,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.snapshot_id = str(snapshot_id)
        self.kv_cache = kv_cache if kv_cache is not None else PrefixKVCache()
        self.model_dtype = model_dtype
        self.scoring_options = dict(scoring_options)

    def __call__(
        self,
        target_text: str,
        reference_text: str | None = None,
        *,
        direct_reference: bool = False,
        include_target_anchor: bool = True,
        target_anchor_mode: str = "skeleton",
        reference_body_budget: int | None = None,
        reference_anchor_budget: int | None = None,
    ) -> float:
        return float(
            score_conditional_likelihood_kv(
                self.model,
                self.tokenizer,
                reference_text,
                target_text,
                direct_reference=direct_reference,
                include_target_anchor=include_target_anchor,
                target_anchor_mode=target_anchor_mode,
                reference_body_budget=reference_body_budget,
                reference_anchor_budget=reference_anchor_budget,
                snapshot_id=self.snapshot_id,
                model_dtype=self.model_dtype,
                kv_cache=self.kv_cache,
                **self.scoring_options,
            )
        )


def score_conditionals_batch(
    model: Any,
    tokenizer: Any,
    targets: Sequence[str],
    references: Sequence[str | None],
    *,
    scoring_options: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Padded right-batch inference with target-only masks for parity checks."""
    if len(targets) != len(references):
        raise ValueError("targets and references must have equal length")
    options = dict(scoring_options or {})
    examples = [build_conditioned_token_ids(tokenizer, target, reference, **options) for target, reference in zip(targets, references)]
    if any(not example.valid for example in examples):
        raise ValueError("Batch contains an invalid conditioned example")
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        raise ValueError("Tokenizer must expose PAD or EOS to construct a masked right-padded batch")
    padded = pad_conditioned_token_ids(examples, int(pad_id))
    import torch

    device = _model_device(model)
    input_ids = torch.as_tensor(padded["input_ids"], dtype=torch.long, device=device)
    attention_mask = torch.as_tensor(padded["attention_mask"], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits, _ = _call_model(model, input_ids, attention_mask, use_cache=False)
    return np.asarray(
        [float(score_target_logprob_from_logits(logits[index : index + 1, : len(example.input_ids)], example)) for index, example in enumerate(examples)],
        dtype=np.float32,
    )


def _stable_hash_seed(seed: int, domain: str, payload: bytes = b"") -> int:
    digest = hashlib.sha256(str(seed).encode("ascii") + b"|" + domain.encode("utf-8") + b"|" + payload).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def build_b02_derangement_scores(
    b01_scores: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
    *,
    seed: int = 20261207,
    passage_bytes: Sequence[bytes] | bytes | None = None,
    return_permutations: bool = False,
) -> np.ndarray | DerangementResult:
    """Assign each target's exact B01 score columns through a uniform derangement."""
    values = np.asarray(b01_scores, dtype=np.float64)
    was_vector = values.ndim == 1
    if was_vector:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("B01 scores must be finite [targets, classes] values with at least two classes")
    if isinstance(passage_bytes, bytes) or passage_bytes is None:
        payloads = [passage_bytes or b""] * values.shape[0]
    else:
        payloads = list(passage_bytes)
        if len(payloads) != values.shape[0]:
            raise ValueError("passage_bytes must align with B01 target rows")
    permutations = np.empty((values.shape[0], values.shape[1]), dtype=np.int64)
    result = np.empty_like(values)
    for row_index, payload in enumerate(payloads):
        rng = np.random.Generator(np.random.PCG64(_stable_hash_seed(seed, "R09-B-RANDOM", bytes(payload))))
        order = np.arange(values.shape[1], dtype=np.int64)
        while True:
            rng.shuffle(order)
            if np.all(order != np.arange(values.shape[1])):
                break
        permutations[row_index] = order
        result[row_index] = values[row_index, order]
    if was_vector:
        result = result[0]
        permutations = permutations[0]
    if return_permutations:
        return DerangementResult(result, permutations)
    return result


def _unit_cosine(target: np.ndarray, reference: np.ndarray) -> float:
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    if target.shape != reference.shape:
        raise ValueError("Target and reference embedding dimensions differ")
    target_norm = float(np.linalg.norm(target))
    reference_norm = float(np.linalg.norm(reference))
    if target_norm <= 0.0 or reference_norm <= 0.0:
        return 0.0
    cosine = float(np.dot(target, reference) / (target_norm * reference_norm))
    return float(np.clip(cosine, -1.0, 1.0))


def score_b03_cosine_control(
    target_vector: Sequence[float] | np.ndarray,
    reference_vectors: Mapping[str, Sequence[float] | np.ndarray] | Sequence[Sequence[float]] | np.ndarray,
    *,
    reference_ids: Sequence[str] | None = None,
    b01_reference_ids: Sequence[str] | None = None,
    scale: float = SCORE_SCALE,
) -> np.ndarray:
    """Return scaled class cosine logits on the exact B01 reference documents."""
    if reference_ids is not None and b01_reference_ids is not None:
        if tuple(reference_ids) != tuple(b01_reference_ids):
            raise ValueError("B03 references must be exactly the B01 reference set and order")
    if isinstance(reference_vectors, Mapping):
        vectors = [reference_vectors[label] for label in contracts.LABELS]
    else:
        vectors = list(np.asarray(reference_vectors, dtype=object))
        if len(vectors) != len(contracts.LABELS):
            vectors = list(reference_vectors)  # type: ignore[arg-type]
    if len(vectors) != len(contracts.LABELS):
        raise ValueError("B03 requires one reference vector for each frozen class")
    return np.asarray([float(scale) * _unit_cosine(np.asarray(target_vector), np.asarray(vector)) for vector in vectors], dtype=np.float64)


def softmax_class_probabilities(logits: Sequence[float] | np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Stable zero-fit or fixed-temperature softmax over canonical class order."""
    values = np.asarray(logits, dtype=np.float64)
    if values.shape[-1] != len(contracts.LABELS) or not np.isfinite(values).all():
        raise ValueError("Class logits must be finite and use the canonical 18-class order")
    if not math.isfinite(float(temperature)) or float(temperature) <= 0:
        raise ValueError("temperature must be finite and positive")
    scaled = values / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exponents = np.exp(shifted)
    return exponents / np.sum(exponents, axis=-1, keepdims=True)


def _column_index(label: str) -> int:
    try:
        return contracts.LABEL_TO_IDX[str(label)]
    except KeyError as exc:
        raise ValueError(f"Unknown canonical class label: {label}") from exc


def _row_mapping(row: Any) -> dict[str, Any]:
    if isinstance(row, Mapping):
        return dict(row)
    if hasattr(row, "to_dict"):
        return dict(row.to_dict())
    raise TypeError("Rows must be mappings or pandas-like records")


def _first(row: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in row and row[name] is not None and not (isinstance(row[name], float) and math.isnan(row[name])):
            return row[name]
    return default


def _rows(frame: Any) -> list[dict[str, Any]]:
    if hasattr(frame, "to_dict") and hasattr(frame, "columns"):
        return [dict(row) for row in frame.to_dict(orient="records")]
    return [_row_mapping(row) for row in frame]


def _source_name(row: Mapping[str, Any]) -> str:
    raw = str(_first(row, ("source_group", "source", "dataset"), "")).casefold()
    if raw in {"p1", "external_p1", "ntl-r05b-p1"} or raw.endswith("-p1") or raw.startswith("p1"):
        return "p1"
    if raw in {"official", "official_train", "dev", "train", "official-train"}:
        return "official"
    return raw


def _prompt_key(row: Mapping[str, Any]) -> str:
    value = _first(row, ("canonical_prompt_key", "prompt_key", "canonical_prompt_id"))
    if value is None:
        value = _first(row, ("prompt_id", "source_prompt_id"))
        if value is None:
            raise ValueError("Each row must expose a canonical prompt key or prompt ID")
        value = f"{_source_name(row)}::{value}"
    return str(value)


def _row_id(row: Mapping[str, Any]) -> str:
    value = _first(row, ("canonical_fit_id", "fit_id", "id", "row_id"))
    if value is None:
        raise ValueError("Each row must expose a stable fit/row ID")
    return str(value)


def _row_prompt_id(row: Mapping[str, Any]) -> str:
    value = _first(row, ("canonical_prompt_id", "prompt_id", "source_prompt_id", "prompt_key"))
    if value is None:
        raise ValueError("Each row must expose a stable prompt ID")
    return str(value)


def _row_label(row: Mapping[str, Any]) -> str:
    value = _first(row, ("label", "model", "class_label"))
    if value is None or str(value) not in contracts.LABEL_TO_IDX:
        raise ValueError(f"Each row must use a frozen class label, got {value!r}")
    return str(value)


def _row_text(row: Mapping[str, Any]) -> str:
    value = _first(row, ("text", "passage", "content", "completion"))
    if value is None:
        raise ValueError("Each row must contain caller-supplied passage text")
    return str(value)


def _row_fingerprint(row: Mapping[str, Any]) -> str:
    for name in (
        "prompt_sent_normalized_hash",
        "exact_prompt_sha256",
        "prompt_hash",
        "prompt_fingerprint",
        "prompt_sha256",
    ):
        value = row.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        normalized = str(value).strip()
        if normalized:
            return normalized.casefold()
    return ""


def _fold(row: Mapping[str, Any]) -> int | None:
    value = _first(row, ("fold", "r06_dev_fold"))
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalized_duplicate_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def _trigrams(text: str) -> set[tuple[str, str, str]]:
    words = _word_tokens(text)
    return {tuple(words[index : index + 3]) for index in range(max(0, len(words) - 2))}


def _trigram_jaccard(left: str, right: str) -> float:
    a, b = _trigrams(left), _trigrams(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _token_length(tokenizer: Any, text: str) -> int:
    if tokenizer is None:
        return len(_word_tokens(text))
    return len(_encode(tokenizer, text))


def _complete_prompt_keys(rows: Sequence[Mapping[str, Any]]) -> set[str]:
    by_key: dict[str, set[str]] = {}
    for row in rows:
        if _source_name(row) not in {"official", "p1"}:
            continue
        by_key.setdefault(_prompt_key(row), set()).add(_row_label(row))
    return {key for key, labels in by_key.items() if labels == set(contracts.LABELS)}


def _format_flag(text: str) -> bool:
    return _LIST_PREFIX_RE.match(text) is not None


def _empty_bank(target: Mapping[str, Any], reason: str, excluded: Iterable[str] = ()) -> ReferenceBank:
    return ReferenceBank((), _row_id(target), _prompt_key(target), None, 0, 0, False, reason, tuple(sorted(set(excluded))))


def select_fold_reference_bank(
    fit_rows: Any,
    target: Mapping[str, Any] | Any,
    *,
    scored_rows: Any | None = None,
    outer_fold: int | None = None,
    inner_fold: int | None = None,
    pilot_p1_only: bool = False,
    tokenizer: Any = None,
    seed: int = 20261207,
    code: int = 0,
) -> ReferenceBank:
    """Select one same-class reference per class from complete Official/P1 fit groups.

    Outer fold ``k`` excludes Official fold ``k``. Inner pair ``(k,j)`` excludes
    both folds. P1 is preferred only when every class has a feasible reference;
    otherwise a complete Official-only bank is used. A supplied target roster is
    used for prompt-key and exact-fingerprint disjointness checks.
    """
    target_row = _row_mapping(target)
    fit = _rows(fit_rows)
    target_roster = _rows(scored_rows) if scored_rows is not None else [target_row]
    target_key = _prompt_key(target_row)
    if outer_fold is not None and (int(outer_fold) < 0 or int(outer_fold) > 4):
        raise ValueError("outer_fold must be a frozen R06 fold in [0, 4]")
    if inner_fold is not None:
        if outer_fold is None or int(inner_fold) < 0 or int(inner_fold) > 4 or int(inner_fold) == int(outer_fold):
            raise ValueError("inner_fold requires a distinct valid outer_fold")
    if inner_fold is not None and _fold(target_row) != int(inner_fold):
        raise ValueError("Inner validation target is not from the requested inner fold")
    if outer_fold is not None and inner_fold is None and _fold(target_row) != int(outer_fold):
        raise ValueError("Outer validation target is not from the requested outer fold")
    if pilot_p1_only and any(_source_name(row) != "p1" for row in fit):
        fit = [row for row in fit if _source_name(row) == "p1"]

    forbidden_folds = {int(value) for value in (outer_fold, inner_fold) if value is not None}
    excluded_validation_rows = [
        row
        for row in fit
        if _source_name(row) == "official" and _fold(row) in forbidden_folds
    ]
    eligible: list[dict[str, Any]] = []
    for row in fit:
        source = _source_name(row)
        if source not in {"official", "p1"} or (pilot_p1_only and source != "p1"):
            continue
        row_fold = _fold(row)
        if source == "official" and forbidden_folds:
            if row_fold is None or row_fold in forbidden_folds:
                continue
        eligible.append(row)
    complete_keys = _complete_prompt_keys(eligible)
    eligible = [row for row in eligible if _prompt_key(row) in complete_keys]
    full_scored_roster = target_roster + excluded_validation_rows
    roster_keys = {_prompt_key(row) for row in full_scored_roster}
    roster_fingerprints = {value for value in (_row_fingerprint(row) for row in full_scored_roster) if value}
    excluded_keys = {
        _prompt_key(row)
        for row in eligible
        if _prompt_key(row) in roster_keys or (_row_fingerprint(row) and _row_fingerprint(row) in roster_fingerprints)
    }
    eligible = [
        row
        for row in eligible
        if _prompt_key(row) not in roster_keys
        and not (_row_fingerprint(row) and _row_fingerprint(row) in roster_fingerprints)
    ]
    target_text = _row_text(target_row)
    target_norm = _normalized_duplicate_text(target_text)
    target_length = min(TARGET_TOKEN_LIMIT, _token_length(tokenizer, target_text))
    length_tolerance = min(TARGET_TOKEN_LIMIT, max(16, int(math.ceil(0.20 * target_length))))
    target_format = _format_flag(target_text)

    def feasible_by_source(source_name: str) -> tuple[bool, dict[str, list[tuple[dict[str, Any], int, float]]]]:
        by_class: dict[str, list[tuple[dict[str, Any], int, float]]] = {}
        for label in contracts.LABELS:
            candidates: list[tuple[dict[str, Any], int, float]] = []
            seen_texts: set[str] = set()
            for row in sorted(eligible, key=_row_id):
                if _source_name(row) != source_name or _row_label(row) != label:
                    continue
                text = _row_text(row)
                normalized_text = _normalized_duplicate_text(text)
                if not text.strip() or normalized_text == target_norm or normalized_text in seen_texts:
                    continue
                seen_texts.add(normalized_text)
                token_count = _token_length(tokenizer, text)
                if token_count < 16 or token_count > TARGET_TOKEN_LIMIT:
                    continue
                if abs(token_count - target_length) > length_tolerance:
                    continue
                overlap = _trigram_jaccard(text, target_text)
                if overlap > 0.20:
                    continue
                candidates.append((row, token_count, overlap))
            by_class[label] = candidates
        return all(by_class[label] for label in contracts.LABELS), by_class

    source_name = None
    selected_candidates: dict[str, list[tuple[dict[str, Any], int, float]]] = {}
    source_order = ("p1", "official")
    if pilot_p1_only:
        source_order = ("p1",)
    for candidate_source in source_order:
        is_feasible, candidates_by_class = feasible_by_source(candidate_source)
        if is_feasible:
            source_name = candidate_source
            selected_candidates = candidates_by_class
            break
    if source_name is None:
        return _empty_bank(target_row, "no common source has one feasible reference for every class", excluded_keys)

    target_format_candidates: dict[str, list[tuple[dict[str, Any], int, float]]] = {}
    format_feasible = True
    for label in contracts.LABELS:
        matching = [item for item in selected_candidates[label] if _format_flag(_row_text(item[0])) == target_format]
        target_format_candidates[label] = matching
        format_feasible &= bool(matching)
    if format_feasible:
        selected_candidates = target_format_candidates

    selected: list[tuple[dict[str, Any], int, float]] = []
    for label in contracts.LABELS:
        candidates = selected_candidates[label]
        candidates = sorted(
            candidates,
            key=lambda item: (
                abs(item[1] - target_length),
                item[2],
                _row_id(item[0]),
                _stable_hash_seed(seed + int(code), "R09-B-REF", _row_id(item[0]).encode("utf-8")),
            ),
        )
        selected.append(candidates[0])
    body_slot = min(length for _, length, _ in selected)
    anchor_lengths = [min(ANCHOR_TOKEN_LIMIT, _token_length(tokenizer, build_content_skeleton(_row_text(row)))) for row, _, _ in selected]
    anchor_slot = min(anchor_lengths) if anchor_lengths else 0
    entries: list[ReferenceEntry] = []
    for (row, length, _), anchor_length in zip(selected, anchor_lengths):
        entry = ReferenceEntry(
            reference_id=_row_id(row),
            prompt_id=_row_prompt_id(row),
            prompt_key=_prompt_key(row),
            label=_row_label(row),
            source_group=source_name,
            text=_row_text(row),
            token_length=length,
            anchor_token_length=anchor_length,
            body_slot_length=body_slot,
            anchor_slot_length=anchor_slot,
            format_flag=_format_flag(_row_text(row)),
            prompt_fingerprint=_row_fingerprint(row),
            fold=_fold(row),
        )
        entries.append(entry)
    bank = ReferenceBank(
        tuple(entries),
        _row_id(target_row),
        target_key,
        source_name,
        body_slot,
        anchor_slot,
        True,
        None,
        tuple(sorted(excluded_keys)),
    )
    if tokenizer is not None:
        for entry in entries:
            conditioned = build_conditioned_token_ids(
                tokenizer,
                target_text,
                entry.text,
                reference_body_budget=body_slot,
                reference_anchor_budget=anchor_slot,
            )
            if not conditioned.valid:
                return _empty_bank(target_row, conditioned.invalid_reason or "tokenizer invalidated target/reference", excluded_keys)
    validate_reference_bank(bank, target_roster, outer_fold=outer_fold, inner_fold=inner_fold, pilot_p1_only=pilot_p1_only)
    return bank


def validate_reference_bank(
    bank: ReferenceBank,
    scored_rows: Any,
    *,
    outer_fold: int | None = None,
    inner_fold: int | None = None,
    pilot_p1_only: bool = False,
) -> None:
    """Fail closed on prompt/fingerprint/fold contamination or unmatched slots."""
    if not bank.eligible:
        raise ValueError("Cannot validate an ineligible reference bank")
    target_rows = _rows(scored_rows)
    if len(bank.entries) != len(contracts.LABELS) or {entry.label for entry in bank.entries} != set(contracts.LABELS):
        raise ValueError("Reference bank must contain exactly one reference for every frozen class")
    if len({entry.reference_id for entry in bank.entries}) != len(contracts.LABELS):
        raise ValueError("Reference bank contains duplicate reference IDs")
    if len({entry.prompt_key for entry in bank.entries}) != len(contracts.LABELS):
        # A complete prompt may hold many class references. This is valid: IDs
        # remain unique and all prompt keys are independently checked below.
        pass
    target_keys = {_prompt_key(row) for row in target_rows}
    target_fingerprints = {fingerprint for fingerprint in (_row_fingerprint(row) for row in target_rows) if fingerprint}
    forbidden_folds = {int(value) for value in (outer_fold, inner_fold) if value is not None}
    for entry in bank.entries:
        if entry.prompt_key in target_keys or (entry.prompt_fingerprint and entry.prompt_fingerprint in target_fingerprints):
            raise ValueError("Reference bank overlaps a scored prompt key or exact prompt fingerprint")
        if entry.source_group not in ({"p1"} if pilot_p1_only else {"official", "p1"}):
            raise ValueError("Reference bank contains a source outside the frozen Official/P1 scope")
        if entry.source_group == "official" and entry.fold in forbidden_folds:
            raise ValueError("Reference bank contains an outer or inner validation fold")
        if entry.body_slot_length != bank.body_slot_length or entry.anchor_slot_length != bank.anchor_slot_length:
            raise ValueError("Reference bank entries do not share exact body and anchor slot lengths")
        if entry.token_length < entry.body_slot_length or entry.anchor_token_length < entry.anchor_slot_length:
            raise ValueError("Reference slot length exceeds the encoded reference length")


def _uniform_probabilities() -> np.ndarray:
    return np.full(len(contracts.LABELS), 1.0 / len(contracts.LABELS), dtype=np.float64)


def _score_value(
    scorer: Callable[..., Any],
    target_text: str,
    reference_text: str | None,
    *,
    direct_reference: bool = False,
    include_target_anchor: bool = True,
    target_anchor_mode: str = "skeleton",
    reference_body_budget: int | None = None,
    reference_anchor_budget: int | None = None,
) -> float:
    try:
        value = scorer(
            target_text,
            reference_text,
            direct_reference=direct_reference,
            include_target_anchor=include_target_anchor,
            target_anchor_mode=target_anchor_mode,
            reference_body_budget=reference_body_budget,
            reference_anchor_budget=reference_anchor_budget,
        )
    except TypeError as exc:
        message = str(exc)
        if "unexpected keyword" not in message and "positional argument" not in message:
            raise
        value = scorer(target_text, reference_text)
    if isinstance(value, TokenScore):
        score = value.mean_logprob
    elif isinstance(value, Mapping):
        score = value.get("mean_logprob", value.get("score"))
    else:
        score = value
    result = float(score)
    if not math.isfinite(result):
        raise ValueError("Scorer returned a nonfinite likelihood")
    return result


class _StageCapReached(RuntimeError):
    pass


def _check_stage_cap(clock_fn: Callable[[], float], started: float, cap_seconds: float) -> None:
    if float(clock_fn()) - started >= float(cap_seconds):
        raise _StageCapReached


def _monitor_boundary(monitor: Any, *, initial: bool = False, in_flight: bool = False) -> None:
    if monitor is None:
        return
    if initial:
        method = getattr(monitor, "fit_boundary", None) or getattr(monitor, "check", None)
        if callable(method):
            method()
            return
    checker = getattr(monitor, "check", None)
    if callable(checker):
        try:
            parameters = inspect.signature(checker).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_kwargs = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())
        kwargs: dict[str, Any] = {}
        if "force" in parameters or accepts_kwargs:
            kwargs["force"] = False
        if in_flight and ("in_flight" in parameters or accepts_kwargs):
            kwargs["in_flight"] = True
        if kwargs:
            checker(**kwargs)
            return
        due_check = getattr(monitor, "check_if_due", None)
        if callable(due_check):
            try:
                due_parameters = inspect.signature(due_check).parameters
            except (TypeError, ValueError):
                due_parameters = {}
            due_check(force=False) if "force" in due_parameters else due_check()
            return
        checker()
        return
    due_check = getattr(monitor, "check_if_due", None)
    if callable(due_check):
        try:
            due_parameters = inspect.signature(due_check).parameters
        except (TypeError, ValueError):
            due_parameters = {}
        due_check(force=False) if "force" in due_parameters else due_check()


def _resolve_contention_monitor(scorer: Any, monitor: Any) -> Any:
    if monitor is not None:
        return monitor
    model = getattr(scorer, "model", None)
    if model is None:
        return None
    try:
        device = str(next(model.parameters()).device)
    except (AttributeError, StopIteration, TypeError):
        return None
    if device.startswith("cuda"):
        return contracts.ContentionMonitor(gpu_id=4, authorized_gpu_ids=(4,))
    return None


def _resource_probe() -> dict[str, Any]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
                "vram_measurement": "torch.cuda.max_memory_allocated",
            }
    except Exception:
        pass
    return {"peak_vram_bytes": 0, "vram_measurement": "CPU_or_CUDA_unavailable"}


def _json_safe(value: Any) -> Any:
    """Convert reports to JSON primitives without exposing runtime cache state."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "detach") and callable(value.detach):
        try:
            return _json_safe(value.detach().cpu().tolist())
        except Exception:
            return str(value)
    return str(value)


def _cache_summary(cache: PrefixKVCache) -> dict[str, int]:
    return {
        "max_entries": int(cache.max_entries),
        "entry_count": int(cache.entry_count),
        "distinct_prefix_keys": int(cache.distinct_prefix_keys),
        "prefix_computations": int(cache.prefix_computations),
        "reuse_count": int(cache.reuse_count),
        "reused_prefix_tokens": int(cache.reused_prefix_tokens),
    }


def _pick_pilot_targets(p1_rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    p1 = [row for row in p1_rows if _source_name(row) == "p1"]
    complete = _complete_prompt_keys(p1)
    by_prompt: dict[str, list[dict[str, Any]]] = {}
    for row in p1:
        key = _prompt_key(row)
        if key in complete:
            by_prompt.setdefault(key, []).append(row)
    if len(by_prompt) < PILOT_TARGET_GROUPS + 1:
        return [], ()
    keys = sorted(
        by_prompt,
        key=lambda key: hashlib.sha256(("R09-B-PILOT|" + key).encode("utf-8")).hexdigest(),
    )[:PILOT_TARGET_GROUPS]
    targets = [row for key in keys for row in sorted(by_prompt[key], key=lambda row: _column_index(_row_label(row)))]
    if len(targets) != PILOT_TARGET_GROUPS * len(contracts.LABELS):
        return [], tuple(keys)
    return targets, tuple(keys)


def _reference_vector(
    row: Mapping[str, Any], embedding_fn: Callable[[Any], Any] | None
) -> np.ndarray:
    direct = _first(row, ("embedding", "vector", "frozen_embedding"))
    if direct is not None:
        return np.asarray(direct, dtype=np.float64).reshape(-1)
    if embedding_fn is not None:
        try:
            return np.asarray(embedding_fn(row), dtype=np.float64).reshape(-1)
        except (TypeError, AttributeError):
            return np.asarray(embedding_fn(_row_text(row)), dtype=np.float64).reshape(-1)
    return np.zeros(1, dtype=np.float64)


def _class_reference_vectors(bank: ReferenceBank, embedding_fn: Callable[[Any], Any] | None) -> tuple[list[str], list[np.ndarray]]:
    by_class = bank.by_class
    ids = [by_class[label].reference_id for label in contracts.LABELS]
    vectors = [_reference_vector(by_class[label].__dict__, embedding_fn) for label in contracts.LABELS]
    return ids, vectors


def _pairwise_win_rate(scores: Sequence[float], true_index: int) -> float:
    values = np.asarray(scores, dtype=np.float64)
    wrong = np.delete(values, true_index)
    differences = values[true_index] - wrong
    return float(np.mean((differences > 0).astype(float) + 0.5 * (differences == 0))) if len(wrong) else 0.5


def _family_of(label: str) -> str:
    return str(contracts.FAMILY_MAP[label])


def _pilot_metrics(
    targets: Sequence[Mapping[str, Any]],
    b01: np.ndarray,
    b02: np.ndarray,
    b03: np.ndarray,
    conditional: np.ndarray,
    baselines: np.ndarray,
    direct: np.ndarray,
    no_anchor: np.ndarray,
    eligible: np.ndarray,
) -> dict[str, Any]:
    true_indices = np.asarray([_column_index(_row_label(row)) for row in targets], dtype=np.int64)
    rows = np.arange(len(targets))
    uplift = conditional[rows, true_indices] - baselines
    wrong_masks = np.ones_like(b01, dtype=bool)
    wrong_masks[rows, true_indices] = False
    mean_true = float(np.mean(uplift[eligible])) if eligible.any() else 0.0
    mean_wrong = float(np.mean((conditional - baselines[:, None])[wrong_masks & eligible[:, None]])) if eligible.any() else 0.0
    pairwise_b01 = [_pairwise_win_rate(b01[index], int(true_indices[index])) for index in rows[eligible]]
    pairwise_b02 = [_pairwise_win_rate(b02[index], int(true_indices[index])) for index in rows[eligible]]
    pairwise_b03 = [_pairwise_win_rate(b03[index], int(true_indices[index])) for index in rows[eligible]]
    per_prompt_margin: dict[str, float] = {}
    for prompt_key in sorted({_prompt_key(row) for row in targets}):
        indices = [index for index, row in enumerate(targets) if _prompt_key(row) == prompt_key and eligible[index]]
        if not indices:
            per_prompt_margin[prompt_key] = 0.0
            continue
        margins = [b01[index, true_indices[index]] - float(np.mean(np.delete(b01[index], true_indices[index]))) for index in indices]
        per_prompt_margin[prompt_key] = float(np.mean(margins))
    same_family: list[float] = []
    cross_family: list[float] = []
    direct_uplifts: list[float] = []
    no_anchor_uplifts: list[float] = []
    direct_margins: dict[str, float] = {}
    no_anchor_margins: dict[str, float] = {}
    for index, row in enumerate(targets):
        if not eligible[index]:
            continue
        true_label = _row_label(row)
        family = _family_of(true_label)
        true_idx = true_indices[index]
        values = conditional[index]
        for class_index, label in enumerate(contracts.LABELS):
            if class_index == true_idx:
                continue
            (same_family if _family_of(label) == family else cross_family).append(float(values[class_index] - baselines[index]))
        direct_uplifts.append(float(direct[index, true_idx]))
        no_anchor_uplifts.append(float(no_anchor[index, true_idx]))
    for prompt_key in sorted({_prompt_key(row) for row in targets}):
        indices = [index for index, row in enumerate(targets) if _prompt_key(row) == prompt_key and eligible[index]]
        if not indices:
            direct_margins[prompt_key] = 0.0
            no_anchor_margins[prompt_key] = 0.0
            continue
        direct_margins[prompt_key] = float(
            np.mean(
                [direct[index, true_indices[index]] - float(np.mean(np.delete(direct[index], true_indices[index]))) for index in indices]
            )
        ) / SCORE_SCALE
        no_anchor_margins[prompt_key] = float(
            np.mean(
                [no_anchor[index, true_indices[index]] - float(np.mean(np.delete(no_anchor[index], true_indices[index]))) for index in indices]
            )
        ) / SCORE_SCALE
    return {
        "eligible_targets": int(eligible.sum()),
        "target_coverage": float(eligible.mean()) if len(eligible) else 0.0,
        "mean_same_class_uplift_nats_per_token": mean_true,
        "mean_wrong_class_uplift_nats_per_token": mean_wrong,
        "mean_same_minus_wrong_uplift": mean_true - mean_wrong,
        "pairwise_wins": float(np.mean(pairwise_b01)) if pairwise_b01 else 0.0,
        "b02_pairwise_wins": float(np.mean(pairwise_b02)) if pairwise_b02 else 0.0,
        "b03_pairwise_wins": float(np.mean(pairwise_b03)) if pairwise_b03 else 0.0,
        "prompt_true_minus_wrong_margins": per_prompt_margin,
        "same_family_wrong_reference_uplift": float(np.mean(same_family)) if same_family else 0.0,
        "cross_family_wrong_reference_uplift": float(np.mean(cross_family)) if cross_family else 0.0,
        "direct_reference_true_class_uplift": float(np.mean(direct_uplifts)) / SCORE_SCALE if direct_uplifts else 0.0,
        "direct_reference_prompt_true_minus_wrong_margins": direct_margins,
        "no_target_anchor_true_class_uplift": float(np.mean(no_anchor_uplifts)) / SCORE_SCALE if no_anchor_uplifts else 0.0,
        "no_target_anchor_prompt_true_minus_wrong_margins": no_anchor_margins,
        "no_reference_mean_logprob": float(np.mean(baselines[eligible])) if eligible.any() else 0.0,
    }


def run_track_b_pilot_gate(
    p1_rows: Any,
    scorer: Callable[..., Any],
    *,
    tokenizer: Any = None,
    embedding_fn: Callable[[Any], Any] | None = None,
    contention_monitor: Any = None,
    time_cap_seconds: float = OUTER_STAGE_CAP_SECONDS,
    expected_outer_targets: int = 900,
    inner_slice_targets: int = 3600,
    seed: int = 20261207,
    clock_fn: Callable[[], float] = time.monotonic,
    resource_probe: Callable[[], Mapping[str, Any]] = _resource_probe,
) -> dict[str, Any]:
    """Run the P1-only, 36-target readiness pilot and frozen launch gates."""
    if float(time_cap_seconds) <= 0:
        raise ValueError("time_cap_seconds must be positive")
    time_cap_seconds = min(float(time_cap_seconds), OUTER_STAGE_CAP_SECONDS)
    started = float(clock_fn())
    contention_monitor = _resolve_contention_monitor(scorer, contention_monitor)
    p1 = [row for row in _rows(p1_rows) if _source_name(row) == "p1"]
    if tokenizer is None:
        tokenizer = getattr(scorer, "tokenizer", None)
    targets, held_prompt_keys = _pick_pilot_targets(p1)
    if len(targets) != 36:
        return _json_safe({
            "status": "PILOT_ONLY",
            "passed": False,
            "reason": "pilot requires exactly two complete P1 groups and at least one remaining P1 bank group",
            "targets": 0,
            "held_prompt_keys": list(held_prompt_keys),
            "metrics": {},
        })
    holdout = set(held_prompt_keys)
    fit_rows = [row for row in p1 if _prompt_key(row) not in holdout]
    scorer_cache = scorer.kv_cache if isinstance(scorer, ConditionalLikelihoodScorer) else PrefixKVCache()
    banks: list[ReferenceBank] = []
    b01_rows: list[np.ndarray] = []
    b02_rows: list[np.ndarray] = []
    b03_rows: list[np.ndarray] = []
    conditional_rows: list[np.ndarray] = []
    direct_rows: list[np.ndarray] = []
    no_anchor_rows: list[np.ndarray] = []
    baselines: list[float] = []
    eligible: list[bool] = []
    main_target_seconds: list[float] = []
    bank_selection_seconds: list[float] = []
    forward_seconds: list[float] = []
    direct_started_target_seconds: list[float] = []
    b03_degenerate_pairs = 0

    def timed_score(
        target_text: str,
        reference_text: str | None,
        *,
        direct_reference: bool = False,
        target_anchor_mode: str = "skeleton",
        reference_body_budget: int | None = None,
        reference_anchor_budget: int | None = None,
    ) -> float:
        _monitor_boundary(contention_monitor, in_flight=True)
        _check_stage_cap(clock_fn, started, time_cap_seconds)
        return _score_value(
            scorer,
            target_text,
            reference_text,
            direct_reference=direct_reference,
            target_anchor_mode=target_anchor_mode,
            reference_body_budget=reference_body_budget,
            reference_anchor_budget=reference_anchor_budget,
        )

    try:
        _monitor_boundary(contention_monitor, initial=True)
        for target in targets:
            _monitor_boundary(contention_monitor)
            _check_stage_cap(clock_fn, started, time_cap_seconds)
            selection_started = float(clock_fn())
            bank = select_fold_reference_bank(
                fit_rows,
                target,
                scored_rows=targets,
                pilot_p1_only=True,
                tokenizer=tokenizer,
                seed=seed,
                code=0,
            )
            bank_selection_seconds.append(max(0.0, float(clock_fn()) - selection_started))
            banks.append(bank)
            if not bank.eligible:
                b01_rows.append(np.zeros(len(contracts.LABELS), dtype=np.float64))
                b02_rows.append(np.zeros(len(contracts.LABELS), dtype=np.float64))
                b03_rows.append(np.zeros(len(contracts.LABELS), dtype=np.float64))
                conditional_rows.append(np.zeros(len(contracts.LABELS), dtype=np.float64))
                direct_rows.append(np.zeros(len(contracts.LABELS), dtype=np.float64))
                no_anchor_rows.append(np.zeros(len(contracts.LABELS), dtype=np.float64))
                baselines.append(0.0)
                eligible.append(False)
                main_target_seconds.append(0.0)
                continue
            target_text = _row_text(target)
            main_started = float(clock_fn())
            baseline_start = float(clock_fn())
            baseline = timed_score(target_text, None)
            forward_seconds.append(float(clock_fn()) - baseline_start)
            conditional: list[float] = []
            for label in contracts.LABELS:
                reference = bank.by_class[label]
                one_started = float(clock_fn())
                conditional.append(
                    timed_score(
                        target_text,
                        reference.text,
                        reference_body_budget=bank.body_slot_length,
                        reference_anchor_budget=bank.anchor_slot_length,
                    )
                )
                forward_seconds.append(float(clock_fn()) - one_started)
            raw = np.asarray(conditional, dtype=np.float64)
            b01 = SCORE_SCALE * (raw - baseline)
            derangement = build_b02_derangement_scores(b01, seed=seed, passage_bytes=target_text.encode("utf-8"))
            ids, ref_vectors = _class_reference_vectors(bank, embedding_fn)
            target_vector = _reference_vector(target, embedding_fn)
            target_norm = float(np.linalg.norm(target_vector))
            b03_degenerate_pairs += sum(
                1 for vector in ref_vectors if target_norm <= 0.0 or float(np.linalg.norm(vector)) <= 0.0
            )
            b03 = score_b03_cosine_control(
                target_vector,
                ref_vectors,
                reference_ids=ids,
                b01_reference_ids=bank.reference_ids,
            )
            main_target_seconds.append(float(clock_fn()) - main_started)
            b01_rows.append(b01)
            b02_rows.append(np.asarray(derangement, dtype=np.float64))
            b03_rows.append(b03)
            conditional_rows.append(raw)
            baselines.append(baseline)
            eligible.append(True)

            direct_values: list[float] = []
            direct_baseline_started = float(clock_fn())
            direct_baseline = timed_score(target_text, None, direct_reference=True)
            forward_seconds.append(float(clock_fn()) - direct_baseline_started)
            direct_target_started = float(clock_fn())
            for label in contracts.LABELS:
                reference = bank.by_class[label]
                one_started = float(clock_fn())
                direct_values.append(
                    timed_score(
                        target_text,
                        reference.text,
                        direct_reference=True,
                        reference_body_budget=bank.body_slot_length,
                        reference_anchor_budget=bank.anchor_slot_length,
                    )
                )
                forward_seconds.append(float(clock_fn()) - one_started)
            direct_started_target_seconds.append(float(clock_fn()) - direct_target_started)
            direct_rows.append(SCORE_SCALE * (np.asarray(direct_values, dtype=np.float64) - direct_baseline))

            no_anchor_baseline = timed_score(target_text, None, target_anchor_mode="none")
            no_anchor_values: list[float] = []
            for label in contracts.LABELS:
                reference = bank.by_class[label]
                no_anchor_values.append(
                    timed_score(
                        target_text,
                        reference.text,
                        target_anchor_mode="none",
                        reference_body_budget=bank.body_slot_length,
                        reference_anchor_budget=bank.anchor_slot_length,
                    )
                )
            no_anchor_rows.append(SCORE_SCALE * (np.asarray(no_anchor_values, dtype=np.float64) - no_anchor_baseline))
            _check_stage_cap(clock_fn, started, time_cap_seconds)
    except _StageCapReached:
        return _json_safe({
            "status": "CAP_REFUSED",
            "passed": False,
            "reason": "pilot stage reached its hard time cap",
            "targets": len(b01_rows),
            "held_prompt_keys": list(held_prompt_keys),
            "elapsed_seconds": max(0.0, float(clock_fn()) - started),
            "kv_cache": _cache_summary(scorer_cache),
        })
    except Exception as exc:
        error_name = type(exc).__name__
        if error_name in {"ComputeContentionError", "RuntimeError"} and "GPU" in str(exc):
            return _json_safe({
                "status": "CAP_REFUSED",
                "passed": False,
                "reason": "GPU contention or safety verification failed",
                "detail": str(exc),
                "targets": len(b01_rows),
                "held_prompt_keys": list(held_prompt_keys),
            })
        raise

    elapsed = max(0.0, float(clock_fn()) - started)
    b01_array = np.asarray(b01_rows, dtype=np.float64)
    b02_array = np.asarray(b02_rows, dtype=np.float64)
    b03_array = np.asarray(b03_rows, dtype=np.float64)
    conditional_array = np.asarray(conditional_rows, dtype=np.float64)
    direct_array = np.asarray(direct_rows, dtype=np.float64)
    no_anchor_array = np.asarray(no_anchor_rows, dtype=np.float64)
    baseline_array = np.asarray(baselines, dtype=np.float64)
    eligible_array = np.asarray(eligible, dtype=bool)
    metrics = _pilot_metrics(
        targets,
        b01_array,
        b02_array,
        b03_array,
        conditional_array,
        baseline_array,
        direct_array,
        no_anchor_array,
        eligible_array,
    )
    latency_p95 = float(np.percentile(np.asarray(main_target_seconds, dtype=np.float64), 95)) if main_target_seconds else math.inf
    mean_target_seconds = float(np.mean(main_target_seconds)) if main_target_seconds else math.inf
    mean_selection_seconds = float(np.mean(bank_selection_seconds)) if bank_selection_seconds else 0.0
    p95_selection_seconds = float(np.percentile(np.asarray(bank_selection_seconds, dtype=np.float64), 95)) if bank_selection_seconds else 0.0
    projected_per_target = mean_target_seconds + mean_selection_seconds
    projected_outer = 1.5 * projected_per_target * max(0, int(expected_outer_targets))
    projected_panel = 1.5 * projected_per_target * max(0, int(expected_outer_targets) + int(inner_slice_targets))
    metrics.update(
        {
            "pilot_elapsed_seconds": elapsed,
            "p95_main_target_seconds_for_19_forwards": latency_p95,
            "mean_main_target_seconds_for_19_forwards": mean_target_seconds,
            "mean_reference_bank_selection_seconds": mean_selection_seconds,
            "p95_reference_bank_selection_seconds": p95_selection_seconds,
            "projected_reference_selection_seconds_with_1_5_reserve": 1.5 * mean_selection_seconds * max(0, int(expected_outer_targets)),
            "projected_total_seconds_per_target_including_selection": projected_per_target,
            "projected_outer_stage_seconds_with_1_5_reserve": projected_outer,
            "projected_outer_plus_20_slices_seconds_with_1_5_reserve": projected_panel,
            "panel_budget_pass": projected_panel <= PANEL_STAGE_CAP_SECONDS,
            "outer_time_budget_pass": projected_outer <= OUTER_STAGE_CAP_SECONDS,
            "forward_seconds_p95": float(np.percentile(np.asarray(forward_seconds, dtype=np.float64), 95)) if forward_seconds else 0.0,
            "direct_control_seconds_p95_per_target": float(np.percentile(np.asarray(direct_started_target_seconds, dtype=np.float64), 95)) if direct_started_target_seconds else 0.0,
            "b03_degenerate_vector_pairs": int(b03_degenerate_pairs),
            "b03_reference_set_equal_b01": True,
            "b03_uses_full_original_reference": True,
        }
    )
    coverage_pass = metrics["eligible_targets"] >= 34
    performance_pass = (
        metrics["mean_same_class_uplift_nats_per_token"] >= 0.01
        and metrics["mean_same_minus_wrong_uplift"] >= 0.01
        and metrics["pairwise_wins"] >= 0.55
        and metrics["pairwise_wins"] >= metrics["b02_pairwise_wins"] + 0.03
        and metrics["pairwise_wins"] >= metrics["b03_pairwise_wins"] + 0.03
        and len(metrics["prompt_true_minus_wrong_margins"]) == 2
        and all(value > 0.0 for value in metrics["prompt_true_minus_wrong_margins"].values())
    )
    timing_pass = latency_p95 <= PILOT_P95_TARGET_CAP_SECONDS and projected_outer <= OUTER_STAGE_CAP_SECONDS
    if not timing_pass:
        status = "CAP_REFUSED"
        reason = "measured throughput or reserved outer-stage forecast exceeds the frozen budget"
    elif coverage_pass and performance_pass:
        status = "PILOT_PASSED"
        reason = None
    else:
        status = "PILOT_ONLY"
        reason = "one or more frozen pilot coverage/performance gates failed"
    probe = _json_safe(resource_probe())
    return _json_safe({
        "status": status,
        "passed": status == "PILOT_PASSED",
        "reason": reason,
        "targets": 36,
        "held_prompt_keys": list(held_prompt_keys),
        "metrics": metrics,
        "coverage_pass": coverage_pass,
        "performance_pass": performance_pass,
        "timing_pass": timing_pass,
        "resource_probe": probe,
        "kv_cache": _cache_summary(scorer_cache),
        "reference_audit": [bank.audit_manifest() for bank in banks],
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    })


def _row_embedding(row: Mapping[str, Any], embedding_fn: Callable[[Any], Any] | None) -> np.ndarray:
    return _reference_vector(row, embedding_fn)


def _score_target_bank(
    target: Mapping[str, Any],
    bank: ReferenceBank,
    scorer: Callable[..., Any],
    *,
    embedding_fn: Callable[[Any], Any] | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    target_text = _row_text(target)
    if not bank.eligible:
        uniform = _uniform_probabilities()
        return uniform, uniform.copy(), uniform.copy(), 0.0
    baseline = _score_value(scorer, target_text, None)
    conditional = np.asarray(
        [
            _score_value(
                scorer,
                target_text,
                bank.by_class[label].text,
                reference_body_budget=bank.body_slot_length,
                reference_anchor_budget=bank.anchor_slot_length,
            )
            for label in contracts.LABELS
        ],
        dtype=np.float64,
    )
    b01_logits = SCORE_SCALE * (conditional - baseline)
    b02_logits = np.asarray(build_b02_derangement_scores(b01_logits, seed=seed, passage_bytes=target_text.encode("utf-8")), dtype=np.float64)
    ids, vectors = _class_reference_vectors(bank, embedding_fn)
    b03_logits = score_b03_cosine_control(
        _row_embedding(target, embedding_fn),
        vectors,
        reference_ids=ids,
        b01_reference_ids=bank.reference_ids,
    )
    return (
        softmax_class_probabilities(b01_logits),
        softmax_class_probabilities(b02_logits),
        softmax_class_probabilities(b03_logits),
        baseline,
    )


def _metrics_for_predictions(labels: Sequence[str], probabilities: np.ndarray) -> dict[str, Any]:
    if len(labels) == 0:
        return {"n": 0, "accuracy": 0.0, "mean_log_likelihood": 0.0}
    indices = np.asarray([_column_index(label) for label in labels], dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    hits = probs.argmax(axis=1) == indices
    ll = -np.log(np.maximum(probs[np.arange(len(indices)), indices], np.finfo(np.float64).tiny))
    return {
        "n": int(len(labels)),
        "hits": int(hits.sum()),
        "accuracy": float(hits.mean()),
        "mean_negative_log_likelihood": float(ll.mean()),
    }


def run_track_b_cv(
    official_rows: Any,
    p1_rows: Any,
    scorer: Callable[..., Any],
    *,
    tokenizer: Any = None,
    embedding_fn: Callable[[Any], Any] | None = None,
    contention_monitor: Any = None,
    output_dir: str | None = None,
    project_root: str = ".",
    outer_stage_cap_seconds: float = OUTER_STAGE_CAP_SECONDS,
    pilot_time_cap_seconds: float = OUTER_STAGE_CAP_SECONDS,
    seed: int = 20261207,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Run the five outer folds after the 36-target pilot passes; publish immutably if requested."""
    official = [row for row in _rows(official_rows) if _source_name(row) == "official"]
    p1 = [row for row in _rows(p1_rows) if _source_name(row) == "p1"]
    if tokenizer is None:
        tokenizer = getattr(scorer, "tokenizer", None)
    contention_monitor = _resolve_contention_monitor(scorer, contention_monitor)
    folds = sorted({value for row in official if (value := _fold(row)) is not None})
    if folds != [0, 1, 2, 3, 4]:
        raise ValueError("Full R09-B CV requires the five frozen outer fold IDs 0..4")
    if float(outer_stage_cap_seconds) <= 0:
        raise ValueError("outer_stage_cap_seconds must be positive")
    outer_stage_cap_seconds = min(float(outer_stage_cap_seconds), OUTER_STAGE_CAP_SECONDS)
    pilot_time_cap_seconds = min(float(pilot_time_cap_seconds), OUTER_STAGE_CAP_SECONDS)
    pilot = run_track_b_pilot_gate(
        p1,
        scorer,
        tokenizer=tokenizer,
        embedding_fn=embedding_fn,
        contention_monitor=contention_monitor,
        time_cap_seconds=pilot_time_cap_seconds,
        expected_outer_targets=len(official),
        inner_slice_targets=4 * len(official),
        seed=seed,
        clock_fn=clock_fn,
    )

    def publish_status_record(report: dict[str, Any]) -> dict[str, Any]:
        report = _json_safe(report)
        if output_dir is None:
            return report
        path = f"{output_dir.rstrip('/')}/track_b_manifest.json"
        sha = contracts.write_immutable_json(path, report, "r09_manifest_json", project_root=project_root)
        report["manifest_sha256"] = sha
        report["artifact_paths"] = {"manifest": path}
        return report

    if pilot.get("status") != "PILOT_PASSED" or not pilot.get("passed", False):
        return publish_status_record({
            "status": pilot.get("status", "PILOT_ONLY"),
            "reason": "five-fold scoring was refused because the independent P1 pilot did not pass",
            "pilot": pilot,
            "folds_completed": [],
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        })

    started = float(clock_fn())
    records: list[dict[str, Any]] = []
    fold_metrics: dict[str, Any] = {}
    bank_audit: list[dict[str, Any]] = []
    b03_degenerate_pairs = 0
    cache = scorer.kv_cache if isinstance(scorer, ConditionalLikelihoodScorer) else PrefixKVCache()
    try:
        _monitor_boundary(contention_monitor, initial=True)
    except contracts.ComputeContentionError as exc:
        return publish_status_record({
            "status": "CAP_REFUSED",
            "reason": "GPU contention monitor refused the outer stage",
            "detail": str(exc),
            "pilot": pilot,
            "folds_completed": [],
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        })
    for outer in range(5):
        fold_targets = [row for row in official if _fold(row) == outer]
        fold_fit = [row for row in official if _fold(row) != outer] + p1
        fold_predictions: dict[str, list[np.ndarray]] = {"b01": [], "b02": [], "b03": [], "no_reference": []}
        fold_labels: list[str] = []
        for target in fold_targets:
            try:
                _monitor_boundary(contention_monitor, in_flight=True)
            except contracts.ComputeContentionError as exc:
                return publish_status_record({
                    "status": "CAP_REFUSED",
                    "reason": "GPU contention monitor refused the outer stage",
                    "detail": str(exc),
                    "pilot": pilot,
                    "folds_completed": sorted(fold_metrics),
                    "partial_fold": outer,
                    "scope_tag": contracts.SCOPE_TAG,
                    "submission_clearance": contracts.SUBMISSION_CLEARANCE,
                })
            if float(clock_fn()) - started >= float(outer_stage_cap_seconds):
                return publish_status_record({
                    "status": "CAP_REFUSED",
                    "reason": "outer stage reached the hard 30-minute cap before all folds completed",
                    "pilot": pilot,
                    "folds_completed": sorted(fold_metrics),
                    "partial_fold": outer,
                    "elapsed_seconds": max(0.0, float(clock_fn()) - started),
                    "scope_tag": contracts.SCOPE_TAG,
                    "submission_clearance": contracts.SUBMISSION_CLEARANCE,
                })
            bank = select_fold_reference_bank(
                fold_fit,
                target,
                scored_rows=fold_targets,
                outer_fold=outer,
                tokenizer=tokenizer,
                seed=seed,
                code=outer,
            )
            if bank.eligible:
                validate_reference_bank(bank, fold_targets, outer_fold=outer)
            probabilities = _score_target_bank(target, bank, scorer, embedding_fn=embedding_fn, seed=seed + outer)
            b01, b02, b03, baseline = probabilities
            if bank.eligible:
                target_vector = _row_embedding(target, embedding_fn)
                target_norm = float(np.linalg.norm(target_vector))
                b03_degenerate_pairs += sum(
                    1
                    for vector in (_reference_vector(bank.by_class[label].__dict__, embedding_fn) for label in contracts.LABELS)
                    if target_norm <= 0.0 or float(np.linalg.norm(vector)) <= 0.0
                )
            no_reference = _uniform_probabilities()
            for arm, row_probabilities in zip(("b01", "b02", "b03", "no_reference"), (b01, b02, b03, no_reference)):
                fold_predictions[arm].append(row_probabilities)
            label = _row_label(target)
            fold_labels.append(label)
            target_id = _row_id(target)
            output: dict[str, Any] = {"outer_fold": outer, "target_id": target_id, "label": label, "baseline_mean_logprob": baseline, "reference_eligible": bank.eligible}
            for arm, probs in (("b01", b01), ("b02", b02), ("b03", b03), ("no_reference", no_reference)):
                for class_index, class_label in enumerate(contracts.LABELS):
                    output[f"{arm}_p_{class_index:02d}"] = float(probs[class_index])
            records.append(output)
            bank_audit.append(bank.audit_manifest())
        per_fold: dict[str, Any] = {}
        for arm in ("b01", "b02", "b03", "no_reference"):
            matrix = np.asarray(fold_predictions[arm], dtype=np.float64) if fold_predictions[arm] else np.empty((0, len(contracts.LABELS)))
            per_fold[arm] = _metrics_for_predictions(fold_labels, matrix)
        fold_metrics[str(outer)] = per_fold

    elapsed = max(0.0, float(clock_fn()) - started)
    if elapsed > float(outer_stage_cap_seconds):
        return publish_status_record({
            "status": "CAP_REFUSED",
            "reason": "outer stage exceeded its hard cap",
            "pilot": pilot,
            "folds_completed": [0, 1, 2, 3, 4],
            "elapsed_seconds": elapsed,
            "scope_tag": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        })
    aggregate: dict[str, Any] = {}
    labels_all = [record["label"] for record in records]
    for arm in ("b01", "b02", "b03", "no_reference"):
        matrix = np.asarray([[record[f"{arm}_p_{class_index:02d}"] for class_index in range(len(contracts.LABELS))] for record in records], dtype=np.float64)
        aggregate[arm] = _metrics_for_predictions(labels_all, matrix)
    manifest: dict[str, Any] = {
        "schema": "ntl-r09-track-b-v1",
        "status": "COMPLETE",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "split_sha256": contracts.R06_SPLIT_SHA256,
        "score_scale": SCORE_SCALE,
        "skeleton": "NFKC/casefold apostrophe-normalized first 32 distinct content words sorted by Unicode code point",
        "outer_folds": [0, 1, 2, 3, 4],
        "targets_scored": len(records),
        "pilot_status": pilot.get("status"),
        "elapsed_seconds": elapsed,
        "aggregate_metrics": aggregate,
        "fold_metrics": fold_metrics,
        "reference_audit": bank_audit,
        "kv_cache": _cache_summary(cache),
        "reference_text_emitted": False,
        "b03_reference_view": "full original reference text; exact same reference IDs as B01",
        "b03_degenerate_vectors_score": 0.0,
        "b03_degenerate_vector_pairs": int(b03_degenerate_pairs),
    }
    result: dict[str, Any] = {
        "status": "COMPLETE",
        "pilot": pilot,
        "folds_completed": [0, 1, 2, 3, 4],
        "targets_scored": len(records),
        "aggregate_metrics": aggregate,
        "fold_metrics": fold_metrics,
        "records": records,
        "manifest": manifest,
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    if output_dir is not None:
        import pandas as pd

        scores_path = f"{output_dir.rstrip('/')}/track_b_scores.parquet"
        manifest_path = f"{output_dir.rstrip('/')}/track_b_manifest.json"
        manifest = _json_safe(manifest)
        result["scores_sha256"] = contracts.write_immutable_parquet(scores_path, pd.DataFrame.from_records(records), "r09_track_b_scores_parquet", project_root=project_root)
        manifest["scores_sha256"] = result["scores_sha256"]
        result["manifest_sha256"] = contracts.write_immutable_json(manifest_path, manifest, "r09_manifest_json", project_root=project_root)
        result["artifact_paths"] = {"scores": scores_path, "manifest": manifest_path}
    return _json_safe(result)


__all__ = [
    "ANCHOR_TOKEN_LIMIT",
    "anchor",
    "ConditionedTokenIds",
    "ConditionalLikelihoodScorer",
    "DerangementResult",
    "OUTER_STAGE_CAP_SECONDS",
    "PANEL_STAGE_CAP_SECONDS",
    "PILOT_P95_TARGET_CAP_SECONDS",
    "PrefixKVCache",
    "ReferenceBank",
    "ReferenceEntry",
    "SCORE_SCALE",
    "SKELETON_LIMIT_WORDS",
    "TARGET_TOKEN_LIMIT",
    "TokenScore",
    "build_b02_derangement_scores",
    "build_conditioned_token_ids",
    "build_content_skeleton",
    "pad_conditioned_token_ids",
    "run_track_b_cv",
    "run_track_b_pilot_gate",
    "score_b03_cosine_control",
    "score_conditional_likelihood_kv",
    "score_conditionals_batch",
    "score_target_logprob_from_logits",
    "select_fold_reference_bank",
    "softmax_class_probabilities",
    "validate_reference_bank",
]

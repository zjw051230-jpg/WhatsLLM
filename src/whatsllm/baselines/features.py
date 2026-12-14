"""Raw-preserving, fold-local feature extraction used by sparse baselines."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from ..split import PROJECT_ROOT

FUNCTION_WORDS = (
    "the", "of", "and", "to", "a", "in", "is", "it", "you", "that",
    "he", "was", "for", "on", "are", "with", "as", "his", "they", "be",
    "at", "one", "have", "this", "from", "or", "had", "by", "not", "but",
)
_WORD_RE = re.compile(r"[\w]+(?:['’][\w]+)*", flags=re.UNICODE)
_SENTENCE_RE = re.compile(r"[^.!?]+(?:[.!?]+|$)", flags=re.UNICODE)
_CONTRACTION_RE = re.compile(r"['’](?:s|t|re|ve|ll|d|m)\b", flags=re.IGNORECASE)
_PUNCT = (
    ("curly_quote", "‘’“”"),
    ("straight_quote", "\"'"),
    ("em_dash", "—"),
    ("spaced_em_dash", " — "),
    ("en_dash", "–"),
    ("colon", ":"),
    ("semicolon", ";"),
    ("comma", ","),
    ("period", "."),
    ("question", "?"),
    ("exclamation", "!"),
    ("parens", "()"),
)


def _word_tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_RE.findall(text) if part.strip()]


def _char_class(char: str) -> str:
    if not char:
        return "empty"
    if char.isspace():
        return "whitespace"
    if char.isalpha():
        return "alpha"
    if char.isdigit():
        return "digit"
    category = unicodedata.category(char)
    if category.startswith("P"):
        return "punct"
    return "other"


def _stylometric_names(include_raw_length: bool, include_normalized_style: bool) -> list[str]:
    names: list[str] = []
    if include_raw_length:
        names.extend(
            ["char_count", "word_count", "sentence_count", "avg_word_len",
             "avg_sentence_words", "max_sentence_words", "std_sentence_words"]
        )
    if include_normalized_style:
        for label, _ in _PUNCT:
            names.extend([f"{label}_per_1k_chars", f"{label}_per_100_words"])
        names.extend(
            ["uppercase_ratio", "digit_ratio", "type_token_ratio", "hapax_ratio",
             "mean_word_length", "std_word_length", "contraction_rate_per_100_words"]
        )
        classes = ("empty", "whitespace", "alpha", "digit", "punct", "other")
        names.extend(f"opening_{value}" for value in classes)
        names.extend(f"closing_{value}" for value in classes)
        names.extend(f"function_{word}_per_100_words" for word in FUNCTION_WORDS)
    return names


def extract_stylometric_features(
    texts: Sequence[str],
    include_raw_length: bool = True,
    include_normalized_style: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Extract deterministic statistics while leaving input text unmodified."""
    names = _stylometric_names(include_raw_length, include_normalized_style)
    rows: list[list[float]] = []
    for raw_text in texts:
        if not isinstance(raw_text, str):
            raise TypeError("stylometric text values must be strings")
        text = raw_text
        words = _word_tokens(text)
        word_lengths = [len(word) for word in words]
        sentences = _sentences(text)
        sentence_word_counts = [len(_word_tokens(sentence)) for sentence in sentences]
        values: list[float] = []
        if include_raw_length:
            values.extend(
                [
                    float(len(text)),
                    float(len(words)),
                    float(len(sentences)),
                    float(np.mean(word_lengths)) if word_lengths else 0.0,
                    float(np.mean(sentence_word_counts)) if sentence_word_counts else 0.0,
                    float(max(sentence_word_counts, default=0)),
                    float(np.std(sentence_word_counts)) if sentence_word_counts else 0.0,
                ]
            )
        if include_normalized_style:
            char_denominator = max(1, len(text))
            word_denominator = max(1, len(words))
            for _, chars in _PUNCT:
                count = sum(text.count(char) for char in set(chars)) if chars != " — " else text.count(chars)
                values.extend([1000.0 * count / char_denominator, 100.0 * count / word_denominator])
            alpha_count = sum(char.isalpha() for char in text)
            uppercase_count = sum(char.isupper() for char in text)
            digit_count = sum(char.isdigit() for char in text)
            counts: dict[str, int] = {}
            for word in words:
                folded = word.casefold()
                counts[folded] = counts.get(folded, 0) + 1
            word_mean = float(np.mean(word_lengths)) if word_lengths else 0.0
            word_std = float(np.std(word_lengths)) if word_lengths else 0.0
            values.extend(
                [
                    uppercase_count / max(1, alpha_count),
                    digit_count / char_denominator,
                    len(counts) / word_denominator,
                    sum(count == 1 for count in counts.values()) / word_denominator,
                    word_mean,
                    word_std,
                    100.0 * len(_CONTRACTION_RE.findall(text)) / word_denominator,
                ]
            )
            opening = _char_class(text[0]) if text else "empty"
            closing = _char_class(text[-1]) if text else "empty"
            classes = ("empty", "whitespace", "alpha", "digit", "punct", "other")
            values.extend(float(opening == value) for value in classes)
            values.extend(float(closing == value) for value in classes)
            for function_word in FUNCTION_WORDS:
                count = sum(token.casefold() == function_word for token in words)
                values.append(100.0 * count / word_denominator)
        rows.append(values)
    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.size == 0:
        matrix = np.zeros((0, len(names)), dtype=np.float64)
    return matrix, names


@dataclass(frozen=True)
class TokenizerSpec:
    name: str
    path: str
    sha256: str


DEFAULT_TOKENIZER_SPECS = (
    TokenizerSpec(
        "modernbert_base",
        str(PROJECT_ROOT / "runs/NTL-R04/base_models/modernbert-base/tokenizer.json"),
        "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1",
    ),
    TokenizerSpec(
        "qwen3_8b_base",
        str(PROJECT_ROOT / "reproduction/data/model-cache/qwen3-8b-base-trunk/tokenizer.json"),
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    ),
)


def _spec_values(spec: Any) -> tuple[str, Path, str]:
    if isinstance(spec, Mapping):
        return str(spec["name"]), Path(spec["path"]), str(spec["sha256"])
    return str(spec.name), Path(spec.path), str(spec.sha256)


class CrossTokenizerExtractor:
    """Load pinned local tokenizers and compute row-local token statistics."""

    def __init__(self, tokenizer_specs: Sequence[Any] = DEFAULT_TOKENIZER_SPECS):
        if len(tokenizer_specs) != 2:
            raise ValueError("exactly two verified tokenizer specs are required")
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - environment contract
            raise RuntimeError("the tokenizers package is required for cross-tokenizer features") from exc
        self.specs = [_spec_values(spec) for spec in tokenizer_specs]
        self.tokenizers = []
        for name, path, expected_sha in self.specs:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected_sha:
                raise ValueError(f"tokenizer SHA-256 mismatch for {name}")
            self.tokenizers.append(Tokenizer.from_file(str(path)))
        self.feature_names = [
            f"{name}_{feature}"
            for name, _, _ in self.specs
            for feature in ("token_count", "bytes_per_token", "chars_per_token", "tokens_per_word", "punct_only_token_share")
        ] + ["qwen_to_modernbert_token_ratio", "qwen_to_modernbert_bpt_diff"]

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("cross-tokenizer text values must be strings")
            word_count = max(1, len(_word_tokens(text)))
            byte_count = len(text.encode("utf-8"))
            per_tokenizer: list[tuple[int, float]] = []
            row: list[float] = []
            for tokenizer in self.tokenizers:
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                count = len(ids)
                if count:
                    token_texts = [tokenizer.decode([token_id], skip_special_tokens=False) for token_id in ids]
                    punctuation_only = sum(
                        bool(piece) and all(unicodedata.category(char)[0] in {"P", "S"} for char in piece)
                        for piece in token_texts
                    ) / count
                else:
                    punctuation_only = 0.0
                bpt = byte_count / max(1, count)
                per_tokenizer.append((count, bpt))
                row.extend([float(count), bpt, len(text) / max(1, count), count / word_count, punctuation_only])
            modern_count, modern_bpt = per_tokenizer[0]
            qwen_count, qwen_bpt = per_tokenizer[1]
            row.extend([qwen_count / max(1, modern_count), qwen_bpt - modern_bpt])
            rows.append(row)
        return np.asarray(rows, dtype=np.float64).reshape(len(texts), len(self.feature_names))


class FoldSparseFeaturePipeline:
    """A TF-IDF/scaler pipeline whose learned state is fitted only on train text."""

    def __init__(
        self,
        *,
        include_char: bool = False,
        include_word: bool = True,
        include_raw_length: bool = True,
        include_normalized_style: bool = True,
        include_cross_tokenizer: bool = False,
        char_ngram_range: tuple[int, int] = (2, 5),
        char_max_features: int = 80000,
        char_min_df: int = 2,
        word_ngram_range: tuple[int, int] = (1, 2),
        word_max_features: int = 40000,
        word_min_df: int = 2,
        tokenizer_specs: Sequence[Any] = DEFAULT_TOKENIZER_SPECS,
    ):
        self.include_char = include_char
        self.include_word = include_word
        self.include_raw_length = include_raw_length
        self.include_normalized_style = include_normalized_style
        self.include_cross_tokenizer = include_cross_tokenizer
        self.char_vectorizer = (
            TfidfVectorizer(
                analyzer="char",
                ngram_range=char_ngram_range,
                max_features=char_max_features,
                min_df=char_min_df,
                lowercase=False,
                sublinear_tf=True,
                dtype=np.float64,
            )
            if include_char
            else None
        )
        self.word_vectorizer = (
            TfidfVectorizer(
                analyzer="word",
                token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                ngram_range=word_ngram_range,
                max_features=word_max_features,
                min_df=word_min_df,
                lowercase=False,
                sublinear_tf=True,
                dtype=np.float64,
            )
            if include_word
            else None
        )
        self.tokenizer_specs = tokenizer_specs
        self.cross_tokenizer = None
        self.scaler = StandardScaler(with_mean=False)
        self._style_fitted = False

    def _style(self, texts: Sequence[str]) -> np.ndarray:
        style, _ = extract_stylometric_features(
            texts,
            include_raw_length=self.include_raw_length,
            include_normalized_style=self.include_normalized_style,
        )
        if self.include_cross_tokenizer:
            if self.cross_tokenizer is None:
                self.cross_tokenizer = CrossTokenizerExtractor(self.tokenizer_specs)
            cross = self.cross_tokenizer.transform(texts)
            style = np.hstack([style, cross]) if style.shape[1] else cross
        return style

    def fit_transform(self, train_texts: Sequence[str]) -> sparse.csr_matrix:
        texts = list(train_texts)
        blocks = []
        if self.char_vectorizer is not None:
            blocks.append(self.char_vectorizer.fit_transform(texts))
        if self.word_vectorizer is not None:
            blocks.append(self.word_vectorizer.fit_transform(texts))
        style = self._style(texts)
        if style.shape[1]:
            style_scaled = self.scaler.fit_transform(style)
            self._style_fitted = True
            blocks.append(sparse.csr_matrix(style_scaled))
        if not blocks:
            raise ValueError("the feature pipeline has no enabled features")
        self.n_features_in_ = int(sum(block.shape[1] for block in blocks))
        return sparse.hstack(blocks, format="csr", dtype=np.float64)

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        texts = list(texts)
        blocks = []
        if self.char_vectorizer is not None:
            blocks.append(self.char_vectorizer.transform(texts))
        if self.word_vectorizer is not None:
            blocks.append(self.word_vectorizer.transform(texts))
        style = self._style(texts)
        if style.shape[1]:
            if not self._style_fitted:
                raise RuntimeError("style scaler must be fitted on the training fold")
            blocks.append(sparse.csr_matrix(self.scaler.transform(style)))
        return sparse.hstack(blocks, format="csr", dtype=np.float64)

'''Self-gated specialist disambiguation for the three GPT-5.6 variants (Exp-70 QwenTrio).'''
import glob
import numpy as np
import pandas as pd
from pathlib import Path


def dataset_root(ref):
    root = Path('/kaggle/input')
    for cand in (root / 'datasets' / ref, root / ref.split('/')[-1]):
        if cand.is_dir():
            return cand
    slug = ref.split('/')[-1]
    hits = [Path(p) for p in glob.glob(f'/kaggle/input/**/{slug}', recursive=True) if Path(p).is_dir()]
    if hits:
        return hits[0]
    raise FileNotFoundError(f'Dataset directory not found: {ref}')


class GPTTrio:
    names = ('gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra')

    @classmethod
    def panel(cls):
        frame = pd.read_csv(dataset_root('sambitpadhan/ntl-original-matched-regime-pilot') / 'passages.csv')
        panel = frame.loc[frame.split.eq('locked_holdout') & frame.quality_ok & frame.model.isin(cls.names)].copy()
        counts = pd.crosstab(panel.prompt_id, panel.model).reindex(columns=cls.names)
        if counts.shape != (6, 3) or not counts.eq(3).all().all() or panel.text.nunique() != 54:
            raise ValueError('Unexpected six-prompt validation panel')
        return panel.reset_index(drop=True)

    @classmethod
    def select(cls, decisions, reader):
        return np.flatnonzero(np.asarray(cls.names)[reader.argmax(1)] == np.asarray(decisions))

    @classmethod
    def mix(cls, reader, expert):
        if reader.shape != expert.shape or reader.ndim != 2 or reader.shape[1] != 3 or not np.isfinite(reader).all() or not np.isfinite(expert).all():
            raise ValueError('Expected aligned finite scores for all three variants')
        return np.asarray(cls.names)[(0.75 * reader + 0.25 * expert).argmax(1)]

    @classmethod
    def check(cls, panel, reader, expert):
        baseline = np.asarray(cls.names)[reader.argmax(1)]
        updated = cls.mix(reader, expert)
        if len(panel) != len(updated):
            raise ValueError('Panel and predictions differ')
        truth = panel.model.to_numpy()
        delta = (updated == truth).astype(int) - (baseline == truth).astype(int)
        by_prompt = pd.Series(delta).groupby(panel.prompt_id.to_numpy()).sum()
        return dict(
            approved=bool(delta.sum() > 0 and (by_prompt > 0).sum() >= 2),
            fixed=int((delta > 0).sum()),
            lost=int((delta < 0).sum()),
            by_prompt={str(k): int(v) for k, v in by_prompt.items()},
        )


class QwenTrio(GPTTrio):
    @classmethod
    def corpus(cls, official, panel):
        frame = pd.read_parquet(dataset_root('kilupy/ntl-18-model-corpus') / 'ntl_18model_passages.parquet')
        rows = frame[frame.model.isin(cls.names)]
        wide = rows.pivot(index='prompt_id', columns='model', values='text').loc[:, list(cls.names)]
        if wide.shape != (300, 3) or wide.isna().any().any():
            raise ValueError('Expected 300 complete three-author training prompts')
        norm = lambda text: ' '.join(str(text).casefold().split())
        excluded = set(pd.concat([official.text, panel.text]).dropna().map(norm))
        clean = ~wide.apply(lambda col: col.map(norm).isin(excluded)).any(axis=1)
        if clean.sum() < 200:
            raise ValueError('Too few disjoint training prompts')
        return wide.loc[clean]

    @staticmethod
    def scores(features, query):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import normalize
        x = normalize(features).reshape(-1, 3, features.shape[1])
        centered = (x - x.mean(axis=1, keepdims=True)).reshape(-1, x.shape[-1])
        model = LogisticRegression(C=8, fit_intercept=False, max_iter=500)
        model.fit(centered, np.tile(np.arange(3), len(x)))
        return model.predict_log_proba(normalize(query) - x.mean(axis=(0, 1)))

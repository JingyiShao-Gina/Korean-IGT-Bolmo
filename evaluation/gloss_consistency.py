"""How consistent and how complex is each language's training data? (no GPU)

Possible reasons why one language is easier than another (e.g. Ainu vs Tsez and Jejueo): amount of data, word
complexity, how often a word keeps the same gloss, how often test words were seen in training, script and
transliteration. This script measures the data-side ones from the training split (aligned rows: as many input
words as gloss words, as in evaluation/lexicon_baseline.py) and the test split.

Usage: python evaluation/gloss_consistency.py  ->  results/evaluation/gloss_consistency.csv
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lexicon_baseline as lx  # noqa: E402
from metrics import morphemes, normalize  # noqa: E402

pd, ROOT = lx.pd, lx.ROOT


def stats(lang: str) -> dict:
    train, test = lx.load(lang, "train"), lx.load(lang, "test")
    gloss_of, translit_of = defaultdict(Counter), defaultdict(Counter)
    aligned_rows, words, morphs, in_words = 0, 0, 0, 0
    for r in train:
        ws, gs = lx.input_words(r.get("text") or ""), lx.gloss_words(lang, r.get("glosses") or "")
        ts = (r.get("transcription") or "").split()
        in_words += len(ws)
        if not ws or len(ws) != len(gs):
            continue
        aligned_rows += 1
        for i, (w, g) in enumerate(zip(ws, gs)):
            gloss_of[w][g] += 1
            words += 1
            morphs += len([m for m in morphemes(normalize(g))])
            if len(ts) == len(ws):
                translit_of[w][ts[i].casefold()] += 1
    repeated = {w: c for w, c in gloss_of.items() if sum(c.values()) >= 2}
    rep_tokens = sum(sum(c.values()) for c in repeated.values())
    majority = sum(c.most_common(1)[0][1] for c in repeated.values())
    t_rep = {w: c for w, c in translit_of.items() if sum(c.values()) >= 2}
    test_tokens = test_seen = test_ambiguous = 0
    for r in test:
        ws, gs = lx.input_words(r.get("text") or ""), lx.gloss_words(lang, r.get("glosses") or "")
        if not ws or len(ws) != len(gs):
            continue
        for w in ws:
            test_tokens += 1
            test_seen += w in gloss_of
            test_ambiguous += w in gloss_of and len(gloss_of[w]) > 1
    return {
        "language": lang,
        "train_rows": len(train),
        "train_rows_aligned_to_input": aligned_rows,
        "train_input_words": in_words,
        "words_per_sentence": in_words / len(train),
        "morphemes_per_word": morphs / max(1, words),
        "word_types": len(gloss_of),
        "type_token_ratio": len(gloss_of) / max(1, words),
        "share_of_word_tokens_with_the_majority_gloss": majority / max(1, rep_tokens),
        "share_of_repeated_word_types_with_more_than_one_gloss": sum(len(c) > 1 for c in repeated.values())
        / max(1, len(repeated)),
        "mean_glosses_per_repeated_word_type": sum(len(c) for c in repeated.values()) / max(1, len(repeated)),
        "share_of_word_tokens_with_the_majority_transliteration": sum(c.most_common(1)[0][1] for c in t_rep.values())
        / max(1, sum(sum(c.values()) for c in t_rep.values())),
        "test_words_seen_in_training": test_seen / max(1, test_tokens),
        "test_words_seen_with_more_than_one_gloss": test_ambiguous / max(1, test_tokens),
    }


def main():
    out = pd.DataFrame([stats(lang) for lang in lx.LANGS])
    path = ROOT / "results/evaluation/gloss_consistency.csv"
    out.to_csv(path, index=False, float_format="%.4f")
    print(out.set_index("language").T.round(3).to_string())
    print("Wrote", path.relative_to(ROOT))
    return out


if __name__ == "__main__":
    main()

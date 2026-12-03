"""Hand-checked cases for evaluation/lexicon_baseline.py (no data download): python evaluation/test_lexicon.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lexicon_baseline as lx  # noqa: E402


def test_key_normalization():
    assert lx.key("Bilq’isdis,") == "bilq'isdis"
    assert lx.key("DÄX.") == "däx"
    assert lx.input_words("  mi  däx ,  nexa! ") == ["mi", "däx", "nexa"]


def test_build_uses_aligned_rows_and_most_frequent_gloss():
    rows = [{"text": "a b", "glosses": "x-PL y"},
            {"text": "a c", "glosses": "x-PL z"},
            {"text": "a", "glosses": "w"},          # aligned: a -> w once (x-PL twice wins)
            {"text": "b c d", "glosses": "only two"}]  # not aligned: ignored
    lex, aligned = lx.build(rows, "tsez")
    assert aligned == 3
    assert lex == {"a": "x-PL", "b": "y", "c": "z"}


def test_tie_keeps_the_first_gloss_seen():
    lex, _ = lx.build([{"text": "a", "glosses": "first"}, {"text": "a", "glosses": "second"}], "tsez")
    assert lex["a"] == "first"


def test_jejueo_detached_affixes_are_joined_before_pairing():
    # Jejueo writes "goat -ADD"; joined that is one gloss word, paired with one input word
    lex, aligned = lx.build([{"text": "양두 잇구", "glosses": "goat -ADD EXIST -CVB"}], "jejueo")
    assert aligned == 1 and lex == {"양두": "goat-ADD", "잇구": "EXIST-CVB"}


def test_dictionary_and_hybrid_gloss():
    lex = {"a": "x-PL", "c": "z"}
    assert lx.dictionary_gloss(lex, "a b c") == "x-PL ? z"
    # unseen "b" takes the model's word at the same position; the model's other words are ignored
    assert lx.hybrid_gloss(lex, "a b c", ["m1", "m2", "m3", "m4"]) == "x-PL m2 z"
    # model gloss shorter than the input: "?"
    assert lx.hybrid_gloss(lex, "a b c d", ["m1"]) == "x-PL ? z ?"
    assert lx.coverage(lex, ["a b", "c"]) == 2 / 3


def test_hybrid_scores_at_least_the_dictionary_on_a_toy_case():
    import pandas as pd
    lex = {"a": "x"}
    d = pd.DataFrame({"gold_gloss": ["x y"], "gold_transliteration": ["a b"], "pred_transliteration": ["a b"],
                      "parse_status": ["ok"], "truncated": ["False"]})
    d["pred_gloss"] = [lx.dictionary_gloss(lex, "a b")]
    dic = lx.score("tsez", d)["gloss_morpheme_accuracy"]
    d["pred_gloss"] = [lx.hybrid_gloss(lex, "a b", ["q", "y"])]
    hyb = lx.score("tsez", d)["gloss_morpheme_accuracy"]
    assert dic == 0.5 and hyb == 1.0


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

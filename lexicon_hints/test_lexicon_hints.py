"""CPU checks of lexicon_hints/lexicon_hints.py (no Bolmo weights): python lexicon_hints/test_lexicon_hints.py"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lexicon_hints as lh  # noqa: E402

lb, af, rz = lh.lb, lh.af, lh.rz
A = {lang: lb.train_prompt(lang, "all_in_one", "line", 3, "retrieved")[0] for lang in lh.LANGS}
D = {(lang, h): lh.data(lang, h) for lang in lh.LANGS for h in (False, True)}


def test_settings_differ_from_a_only_in_scope_hints_and_length():
    for lang in lh.LANGS:
        a = lb.run_settings(lb.load_config(), "3shot", "all_in_one", lang, None, "line")
        for scope, hints, tag in (("all-linear", False, "_alllinear"), ("all-linear", True, "_alllinear_hints"),
                                  ("qv", True, "_hints")):
            s = lh.settings(lang, scope, hints)
            assert {k: v for k, v in s["training"].items() if k != "max_seq_bytes"} == \
                   {k: v for k, v in a["training"].items() if k != "max_seq_bytes"}
            assert {k: v for k, v in s["adapter"].items() if k != "target_modules_regex"} == \
                   {k: v for k, v in a["adapter"].items() if k != "target_modules_regex"}
            assert s["adapter"]["target_modules_regex"] == lh.SCOPES[scope] and s["training"]["max_seq_bytes"] == 6656
            assert s["run_id"] == f"bolmo-1b_{lang}_all_in_one_r16_lr2e-4_train3shotret{tag}_s42"
    try:
        lh.settings("tsez", "qv", False)
    except SystemExit:
        pass
    else:
        raise AssertionError("q/v without hints is A")


def test_all_linear_scope_matches_the_capacity_test():
    sys.path.insert(0, str(lh.ROOT / "capacity"))
    import capacity_test as ct
    assert lh.SCOPES == ct.SCOPES


def test_same_training_rows_as_a_and_nothing_left_out():
    max_a = lb.load_config()["runs"]["3shot"]["max_seq_bytes"]
    for lang, n in (("tsez", 3546), ("jejueo", 686)):  # A's n_train_examples
        a_ex, _ = lb.prepare_examples(D[(lang, False)]["rows"], "all_in_one", A[lang], max_a, "line")
        for h in (False, True):
            d = D[(lang, h)]
            assert [e["row_id"] for e in d["train_ex"]] == [e["row_id"] for e in a_ex] and len(d["train_ex"]) == n
            assert not d["train_report"]["dropped_too_long"] and not d["dev_report"]["dropped_too_long"]
            assert [e["target"] for e in d["train_ex"]] == [e["target"] for e in a_ex]


def test_prompts_equal_a_except_the_words_block():
    for lang in lh.LANGS:
        rows = lb._rows(lang, "train", 30) + lb._rows(lang, "test", 30)
        e1, e2 = D[(lang, False)]["prompt"], D[(lang, True)]["prompt"]
        for r in rows:
            assert e1(r) == A[lang](r)
            p2 = e2(r)
            assert [e["id"] for e in e2.examples(r)] == [e["id"] for e in A[lang].examples(r)]
            head, block = A[lang](r)[: -len("Transliteration:")], p2[len(A[lang](r)) - len("Transliteration:"):]
            assert p2.startswith(head) and p2.endswith("\nTransliteration:")
            assert block.startswith(af.HINTS_HEADER)
            assert len(block.strip().split("\n")) == 1 + len(af.input_words(r["text"])) + 1


def test_a_training_row_never_sees_its_own_analysis():
    h = D[("tsez", True)]["prompt"].hints
    rows = [r for r in lb._rows("tsez", "train", None) if af.aligned_row(r, False)]
    only = []  # words that occur in exactly one training row: their hint must be "not in the training data"
    from collections import Counter
    n = Counter(af.key(w) for r in rows for w in set(af.input_words(r["text"])))
    for r in rows[:400]:
        for w in af.input_words(r["text"]):
            if n[af.key(w)] == 1:
                only.append((w, h.candidates(w, r)))
    assert only and all(c == [] for _, c in only)


def test_test_rows_see_all_training_analyses():
    h = D[("tsez", True)]["prompt"].hints
    r = lb._rows("tsez", "test", 1)[0]
    words = af.input_words(r["text"])
    assert any(h.candidates(w, r) for w in words)
    assert re.search(r"\(\d+x\)", h.block(r))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

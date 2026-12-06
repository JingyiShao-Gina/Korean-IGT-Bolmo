"""CPU checks of lexicon_hints/lexicon_hints.py (no Bolmo weights): python lexicon_hints/test_lexicon_hints.py"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lexicon_hints as lh  # noqa: E402

lb, af, rz = lh.lb, lh.af, lh.rz
A = {lang: lb.train_prompt(lang, "all_in_one", "line", 3, "retrieved")[0] for lang in lh.HINT_LANGS}
D = {(lang, h): lh.data(lang, h) for lang in lh.HINT_LANGS for h in (False, True)}


def test_settings_differ_from_a_only_in_scope_hints_and_length():
    for lang in lh.HINT_LANGS:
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
    for lang in lh.HINT_LANGS:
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


def test_seed_ainu_and_input_options():
    import unicodedata
    assert lh.settings("tsez", "all-linear", True, 43)["run_id"] == \
        "bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_s43"
    assert lh.settings("tsez", "all-linear", True, 43)["training"]["seed"] == 43
    assert lh.settings("tsez", "all-linear", True, None, "latin")["run_id"].endswith("_alllinear_hints_latin_s42")
    assert lh.settings("jejueo", "all-linear", True, None, "jamo")["run_id"].endswith("_alllinear_hints_jamo_s42")
    assert lh.settings("ainu", "all-linear", False)["run_id"] == "bolmo-1b_ainu_all_in_one_r16_lr2e-4_train3shotret_alllinear_s42"
    for bad in (("ainu", "all-linear", True), ("tsez", "all-linear", True, None, "jamo")):
        try:
            lh.settings(*bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(bad)
    assert lh.hangul_jamo("우린 Межи") == unicodedata.normalize("NFD", "우린") + " Межи"


def test_form_prompt_is_a_with_only_the_input_field_changed():
    import unicodedata
    for lang in ("tsez", "jejueo"):
        rows = lb._rows(lang, "train", 20) + lb._rows(lang, "test", 20)
        native = lh.FormPrompt(lang, False, "native")  # sanity: the class reproduces A's prompt exactly
        for r in rows:
            assert native(r) == A[lang](r)
        lat = lh.FormPrompt(lang, True, "latin")
        for r in rows:
            p = lat(r)
            assert [e["id"] for e in lat.examples(r)] == [e["id"] for e in A[lang].examples(r)]
            assert rz._one_line(r["transcription"]) in p and rz._one_line(r["text"]) not in p
            words = p.split(af.HINTS_HEADER)[1].split("\nTransliteration:")[0]
            assert [ln.split(". ", 1)[1].split(": ", 1)[0] for ln in words.strip().split("\n")] == \
                af.input_words(r["transcription"])  # the words block lists the Latin words
    jam = lh.FormPrompt("jejueo", True, "jamo")
    nat = D[("jejueo", True)]["prompt"]
    for r in lb._rows("jejueo", "train", 20) + lb._rows("jejueo", "test", 20):
        p = jam(r)
        assert not any("\uac00" <= ch <= "\ud7a3" for ch in p)        # no precomposed syllable left
        assert unicodedata.normalize("NFC", p) == nat(r)                # same prompt, analyses and examples


def test_latin_and_jamo_train_on_a_rows_and_nothing_left_out():
    for lang, form, n in (("tsez", "latin", 3546), ("jejueo", "jamo", 686)):
        d = lh.data(lang, True, False, form)
        assert len(d["train_ex"]) == n and not d["train_report"]["dropped_too_long"]
        assert [e["target"] for e in d["train_ex"]] == [e["target"] for e in D[(lang, True)]["train_ex"]]


def test_words_answer_same_rows_and_prompts_as_e2_except_the_answer():
    s = lh.settings("tsez", "all-linear", True, answer="words")
    assert s["run_id"] == "bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_aligned-tsez_s42"
    assert s["training"]["max_seq_bytes"] == lh.WORDS_MAX_SEQ_BYTES and s["answer"] == "words"
    for bad in (("ainu", "all-linear", False), ("tsez", "all-linear", True, None, "latin")):
        try:
            lh.settings(*bad, answer="words")
        except SystemExit:
            continue
        raise AssertionError(bad)
    d, e2 = lh.data("tsez", True, answer="words"), D[("tsez", True)]
    assert not d["train_report"]["dropped_too_long"] and not d["dev_report"]["dropped_too_long"]
    assert sorted(str(e["row_id"]) for e in d["train_ex"]) == sorted(str(e["row_id"]) for e in e2["train_ex"])
    by_id = {str(e["row_id"]): e for e in e2["train_ex"]}
    n_words = 0
    for e in d["train_ex"]:
        ref = by_id[str(e["row_id"])]
        if e["target"].startswith("\n1. "):  # word-by-word: E2's prompt with the word-by-word instruction
            n_words += 1
            assert e["prompt"] == ref["prompt"].replace(af.wf.ANSWER_LINES, af.ANSWER_ALIGNED)
        else:  # rows that cannot be written word by word: exactly E2's example
            assert (e["prompt"], e["target"]) == (ref["prompt"], ref["target"])
    assert n_words == d["aligned_report"]["train_aligned_examples"] > 3000


def test_words_output_is_scored_as_one_gloss_line():
    import tempfile
    sys.path.insert(0, str(lh.ROOT / "evaluation"))
    import lexicon_baseline as lx
    rows = [r for r in lb._rows("tsez", "test", 40) if af.aligned_row(r, False)][:10]
    name = lb.prediction_name(lh.settings("tsez", "all-linear", True, answer="words")["run_id"],
                              "loss-selected", 665, 3, "test")
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / name
        lx.pd.DataFrame([{**rz._gold(r), "pred_transliteration": "", "pred_gloss": "", "parse_status": "",
                          "truncated": False, "raw_output": af.target(r, False) + "\n\nTranslation: x",
                          "n_new_tokens": 0} for r in rows]).to_csv(f, index=False)
        d = lx.stopped("tsez", "all_in_one", f)
    assert lx.score("tsez", d)["gloss_morpheme_accuracy"] == 1.0


def test_similar_hints_change_only_the_unseen_word_lines():
    assert lh.settings("jejueo", "all-linear", True, similar=True)["run_id"] == \
        "bolmo-1b_jejueo_all_in_one_r16_lr2e-4_train3shotret_alllinear_hints_similar_s42"
    try:
        lh.settings("jejueo", "all-linear", False, similar=True)
    except SystemExit:
        pass
    else:
        raise AssertionError("--similar needs --hints")
    for lang in ("tsez", "jejueo"):
        d, e2 = lh.data(lang, True, similar=True), D[(lang, True)]
        assert lh.af.Hints is not lh.SimilarHints and isinstance(d["prompt"].hints, lh.SimilarHints)
        assert not d["train_report"]["dropped_too_long"] and not d["dev_report"]["dropped_too_long"]
        assert [e["row_id"] for e in d["train_ex"]] == [e["row_id"] for e in e2["train_ex"]]
        assert [e["target"] for e in d["train_ex"]] == [e["target"] for e in e2["train_ex"]]
        n_sim = 0
        for e, f in zip(d["train_ex"], e2["train_ex"]):
            a, b = e["prompt"].split("\n"), f["prompt"].split("\n")
            assert len(a) == len(b)
            for x, y in zip(a, b):
                if x != y:  # only an unseen word's line, extended by its similar words
                    assert y.endswith(af.NOT_SEEN) and x.startswith(y + " similar: ")
                    n_sim += 1
        assert n_sim > 100


def test_similar_words_respect_the_leave_out():
    h = lh.data("jejueo", True, similar=True)["prompt"].hints
    rows = [r for r in lb._rows("jejueo", "train", None)][:300]
    for r in rows:
        for w in af.input_words(r["text"]):
            if not h.candidates(w, r):
                for k, t, g in h.similar(w, r):
                    assert h.candidates(k, r) and k != af.key(w)  # a neighbour has analyses outside the row's group


def test_words_generation_continues_the_prefix():
    k, P = lh.WORDS_KIND, lh.WORDS_PREFIX
    assert not rz.is_complete(k, "") and not rz.is_complete(k, " Meži = you.PL") and not rz.is_complete(k, " Meži = you.PL\n")
    assert not rz.is_complete(k, " Meži = you.PL\n2. di = me\n")
    assert rz.is_complete(k, " Meži = you.PL\n2. di = me\n\n") and rz.is_complete(k, " Meži = you.PL\nTranslation: x\n")
    assert af.parse_aligned(P + " Meži = you.PL\n2. di = me\n\n") == ("Meži di", "you.PL me", "ok")
    assert rz.is_complete("aligned", "\n1. a = b\n2. c = d\n\n") and not rz.is_complete("all_in_one", " a b")
    r = [r for r in lb._rows("tsez", "test", 20) if af.aligned_row(r, False)][0]
    assert af.target(r, False).startswith(P + " ")  # the trained answer continues the prefix with a space


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

"""CPU-only checks of the input-aligned format with word hints (no model, no GPU, no download):
    python multilingual/test_aligned.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_multilingual as ml  # noqa: E402

af, lb = ml.af, ml.lb
cfg = lb.load_config()
LANGS = ["ainu", "tsez", "jejueo"]


def row(i, text, translit, gloss, rid=None):
    return {"id": rid or f"r{i}", "text": text, "translation": f"translation {i}", "transcription": translit,
            "glosses": gloss}


TRAIN = [row(0, "Аба ди, бижан.", "aba di bižan", "mother me III-lead"),
         row(1, "ди бижан", "di bižan", "I.ERG III-lead"),
         row(2, "ди", "di", "me"),
         row(3, "ди мец", "di", "me")]  # not aligned (2 input words, 1 transliteration word)


def test_words_and_alignment():
    assert af.input_words("Аба ди, бижан . —") == ["Аба", "ди,", "бижан"]
    assert af.key("ди,") == "ди"
    assert [af.aligned_row(r, False) for r in TRAIN] == [True, True, True, False]
    # Jejueo: detached affixes are joined before counting
    assert af.aligned_row(row(9, "양두 잇구", "jaŋtu isʰku", "goat -ADD EXIST -CVB"), True)


def test_hints_leave_out_the_row_itself():
    h = af.Hints(TRAIN, False)
    # test row: all training rows; "me" (2x) before "I.ERG" (1x)
    assert h.candidates("ди", {"id": "test-1", "text": "ди"}) == [("di", "me", 2), ("di", "I.ERG", 1)]
    # training row r2 does not see itself; the tie (1x each) is broken alphabetically
    assert h.candidates("ди", TRAIN[2]) == [("di", "I.ERG", 1), ("di", "me", 1)]
    assert h.candidates("Аба", TRAIN[0]) == []
    assert h.candidates("мец", {"id": "test-1", "text": "мец"}) == []  # r3 is not aligned, so it gives no hints


def test_hint_forms_merge_case_and_punctuation():
    h = af.Hints([row(0, "Ми", "Mi,", "you"), row(1, "ми", "mi", "you")], False)
    assert h.candidates("ми", {"id": "test", "text": "ми"}) == [("mi", "you", 2)]
    assert af.hint_form("q’ˤuyzix.") == "q’ˤuyzix" and af.hint_form("=an") == "=an" and af.hint_form("...") == "..."


def test_a_dev_row_with_a_training_rows_id_is_not_treated_as_training():
    h = af.Hints(TRAIN, False)
    dev_row = {"id": "r2", "text": "ди бижан мец"}  # Tsez reuses ids across splits; the text differs
    assert h.candidates("ди", dev_row) == [("di", "me", 2), ("di", "I.ERG", 1)]  # all training rows
    assert h.candidates("ди", TRAIN[2]) == [("di", "I.ERG", 1), ("di", "me", 1)]  # the real training row r2


def test_hints_leave_out_the_whole_recording_for_doreco_ids():
    rows = [row(0, "난", "nan", "1SG-TOP", "DoReCo_doreco_jeju1234_jeju0045_0001"),
            row(1, "난", "nan", "1SG-TOP", "DoReCo_doreco_jeju1234_jeju0045_0002"),
            row(2, "난", "nan", "I-TOP", "DoReCo_doreco_jeju1234_jeju0099_0001")]
    h = af.Hints(rows, False)
    assert af.group_of(rows[0]["id"]) == "DoReCo_doreco_jeju1234_jeju0045"
    assert h.candidates("난", rows[0]) == [("nan", "I-TOP", 1)]  # same recording left out
    assert h.candidates("난", {"id": "DoReCo_doreco_jeju1234_jeju0500_0001", "text": "난"})[0] == ("nan", "1SG-TOP", 2)


def test_block_prompt_and_target():
    h = af.Hints(TRAIN, False)
    r = row(5, "ди мец.", "di mec", "me II-other")
    assert h.block(r) == ("Words (with their analyses in the training data, most frequent first):\n"
                          "1. ди: di = me (2x); di = I.ERG (1x)\n"
                          "2. мец.: (not in the training data)")
    template = lb.load_templates("tsez", "line")["all_in_one"]
    t = af.aligned_instructions(template)
    assert lb.wf.ANSWER_LINES not in t and af.ANSWER_ALIGNED in t
    base = lb.prompt_fn({"all_in_one": t}, "all_in_one", "Tsez")
    p = af.AlignedPrompt(base, h)(r)
    assert p.endswith(h.block(r) + "\nTransliteration:") and p.count("Transliteration:") >= 1
    assert af.target(r, False) == "\n1. di = me\n2. mec = II-other"


def test_parse_round_trip_and_equals_signs():
    tgt = "\n1. i= = 4.A=see\n2. resu = raise\n3. =an = =4.S"
    assert af.parse_aligned(tgt) == ("i= resu =an", "4.A=see raise =4.S", "ok")
    # a line without ' = ' keeps its position with an empty gloss; numbering out of order ends the answer
    assert af.parse_aligned("\n1. di\n2. mec = other\n4. x = y") == ("di mec", "_ other", "ok")
    assert af.parse_aligned("Gloss: something") == ("", "", "empty_gloss")


def test_stop_rule():
    assert not af.aligned_complete("\n1. di = me\n2. mec = oth")      # line 2 not finished
    assert not af.aligned_complete("\n1. di = me\n2. mec = other\n")  # could continue with 3.
    assert af.aligned_complete("\n1. di = me\n2. mec = other\n\n")    # blank line after the answer
    assert af.aligned_complete("\n1. di = me\n1. di = me\n")          # number out of order (a loop)
    assert lb.rz.is_complete(af.KIND, "\n1. di = me\nGloss:\n")       # registered with rz.is_complete


def test_run_settings_and_files_are_recognised():
    s = ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS), None, 1.0, shots=3, aligned=["tsez", "jejueo"])
    assert s["run_id"] == "bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_train3shotret_aligned-tsez-jejueo_s42"
    assert s["training"]["max_seq_bytes"] == 6144 and s["aligned"] == ["tsez", "jejueo"]
    plain = ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS), None, 1.0, shots=3)
    assert plain["aligned"] == [] and plain["training"]["max_seq_bytes"] == 4096 and "_aligned" not in plain["run_id"]
    for bad in (["korean"], ["tsez", "tsez"]):
        try:
            ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS), None, 1.0, shots=3, aligned=bad)
        except SystemExit:
            continue
        raise AssertionError(f"accepted --aligned {bad}")
    sys.path.insert(0, str(ml.ROOT / "evaluation"))
    import rescore_loop_stop as rs
    name = lambda lang: lb.prediction_name(ml.lang_run_id(s, lang), "loss-selected", 9, 3, "test")  # noqa: E731
    assert rs.answer_format(Path(name("tsez"))) == "aligned" and rs.answer_format(Path(name("jejueo"))) == "aligned"
    assert rs.answer_format(Path(name("ainu"))) == "line"
    assert rs.stop_kind("all_in_one", "aligned") == af.KIND
    assert rs.parse("all_in_one", "\n1. di = me\n", "aligned") == ("di", "me", "ok")


FAKE = {"train": [row(i, f"ди мец{i}", f"di mec{i}", f"me other{i}", f"tr{i}") for i in range(6)]
                  + [row(9, "ди мец9 ва", "di", "me", "tr9")],          # not aligned: 3 input words, 1 translit word
        "dev": [row(20, "ди мец1", "di mec1", "me other1", "dv0")],
        "test": [row(30, "мец2 ди", "mec2 di", "other2 me", "te0")]}


def with_fake_data(fn):
    def wrapped():
        real_rows, real_pool = lb._rows, lb.example_pool
        lb._rows = lambda lang, split, limit: FAKE[split][:limit] if limit else list(FAKE[split])
        lb.example_pool = lambda lang: list(FAKE["train"][:6])
        try:
            fn()
        finally:
            lb._rows, lb.example_pool = real_rows, real_pool
    wrapped.__name__ = fn.__name__
    return wrapped


@with_fake_data
def test_b_c_d_prompts_and_targets():
    """B: aligned answer + plain numbered words; C: line answer + hints; D: aligned answer + hints, and the rows
    that cannot be aligned keep the line answer WITH hints (C-style)."""
    B = ml.language_data("tsez", 6144, False, shots=3, drop_dev_test_text=True, aligned=True, hints=False)
    C = ml.language_data("tsez", 6144, False, shots=3, drop_dev_test_text=True, aligned=False, hints=True)
    D = ml.language_data("tsez", 6144, False, shots=3, drop_dev_test_text=True, aligned=True, hints=True)
    is_al = lambda ex: ex["target"].startswith("\n1. ")  # noqa: E731
    # C: every row in the line format, every prompt with the hints block, answer instruction unchanged
    assert not any(is_al(e) for e in C["train_ex"]) and C["fmt"] == "line"
    assert all(af.HINTS_HEADER in e["prompt"] and lb.wf.ANSWER_LINES in e["prompt"] for e in C["train_ex"])
    for X, hinted in ((B, False), (D, True)):
        al = [e for e in X["train_ex"] if is_al(e)]
        line = [e for e in X["train_ex"] if not is_al(e)]
        assert X["fmt"] == af.KIND and len(al) >= 1 and [e["row_id"] for e in line] == ["tr9"]
        for e in al:
            assert af.ANSWER_ALIGNED in e["prompt"] and (af.HINTS_HEADER in e["prompt"]) == hinted
            assert hinted or "\nWords:\n1. ди\n2. мец" in e["prompt"]
        assert (af.HINTS_HEADER in line[0]["prompt"]) == hinted and lb.wf.ANSWER_LINES in line[0]["prompt"]
    # no leakage. tr1 has the dev text "ди мец1", so it is out of training and of every hint: 5 aligned rows
    # remain (tr0, tr2-tr5). tr0 does not see itself (ди 4x; мец0 occurs only in tr0, so no hint); the test row
    # sees all 5 rows (ди 5x)
    p0 = next(e["prompt"] for e in D["train_ex"] if e["row_id"] == "tr0")
    assert "1. ди: di = me (4x)" in p0 and "2. мец0: (not in the training data)" in p0
    assert "tr1" not in {e["row_id"] for e in D["train_ex"]}
    t = D["prompt"](FAKE["test"][0])
    assert "1. мец2: mec2 = other2 (1x)" in t and "2. ди: di = me (5x)" in t
    assert "mec1" not in D["prompt"](FAKE["dev"][0]).split("Words")[-1]  # the dev text's own analysis is hidden


@with_fake_data
def test_settings_tags_and_training_sample():
    up = ml.parse_upsample(None, LANGS)
    C = ml.run_settings(cfg, LANGS, up, None, 1.0, shots=3, hints=["tsez", "jejueo"])
    D = ml.run_settings(cfg, LANGS, up, None, 1.0, shots=3, aligned=["tsez", "jejueo"], hints=["tsez", "jejueo"])
    assert C["run_id"].endswith("_train3shotret_hints-tsez-jejueo_s42") and C["training"]["max_seq_bytes"] == 6144
    assert D["run_id"].endswith("_train3shotret_hints-tsez-jejueo_aligned-tsez-jejueo_s42")
    sys.path.insert(0, str(ml.ROOT / "evaluation"))
    import rescore_loop_stop as rs
    name = lambda s, lang: lb.prediction_name(ml.lang_run_id(s, lang), "loss-selected", 9, 3, "test")  # noqa: E731
    assert rs.answer_format(Path(name(C, "tsez"))) == "line"  # hints only: line answers
    assert rs.answer_format(Path(name(D, "tsez"))) == "aligned"
    A = ml.run_settings(cfg, LANGS, up, None, 1.0, shots=3)
    rows = ml.training_sample(A, "tsez", 3)
    assert len(rows) == 3 and rows == ml.training_sample(A, "tsez", 3)  # seeded
    assert {r["id"] for r in rows} <= {r["id"] for r in FAKE["train"]}
    # with --aligned only rows trained in the aligned format are sampled
    assert "tr9" not in {r["id"] for r in ml.training_sample(D, "tsez", 7)}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

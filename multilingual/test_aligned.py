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
    assert h.candidates("ди", "test-1") == [("di", "me", 2), ("di", "I.ERG", 1)]
    # training row r2 does not see itself
    assert h.candidates("ди", "r2") == [("di", "me", 1), ("di", "I.ERG", 1)]
    assert h.candidates("Аба", "r0") == []
    assert h.candidates("мец", "test-1") == []  # r3 is not aligned, so it gives no hints


def test_hint_forms_merge_case_and_punctuation():
    h = af.Hints([row(0, "Ми", "Mi,", "you"), row(1, "ми", "mi", "you")], False)
    assert h.candidates("ми", "test") == [("mi", "you", 2)]
    assert af.hint_form("q’ˤuyzix.") == "q’ˤuyzix" and af.hint_form("=an") == "=an" and af.hint_form("...") == "..."


def test_hints_leave_out_the_whole_recording_for_doreco_ids():
    rows = [row(0, "난", "nan", "1SG-TOP", "DoReCo_doreco_jeju1234_jeju0045_0001"),
            row(1, "난", "nan", "1SG-TOP", "DoReCo_doreco_jeju1234_jeju0045_0002"),
            row(2, "난", "nan", "I-TOP", "DoReCo_doreco_jeju1234_jeju0099_0001")]
    h = af.Hints(rows, False)
    assert af.group_of(rows[0]["id"]) == "DoReCo_doreco_jeju1234_jeju0045"
    assert h.candidates("난", rows[0]["id"]) == [("nan", "I-TOP", 1)]  # same recording left out
    assert h.candidates("난", "DoReCo_doreco_jeju1234_jeju0500_0001")[0] == ("nan", "1SG-TOP", 2)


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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

"""CPU checks of input_ablation/input_ablation.py (no Bolmo weights): python input_ablation/test_input_ablation.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import input_ablation as ia  # noqa: E402

lb, rz = ia.lb, ia.rz
CYRILLIC = set("абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯӀ")
HANGUL = lambda s: any("가" <= ch <= "힣" for ch in s)  # noqa: E731
PROMPTS = {(lang, cond): ia.ConditionPrompt(lang, cond) for lang in ia.LANGS for cond in ia.CONDITIONS}
A = {lang: lb.train_prompt(lang, ia.STRATEGY, ia.FMT, 3, "retrieved")[0] for lang in ia.LANGS}


def test_settings_equal_a_except_the_run_id():
    for lang in ia.LANGS:
        a = lb.run_settings(lb.load_config(), "3shot", "all_in_one", lang, None, "line")
        for cond in ia.CONDITIONS:
            s = ia.settings(lang, cond)
            assert s["training"] == a["training"] and s["adapter"] == a["adapter"]
            assert s["baseline_run_id"] == a["run_id"] == f"bolmo-1b_{lang}_all_in_one_r16_lr2e-4_train3shotret_s42"
            assert s["run_id"] == f"bolmo-1b_{lang}_{ia.CONDITIONS[cond]['name']}_r16_lr2e-4_train3shotret_s42"
    assert a["training"]["num_train_epochs"] == 3 and a["training"]["lr_scheduler_type"] == "linear"


def test_same_examples_as_a_and_only_the_shown_fields_differ():
    for lang in ia.LANGS:
        rows = lb._rows(lang, "train", 40) + lb._rows(lang, "test", 20)
        for r in rows:
            ids_a = [e["id"] for e in A[lang].examples(r)]
            b, c = PROMPTS[(lang, "B")], PROMPTS[(lang, "C")]
            assert [e["id"] for e in b.examples(r)] == [e["id"] for e in c.examples(r)] == ids_a
            pb, pc, pa = b(r), c(r), A[lang](r)
            assert pb.endswith("\nGloss:") and pc.endswith("\nGloss:") and pa.endswith("Transliteration:")
            # B shows the native script and never a transliteration; C the transliteration and never the script
            assert "Transliteration" not in pb and rz._one_line(r["text"]) in pb
            assert rz._one_line(r["transcription"]) in pc and rz._one_line(r["text"]) not in pc
            assert "Original" not in pc
            for e in b.examples(r):
                assert rz._one_line(e["transcription"]) not in pb and rz._one_line(e["glosses"]) in pb
            if lang == "tsez":
                assert not CYRILLIC & set(pc) and CYRILLIC & set(pb)
            else:
                assert not HANGUL(pc) and HANGUL(pb)
            # the sentence block has no answer: its only 'Gloss:' is the final label
            for p in (pb, pc):
                assert p.split("\n\n")[-1].count("Gloss:") == 1


def test_prompt_layout_matches_a():
    r = lb._rows("tsez", "test", 1)[0]
    pa, pb = A["tsez"](r), PROMPTS[("tsez", "B")](r)
    head = "You are a linguist specializing in interlinear glossed text (IGT).\nLanguage: Tsez\n\n"
    assert pa.startswith(head) and pb.startswith(head)
    assert len(pa.split("\n\n")) == len(pb.split("\n\n"))  # header, instructions, 3 examples, the sentence
    sent = pb.split("\n\n")[-1]
    assert sent == f"Original Tsez script: {rz._one_line(r['text'])}\nEnglish translation: " \
                   f"{rz._one_line(r['translation'])}\nGloss:"
    sent_c = PROMPTS[("tsez", "C")](r).split("\n\n")[-1]
    assert sent_c == f"Transliteration: {rz._one_line(r['transcription'])}\nEnglish translation: " \
                     f"{rz._one_line(r['translation'])}\nGloss:"


def test_target_completion_and_parse():
    r = lb._rows("tsez", "train", 1)[0]
    t = ia.target(r)
    assert t == " " + rz._one_line(r["glosses"])
    assert not rz.is_complete(ia.STOP_KIND, t) and rz.is_complete(ia.STOP_KIND, t + "\n")
    assert ia.parse(t + "\n") == (rz._one_line(r["glosses"]), "ok")
    assert ia.parse("") == ("", "empty_gloss") and ia.parse("\n\n") == ("", "empty_gloss")


def test_training_rows_are_a_rows_and_all_fit():
    max_bytes = lb.load_config()["runs"]["3shot"]["max_seq_bytes"]
    for lang, n_a in (("tsez", 3546), ("jejueo", 686)):  # A's n_train_examples (results/lora/<lang>/.../run_meta.json)
        _, rows = ia.train_rows(lang, False)
        a_ex, _ = lb.prepare_examples(rows, ia.STRATEGY, A[lang], max_bytes, ia.FMT)
        for cond in ia.CONDITIONS:
            ex, rep = ia.build_examples(rows, cond, PROMPTS[(lang, cond)], max_bytes)
            assert [e["row_id"] for e in ex] == [e["row_id"] for e in a_ex] and len(ex) == n_a
            assert not rep["dropped_too_long"] and rep["max_example_bytes"] <= max_bytes


def test_records_have_a_columns():
    rows = lb._rows("tsez", "test", 2)
    recs = ia.records(rows, [(" X-ERG go\n", 9, False), ("", 0, True)], PROMPTS[("tsez", "B")])
    a_cols = ["id", "text", "translation", "gold_transliteration", "gold_gloss", "pred_transliteration",
              "pred_gloss", "parse_status", "truncated", "raw_output", "n_new_tokens", "icl_example_ids"]
    assert list(recs[0]) == a_cols
    assert recs[0]["pred_gloss"] == "X-ERG go" and recs[1]["parse_status"] == "empty_gloss"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

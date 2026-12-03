"""CPU-only checks for the LoRA data pipeline (no model, no GPU, no download):  python lora/test_lora.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_bolmo as lb  # noqa: E402

rz = lb.rz
cfg = lb.load_config()
LANGS = ("ainu", "tsez", "jejueo")
ROW = {"id": "x1", "text": "オラウン チセ ソイ タ", "translation": "When i made it to the front of my home,",
       "transcription": "oraun cise soy ta", "glosses": "then house outside at"}
TRAIN = [{"id": f"t{i}", "text": f"ア イ ウ エ {i}", "translation": f"sentence {i}",
          "transcription": f"a i u e {i}", "glosses": f"1SG-a go-PST and NEG {i}"} for i in range(6)]


def _prompt(lang, strategy, examples=None):
    return lb.prompt_fn(lb.load_templates(lang), strategy, lb.lang_info(lang)["language_name"], examples)


def test_prompts_are_the_zero_shot_prompt_files():
    zs = lb.load_zs_config()
    for lang in LANGS:
        name = lb.lang_info(lang)["language_name"]
        T = lb.load_templates(lang)
        assert set(T) == {"all_in_one", "step_by_step"}
        for k in T:
            assert T[k] == rz.fill_language(rz.load_prompt(zs["prompts"][k]), name)
            assert "{language}" not in T[k] and f"Original {name} script:" in T[k]
    assert "Work step by step." in lb.load_templates("ainu")["step_by_step"]
    assert "Work step by step." not in lb.load_templates("ainu")["all_in_one"]


def test_target_round_trips_through_the_strategy_parser():
    for lang in LANGS:
        for strategy in lb.STRATEGIES:
            [ex] = lb.build_examples([ROW], strategy, _prompt(lang, strategy))
            assert ex["prompt"].endswith("Transliteration:") and ex["kind"] == strategy
            assert ex["target"] == " oraun cise soy ta\nGloss: then house outside at"
            assert lb.PARSERS[strategy](ex["target"]) == (ROW["transcription"], ROW["glosses"], "ok")
            # what a trained model generates (target + stop) is complete under the stop rule
            assert rz.is_complete("all_in_one", ex["target"] + "\n")


def test_answer_fields_are_one_line_and_unusable_rows_are_left_out():
    messy = {**ROW, "id": "m", "transcription": " oraun\ncise  soy ", "glosses": "then\nhouse"}
    [ex] = lb.build_examples([messy], "all_in_one", _prompt("ainu", "all_in_one"))
    assert ex["target"] == " oraun cise soy\nGloss: then house"
    bad = [{**ROW, "id": "a", "glosses": ""}, {**ROW, "id": "b", "transcription": None},
           {**ROW, "id": "c", "text": None}, {**ROW, "id": "d", "translation": "  "}]
    kept, rep = lb.prepare_examples([ROW] + bad, "step_by_step", _prompt("tsez", "step_by_step"), 10_000)
    assert [e["row_id"] for e in kept] == ["x1"] and rep["dropped_empty_field"] == ["a", "b", "c", "d"]
    # a missing input still gives a prompt (for dev/test generation), never a crash
    assert "Original Tsez script: \n" in _prompt("tsez", "all_in_one")({**ROW, "text": None})


def test_too_long_examples_are_left_out_and_reported():
    make = _prompt("jejueo", "all_in_one")
    [ex] = lb.build_examples([ROW], "all_in_one", make)
    n = lb.example_bytes(ex)
    assert n == len(lb.encode_example(ex["prompt"], ex["target"], bos=1, eos=1, offset=4)["ids"])
    kept, rep = lb.prepare_examples([ROW], "all_in_one", make, n)
    assert len(kept) == 1 and rep["dropped_too_long"] == []
    kept, rep = lb.prepare_examples([ROW], "all_in_one", make, n - 1)
    assert kept == [] and rep["dropped_too_long"] == ["x1"] and rep["max_example_bytes"] == n


def test_few_shot_prompt_equals_run_zero_shot():
    ex = rz.select_examples(TRAIN, 3, 42)
    for strategy in lb.STRATEGIES:
        T = lb.load_templates("ainu")
        ours = _prompt("ainu", strategy, ex)(ROW)
        theirs = rz.render(rz.add_examples(T[strategy], rz.examples_block(ex, "Ainu"), "Ainu"),
                           original_script=ROW["text"], translation=ROW["translation"])
        assert ours == theirs and ours.endswith(f"Original Ainu script: {ROW['text']}\n"
                                                f"English translation: {ROW['translation']}\nTransliteration:")
        assert ours.count("\nGloss: ") == 3
    assert _prompt("ainu", "all_in_one", [])(ROW) == _prompt("ainu", "all_in_one")(ROW)


def test_encoding_masks_prompt_and_appends_eos():
    e = lb.encode_example("ab:", " 한", bos=1, eos=1, offset=4)
    assert e["ids"] == [1, 4 + 97, 4 + 98, 4 + 58, 4 + 32, 4 + 0xED, 4 + 0x95, 4 + 0x9C, 1]
    assert e["n_prompt"] == 4 and e["n_target"] == 5
    assert len(e["ids"]) - e["n_prompt"] == e["n_target"]


def test_eval_steps_every_half_epoch():
    total, steps = lb.eval_steps(2079, 3, 16, 0.5)
    assert total == 390 and steps == [65, 130, 195, 260, 325, 390]
    total, steps = lb.eval_steps(704, 3, 16, 0.5)
    assert total == 132 and len(steps) == 6 and steps[-1] == 132
    # the Tsez runs keep their schedules (line: 3,555 examples)...
    assert lb.eval_steps(3555, 3, 16, 0.5) == (667, [111, 222, 333, 444, 555, 667])
    # ...and a total that is not a round step no longer adds a near-duplicate last checkpoint (was 664 + 665)
    assert lb.eval_steps(3544, 3, 16, 0.5) == (665, [111, 222, 332, 443, 554, 665])


def test_micro_order_is_deterministic_and_covers_each_epoch():
    a, b = lb.micro_order(10, 3, 42), lb.micro_order(10, 3, 42)
    assert a == b and len(a) == 30
    for k in range(3):
        assert sorted(a[10 * k:10 * (k + 1)]) == list(range(10))
    assert a[:10] != a[10:20]


def test_selection_rules_and_tie_break():
    m = [{"step": "65", "epoch": "0.5", "val_loss": "1.0", "val_gloss_chrfpp": "40", "val_transliteration_chrfpp": "1"},
         {"step": "130", "epoch": "1", "val_loss": "0.8", "val_gloss_chrfpp": "45", "val_transliteration_chrfpp": "1"},
         {"step": "195", "epoch": "1.5", "val_loss": "0.8", "val_gloss_chrfpp": "45", "val_transliteration_chrfpp": "1"},
         {"step": "260", "epoch": "2", "val_loss": "0.9", "val_gloss_chrfpp": "44", "val_transliteration_chrfpp": "1"}]
    sel = lb.select_checkpoints(m)
    assert sel["loss"]["step"] == "130" and sel["chrf"]["step"] == "130" and sel["same_checkpoint"]


def test_run_settings_ids_and_paths():
    s = lb.run_settings(cfg, "baseline", "step_by_step", "ainu")
    assert s["run_id"] == "bolmo-1b_ainu_step_by_step_r16_lr2e-4_s42"
    s = lb.run_settings(cfg, "r32", "all_in_one", "jejueo", seed=43)
    assert (s["adapter"]["r"], s["adapter"]["lora_alpha"], s["training"]["seed"]) == (32, 64, 43)
    assert s["run_id"] == "bolmo-1b_jejueo_all_in_one_r32_lr2e-4_s43"

    class A:
        out_root, smoke = "/x", True
    assert lb.run_path(A, cfg, s) == Path("/x/jejueo/bolmo-1b_jejueo_all_in_one_r32_lr2e-4_s43_smoke")
    assert lb.prediction_name("R", "loss-selected", 390, 3, "test") == "R_loss-selected_step390_3shot_test.csv"
    assert lb.prediction_name("R", "chrf-selected", 65, 0, "test") == "R_chrf-selected_step65_test.csv"
    for bad in (("baseline", "two_stage", "ainu"), ("baseline", "all_in_one", "korean2")):
        try:
            lb.run_settings(cfg, *bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(bad)


def test_cli_rejects_shots_outside_predict():
    try:
        lb.main(["train", "--lang", "ainu", "--strategy", "all_in_one", "--shots", "3"])
    except SystemExit as e:
        assert "only for predict" in str(e)
    else:
        raise AssertionError("--shots accepted for train")


def test_chrf_counts_empty_predictions():
    recs = [{"pred_gloss": "1SG-a go-PST", "gold_gloss": "1SG-a go-PST",
             "pred_transliteration": "", "gold_transliteration": "a i u"}]
    s = lb.chrf_scores(recs, cfg["chrf"])
    assert s["gloss_chrfpp"] == 100.0 and s["transliteration_chrfpp"] == 0.0
    assert "nc:6" in s["chrf_signature"] and "nw:2" in s["chrf_signature"]


def test_truncation_flag():
    looping = "oraun cise\nGloss: then house" + "-Q" * 600
    assert lb.is_truncated(False, looping[:1023], "all_in_one")                 # no <eos>, gloss line unfinished
    assert not lb.is_truncated(True, "oraun cise\nGloss: then house", "all_in_one")   # ended with <eos>
    assert not lb.is_truncated(False, "oraun\nGloss: then\n", "all_in_one")     # stopped: answer complete


# ---------------------------------------------------------------- --format word

WF = lb.wf


def test_word_target_round_trips_through_icl_word_parser_and_stop_rule():
    make = lb._zero_shot_prompt("tsez", "all_in_one", "word")
    [ex] = lb.build_examples([ROW], "all_in_one", make, "word")
    assert ex["prompt"].endswith("Transliteration:") and WF.ANSWER_WORDS in ex["prompt"]
    assert WF.ANSWER_LINES not in ex["prompt"]
    assert ex["target"] == (" oraun cise soy ta\nGloss:\noraun = then\ncise = house\nsoy = outside\nta = at")
    assert lb.parse_answer("all_in_one", "word", ex["target"]) == (ROW["transcription"], ROW["glosses"], "ok")
    # the generated answer (target + newline) is complete under the word stop rule, not before the last line
    assert lb.rz.is_complete(lb.stop_kind("word"), ex["target"] + "\n")
    assert not lb.rz.is_complete(lb.stop_kind("word"), ex["target"].rsplit("\n", 1)[0] + "\n")
    assert not lb.is_truncated(True, ex["target"], lb.stop_kind("word"))


def test_word_target_matches_icl_example_block():
    """LoRA's word target must be byte-identical to how run_icl.py --format word shows a solved example."""
    block = WF.examples_block([ROW], "Tsez", False)
    make = lb._zero_shot_prompt("tsez", "all_in_one", "word")
    [ex] = lb.build_examples([ROW], "all_in_one", make, "word")
    assert block.endswith("Transliteration:" + ex["target"])


def test_word_prompt_equals_icl_word_template():
    T = lb.load_templates("tsez", "word")
    expected = WF.word_instructions(lb.rz.fill_language(lb.rz.load_prompt(lb.load_zs_config()["prompts"]["all_in_one"]), "Tsez"))
    assert T["all_in_one"] == expected
    assert lb.load_templates("tsez")["all_in_one"] != expected   # line format unchanged


def test_word_format_leaves_out_unaligned_rows_and_reports_them():
    bad = {**ROW, "id": "u", "glosses": "then house outside"}            # 4 words vs 3 glosses
    make = lb._zero_shot_prompt("tsez", "all_in_one", "word")
    kept, rep = lb.prepare_examples([ROW, bad], "all_in_one", make, 10_000, "word")
    assert [e["row_id"] for e in kept] == ["x1"] and rep["dropped_not_word_aligned"] == ["u"]
    kept, rep = lb.prepare_examples([ROW, bad], "all_in_one", lb._zero_shot_prompt("tsez", "all_in_one"), 10_000)
    assert len(kept) == 2 and rep["dropped_not_word_aligned"] == []   # line format keeps both


def test_word_format_joins_detached_affixes_for_alignment():
    row = {**ROW, "glosses": "then house -LOC outside at"}             # Jejueo-style detached affix
    make = lb._zero_shot_prompt("jejueo", "all_in_one", "word")
    assert lb.build_examples([row], "all_in_one", make, "word", affixes_joined=False) == []
    [ex] = lb.build_examples([row], "all_in_one", make, "word", affixes_joined=True)
    assert "cise = house-LOC" in ex["target"]


def test_word_run_id_and_scoring_scripts_recognise_it():
    s = lb.run_settings(cfg, "baseline", "all_in_one", "tsez", fmt="word")
    assert s["run_id"] == "bolmo-1b_tsez_all_in_one_word_r16_lr2e-4_s42" and s["format"] == "word"
    assert lb.run_settings(cfg, "baseline", "all_in_one", "tsez")["run_id"] == "bolmo-1b_tsez_all_in_one_r16_lr2e-4_s42"
    sys.path.insert(0, str(lb.ROOT / "evaluation"))
    import evaluate as ev
    import rescore_loop_stop as rs
    assert ev.RUN_RE.match(s["run_id"])["fmt"] == "_word"
    name = lb.prediction_name(s["run_id"], "loss-selected", 667, 0, "test")
    assert rs.answer_format(Path(name)) == "word"
    assert rs.answer_format(Path(lb.prediction_name("bolmo-1b_tsez_all_in_one_r16_lr2e-4_s42", "loss-selected", 667, 0, "test"))) == "line"
    lora_pattern = [p for p in rs.PATTERNS if p[0].startswith("lora")][0][1]
    m = lora_pattern.search(name)
    assert m and m["word"] and m["strategy"] == "all_in_one"
    assert cfg["generation"]["max_new_bytes_word"] >= 1024


def test_ep6_run_gets_its_own_run_id_and_is_scored():
    s = lb.run_settings(cfg, "ep6", "all_in_one", "jejueo", fmt="word")
    assert s["run_id"] == "bolmo-1b_jejueo_all_in_one_word_r16_lr2e-4_ep6_s42"
    assert s["training"]["num_train_epochs"] == 6 and s["training"]["eval_every_epochs"] == 1.0
    sys.path.insert(0, str(lb.ROOT / "evaluation"))
    import evaluate as ev
    import rescore_loop_stop as rs
    assert ev.RUN_RE.match(s["run_id"])["ep"] == "6"
    name = lb.prediction_name(s["run_id"], "loss-selected", 242, 0, "test")
    assert rs.answer_format(Path(name)) == "word"
    glob, pattern, label = [p for p in rs.PATTERNS if p[0].startswith("lora")][0]
    assert label(pattern.search(name)) == "LoRA r16 lr2e-4, 6 epochs, word-by-word"

def test_3shot_run_settings_and_run_id():
    for lang in LANGS:
        for run, tag, selection in (("3shot", "_train3shotret", "retrieved"), ("3shot_fixed", "_train3shot", "fixed")):
            s = lb.run_settings(cfg, run, "all_in_one", lang)
            assert s["run_id"] == f"bolmo-1b_{lang}_all_in_one_r16_lr2e-4{tag}_s42"
            t = s["training"]
            assert (t["train_shots"], t["train_example_selection"], t["max_seq_bytes"]) == (3, selection, 4096)
            assert (t["num_train_epochs"], t["eval_every_epochs"]) == (3, 0.5)
            assert s["adapter"]["r"] == 16 and t["learning_rate"] == 2e-4 and t["seed"] == 42
        # the zero-shot runs keep their run ids, settings and folders
        b = lb.run_settings(cfg, "baseline", "all_in_one", lang)
        assert b["run_id"] == f"bolmo-1b_{lang}_all_in_one_r16_lr2e-4_s42"
        assert (b["training"]["train_shots"], b["training"]["max_seq_bytes"]) == (0, 2048)
    assert lb.run_settings(cfg, "ep6", "all_in_one", "jejueo", fmt="word")["training"]["train_shots"] == 0
    # 6 checkpoints, as in the baseline (Tsez: 3,557 rows -> same schedule as the zero-shot run)
    total, steps = lb.eval_steps(3557 - 3, 3, 16, 0.5)
    assert len(steps) == 6 and steps[-1] == total
    # fixed examples stay line-format only; retrieved examples (--run 3shot) also work word by word
    try:
        lb.run_settings(cfg, "3shot_fixed", "all_in_one", "tsez", fmt="word")
    except SystemExit as e:
        assert "word" in str(e)
    else:
        raise AssertionError("3shot_fixed accepted with --format word")


def test_fixed_3shot_training_prompt_equals_predict_prompt_and_leaves_out_example_rows():
    for lang in LANGS:
        name = lb.lang_info(lang)["language_name"]
        for strategy in lb.STRATEGIES:
            zero, ex0 = lb.train_prompt(lang, strategy, "line", 0)
            assert ex0 == [] and zero(ROW) == _prompt(lang, strategy)(ROW)
            make, ex = lb.train_prompt(lang, strategy, "line", 3, "fixed")
            fixed = lb.few_shot_examples(lang, 3)
            assert [e["id"] for e in ex] == [e["id"] for e in fixed]
            # the training prompt is exactly what `predict --shots 3` sends (and the 3-shot baseline)
            assert make(ROW) == _prompt(lang, strategy, fixed)(ROW)
            p = make(ROW)
            assert p.endswith("Transliteration:") and p.count(f"Original {name} script:") == 4
            assert p.rstrip().endswith(f"Original {name} script: {ROW['text']}\nEnglish translation: "
                                       f"{ROW['translation']}\nTransliteration:")
            for e in fixed:
                assert rz._one_line(e["glosses"]) in p
            [t] = lb.build_examples([ROW], strategy, make)
            assert t["target"] == " oraun cise soy ta\nGloss: then house outside at"
        train = lb._rows(lang, "train", None)
        kept = lb.without_example_rows(train, ex)
        assert len(kept) == len(train) - 3 and not {e["id"] for e in ex} & {r["id"] for r in kept}
        # with max_seq_bytes 4096 no training row is too long
        _, rep = lb.prepare_examples(kept, "step_by_step", lb.train_prompt(lang, "step_by_step", "line", 3, "fixed")[0], 4096)
        assert rep["dropped_too_long"] == [], (lang, len(rep["dropped_too_long"]))


def test_3shot_runs_are_scored_with_the_right_labels():
    sys.path.insert(0, str(lb.ROOT / "evaluation"))
    import evaluate as ev
    import rescore_loop_stop as rs
    assert ev.RUN_RE.match("bolmo-1b_tsez_all_in_one_r16_lr2e-4_s42")["train_shots"] is None
    glob, pattern, label = [p for p in rs.PATTERNS if p[0].startswith("lora")][0]
    for run, kind, tag in (("3shot", "retrieved", "_train3shotret"), ("3shot_fixed", "fixed", "_train3shot")):
        s = lb.run_settings(cfg, run, "all_in_one", "tsez")
        m = ev.RUN_RE.match(s["run_id"])
        assert m and m["train_shots"] == "3" and bool(m["retrieved"]) == (kind == "retrieved")
        assert m["lang"] == "tsez" and not m["fmt"] and not m["ep"]
        with3 = lb.prediction_name(s["run_id"], "loss-selected", 664, 3, "test")
        without = lb.prediction_name(s["run_id"], "loss-selected", 664, 0, "test")
        assert with3 == f"bolmo-1b_tsez_all_in_one_r16_lr2e-4{tag}_s42_loss-selected_step664_3shot_test.csv"
        test_prompt = "3 retrieved examples" if kind == "retrieved" else "3-shot prompt"
        assert label(pattern.search(with3)) == f"LoRA r16 lr2e-4, trained with 3 {kind} examples + {test_prompt}"
        assert label(pattern.search(without)) == f"LoRA r16 lr2e-4, trained with 3 {kind} examples"
        assert ev.TEST_RE.search(with3)["shots"] == "3" and ev.TEST_RE.search(without)["shots"] is None
        assert rs.answer_format(Path(with3)) == "line"
    # the zero-shot runs keep their labels
    old = "bolmo-1b_tsez_all_in_one_r16_lr2e-4_s42_loss-selected_step667_test.csv"
    assert label(pattern.search(old)) == "LoRA r16 lr2e-4"


def test_retrieved_3shot_prompt_equals_icl_prompt_and_never_shows_the_row_itself():
    sys.path.insert(0, str(lb.ROOT / "icl"))
    import run_icl as icl
    for lang in LANGS:
        name = lb.lang_info(lang)["language_name"]
        pool = lb.example_pool(lang)
        # same pool as the ICL runs
        info, zs = lb.lang_info(lang), lb.load_zs_config()
        eval_texts = [r["text"] for sp in ("dev", "test") for r in rz.load_rows(sp, None, info["manifest_path"])]
        assert [r["id"] for r in pool] == [r["id"] for r in icl._filtered(lb._rows(lang, "train", None), eval_texts, zs["few_shot"])]
        for strategy in lb.STRATEGIES:
            make, leave_out = lb.train_prompt(lang, strategy, "line", 3, "retrieved")
            assert leave_out == [] and isinstance(make, lb.RetrievedPrompt)
            template = lb.load_templates(lang)[strategy]
            # a test row: byte-identical to the prompt icl/run_icl.py builds (examples, order, format)
            for r in lb._rows(lang, "test", 5):
                ex, _ = icl.Retriever(pool).select(r, 3)
                want = rz.render(rz.add_examples(template, rz.examples_block(ex, name), name),
                                 original_script=r["text"], translation=r["translation"])
                assert make(r) == want and [e["id"] for e in make.examples(r)] == [e["id"] for e in ex]
            # a training row that is in the pool: never its own example, nor a row with the same text
            for r in pool[:20]:
                ex = make.examples(r)
                assert len(ex) == 3 and r["id"] not in [e["id"] for e in ex]
                assert all(rz._one_line(e["text"]) != rz._one_line(r["text"]) for e in ex)
                # (near-duplicates, e.g. Ainu rows that differ only in final punctuation, stay allowed, exactly as
                # for the ICL test rows; their gloss can be almost the row's own gloss)
                assert make(r).endswith("Transliteration:")
        # the default ICL behaviour is unchanged: without exclude_self a pool row is among its own examples
        r = pool[0]
        assert r["id"] in [e["id"] for e in icl.Retriever(pool).select(r, 3)[0]]


def test_3shot_runs_leave_out_train_rows_with_dev_or_test_text():
    expected = {"jejueo": 18, "tsez": 11, "ainu": 34}
    for lang in LANGS:
        assert lb.run_settings(cfg, "3shot", "all_in_one", lang)["training"]["drop_train_rows_with_dev_test_text"] is True
        assert lb.run_settings(cfg, "3shot_fixed", "all_in_one", lang)["training"]["drop_train_rows_with_dev_test_text"] is True
        # earlier runs keep their training rows (results and resumes unchanged)
        assert lb.run_settings(cfg, "baseline", "all_in_one", lang)["training"]["drop_train_rows_with_dev_test_text"] is False
        assert lb.run_settings(cfg, "ep6", "all_in_one", lang)["training"]["drop_train_rows_with_dev_test_text"] is False
        train = lb._rows(lang, "train", None)
        kept = lb.without_dev_test_texts(train, lang)
        assert len(train) - len(kept) == expected[lang], (lang, len(train) - len(kept))
        eval_texts = {rz._one_line(r["text"]) for sp in ("dev", "test") for r in lb._rows(lang, sp, None)}
        assert not any(rz._one_line(r["text"]) in eval_texts for r in kept)
        # and no retrieved example is a dev/test sentence either (the ICL pool already excludes them)
        assert not any(rz._one_line(r["text"]) in eval_texts for r in lb.example_pool(lang))


def test_cli_shots_defaults_and_errors():
    for argv in (["train", "--lang", "tsez", "--strategy", "all_in_one", "--run", "3shot", "--shots", "0"],
                 ["predict", "--lang", "tsez", "--strategy", "all_in_one", "--shots", "-1"]):
        try:
            lb.main(argv)
        except SystemExit:
            pass
        else:
            raise AssertionError(argv)


def test_cli_rejects_shots_with_word_format():
    try:
        lb.main(["predict", "--lang", "tsez", "--strategy", "all_in_one", "--format", "word", "--shots", "3"])
    except SystemExit as e:
        assert "word" in str(e)
    else:
        raise AssertionError("--shots accepted with --format word")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")

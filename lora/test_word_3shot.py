"""Checks for LoRA '--run 3shot_word --format word' (Tsez) on the real data; no model, no GPU:
    python lora/test_word_3shot.py
The run must differ from the line '3shot' run ONLY in the answer format: same settings (except max_seq_bytes,
which only leaves out longer examples and leaves out none in either run), the same training rows in the same order,
the same retrieved examples for every row."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_bolmo as lb  # noqa: E402

rz, wf = lb.rz, lb.wf
cfg = lb.load_config()
LANG, STRATEGY = "tsez", "all_in_one"


def test_settings_and_run_id():
    w = lb.run_settings(cfg, "3shot_word", STRATEGY, LANG, fmt="word")
    l = lb.run_settings(cfg, "3shot", STRATEGY, LANG)
    assert w["run_id"] == "bolmo-1b_tsez_all_in_one_word_r16_lr2e-4_train3shotret_s42"
    assert l["run_id"] == "bolmo-1b_tsez_all_in_one_r16_lr2e-4_train3shotret_s42"
    assert w["adapter"] == l["adapter"]
    diff = {k for k in w["training"] if w["training"][k] != l["training"][k]}
    assert diff == {"max_seq_bytes"}, diff
    assert (w["training"]["max_seq_bytes"], l["training"]["max_seq_bytes"]) == (5120, 4096)
    t = w["training"]
    assert (t["num_train_epochs"], t["eval_every_epochs"], t["seed"], t["learning_rate"]) == (3, 0.5, 42, 2e-4)
    assert (t["train_shots"], t["train_example_selection"], t["drop_train_rows_with_dev_test_text"]) == (3, "retrieved", True)
    for run in ("3shot", "3shot_fixed"):  # word format with examples only through 3shot_word
        try:
            lb.run_settings(cfg, run, STRATEGY, LANG, fmt="word")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"--run {run} --format word accepted")


def test_same_rows_same_order_same_examples_as_line_3shot():
    sys.path.insert(0, str(lb.ROOT / "icl"))
    import run_icl as icl
    w = lb.run_settings(cfg, "3shot_word", STRATEGY, LANG, fmt="word")["training"]
    l = lb.run_settings(cfg, "3shot", STRATEGY, LANG)["training"]
    aj, name = lb.join_affixes(LANG), lb.lang_info(LANG)["language_name"]
    pool_w, pool_l = lb.example_pool(LANG, "word"), lb.example_pool(LANG)
    assert len(pool_l) == 1177 and [r["id"] for r in pool_w] == [r["id"] for r in pool_l]
    make_w, left_w = lb.train_prompt(LANG, STRATEGY, "word", 3, "retrieved")
    make_l, left_l = lb.train_prompt(LANG, STRATEGY, "line", 3, "retrieved")
    assert left_w == left_l == []
    # the training rows exactly as cmd_train builds them for both runs
    rows = lb.without_dev_test_texts(lb._rows(LANG, "train", None), LANG)
    ex_w, rep_w = lb.prepare_examples(rows, STRATEGY, make_w, w["max_seq_bytes"], "word", aj)
    ex_l, rep_l = lb.prepare_examples(rows, STRATEGY, make_l, l["max_seq_bytes"], "line", aj)
    assert len(ex_w) == len(ex_l) == 3546, (len(ex_w), len(ex_l))
    assert rep_w["dropped_too_long"] == [] and rep_l["dropped_too_long"] == []
    assert rep_w["dropped_not_word_aligned"] == []
    assert 4096 < rep_w["max_example_bytes"] <= 5120, rep_w["max_example_bytes"]  # the row 4096 would leave out
    # same rows in the same order; micro_order depends only on (n, seed), so the training order is identical
    assert [e["row_id"] for e in ex_w] == [e["row_id"] for e in ex_l]
    assert lb.micro_order(len(ex_w), 3, 42) == lb.micro_order(len(ex_l), 3, 42)
    assert lb.eval_steps(len(ex_w), 3, 16, 0.5) == (665, [111, 222, 332, 443, 554, 665])
    # every training row: the same 3 retrieved example sentences, never itself; word-format target
    by_id = {r["id"]: r for r in rows}
    for e in ex_w:
        r = by_id[e["row_id"]]
        ids = [x["id"] for x in make_w.examples(r)]
        assert len(ids) == 3 and r["id"] not in ids and ids == [x["id"] for x in make_l.examples(r)]
        assert e["target"] == lb.word_target(r, aj) and e["prompt"] == make_w(r)
    # dev/test prompts byte-identical to icl/run_icl.py --format word with K = 3
    template = lb.load_templates(LANG, "word")[STRATEGY]
    assert template == wf.word_instructions(
        rz.fill_language(rz.load_prompt(lb.load_zs_config()["prompts"][STRATEGY]), name))
    retr = icl.Retriever(pool_w)
    for split in ("dev", "test"):
        for r in lb._rows(LANG, split, 20):
            ex, _ = retr.select(r, 3)
            assert make_w(r) == rz.render(rz.add_examples(template, wf.examples_block(ex, name, aj), name),
                                          original_script=r["text"], translation=r["translation"])
            assert [x["id"] for x in make_w.examples(r)] == [x["id"] for x in make_l.examples(r)]
    _, rep_dev = lb.prepare_examples(lb._rows(LANG, "dev", None), STRATEGY, make_w, w["max_seq_bytes"], "word", aj)
    assert rep_dev["dropped_too_long"] == [] and rep_dev["dropped_not_word_aligned"] == []
    # --shots 0 at test time: the zero-shot word prompt
    make0, _ = lb.train_prompt(LANG, STRATEGY, "word", 0, "retrieved")
    assert make0(rows[0]) == lb._zero_shot_prompt(LANG, STRATEGY, "word")(rows[0])


def test_scoring_label_and_cli():
    sys.path.insert(0, str(lb.ROOT / "evaluation"))
    import evaluate as ev
    import rescore_loop_stop as rs
    run_id = lb.run_settings(cfg, "3shot_word", STRATEGY, LANG, fmt="word")["run_id"]
    m = ev.RUN_RE.match(run_id)
    assert m["fmt"] == "_word" and m["train_shots"] == "3" and m["retrieved"] == "ret"
    glob, pattern, label = [p for p in rs.PATTERNS if p[0].startswith("lora")][0]
    for k, want in ((3, "LoRA r16 lr2e-4, trained with 3 retrieved examples, word-by-word + 3 retrieved examples"),
                    (0, "LoRA r16 lr2e-4, trained with 3 retrieved examples, word-by-word")):
        name = lb.prediction_name(run_id, "loss-selected", 665, k, "test")
        assert rs.answer_format(Path(name)) == "word" and label(pattern.search(name)) == want
    for run in ("baseline", "ep6"):  # word runs trained without examples cannot be tested with examples
        try:
            lb.main(["predict", "--lang", LANG, "--strategy", STRATEGY, "--format", "word", "--run", run, "--shots", "3"])
        except SystemExit as e:
            assert "word" in str(e)
        else:
            raise AssertionError(f"--shots 3 accepted for --run {run} --format word")


def test_three_test_sentences_occur_in_train():
    """Option 2b: the 3 test sentences whose text also occurs in train (9 train rows; the zero-shot runs trained on them)."""
    train = {rz._one_line(r["text"]) for r in lb._rows(LANG, "train", None)}
    leaked = [r for r in lb._rows(LANG, "test", None) if rz._one_line(r["text"]) in train]
    assert len(leaked) == 3, len(leaked)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} passed")

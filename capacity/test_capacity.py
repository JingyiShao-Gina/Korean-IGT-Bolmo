"""CPU checks of capacity/capacity_test.py and score_capacity.py (no Bolmo weights):
python capacity/test_capacity.py"""
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capacity_test as ct  # noqa: E402
import score_capacity as sc  # noqa: E402

lb, af, rz, dg = ct.lb, ct.af, ct.rz, ct.dg
sys.path.insert(0, str(ct.ROOT / "multilingual"))
import test_diagnostics as td  # noqa: E402  (fake model)

D = ct.data()


def test_scopes_match_only_the_global_transformer():
    assert ct.settings("qv")["adapter"]["target_modules_regex"] == lb.load_config()["adapter"]["target_modules_regex"]
    names = [f"model.layers.{i}.{m}" for i in (0, 15) for m in
             ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
              "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
    other = ["model.local_encoder.layers.0.mlp.gate_proj", "model.local_decoder.layers.3.mlp.down_proj",
             "model.local_encoder.boundary_predictor_module.q_proj_layer", "model.local_decoder.in_projection",
             "model.local_encoder.out_projection", "lm_head", "model.layers.0.self_attn", "model.layers.0.mlp"]
    al = [n for n in names + other if re.fullmatch(ct.SCOPES["all-linear"], n)]
    qv = [n for n in names + other if re.fullmatch(ct.SCOPES["qv"], n)]
    assert al == names and qv == [n for n in names if n.endswith(("q_proj", "v_proj"))]
    # LoRA r16 parameters (hidden 2048, MLP 8192, 16 layers): 2.1M (q/v) vs 12.1M (all-linear); the run records them
    r, h, m = 16, 2048, 8192
    assert 16 * 2 * r * (h + h) == 2_097_152
    assert 16 * (4 * r * (h + h) + 3 * r * (h + m)) == 12_058_624


def test_settings_differ_only_in_scope():
    a, b = ct.settings("qv"), ct.settings("all-linear")
    assert a["training"] == b["training"]
    assert {k: v for k, v in a["adapter"].items() if k != "target_modules_regex"} == \
           {k: v for k, v in b["adapter"].items() if k != "target_modules_regex"}
    tr = a["training"]
    assert (tr["learning_rate"], tr["gradient_accumulation_steps"], tr["per_device_train_batch_size"], tr["seed"],
            tr["num_train_epochs"], tr["warmup_steps"], tr["train_shots"]) == (2e-4, 16, 1, 42, 20, 10, 3)
    assert a["adapter"]["r"] == 16 and a["run_id"] != b["run_id"]


def test_data_is_the_same_256_and_100_rows_and_fits():
    again = ct.data()
    assert [r["id"] for r in D["train_rows"]] == [r["id"] for r in again["train_rows"]]
    assert [r["id"] for r in D["dev_rows"]] == [r["id"] for r in again["dev_rows"]]
    assert len(D["train_rows"]) == len(D["train_ex"]) == 256 and len(D["dev_rows"]) == len(D["dev_ex"]) == 100
    assert len({af.row_key(r) for r in D["train_rows"]}) == 256
    assert ct.epoch_steps(len(D["train_ex"]), 16, ct.LOSS_EPOCHS) == {3: 48, 5: 80, 10: 160, 15: 240, 20: 320}


def test_retrieval_uses_only_the_256_rows_never_self_or_same_text():
    keys = {af.row_key(r) for r in D["train_rows"]}
    p = D["prompt"]
    for r in D["train_rows"] + D["dev_rows"]:
        ex = p.examples(r)
        assert len(ex) == 3 and all(af.row_key(e) in keys for e in ex)
        assert all(rz._one_line(e["text"]) != rz._one_line(r["text"]) for e in ex)
    # a training row whose text is duplicated in the subset never sees the duplicate
    r = dict(D["train_rows"][0])
    dup = {**D["train_rows"][1], "text": r["text"]}
    q = ct.SubsetPrompt([r, dup] + D["train_rows"][2:10])
    assert all(rz._one_line(e["text"]) != rz._one_line(r["text"]) for e in q.examples(r))
    # the prompt is the 3-shot all-in-one prompt of the existing runs, with examples from the subset
    tmpl = lb.RetrievedPrompt(p.template, p.name, D["train_rows"], 3)
    assert p(D["dev_rows"][0]) == tmpl(D["dev_rows"][0])


def test_constant_schedule_resumes_exactly():
    import torch
    from transformers import get_constant_schedule_with_warmup

    def make():
        w = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([w], lr=2e-4)
        return opt, get_constant_schedule_with_warmup(opt, ct.WARMUP_STEPS)

    opt, sch = make()
    full = []
    for _ in range(30):
        full.append(sch.get_last_lr()[0])
        opt.step()
        sch.step()
    assert full[:ct.WARMUP_STEPS] == sorted(full[:ct.WARMUP_STEPS]) and set(full[ct.WARMUP_STEPS:]) == {2e-4}
    opt, sch = make()
    for _ in range(15):
        opt.step()
        sch.step()
    state = (opt.state_dict(), sch.state_dict())
    opt2, sch2 = make()
    opt2.load_state_dict(state[0])
    sch2.load_state_dict(state[1])
    rest = []
    for _ in range(15):
        rest.append(sch2.get_last_lr()[0])
        opt2.step()
        sch2.step()
    assert rest == full[15:]


def test_file_names_are_read_by_the_scorers():
    for scope in ("qv", "all-linear", "base"):
        f = Path(ct.file_name(scope, 3, "train256"))
        assert ct.dg.ml.lb and sc.wd.lang_of(f) == "tsez" and sc.wd.split_of(f) == "train"
        assert sc.NAME.match(f.name)["scope"] == scope
        assert sc.wd.split_of(Path(ct.file_name(scope, 20, "dev"))) == "dev"


def _gold_recs(rows, wrong=0):
    recs = []
    for i, r in enumerate(rows):
        t, g = lb.answer_fields(r)
        g = "X" if i < wrong else g
        recs.append({**rz._gold(r), "pred_transliteration": t, "pred_gloss": g, "parse_status": "ok",
                     "truncated": False, "raw_output": f" {t}\nGloss: {g}\n", "n_new_tokens": 1})
    return recs


def fake():
    m = td.fake_model()
    m.dtype = "torch.float32"
    return m


def test_evaluate_writes_losses_after_generation_and_the_scorer_reads_everything():
    m = fake()
    small = {**D, "train_rows": D["train_rows"][:4], "dev_rows": D["dev_rows"][:3],
             "train_ex": D["train_ex"][:4], "dev_ex": D["dev_ex"][:3]}
    with tempfile.TemporaryDirectory() as tmp:
        folders = []
        for scope, epochs in (("base", (0,)), ("qv", (3, 20)), ("all-linear", (3, 20))):
            run = Path(tmp) / scope
            (run / "eval").mkdir(parents=True)
            meta = {"scope": scope, "train_row_ids": [r["id"] for r in D["train_rows"]]}
            if scope != "base":
                meta.update({"lora_modules": ["a"] * (32 if scope == "qv" else 112), "trainable_parameters": 1,
                             "total_parameters": 2, "dtype": "torch.float32"})
            (run / "run_meta.json").write_text(json.dumps(meta))
            for e in epochs:
                wrong = {0: 4, 3: 2, 20: 0}[e]
                m.predict_rows = lambda rows, *a, w=wrong: _gold_recs(rows, w)
                rows = ct.evaluate(m, small, run / "eval", scope, e, True, {}, lb.load_config()["chrf"], {})
                assert {r["region"] for r in rows} == {"transliteration", "gloss", "header", "eos", "all"}
                assert e in ct.evaluated_epochs(run / "eval")
            if scope != "base":
                (run / "eval" / "train_log.csv").write_text("step,epoch,train_loss\n1,0.5,1.0\n2,1.0,0.9\n3,1.5,0.8\n")
            folders.append(run / "eval")
            for f in ("run_meta.json",):
                (run / "eval" / f).write_text((run / f).read_text())
        out = Path(tmp) / "scores"
        sc.main([*map(str, folders), "--out", str(out)])
        s = __import__("pandas").read_csv(out / "scores.csv")
        top = s[(s.scope == "qv") & (s.epoch == 20) & (s.split == "train4")].gloss_morpheme_accuracy.item()
        assert top == 1.0
        c = __import__("pandas").read_csv(out / "comparisons.csv")
        assert {"qv: epoch 20 vs 3", "epoch 3: all-linear vs qv", "qv epoch 20 vs base model"} <= set(c.comparison)
        assert (out / "word_diagnosis.csv").exists() and (out / "losses.csv").exists()


def test_a_crash_during_generation_leaves_the_epoch_unevaluated():
    m = fake()
    small = {**D, "train_rows": D["train_rows"][:2], "dev_rows": D["dev_rows"][:2],
             "train_ex": D["train_ex"][:2], "dev_ex": D["dev_ex"][:2]}

    def boom(*a, **k):
        raise RuntimeError("disconnect")

    m.predict_rows = boom
    with tempfile.TemporaryDirectory() as tmp:
        try:
            ct.evaluate(m, small, Path(tmp), "qv", 3, True, {}, {}, {})
        except RuntimeError:
            pass
        assert 3 not in ct.evaluated_epochs(Path(tmp))


def test_cli_needs_a_scope():
    try:
        ct.main(["train"])
    except SystemExit as e:
        assert "scope" in str(e)
    else:
        raise AssertionError


def test_follow_up_scopes_match_the_parameter_count():
    """Real module shapes of Bolmo 1B's global transformer: q/k/v/o 2048x2048, gate/up 2048->8192, down 8192->2048."""
    shapes = {"q_proj": (2048, 2048), "k_proj": (2048, 2048), "v_proj": (2048, 2048), "o_proj": (2048, 2048),
              "gate_proj": (2048, 8192), "up_proj": (2048, 8192), "down_proj": (8192, 2048)}
    names = [f"model.layers.{i}.{'self_attn' if m.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj')) else 'mlp'}.{m}"
             for i in range(16) for m in shapes]
    other = ["model.local_encoder.layers.0.mlp.up_proj", "lm_head", "model.layers.0.self_attn.q_norm"]

    def count(scope):
        s = ct.settings(scope)
        r = s["adapter"]["r"]
        hit = [n for n in names + other if re.fullmatch(s["adapter"]["target_modules_regex"], n)]
        assert all(n in names for n in hit)
        return sum(r * sum(shapes[n.rsplit(".", 1)[1]]) for n in hit), s

    full, _ = count("all-linear")
    assert full == 12_058_624 and count("qv")[0] == 2_097_152
    for scope, n in (("qv-r92", full), ("attn-r46", full), ("ffn", 7_864_320), ("ffn-r24", 11_796_480)):
        c, s = count(scope)
        assert c == n and s["adapter"]["lora_alpha"] == 2 * s["adapter"]["r"], scope
        assert f"_{scope}_r{s['adapter']['r']}_" in s["run_id"]
        base = ct.settings("all-linear")
        assert {k: v for k, v in s["training"].items()} == base["training"]
        assert {k: v for k, v in s["adapter"].items() if k not in ("target_modules_regex", "r", "lora_alpha")} == \
               {k: v for k, v in base["adapter"].items() if k not in ("target_modules_regex", "r", "lora_alpha")}
    assert ct.settings("qv")["adapter"]["lora_alpha"] == 32 and ct.settings("all-linear")["adapter"]["r"] == 16


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

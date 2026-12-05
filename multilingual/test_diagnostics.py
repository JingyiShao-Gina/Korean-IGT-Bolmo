"""CPU checks of multilingual/diagnostics.py, score_diagnostics.py helpers and the dev-file support
(no Bolmo weights; the loss check uses a small fake model): python multilingual/test_diagnostics.py"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics as dg  # noqa: E402

ml, lb, af, rz = dg.ml, dg.lb, dg.af, dg.rz
sys.path.insert(0, str(ml.ROOT / "evaluation"))
import word_diagnosis as wd  # noqa: E402

LINE = " Meži di bižan\nGloss: you.PL me III-lead-FUT.DEF"
ALIGNED = "\n1. Meži = you.PL\n2. i= = 4.A=see"


def test_regions_rebuild_the_target_and_count_bytes():
    assert dg.target_regions(LINE) == [(" ", "header"), ("Meži di bižan", "transliteration"),
                                       ("\nGloss: ", "header"), ("you.PL me III-lead-FUT.DEF", "gloss")]
    labels = dg.byte_labels(LINE)
    assert len(labels) == len(LINE.encode("utf-8")) + 1 and labels[-1] == "eos"
    assert labels.count("transliteration") == len("Meži di bižan".encode("utf-8"))  # ž is 2 bytes
    assert labels.count("gloss") == len("you.PL me III-lead-FUT.DEF")
    assert labels.count("header") == len(" ") + len("\nGloss: ")
    reg = dg.target_regions(ALIGNED)
    assert "".join(t for t, _ in reg) == ALIGNED
    assert [t for t, r in reg if r == "transliteration"] == ["Meži", "i="]
    assert [t for t, r in reg if r == "gloss"] == ["you.PL", "4.A=see"]
    # every training target of both formats splits cleanly
    r = {"id": "x", "text": "ди мец", "transcription": "di mec", "glosses": "me other", "translation": "t"}
    assert dg.byte_labels(af.target(r, False))[-1] == "eos"
    assert dg.target_regions(" a\nGloss: b")[1] == ("a", "transliteration")


def test_oracle_prefix_parse_and_stop():
    r = {"id": "1", "text": "Межи ди", "transcription": "Meži  di", "glosses": "you.PL me", "translation": "t"}
    p = dg.gold_prefix(r)
    assert p == " Meži di\nGloss:"  # the training target's own transliteration line (one line, single spaces)
    assert lb.build_examples([r], "all_in_one", lambda x: "P")[0]["target"].startswith(p)
    assert dg.parse_oracle(p, " you.PL me\n") == ("Meži di", "you.PL me", "ok")
    assert not dg.gloss_line_complete(" you.PL m") and dg.gloss_line_complete(" you.PL me\n")
    assert rz.is_complete(dg.GOLD_KIND, " x\n") and not rz.is_complete(dg.GOLD_KIND, " x")
    assert rz.is_complete("all_in_one", " a\nGloss: b\n")  # other kinds unchanged


def fake_model():
    import torch

    V, offset, boundary = 600, 4, 300

    class Core:
        tokenizer = SimpleNamespace(expand_byte_ids=lambda ids: list(ids))

        def prefill_boundary_prediction_forward(self, ids, expanded_input_ids):
            g = torch.Generator().manual_seed(1)
            return (torch.rand(ids.shape, generator=g) > 0.5).long()

    class Base:
        def __call__(self, input_ids, expanded_input_ids, boundary_mask, use_cache):
            g = torch.Generator().manual_seed(2)
            return SimpleNamespace(logits=torch.randn(1, input_ids.shape[1], V, generator=g))

        def eval(self):
            return self

    m = SimpleNamespace(torch=torch, chunk_size=8, pad=0, device="cpu", core=Core(), base=Base(),
                        boundary_offset=boundary, reset_cache=lambda: None, bos=1, eos=2, offset=offset)
    m.example_loss = lambda ex: lb.Bolmo.example_loss(m, ex)
    return m


def test_per_byte_losses_are_what_training_sums():
    m = fake_model()
    enc = lb.encode_example("prompt é", LINE, bos=m.bos, eos=m.eos, offset=m.offset)
    per = dg.per_byte_loss(m, enc)
    ref, n = lb.Bolmo.example_loss(m, enc)
    assert len(per) == n == len(dg.byte_labels(LINE)) and abs(per.sum().item() - ref.item()) < 1e-4
    acc = dg.region_losses(m, [{"prompt": "prompt é", "target": LINE}, {"prompt": "p", "target": ALIGNED}])
    assert acc["eos"][1] == 2 and acc["eos"][2] == 2
    assert acc["transliteration"][1] == len("Meži di bižan".encode()) + len("Meži".encode()) + len("i=")
    total = sum(v[0] for v in acc.values())
    want = sum(lb.Bolmo.example_loss(m, lb.encode_example(p, t, bos=1, eos=2, offset=4))[0].item()
               for p, t in (("prompt é", LINE), ("p", ALIGNED)))
    assert abs(total - want) < 1e-3


def test_dev_predictions_are_copied_only_in_the_training_precision():
    import json
    assert dg.can_copy_dev("torch.bfloat16", "torch.bfloat16")
    assert not dg.can_copy_dev("torch.bfloat16", "torch.float32")  # a T4 session: generate again
    assert not dg.can_copy_dev(None, "torch.bfloat16")             # unknown: generate again
    with tempfile.TemporaryDirectory() as tmp:
        rd = SimpleNamespace(path=Path(tmp))
        assert dg.training_dtype(rd) is None
        (Path(tmp) / "run_meta.json").write_text(json.dumps({"dtype": "torch.bfloat16"}))
        assert dg.training_dtype(rd) == "torch.bfloat16"


def test_word_diagnosis_reads_dev_oracle_and_train_names():
    s = ml.run_settings(lb.load_config(), ["ainu", "tsez", "jejueo"], ml.parse_upsample(None, ["ainu", "tsez", "jejueo"]),
                        None, 1.0, shots=3)
    name = lambda split: Path(lb.prediction_name(ml.lang_run_id(s, "tsez"), "loss-selected", 9, 3, split))  # noqa: E731
    assert [wd.split_of(name(x)) for x in ("test", "dev", "dev_goldtranslit", "train200")] == \
        ["test", "dev", "dev, gold transliteration (oracle)", "train"]
    assert {wd.lang_of(name(x)) for x in ("test", "dev", "dev_goldtranslit", "train200")} == {"tsez"}
    assert wd.lang_of(Path("x/dev_predictions/jejueo_step-002049.csv")) == "jejueo"
    assert wd.split_of(Path("jejueo_step-002049.csv")) == "dev"


def test_export_dev_predictions_renames_the_selected_checkpoints():
    import json
    s = ml.run_settings(lb.load_config(), ["ainu", "tsez"], ml.parse_upsample(None, ["ainu", "tsez"]), None, 1.0,
                        shots=3)
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "run", Path(tmp) / "out"
        (src / "dev_predictions").mkdir(parents=True)
        (src / "selection.json").write_text(json.dumps({"loss": {"step": "20"}, "chrf": {"step": "10"}}))
        for lang in ("ainu", "tsez"):
            for st in (10, 20, 30):
                (src / "dev_predictions" / f"{lang}_step-{st:06d}.csv").write_text("id\n")
        out = ml.export_dev_predictions(s, src, dst)
        names = sorted(p.name for p in out)
        assert len(out) == 4 and all(n.endswith("_3shot_dev.csv") for n in names)
        assert any("loss-selected_step20" in n for n in names) and any("chrf-selected_step10" in n for n in names)
        assert not any("step30" in n for n in names)


def test_training_sample_reuses_language_data():
    import test_aligned as ta
    real_rows, real_pool = lb._rows, lb.example_pool
    lb._rows = lambda lang, split, limit: list(ta.FAKE[split])
    lb.example_pool = lambda lang: list(ta.FAKE["train"][:6])
    try:
        s = ml.run_settings(lb.load_config(), ta.LANGS, ml.parse_upsample(None, ta.LANGS), None, 1.0, shots=3)
        d = ml.language_data("tsez", 4096, False, shots=3, drop_dev_test_text=True)
        assert ml.training_sample(s, "tsez", 3, data=d) == ml.training_sample(s, "tsez", 3)
    finally:
        lb._rows, lb.example_pool = real_rows, real_pool


def test_cli_accepts_the_new_command_and_options():
    import argparse
    seen = {}
    real = dg.run
    dg.run = lambda args, cfg: seen.setdefault("args", args)
    try:
        ml.main(["diagnose", "--shots", "3", "--parts", "train,oracle", "--sample", "50"])
    finally:
        dg.run = real
    a = seen["args"]
    assert isinstance(a, argparse.Namespace) and a.parts == "train,oracle" and a.sample == 50 and not a.with_dev


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

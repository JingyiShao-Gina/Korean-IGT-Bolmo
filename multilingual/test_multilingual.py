"""CPU-only checks for the multilingual LoRA data pipeline (no model, no GPU, no download):
    python multilingual/test_multilingual.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lora_multilingual as ml  # noqa: E402

lb = ml.lb
cfg = lb.load_config()
LANGS = ["ainu", "tsez", "jejueo"]


def fake_rows(lang, split, limit):
    n = {"train": {"ainu": 6, "tsez": 4, "jejueo": 2, "korean": 3}[lang], "dev": 2, "test": 3}[split]
    rows = [{"id": f"{lang}-{split}-{i}", "text": f"{lang} text {i}", "translation": f"translation {i}",
             "transcription": f"w{i} x{i}", "glosses": f"go-PST and{i}"} for i in range(n)]
    return rows[:limit] if limit else rows


lb._rows = fake_rows  # no dataset download in tests


def test_upsample_parsing():
    assert ml.parse_upsample(None, LANGS) == {"ainu": 1, "tsez": 1, "jejueo": 1}
    assert ml.parse_upsample("none", LANGS) == {"ainu": 1, "tsez": 1, "jejueo": 1}
    assert ml.parse_upsample("jejueo=5", LANGS) == {"ainu": 1, "tsez": 1, "jejueo": 5}
    assert ml.parse_upsample("jejueo=5,tsez=2", LANGS)["tsez"] == 2
    for bad in ("korean=2", "jejueo=0", "jejueo=1.5", "jejueo"):
        try:
            ml.parse_upsample(bad, LANGS)
        except SystemExit:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_settings_are_the_monolingual_baseline():
    base = lb.run_settings(cfg, "baseline", "all_in_one", "ainu")
    s = ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS), None, 1.0)
    assert s["adapter"] == base["adapter"]
    assert {k: v for k, v in s["training"].items() if k != "eval_every_epochs"} == \
           {k: v for k, v in base["training"].items() if k != "eval_every_epochs"}
    assert s["training"]["eval_every_epochs"] == 1.0 and s["training"]["train_shots"] == 0
    assert s["run_id"] == "bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_eval1_s42"
    up = ml.run_settings(cfg, LANGS, ml.parse_upsample("jejueo=5", LANGS), None, 0.5)
    assert up["run_id"] == "bolmo-1b_multi-ainu-tsez-jejueo_all_in_one_r16_lr2e-4_upjejueo5_s42"
    assert ml.lang_run_id(s, "tsez") == "bolmo-1b_tsez_all_in_one_r16_lr2e-4_eval1_multi_s42"
    for bad in (["ainu"], ["ainu", "ainu"], ["ainu", "korean_x"]):
        try:
            ml.run_settings(cfg, bad, ml.parse_upsample(None, bad[:1]), None, 1.0)
        except SystemExit:
            continue
        raise AssertionError(f"accepted --langs {bad}")


def test_each_language_keeps_its_own_prompt_and_kind():
    data = {l: ml.language_data(l, 2048, smoke=False) for l in LANGS}
    for l, d in data.items():
        name = lb.lang_info(l)["language_name"]
        assert len(d["train_ex"]) == len(fake_rows(l, "train", None)) and len(d["dev_ex"]) == 2
        for ex in d["train_ex"] + d["dev_ex"]:
            assert ex["kind"] == l
            assert f"Language: {name}" in ex["prompt"] and ex["prompt"].endswith("Transliteration:")
            assert ex["prompt"] == lb._zero_shot_prompt(l, "all_in_one")(
                next(r for r in fake_rows(l, "train", None) + fake_rows(l, "dev", None) if r["id"] == ex["row_id"]))


def test_combined_training_set_and_upsampling():
    data = {l: ml.language_data(l, 2048, smoke=False) for l in LANGS}
    plain = ml.combine_training(data, ml.parse_upsample(None, LANGS))
    assert [sum(e["kind"] == l for e in plain) for l in LANGS] == [6, 4, 2]
    up = ml.combine_training(data, ml.parse_upsample("jejueo=5", LANGS))
    assert [sum(e["kind"] == l for e in up) for l in LANGS] == [6, 4, 10]


def test_macro_metrics_and_selection():
    langs = ["ainu", "jejueo"]
    per = {"ainu": {"gloss_chrfpp": 40.0, "transliteration_chrfpp": 80.0, "parse_failure_rate": 0.0},
           "jejueo": {"gloss_chrfpp": 10.0, "transliteration_chrfpp": 20.0, "parse_failure_rate": 0.1}}
    r1 = ml.macro_row(10, 1.0, {"all": 0.6, "ainu": 0.4, "jejueo": 1.2}, per, 5.0)
    assert r1["val_loss"] == 0.8 and r1["val_loss_pooled"] == 0.6
    assert r1["val_gloss_chrfpp"] == 25.0 and r1["val_transliteration_chrfpp"] == 50.0
    assert r1["val_gloss_chrfpp_jejueo"] == 10.0 and r1["parse_failure_rate_jejueo"] == 0.1
    assert set(r1) == set(ml.metric_fields(langs))
    per2 = {"ainu": dict(per["ainu"], gloss_chrfpp=38.0), "jejueo": dict(per["jejueo"], gloss_chrfpp=16.0)}
    r2 = ml.macro_row(20, 2.0, {"all": 0.5, "ainu": 0.45, "jejueo": 1.0}, per2, 5.0)
    rows = [{k: str(v) for k, v in r.items()} for r in (r1, r2)]
    sel = lb.select_checkpoints(rows)
    assert sel["loss"]["step"] == "20" and sel["chrf"]["step"] == "20"  # macro 0.725 < 0.8; macro chrF 27 > 25


def test_prediction_names_match_the_scorer():
    import re
    s = ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS), None, 1.0)
    pred = re.compile(r"_(?P<sel>loss|chrf)-selected_step(?P<step>\d+)_test\.csv$")
    name = lb.prediction_name(ml.lang_run_id(s, "jejueo"), "loss-selected", 412, 0, "test")
    m = pred.search(name)
    assert name.startswith("bolmo-1b_jejueo_all_in_one_") and m and m["sel"] == "loss" and m["step"] == "412"


def test_train_only_language():
    s = ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS + ["korean"]), None, 1.0, ["korean"])
    assert s["run_id"] == "bolmo-1b_multi-ainu-tsez-jejueo+korean_all_in_one_r16_lr2e-4_eval1_s42"
    assert s["langs"] == LANGS and s["train_langs"] == LANGS + ["korean"]
    assert ml.lang_run_id(s, "tsez") == "bolmo-1b_tsez_all_in_one_r16_lr2e-4_eval1_multi_s42"
    d = ml.language_data("korean", 2048, smoke=False, train_only=True)
    assert len(d["train_ex"]) == 3 and d["dev_ex"] == [] and d["dev_rows"] == []
    assert all(e["kind"] == "korean" and "Language: Korean" in e["prompt"] for e in d["train_ex"])
    for bad in (["ainu"], ["korean", "korean"]):
        try:
            ml.run_settings(cfg, LANGS, ml.parse_upsample(None, LANGS), None, 1.0, bad)
        except SystemExit:
            continue
        raise AssertionError(f"accepted --train-only {bad}")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok", t.__name__)
    print(f"{len(tests)} tests passed")

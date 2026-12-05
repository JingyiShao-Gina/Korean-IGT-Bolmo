"""Score the capacity test (CPU; diagnostic numbers, not results).

Usage (from the repository root), with the unzipped folders of the runs (any subset):
    python capacity/score_capacity.py <base folder> <qv folder> <all-linear folder> [--out results/capacity]

Writes to --out:
- scores.csv: per scope, epoch and split (train256 / dev): unified scoring (loop-stopped, as
  results/evaluation/unified_test_scores.csv): morpheme and word accuracy, chrF++, parse failures.
- word_diagnosis.csv: evaluation/word_diagnosis.py with the dictionary built from the 256 TRAINING ROWS of this
  test (not the full Tsez training set), so `seen` means seen in the 256 rows (for a training row: in another
  of them). Dictionary accuracy on the same words is the reference for memorisation.
- losses.csv: teacher-forced loss per byte by region (all, transliteration, gloss, header, eos), every epoch.
- comparisons.csv: paired bootstrap 95% CIs of morpheme accuracy (evaluation/bootstrap_ci.py procedure) for
  epoch 20 vs 3 within a scope, and all-linear vs qv at the same epoch, on train and dev.
- trainable.csv: LoRA modules and trainable parameters per scope; convergence.csv: whether the loss still falls
  at the last epoch (training-log slope over the last epoch and the epoch-15 -> 20 change of the losses).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "evaluation"))
import lexicon_baseline as lx  # noqa: E402
import word_diagnosis as wd  # noqa: E402
import bootstrap_ci as bc  # noqa: E402

pd = lx.pd
LANG = "tsez"
NAME = re.compile(r"capacity_(?P<lang>[a-z]+)_(?P<scope>[a-z0-9-]+)_ep(?P<epoch>\d+)_(?P<split>train\d+|dev)\.csv$")


def prediction_files(folders: list[Path]) -> list[tuple[Path, dict]]:
    out = []
    for folder in folders:
        for f in sorted(folder.glob("capacity_*_ep*_*.csv")):
            m = NAME.match(f.name)
            if m:
                out.append((f, {**m.groupdict(), "epoch": int(m["epoch"])}))
    return out


def train_rows(folders: list[Path]) -> list[dict]:
    """The 256 training rows (ids from any folder's run_meta.json; all folders must agree)."""
    ids = None
    for folder in folders:
        f = folder / "run_meta.json"
        if f.exists():
            got = [str(i) for i in json.loads(f.read_text(encoding="utf-8"))["train_row_ids"]]
            if ids is not None and got != ids:
                raise SystemExit(f"{folder}: different training rows than the other folders")
            ids = got
    if ids is None:
        raise SystemExit("no run_meta.json in the folders")
    by_id = {str(r["id"]): r for r in lx.load(LANG, "train")}
    return [by_id[i] for i in ids]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "capacity")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    files = prediction_files(args.folders)
    if not files:
        raise SystemExit("no capacity_*_ep*_*.csv files in the folders")
    pd.set_option("display.width", 250)

    # scores
    scores, frames = [], {}
    for f, k in files:
        df = lx.stopped(k["lang"], "all_in_one", f)
        frames[(k["scope"], k["epoch"], k["split"])] = df
        scores.append({"scope": k["scope"], "epoch": k["epoch"], "split": k["split"], **lx.score(k["lang"], df),
                       "file": f.name})
    s = pd.DataFrame(scores).sort_values(["split", "scope", "epoch"])
    s.to_csv(args.out / "scores.csv", index=False, float_format="%.4f")
    print(s[["scope", "epoch", "split", "n", "gloss_morpheme_accuracy", "gloss_word_accuracy", "gloss_chrfpp",
             "transliteration_chrfpp", "parse_failure_rate"]].round(4).to_string(index=False))

    # word diagnosis against the 256-row dictionary
    dic = wd.Dictionary(LANG, train_rows(args.folders))
    wrows = []
    for f, k in files:
        rows, _ = wd.diagnose(LANG, f, dic)
        wrows += [{"scope": k["scope"], "epoch": k["epoch"], **r} for r in rows]
    w = pd.DataFrame(wrows)
    w.to_csv(args.out / "word_diagnosis.csv", index=False, float_format="%.4f")
    print("\nWords seen in the 256 training rows / unseen (dictionary = the 256 rows):")
    print(w[w.group.isin(["seen", "unseen"])].sort_values(["split", "group", "scope", "epoch"])
          [["scope", "epoch", "split", "group", "share_of_gold_words", "dictionary_word_acc", "model_word_acc",
            "model_aligned_word_acc"]].round(3).to_string(index=False))

    # losses
    lf = [pd.read_csv(p) for folder in args.folders for p in [folder / "losses.csv"] if p.exists()]
    if lf:
        losses = pd.concat(lf).sort_values(["scope", "split", "region", "epoch"])
        losses.to_csv(args.out / "losses.csv", index=False)
        print("\nTeacher-forced loss per byte (columns: epoch):")
        print(losses[losses.region.isin(["all", "transliteration", "gloss"])]
              .pivot_table(index=["split", "region", "scope"], columns="epoch", values="loss_per_byte")
              .round(4).to_string())

    # paired bootstrap comparisons (same rows)
    rng, comp = np.random.default_rng(bc.SEED), []
    pairs = []
    for (scope, ep, split) in frames:
        if ep == 20 and (scope, 3, split) in frames:
            pairs.append(((scope, 20, split), (scope, 3, split), f"{scope}: epoch 20 vs 3"))
        if scope == "all-linear" and ("qv", ep, split) in frames:
            pairs.append(((scope, ep, split), ("qv", ep, split), f"epoch {ep}: all-linear vs qv"))
        if scope not in ("all-linear", "qv", "base") and ("all-linear", ep, split) in frames:  # follow-up scopes
            pairs.append(((scope, ep, split), ("all-linear", ep, split), f"epoch {ep}: {scope} vs all-linear"))
        if ep > 0 and (s0 := ("base", 0, split)) in frames:
            pairs.append(((scope, ep, split), s0, f"{scope} epoch {ep} vs base model"))
    for a, b, label in sorted(pairs, key=lambda x: (x[0][2], x[2])):
        da, db = frames[a].set_index("id"), frames[b].set_index("id")
        common = [i for i in da.index if i in set(db.index)]
        da, db = da.loc[common], db.loc[common]
        bs = lx.bootstrap(lx.per_sentence(LANG, da.pred_gloss, da.gold_gloss),
                          lx.per_sentence(LANG, db.pred_gloss, db.gold_gloss), rng)
        comp.append({"split": a[2], "comparison": label, "rows": len(common), "a": bs["a"], "b": bs["b"],
                     "a_minus_b": bs["diff"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"],
                     "significant": bs["significant"]})
    if comp:
        c = pd.DataFrame(comp)
        c.to_csv(args.out / "comparisons.csv", index=False, float_format="%.4f")
        print("\nMorpheme accuracy, paired bootstrap 95% CI:")
        print(c.round(4).to_string(index=False))

    # trainable parameters and convergence
    tp, conv = [], []
    for folder in args.folders:
        f = folder / "run_meta.json"
        meta = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if "trainable_parameters" in meta:
            tp.append({"scope": meta["scope"], "lora_modules": len(meta["lora_modules"]),
                       "trainable_parameters": meta["trainable_parameters"],
                       "total_parameters": meta["total_parameters"], "dtype": meta["dtype"]})
        log = folder / "train_log.csv"
        if log.exists() and "trainable_parameters" in meta:
            t = pd.read_csv(log)
            last = t[t.epoch > t.epoch.max() - 1]
            slope = np.polyfit(last.step, last.train_loss, 1)[0] * len(last) if len(last) > 2 else None
            row = {"scope": meta["scope"], "last_epoch": float(t.epoch.max()),
                   "train_loss_change_over_last_epoch_fit": slope}
            if lf:
                for split in ("train", "dev"):
                    x = losses[(losses.scope == meta["scope"]) & (losses.split == split) & (losses.region == "all")]
                    x = x.set_index("epoch").loss_per_byte
                    if 15 in x and 20 in x:
                        row[f"{split}_loss_ep15_to_ep20"] = x[20] - x[15]
            conv.append(row)
    if tp:
        pd.DataFrame(tp).to_csv(args.out / "trainable.csv", index=False)
        print("\n" + pd.DataFrame(tp).to_string(index=False))
    if conv:
        cv = pd.DataFrame(conv)
        cv.to_csv(args.out / "convergence.csv", index=False, float_format="%.5f")
        print("\nConvergence (negative = the loss still falls; then 20 epochs did not converge):")
        print(cv.round(5).to_string(index=False))
    print("Wrote", args.out)


if __name__ == "__main__":
    main()

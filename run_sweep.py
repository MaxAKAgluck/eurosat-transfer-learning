import argparse
import glob
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import pandas as pd
import timm
import torch
import yaml

from src.data.eurosat import load_eurosat_tensors, make_stratified_indices
from src.engine.trainer import assert_pytorch_only, train_and_eval
from src.eval.metrics import plot_confusion_matrix, plot_data_efficiency, plot_misclassified, summarize_runs
from src.models.baseline import build_scratch_resnet18
from src.models.cnn import build_resnet50
from src.models.vit import build_vit

assert_pytorch_only()

R50 = "resnet50.a1_in1k"
VIT_SUP = "vit_small_patch16_224.augreg_in1k"
DINO = "vit_small_patch14_dinov2.lvd142m"

FRAC_VALUE = {"1%": 0.01, "5%": 0.05, "10%": 0.10, "100%": 1.0}


def get_experiments(num_classes=10):
    return [
        ("scratch_r18", "Scratch ResNet-18 (64px)", lambda: build_scratch_resnet18(num_classes), dict(img_size=64, head_lr=1e-3, bb_lr=1e-3)),
        ("r50_lp", "ResNet-50 LinearProbe", lambda: build_resnet50("linear", num_classes, R50), dict(head_lr=3e-3)),
        ("r50_partial", "ResNet-50 Partial (layer4)", lambda: build_resnet50("partial", num_classes, R50), dict(head_lr=1e-3, bb_lr=1e-4)),
        ("r50_full", "ResNet-50 Full-FT", lambda: build_resnet50("full", num_classes, R50), dict(head_lr=1e-3, bb_lr=1e-4)),
        ("vit_lp", "ViT-S/16 LinearProbe", lambda: build_vit(VIT_SUP, "linear", num_classes), dict(head_lr=3e-3)),
        ("vit_partial", "ViT-S/16 Partial (last 2)", lambda: build_vit(VIT_SUP, "partial", num_classes), dict(head_lr=1e-3, bb_lr=5e-5)),
        ("vit_full", "ViT-S/16 Full-FT", lambda: build_vit(VIT_SUP, "full", num_classes), dict(head_lr=1e-3, bb_lr=3e-5)),
        ("vit_lora", "ViT-S/16 LoRA r=8", lambda: build_vit(VIT_SUP, "lora", num_classes, lora_r=8), dict(head_lr=1e-3)),
        ("dino_lp", "DINOv2-S/14 LinearProbe", lambda: build_vit(DINO, "linear", num_classes), dict(head_lr=3e-3)),
        ("dino_partial", "DINOv2-S/14 Partial (last 2)", lambda: build_vit(DINO, "partial", num_classes), dict(head_lr=1e-3, bb_lr=5e-5)),
        ("dino_full", "DINOv2-S/14 Full-FT", lambda: build_vit(DINO, "full", num_classes), dict(head_lr=1e-3, bb_lr=3e-5)),
        ("dino_lora", "DINOv2-S/14 LoRA r=8", lambda: build_vit(DINO, "lora", num_classes, lora_r=8), dict(head_lr=1e-3)),
    ]


def prepare_cache(cfg, out_dir, predownload_models=False):
    cache_path = os.path.join(out_dir, "eurosat_cache.pt")
    if not os.path.exists(cache_path):
        repo_id = cfg["dataset"]["repo_id"]
        print("Loading EuroSAT dataset:", repo_id)
        data = load_eurosat_tensors(repo_id=repo_id)
        torch.save(data, cache_path)
        print("Saved cache to", cache_path)

    # Download checkpoints once before launching 2 GPU workers so they don't collide on HF cache
    if predownload_models:
        num_classes = cfg["dataset"]["num_classes"]
        for name, kw in [(R50, {}), (VIT_SUP, {"img_size": 224}), (DINO, {"img_size": 224})]:
            timm.create_model(name, pretrained=True, num_classes=num_classes, **kw)
    return cache_path


def load_done(out_dir):
    by_key = {}
    files = [os.path.join(out_dir, "eurosat_results.jsonl")] + sorted(
        glob.glob(os.path.join(out_dir, "results_shard*.jsonl"))
    )
    for path in files:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    by_key[(r["exp"], r["data"], int(r["seed"]))] = r
    return by_key


def run_jobs(jobs, cfg, cache_path, out_jsonl, out_dir):
    data = torch.load(cache_path, weights_only=False)
    num_classes = cfg["dataset"]["num_classes"]
    exp_map = {name: (key, fn, kw) for key, name, fn, kw in get_experiments(num_classes)}

    train_cfg = cfg.get("training", {})
    wb_cfg = cfg.get("wandb", {})
    first_seed = cfg["seeds"][0]
    preds_dir = os.path.join(out_dir, "preds")
    os.makedirs(preds_dir, exist_ok=True)

    with open(out_jsonl, "a") as fout:
        for job in jobs:
            exp_name = job["exp"]
            frac = job["data"]
            seed = job["seed"]
            exp_key, build_fn, exp_kw = exp_map[exp_name]

            idx = make_stratified_indices(data["y_tr"], FRAC_VALUE[frac], seed, num_classes=num_classes)
            sub_data = {
                "X_tr": data["X_tr"][idx],
                "y_tr": data["y_tr"][idx],
                "X_va": data["X_va"],
                "y_va": data["y_va"],
                "X_te": data["X_te"],
                "y_te": data["y_te"],
            }

            run_cfg = {
                "exp": exp_name,
                "data": frac,
                "seed": seed,
                "steps": cfg["steps"][frac],
                "batch_size": cfg["batch_size"][frac],
                "weight_decay": train_cfg.get("weight_decay", 0.01),
                "label_smoothing": train_cfg.get("label_smoothing", 0.0),
                "warmup_frac": train_cfg.get("warmup_frac", 0.05),
                "grad_clip": train_cfg.get("grad_clip", 1.0),
                "n_evals": train_cfg.get("n_evals", 6),
                "wandb_enabled": wb_cfg.get("enabled", False),
                "wandb_entity": wb_cfg.get("entity"),
                "wandb_project": wb_cfg.get("project", "eurosat-transfer-learning"),
            }
            run_cfg.update(exp_kw)

            model = build_fn()
            if frac == "100%" and seed == first_seed:
                rec, preds, probs = train_and_eval(model, sub_data, run_cfg, return_preds=True)
                np.savez(
                    os.path.join(preds_dir, f"{exp_key}_100_s{seed}.npz"),
                    y_true=data["y_te"].numpy(),
                    y_pred=preds,
                    probs=probs,
                )
            else:
                rec = train_and_eval(model, sub_data, run_cfg)

            fout.write(json.dumps(rec) + "\n")
            fout.flush()

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--only", default=None, help="Only run experiments matching this substring")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--shard", default=None, help="Run a slice of jobs, e.g. 0/2 or 1/2")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.no_wandb:
        cfg.setdefault("wandb", {})["enabled"] = False

    os.makedirs(args.out_dir, exist_ok=True)

    exps = get_experiments(cfg["dataset"]["num_classes"])
    if args.only:
        exps = [e for e in exps if args.only.lower() in e[1].lower()]

    all_jobs = []
    for seed in cfg["seeds"]:
        for frac in cfg["fractions"]:
            for _, exp_name, _, _ in exps:
                all_jobs.append({"exp": exp_name, "data": frac, "seed": seed})

    cache_path = os.path.join(args.out_dir, "eurosat_cache.pt")
    done = load_done(args.out_dir)

    # Single shard mode (used by the 2-GPU launcher below, or manually with --shard 0/2)
    if args.shard:
        shard_idx, n_shards = [int(x) for x in args.shard.split("/")]
        my_jobs = [j for j in all_jobs[shard_idx::n_shards] if (j["exp"], j["data"], j["seed"]) not in done]
        out_jsonl = os.path.join(args.out_dir, f"results_shard{shard_idx}.jsonl")
        print(f"Shard {args.shard}: running {len(my_jobs)} jobs")
        run_jobs(my_jobs, cfg, cache_path, out_jsonl, args.out_dir)
        return

    t0 = time.time()
    pending = [j for j in all_jobs if (j["exp"], j["data"], j["seed"]) not in done]
    print(f"Total jobs: {len(all_jobs)} | Done: {len(done)} | Remaining: {len(pending)}")

    if pending:
        n_gpus = torch.cuda.device_count()
        cache_path = prepare_cache(cfg, args.out_dir, predownload_models=(n_gpus >= 2))

        if n_gpus >= 2 and len(pending) > 1:
            procs = []
            for gpu_id in range(2):
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                cmd = [
                    sys.executable, "-u", __file__,
                    "--config", args.config,
                    "--out-dir", args.out_dir,
                    "--shard", f"{gpu_id}/2",
                ]
                if args.seeds:
                    cmd += ["--seeds"] + [str(s) for s in args.seeds]
                if args.only:
                    cmd += ["--only", args.only]
                if args.no_wandb:
                    cmd.append("--no-wandb")
                procs.append(subprocess.Popen(cmd, env=env))

            codes = [p.wait() for p in procs]
            assert all(c == 0 for c in codes), f"GPU worker failed with exit codes {codes}"
        else:
            out_jsonl = os.path.join(args.out_dir, "eurosat_results.jsonl")
            run_jobs(pending, cfg, cache_path, out_jsonl, args.out_dir)

    # Merge shard outputs and generate summary tables + plots
    all_done = load_done(args.out_dir)
    rows = [all_done[(j["exp"], j["data"], j["seed"])] for j in all_jobs if (j["exp"], j["data"], j["seed"]) in all_done]
    master_jsonl = os.path.join(args.out_dir, "eurosat_results.jsonl")
    with open(master_jsonl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for shard_file in glob.glob(os.path.join(args.out_dir, "results_shard*.jsonl")):
        os.remove(shard_file)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out_dir, "eurosat_results.csv"), index=False)
        summary = summarize_runs(df, out_csv=os.path.join(args.out_dir, "eurosat_summary.csv"))
        print("\n=== EUROSAT SUMMARY ===")
        print(summary.to_string())
        plot_data_efficiency(summary, os.path.join(args.out_dir, "data_efficiency.png"))

        full_rows = [r for r in rows if r["data"] == "100%"]
        if full_rows and os.path.exists(cache_path):
            best = max(full_rows, key=lambda r: r["test_acc"])
            key_by_name = {name: key for key, name, _, _ in get_experiments(cfg["dataset"]["num_classes"])}
            pred_path = os.path.join(args.out_dir, "preds", f"{key_by_name[best['exp']]}_100_s{cfg['seeds'][0]}.npz")
            if os.path.exists(pred_path):
                data = torch.load(cache_path, weights_only=False)
                p = np.load(pred_path)
                plot_confusion_matrix(
                    p["y_true"], p["y_pred"], class_names=data.get("class_names"),
                    title=f"Confusion Matrix - {best['exp']} (100%)",
                    out_path=os.path.join(args.out_dir, "confusion_matrix_best.png"),
                )
                plot_misclassified(
                    data["X_te"], p["y_true"], p["y_pred"], p["probs"],
                    class_names=data.get("class_names"),
                    out_path=os.path.join(args.out_dir, "misclassified_best.png"),
                )

    print(f"Done in {(time.time() - t0) / 60:.1f} min. Outputs in {args.out_dir}")


if __name__ == "__main__":
    main()

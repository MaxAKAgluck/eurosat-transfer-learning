import math
import os
import random
import sys
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src.data.eurosat import preprocess_batch
from src.models.lora import LoRALinear


def assert_pytorch_only():
    assert "tensorflow" not in sys.modules and "keras" not in sys.modules, "PyTorch-only course rule!"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_amp_dtype(device):
    if device.type != "cuda":
        return torch.float32
    # T4 is compute capability 7.5 (no native bf16), so stick to fp16 there
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def get_norm_stats(model, device):
    # ResNet and DINOv2 use ImageNet stats, augreg ViT uses 0.5/0.5
    cfg = getattr(model, "pretrained_cfg", None) or {}
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406)), device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225)), device=device).view(1, 3, 1, 1)
    return mean, std


def split_param_groups(model):
    # Put classifier head and LoRA weights on head_lr (avoid string matching "fc",
    # which also hits ViT MLP layers like blocks.0.mlp.fc1)
    if hasattr(model, "get_classifier"):
        head_mod = model.get_classifier()
    elif hasattr(model, "fc"):
        head_mod = model.fc
    else:
        head_mod = model.head

    fast_ids = {id(p) for p in head_mod.parameters()}
    for m in model.modules():
        if isinstance(m, LoRALinear):
            for p in m.parameters():
                if p.requires_grad:
                    fast_ids.add(id(p))

    head_params = []
    bb_params = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if id(p) in fast_ids:
            head_params.append(p)
        else:
            bb_params.append(p)
    return head_params, bb_params


def set_frozen_bn_eval(model):
    # Keep ImageNet running stats for frozen BatchNorm layers (linear probe / partial FT)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            if m.weight is not None and not m.weight.requires_grad:
                m.eval()


def infinite_batches(dl):
    while True:
        for batch in dl:
            yield batch


@torch.no_grad()
def evaluate(model, x_all, y_all, mean, std, device, img_size=224, bs=256):
    model.eval()
    amp_dtype = get_amp_dtype(device)
    use_amp = device.type == "cuda"
    dl = DataLoader(TensorDataset(x_all, y_all), batch_size=bs)

    all_preds = []
    all_probs = []
    all_tgts = []
    for bx, by in dl:
        x = preprocess_batch(bx.to(device), mean, std, img_size=img_size, train=False)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(probs.argmax(dim=1).cpu().numpy())
        all_tgts.append(by.numpy())

    preds = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)
    tgts = np.concatenate(all_tgts)
    acc = float((preds == tgts).mean())
    f1 = float(f1_score(tgts, preds, average="macro"))
    return acc, f1, preds, probs


def start_wandb(cfg):
    if not cfg.get("wandb_enabled", False):
        return None
    try:
        import wandb
        run_name = f"{cfg.get('exp', 'run')} ({cfg.get('data', '?')}, s{cfg.get('seed', 42)})"
        return wandb.init(
            project=cfg.get("wandb_project", "eurosat-transfer-learning"),
            entity=cfg.get("wandb_entity") or None,
            name=run_name,
            config=cfg,
            reinit=True,
        )
    except Exception as e:
        print("Could not start wandb, running without it:", e)
        return None


def train_and_eval(model, data, cfg, return_preds=False):
    """Train a model for a fixed step budget, pick best val checkpoint, and evaluate on test."""
    assert_pytorch_only()

    t0 = time.time()
    seed = cfg.get("seed", 42)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = get_amp_dtype(device)

    steps = cfg.get("steps", 600)
    bs = cfg.get("batch_size", 64)
    img_size = cfg.get("img_size", 224)
    head_lr = cfg.get("head_lr", 1e-3)
    bb_lr = cfg.get("bb_lr", 5e-5)
    weight_decay = cfg.get("weight_decay", 0.01)
    label_smoothing = cfg.get("label_smoothing", 0.0)
    warmup_frac = cfg.get("warmup_frac", 0.05)
    grad_clip = cfg.get("grad_clip", 1.0)
    n_evals = cfg.get("n_evals", 6)

    x_tr, y_tr = data["X_tr"], data["y_tr"]
    tr_dl = DataLoader(
        TensorDataset(x_tr, y_tr),
        batch_size=min(bs, len(y_tr)),
        shuffle=True,
        drop_last=True,
    )

    model = model.to(device)
    mean, std = get_norm_stats(model, device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    head_params, bb_params = split_param_groups(model)
    groups = []
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    if bb_params:
        groups.append({"params": bb_params, "lr": bb_lr})
    opt = torch.optim.AdamW(groups, weight_decay=weight_decay)
    trainable_params = [p for g in groups for p in g["params"]]

    warmup = int(warmup_frac * steps)

    def lr_lambda(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    use_amp = device.type == "cuda"
    use_scaler = use_amp and (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    eval_every = max(1, steps // n_evals)
    log_every = max(1, steps // 30)
    best_vacc = -1.0
    best_state = None
    batches = infinite_batches(tr_dl)

    wb_run = start_wandb(cfg)
    try:
        model.train()
        set_frozen_bn_eval(model)

        for step in range(steps):
            bx, by = next(batches)
            x = preprocess_batch(bx.to(device), mean, std, img_size=img_size, train=True)
            by = by.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                # Compute CE in fp32 so fp16 on T4 doesn't overflow
                loss = crit(logits.float(), by)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)

            scale_before = scaler.get_scale() if use_scaler else 1.0
            scaler.step(opt)
            scaler.update()
            if not use_scaler or scaler.get_scale() >= scale_before:
                sched.step()

            if wb_run is not None and ((step + 1) % log_every == 0 or step == 0):
                wb_run.log(
                    {"train/loss": float(loss.item()), "train/lr": opt.param_groups[0]["lr"]},
                    step=step + 1,
                )

            if (step + 1) % eval_every == 0 or (step + 1) == steps:
                vacc, vf1, _, _ = evaluate(model, data["X_va"], data["y_va"], mean, std, device, img_size=img_size)
                if wb_run is not None:
                    wb_run.log({"val/acc": vacc * 100.0, "val/f1": vf1}, step=step + 1)
                if vacc > best_vacc:
                    best_vacc = vacc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()
                set_frozen_bn_eval(model)

        if best_state is not None:
            model.load_state_dict(best_state)

        te_acc, te_f1, te_preds, te_probs = evaluate(
            model, data["X_te"], data["y_te"], mean, std, device, img_size=img_size
        )
        dt = time.time() - t0

        rec = {
            "exp": cfg.get("exp", "unnamed"),
            "data": cfg.get("data", "100%"),
            "seed": seed,
            "val_acc": round(best_vacc * 100.0, 2),
            "test_acc": round(te_acc * 100.0, 2),
            "test_f1": round(te_f1, 4),
            "trainable_pct": round(100.0 * trainable / total, 2),
            "sec": round(dt, 1),
        }

        if wb_run is not None:
            wb_run.summary["val/best_acc"] = rec["val_acc"]
            wb_run.summary["test/acc"] = rec["test_acc"]
            wb_run.summary["test/f1"] = rec["test_f1"]
            wb_run.summary["trainable_pct"] = rec["trainable_pct"]
            wb_run.summary["sec"] = rec["sec"]

        print(
            f"{rec['exp']} ({rec['data']}, s{seed}): "
            f"test_acc={rec['test_acc']:.2f}%, f1={rec['test_f1']:.4f}, "
            f"params={rec['trainable_pct']:.2f}%, {rec['sec']}s"
        )
    finally:
        if wb_run is not None:
            wb_run.finish()

    if return_preds:
        return rec, te_preds, te_probs
    return rec

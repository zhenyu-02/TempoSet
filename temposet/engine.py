"""Training, validation-only selection, checkpoint I/O, and locked terminal evaluation."""
import base64
import copy
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from temposet.corruptions import (
    delete_observations,
    iter_test_plans,
    planner_part,
    removal_plans,
    verify_test_plans,
)
from temposet.data.p12 import file_hash, write_json
from temposet.losses import objective, sample_blackout_channels, update_ema
from temposet.model import TempoSet


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def tensor_part(part, device):
    return {k: torch.as_tensor(part[k], device=device) for k in ("values", "mask", "time", "y")}


def batch_at(part, idx):
    return [part[k][idx] for k in ("values", "mask", "time")]


def compute_metrics(y, pred):
    if pred.ndim == 1:
        return dict(
            auprc=float(average_precision_score(y, pred)),
            auroc=float(roc_auc_score(y, pred)) if len(np.unique(y)) > 1 else None,
        )
    y_hat = pred.argmax(axis=-1)
    return dict(
        accuracy=float((y_hat == y).mean()),
        macro_f1=float(f1_score(y, y_hat, average="macro")),
    )


@torch.no_grad()
def predict(model, part, batch_size=128, device="cpu", detail=False):
    model.eval()
    result = {k: [] for k in ("logit", "logit_phys", "logit_miss", "lam")}
    for start in range(0, len(part["y"]), batch_size):
        args = [
            torch.as_tensor(part[k][start : start + batch_size], device=device)
            for k in ("values", "mask", "time")
        ]
        o = model(*args)
        for key in result:
            result[key].append(o[key].float().cpu().numpy())
    result = {k: np.concatenate(v) for k, v in result.items()}
    if result["logit"].ndim == 1:
        result["probability"] = 1.0 / (1.0 + np.exp(-np.clip(result["logit"], -80.0, 80.0)))
    else:
        shifted = result["logit"] - result["logit"].max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        result["probability"] = exp / exp.sum(axis=-1, keepdims=True)
    return result if detail else result["probability"]


def validation_views(val):
    part = planner_part(val)
    views = [val]
    for rate, seed in ((0.3, 342), (0.5, 542)):
        plan = removal_plans(part, rate, seed)["channel"]
        views.append(delete_observations(part, plan))
    return views


def validation_score(model, views, batch_size, device):
    primary_key = "auprc" if getattr(model, "num_classes", 1) == 1 else "macro_f1"
    scores = [compute_metrics(p["y"], predict(model, p, batch_size, device))[primary_key] for p in views]
    return float(np.dot([0.4, 0.3, 0.3], scores)), dict(zip(("clean", "ch30", "ch50"), scores))


def average_state_dicts(states):
    avg = {}
    for k in states[0]:
        vals = [s[k] for s in states]
        if vals[0].is_floating_point():
            avg[k] = (sum(v.float() for v in vals) / len(vals)).to(vals[0].dtype)
        else:
            avg[k] = vals[0].clone()
    return avg


def load_checkpoint(ckpt_path, device="cpu"):
    """Load a self-contained TempoSet checkpoint (with legacy config-key compatibility)."""
    import inspect

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg = dict(checkpoint["model_config"])
    if "n_classes" in raw_cfg and "num_classes" not in raw_cfg:
        raw_cfg["num_classes"] = raw_cfg.pop("n_classes")
    if "use_jepa" in raw_cfg and "use_ema_align" not in raw_cfg:
        raw_cfg["use_ema_align"] = raw_cfg.pop("use_jepa")
    stats = checkpoint["stats"]
    if "signed_log" not in raw_cfg and "signed_values" in stats:
        raw_cfg["signed_log"] = bool(stats["signed_values"])
    if "horizon" not in raw_cfg and "horizon" in stats:
        raw_cfg["horizon"] = float(stats["horizon"])
    valid_keys = set(inspect.signature(TempoSet.__init__).parameters) - {"self", "stats"}
    m_cfg = {k: v for k, v in raw_cfg.items() if k in valid_keys}
    model = TempoSet(stats, **m_cfg).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval(), checkpoint


def default_training(seed=42):
    """Default P12 training hyperparameters for TempoSet."""
    return dict(
        seed=seed,
        lr=9e-4,
        weight_decay=3e-2,
        batch_size=128,
        epochs=40,
        patience=14,
        pos_weight=1.0,
    )


def train_one(train, val, stats, model_config, train_config, output, device="cpu", deadline=None):
    """Train one seed with validation-only selection (no test argument exists in this interface)."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    seed_all(train_config["seed"])

    use_rank = model_config.get("use_rank", False)
    use_miss_iso = model_config.get("use_miss_iso", False)
    m_cfg = {k: v for k, v in model_config.items() if k not in ("use_rank", "use_miss_iso")}
    if "use_jepa" in m_cfg and "use_ema_align" not in m_cfg:
        m_cfg["use_ema_align"] = m_cfg.pop("use_jepa")

    student = TempoSet(stats, **m_cfg).to(device)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    data = tensor_part(train, device)
    views = validation_views(val)
    opt = torch.optim.AdamW(
        student.parameters(),
        lr=train_config["lr"],
        weight_decay=train_config["weight_decay"],
    )
    epochs = train_config["epochs"]
    warmup = min(3, epochs)

    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / warmup
        return 0.5 * (1.0 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, stale, history = -math.inf, 0, []
    top_ema = []
    started = time.monotonic()

    for epoch in range(epochs):
        student.train()
        order = torch.randperm(len(train["y"]), device=device)
        losses = []
        for idx in order.split(train_config["batch_size"]):
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError("Training deadline reached: no terminal test phase.")
            v, m, t = batch_at(data, idx)
            with torch.no_grad():
                f_clean = student.features(v, m, t)
                dropped1 = sample_blackout_channels(f_clean["alive"], 0.10, 0.40)
                dropped2 = sample_blackout_channels(f_clean["alive"], 0.30, 0.65)
                f_drop1 = student.features.mask_features(f_clean, dropped1)
                f_drop2 = student.features.mask_features(f_clean, dropped2)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                h_clean = student.encode_channels(f_clean)
                clean = student.forward_from_channels(h_clean, f_clean)
                drop1 = student.forward_from_channels(h_clean, f_drop1)
                drop2 = student.forward_from_channels(h_clean, f_drop2)
                with torch.no_grad():
                    tea = teacher.forward_features(f_clean) if student.use_ema_align else None
                loss = objective(
                    clean,
                    [drop1, drop2],
                    tea,
                    data["y"][idx],
                    train_config["pos_weight"],
                    student.use_ema_align,
                    use_rank=use_rank,
                    use_miss_iso=use_miss_iso,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training objective")
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0, error_if_nonfinite=False)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()
            update_ema(teacher, student, decay=0.992)
            losses.append(float(loss.detach()))
        schedule.step()

        candidates = []
        for name, mdl in (("student", student), ("ema", teacher)):
            score, split_scores = validation_score(mdl, views, train_config["batch_size"], device)
            candidates.append(dict(name=name, score=score, metrics=split_scores))

        ema_cand = candidates[1]
        if epoch >= 3 or epochs <= 4:
            cpu_sd = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
            top_ema.append((ema_cand["score"], epoch + 1, cpu_sd))
            top_ema.sort(key=lambda x: x[0], reverse=True)
            top_ema = top_ema[:3]

        winner = ema_cand if (epoch >= 4 and epochs > 4) else max(candidates, key=lambda c: c["score"])
        history.append(
            dict(
                epoch=epoch + 1,
                loss=float(np.mean(losses)),
                lr=opt.param_groups[0]["lr"],
                grad_norm=(float(norm) if math.isfinite(float(norm)) else None),
                candidates=candidates,
            )
        )
        if winner["score"] > best:
            best, stale = winner["score"], 0
            chosen = teacher if winner["name"] == "ema" else student
            checkpoint = dict(
                state_dict={k: v.detach().cpu().clone() for k, v in chosen.state_dict().items()},
                model_config=student.config,
                stats={k: torch.as_tensor(v) for k, v in stats.items()},
                train_config=train_config,
                selection={**winner, "epoch": epoch + 1},
                selection_rule=".4*clean+.3*ch30+.3*ch50; val only; seeds 342/542",
            )
            torch.save(checkpoint, out / "best.pt")
        else:
            stale += 1
        write_json(out / "history.json", history)
        print(
            json.dumps(
                dict(
                    epoch=epoch + 1,
                    val_score=round(winner["score"], 6),
                    selected=winner["name"],
                    val={k: round(v, 5) for k, v in winner["metrics"].items()},
                    seconds=round(time.monotonic() - started, 2),
                )
            ),
            flush=True,
        )
        if stale >= train_config["patience"]:
            break

    # Validation-only comparison: single best checkpoint vs in-run Top-3 EMA weight average (SWA)
    if len(top_ema) >= 2:
        swa_sd = average_state_dicts([x[2] for x in top_ema])
        swa_model = TempoSet(stats, **m_cfg).to(device)
        swa_model.load_state_dict(swa_sd)
        swa_score, swa_metrics = validation_score(swa_model, views, train_config["batch_size"], device)
        if swa_score > best:
            checkpoint = dict(
                state_dict=swa_sd,
                model_config=student.config,
                stats={k: torch.as_tensor(v) for k, v in stats.items()},
                train_config=train_config,
                selection=dict(
                    name="swa_top3_ema",
                    score=swa_score,
                    metrics=swa_metrics,
                    epoch=top_ema[0][1],
                    swa_epochs=[x[1] for x in top_ema],
                ),
                selection_rule=".4*clean+.3*ch30+.3*ch50; val only; seeds 342/542",
            )
            torch.save(checkpoint, out / "best.pt")

    model, checkpoint = load_checkpoint(out / "best.pt", device=device)
    selection = dict(
        **checkpoint["selection"],
        checkpoint_sha256=file_hash(out / "best.pt"),
        epochs_completed=len(history),
        seconds=time.monotonic() - started,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    write_json(out / "selection.json", selection)
    return model.eval(), selection


def final_test(model, test, output, split_id=1, synthetic=False, batch_size=128, device="cpu", dataset="p12"):
    """One-shot locked terminal evaluation across clean + 27 fixed deletion plans."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "TEST_STARTED.json").open("x") as f:
        json.dump(dict(time=time.time(), split_id=split_id, synthetic=synthetic), f)
    hashes = verify_test_plans(test, split_id=split_id, synthetic=synthetic, dataset=dataset)
    write_json(
        out / "plan_verification.json",
        dict(sha256=hashes, reference_matched=(not synthetic and dataset == "p12" and split_id == 1), synthetic=synthetic, dataset=dataset),
    )

    base = predict(model, test, batch_size, device, detail=True)
    rows, corrupt = [], {0.3: [], 0.5: []}
    stay_ids = (
        np.asarray(test["ids"], dtype=str)
        if "ids" in test and test["ids"] is not None
        else np.asarray([f"idx_{i:06d}" for i in range(len(test["y"]))], dtype=str)
    )
    repeat_preds = dict(
        stay_ids=stay_ids,
        y=np.asarray(test["y"], dtype=np.int64),
        clean=np.asarray(base["probability"], dtype=np.float32),
    )
    pp = planner_part(test)
    for key, rate, repeat, mode, seed, plan in iter_test_plans(test):
        changed = delete_observations(pp, plan)
        p = predict(model, changed, batch_size, device)
        repeat_preds[f"{mode}_{rate}_{repeat}"] = np.asarray(p, dtype=np.float32)
        rows.append(
            dict(
                key=key,
                target_rate=rate,
                repeat=repeat,
                mode=mode,
                seed=seed,
                plan_sha256=hashes[key],
                deleted_cells=int(plan.sum()),
                realized_rate=float(plan.sum() / max(1, test["mask"].sum())),
                **compute_metrics(test["y"], p),
            )
        )
        if mode == "channel" and rate in corrupt:
            corrupt[rate].append(p)

    clean_m = compute_metrics(test["y"], base["probability"])
    if getattr(model, "num_classes", 1) == 1:
        summary = dict(
            clean=clean_m["auprc"],
            clean_auroc=clean_m["auroc"],
            ch30=float(np.mean([r["auprc"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.3])),
            ch50=float(np.mean([r["auprc"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.5])),
            ch30_auroc=float(np.mean([r["auroc"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.3])),
            ch50_auroc=float(np.mean([r["auroc"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.5])),
        )
    else:
        summary = dict(
            clean_acc=clean_m["accuracy"],
            clean_f1=clean_m["macro_f1"],
            ch30_acc=float(np.mean([r["accuracy"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.3])),
            ch50_acc=float(np.mean([r["accuracy"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.5])),
            ch30_f1=float(np.mean([r["macro_f1"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.3])),
            ch50_f1=float(np.mean([r["macro_f1"] for r in rows if r["mode"] == "channel" and r["target_rate"] == 0.5])),
        )

    report = dict(
        synthetic=synthetic,
        split_id=split_id,
        n_test=len(test["y"]),
        summary=summary,
        rows=rows,
    )
    write_json(out / "diagnostics.json", report)
    np.savez_compressed(out / "per_repeat_preds.npz", **repeat_preds)

    if getattr(model, "num_classes", 1) == 1:
        def rounded(a, decimals=6):
            return [round(float(x), decimals) for x in a]

        counts = test["mask"].sum(1).astype("<u2")
        export = dict(
            schema=1,
            synthetic=synthetic,
            ids=stay_ids.tolist(),
            y=test["y"].tolist(),
            clean=rounded(base["probability"]),
            ch30=rounded(np.mean(corrupt[0.3], 0)),
            ch50=rounded(np.mean(corrupt[0.5], 0)),
            logit_phys=rounded(base["logit_phys"], 5),
            logit_miss=rounded(base["logit_miss"], 5),
            lam=rounded(base["lam"]),
            counts=dict(
                dtype="<u2",
                shape=list(counts.shape),
                base64=base64.b64encode(counts.tobytes()).decode(),
            ),
            threshold=0.5,
        )
        (out / "badcase_export.json").write_text(
            json.dumps(export, separators=(",", ":"), allow_nan=False)
        )

    write_json(out / "TEST_COMPLETED.json", dict(n_plans=27, time=time.time(), synthetic=synthetic))
    return report


def run_session(parts, stats, metadata, configs, seeds, output, training, device, deadline=None, synthetic=False):
    """Freeze one validation winner per seed BEFORE any test prediction."""
    out = Path(output)
    if out.exists():
        raise FileExistsError("Use a fresh output directory; never overwrite a run.")
    out.mkdir(parents=True)
    pkg_dir = Path(__file__).resolve().parent
    write_json(
        out / "protocol.json",
        dict(
            data=metadata,
            configs=configs,
            seeds=seeds,
            training=training,
            device=device,
            test_policy="terminal phase only after all validation winners are frozen",
            source_sha256={
                str(p.relative_to(pkg_dir)): file_hash(p)
                for p in sorted(pkg_dir.rglob("*.py"))
            },
            versions=dict(
                python=platform.python_version(),
                torch=torch.__version__,
                numpy=np.__version__,
                sklearn=sklearn.__version__,
                cuda=torch.version.cuda,
            ),
            argv=sys.argv,
            gpu=torch.cuda.get_device_name() if device == "cuda" else None,
        ),
    )
    write_json(out / "stats.json", {k: np.asarray(v).tolist() for k, v in stats.items()})
    winners = {}
    for seed in seeds:
        candidates = []
        for config in configs:
            cfg = {k: v for k, v in config.items() if k != "name"}
            cfg_training = {**training, "seed": seed}
            path = out / f"seed{seed}" / config["name"]
            _, selection = train_one(
                parts["train"], parts["val"], stats, cfg, cfg_training, path, device, deadline
            )
            candidates.append(dict(path=str(path), config=config, selection=selection))
        winners[seed] = max(candidates, key=lambda c: c["selection"]["score"])
    write_json(out / "validation_selection.json", winners)

    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("No time remaining for final tests.")
    with (out / "TEST_PHASE_STARTED.json").open("x") as f:
        json.dump(dict(time=time.time(), seeds=seeds), f)

    reports = {}
    for seed, winner in winners.items():
        model, _ = load_checkpoint(Path(winner["path"]) / "best.pt", device=device)
        reports[seed] = final_test(
            model,
            parts["test"],
            out / f"seed{seed}" / "test",
            split_id=metadata.get("split_id", 1),
            synthetic=synthetic,
            batch_size=training["batch_size"],
            device=device,
            dataset=metadata.get("dataset", "p12"),
        )
    result = dict(
        seeds={str(s): r["summary"] for s, r in reports.items()},
        synthetic=synthetic,
    )
    write_json(out / "session_result.json", result)
    return result

"""Binary training and evaluation derived from the archived 3/8 runner (see legacy/protocol.json)."""
from __future__ import annotations
import math
import time
import numpy as np
import torch
from core_experiment import (BATCH_SIZE, COLORS, LR, PlannedStop, colored_batch, digest,
    initial_model, load_checkpoint, model_hash, now, palette, ptag, read_json, restore_rng,
    rng_state, save_checkpoint, save_npz, should_evaluate_recovery, stable_seed, write_csv, write_json)
STOP_REQUESTED = False

def binary_ids(source, digits):
    ids = np.asarray(source["ids"], dtype=np.int64)
    test = np.asarray(source["test_ids"], dtype=np.int64)
    return ids[np.isin(source["labels"][ids], digits)], test[np.isin(source["test_labels"][test], digits)]


def stratified_split(ids, labels, seed, digits):
    """One disjoint 40/40/20 split per seed; invariant to p/exposure length."""
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(ids[labels[ids] == d]) for d in digits]
    if min(map(len, groups)) < 5:
        raise ValueError("At least five source images per digit are needed for each split.")
    pieces = {"exposure": [], "recovery": [], "validation": []}
    for group in groups:
        n = len(group)
        a, b = round(n * .4), round(n * .4)
        pieces["exposure"].append(group[:a])
        pieces["recovery"].append(group[a:a+b])
        pieces["validation"].append(group[a+b:])
    out = {k: np.concatenate(v) for k, v in pieces.items()}
    joined = np.concatenate(list(out.values()))
    if len(joined) != len(ids) or len(np.unique(joined)) != len(ids) or set(joined) != set(ids):
        raise ValueError("Train source split overlaps or loses items.")
    return out


def assign_binary_colors(labels, p, seed, digits):
    if not math.isfinite(p) or not .5 <= p <= 1.:
        raise ValueError("Binary aligned-color probability must be in [0.5,1].")
    rng = np.random.default_rng(seed)
    out = np.empty(len(labels), dtype=np.uint8)
    for digit, aligned_color, opposite in zip(digits, COLORS, reversed(COLORS)):
        ix = rng.permutation(np.flatnonzero(labels == digit))
        aligned = round(len(ix) * p)
        out[ix[:aligned]] = aligned_color
        out[ix[aligned:]] = opposite
        if abs(int((out[labels == digit] == aligned_color).sum()) - len(ix)*p) > .500001:
            raise ValueError("Biased/neutral color distribution verification failed.")
    return out


def make_shared_design(root, source, ids, test_ids, seed, p_values, exposure_epochs, recovery_epochs, name, digits):
    folder = root / "shared" / name / f"seed{seed}"
    splits = stratified_split(ids, source["labels"], stable_seed(name, seed, "split"), digits)
    hue = np.random.default_rng(stable_seed(name, seed, "hue")).uniform(
        -5., 5., len(source["labels"])
    ).astype(np.float32)
    test_hue = np.random.default_rng(stable_seed(name, seed, "test_hue")).uniform(
        -5., 5., len(source["test_labels"])
    ).astype(np.float32)
    arrays = {**splits, "test_ids": test_ids, "hue": hue, "test_hue": test_hue,
              "digits": np.asarray(digits, dtype=np.int64), "colors": np.asarray(COLORS, dtype=np.int64)}
    frequencies = {}
    for p in p_values:
        k = f"exposure_{ptag(p)}"
        arrays[k] = assign_binary_colors(source["labels"][splits["exposure"]], p,
                                         stable_seed(name, seed, "exposure_color"), digits)
        frequencies[k] = {str(d): {str(c): int((arrays[k][source["labels"][splits["exposure"]] == d] == c).sum())
                                   for c in COLORS} for d in digits}
    for e in range(1, recovery_epochs + 1):
        k = f"recovery_colors_{e}"
        arrays[k] = assign_binary_colors(source["labels"][splits["recovery"]], .5,
                                         stable_seed(name, seed, "recovery_color", e), digits)
        frequencies[k] = {str(d): {str(c): int((arrays[k][source["labels"][splits["recovery"]] == d] == c).sum())
                                   for c in COLORS} for d in digits}
        if e > 1 and np.array_equal(arrays[k], arrays[f"recovery_colors_{e-1}"]):
            raise ValueError("Two consecutive recovery color allocations are identical.")
    for e in range(1, max(exposure_epochs) + 1):
        arrays[f"exposure_order_{e}"] = np.random.default_rng(
            stable_seed(name, seed, "exposure_order", e)
        ).permutation(len(splits["exposure"]))
    for e in range(1, recovery_epochs + 1):
        arrays[f"recovery_order_{e}"] = np.random.default_rng(
            stable_seed(name, seed, "recovery_order", e)
        ).permutation(len(splits["recovery"]))
    path = folder / "design.npz"
    if path.exists():
        with np.load(path) as old:
            if set(old.files) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                raise ValueError("Shared design differs from existing run; use another --output.")
    else:
        save_npz(path, **arrays)
    write_json(folder / "color_counts.json", frequencies)
    write_json(folder / "manifest.json", {"seed": seed, "source": name,
        "design_sha256": digest(path), "counts": {k: len(v) for k, v in splits.items()},
        "classes": list(digits), "colors": list(COLORS), "exposure_epochs": exposure_epochs,
        "recovery_epochs": recovery_epochs, "same_hue_per_source": True})
    return {**arrays, "palette": palette(hue), "test_palette": palette(test_hue), "hash": digest(path)}


def binary_metrics(predictions, digits, pair):
    """predictions has columns for colors (3,8); values are class IDs (0,1)."""
    pred = np.asarray(predictions)
    ys = np.asarray(digits)
    if pred.ndim != 2 or pred.shape != (len(ys), 2) or len(ys) == 0:
        raise ValueError("Predictions must be nonempty N x 2 matrix.")
    if not np.isin(pred, (0, 1)).all() or not np.isin(ys, pair).all():
        raise ValueError("Invalid binary predictions or original digit labels.")
    target = (ys == pair[1]).astype(np.uint8)
    right = pred == target[:, None]
    aligned_ix = (ys == pair[1]).astype(np.int64)
    arange = np.arange(len(ys))
    aligned = float(right[arange, aligned_ix].mean())
    conflict = float(right[arange, 1-aligned_ix].mean())
    flip = float((pred[:, 0] != pred[:, 1]).mean())
    mean = float(right.mean())
    q = float(right.all(axis=1).mean())
    gap = aligned - conflict
    if not np.isclose(q, mean-flip/2., atol=1e-12):
        raise AssertionError("Binary all-colors identity Q = M - F/2 failed.")
    return {"mean_color_accuracy": mean, "all_colors_accuracy": q,
            "aligned_accuracy": aligned, "conflict_accuracy": conflict,
            "neutral_accuracy": mean, "shortcut_gap": gap, "abs_shortcut_gap": abs(gap),
            "flip_rate": flip, "recovery_score": mean * (1-abs(gap))*(1-flip),
            f"digit{pair[0]}_q": float(right[ys == pair[0]].all(axis=1).mean()) if (ys == pair[0]).any() else None,
            f"digit{pair[1]}_q": float(right[ys == pair[1]].all(axis=1).mean()) if (ys == pair[1]).any() else None}


def evaluate(model, images, labels, source_ids, rgb_palette, device, batch_size, digits):
    """Exact paired evaluation of BOTH colors of SAME source; no training or RNG change."""
    saved_rng = rng_state()
    was_training = model.training
    out = np.empty((len(source_ids), 2), dtype=np.uint8)
    started = time.perf_counter()
    max_sources = max(1, batch_size // 2)
    try:
        model.eval()
        with torch.inference_mode():
            for st in range(0, len(source_ids), max_sources):
                ids = source_ids[st:st+max_sources]
                t = torch.as_tensor(ids, dtype=torch.long)
                gray = images[t].to(device=device, dtype=torch.float32)/255.
                rgb = rgb_palette[t][:, COLORS].to(device)
                pair = (gray[:, None, None, :, :] * rgb[:, :, :, None, None]).flatten(0, 1)
                result = torch.cat([model(chunk).argmax(1).cpu() for chunk in pair.split(batch_size)])
                out[st:st+len(ids)] = result.reshape(-1,2).numpy().astype(np.uint8)
    finally:
        model.train(was_training)
        restore_rng(saved_rng)
    return out, binary_metrics(out, labels[source_ids], digits), time.perf_counter()-started


def run_path(root, protocol, seed, p, exposure_epochs, source, design, args, name, digits):
    path = root / "runs" / name / f"seed{seed}" / f"exp{exposure_epochs:02d}" / ptag(p)
    path.mkdir(parents=True, exist_ok=True)
    run_id = f"{name}_s{seed}_exp{exposure_epochs}_{ptag(p)}"
    model = initial_model(seed).to(args.device)
    initial_hash = model_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    expected = {"protocol_hash": protocol["protocol_hash"], "design_hash": design["hash"],
                "initial_model_sha256": initial_hash, "run_id": run_id}
    latest = path / "latest.json"
    if latest.exists():
        pointer = read_json(latest)
        checkpoint = path / pointer["file"]
        if digest(checkpoint) != pointer["sha256"]:
            raise ValueError("Latest checkpoint hash mismatch; refusing to resume.")
        state = load_checkpoint(checkpoint)
        if any(state.get(k) != v for k,v in expected.items()):
            raise ValueError("Checkpoint's protocol, seed design, or initialization differs.")
        model.load_state_dict(state.pop("model"))
        optimizer.load_state_dict(state.pop("optimizer"))
        restore_rng(state.pop("rng"))
    else:
        state = {**expected, "epoch_index": 0, "next_batch": 0, "global_step": 0,
                 "recovery_step": 0, "recovery_samples_seen": 0, "exposure_samples_seen": 0,
                 "loss_sum": 0., "correct": 0, "samples": 0,
                 "observations": [], "train_log": [], "prediction_blocks": [],
                 "elapsed_seconds": 0.}
    write_json(path / "config.json", {**expected, "dataset": name, "digits": list(digits), "colors": list(COLORS), "seed": seed,
        "p": p, "exposure_epochs": exposure_epochs, "recovery_epochs": args.recovery_epochs,
        "num_exposure": len(design["exposure"]), "num_recovery": len(design["recovery"]),
        "num_validation": len(design["validation"]), "num_test": len(design["test_ids"]),
        "batch_size": args.batch_size, "checkpoint_every_steps": args.checkpoint_every_steps,
        "late_eval_interval": args.late_eval_interval})
    initial_path = root / "shared" / name / f"seed{seed}" / "initial_model.pt"
    if not initial_path.exists():
        saved_rng = rng_state()
        save_checkpoint(initial_path, initial_model(seed).state_dict())
        restore_rng(saved_rng)
    if model_hash(model) != initial_hash and not latest.exists():
        raise ValueError("Initial model hash changed unexpectedly.")
    buffer = []
    base_elapsed = state["elapsed_seconds"]
    started = time.perf_counter()

    def checkpoint_now():
        # Persist predictions BEFORE checkpoint pointer; orphan blocks are harmless on crash.
        if buffer:
            steps = np.asarray([step for step, _ in buffer], dtype=np.int32)
            values = np.stack([prediction for _,prediction in buffer])
            name = f"validation_block_{steps[0]:07d}_{steps[-1]:07d}.npz"
            predpath = path / "raw" / "predictions" / name
            save_npz(predpath, steps=steps, predictions=values,
                     targets=source["labels"][design["validation"]],
                     class_ids=(source["labels"][design["validation"]] == digits[1]).astype(np.uint8),
                     digits=np.array(digits),
                     source_ids=design["validation"], color_ids=np.asarray(COLORS))
            relative = predpath.relative_to(root).as_posix()
            checksum = digest(predpath)
            positions = {int(step): i for i,step in enumerate(steps)}
            for row in state["observations"]:
                if row["recovery_step"] in positions and "predictions_file" not in row:
                    row["predictions_file"] = relative
                    row["predictions_index"] = positions[row["recovery_step"]]
                    row["predictions_sha256"] = checksum
            state["prediction_blocks"].append({"file": relative, "sha256": checksum,
                                               "from_step": int(steps[0]), "to_step": int(steps[-1])})
            buffer.clear()
        state["elapsed_seconds"] = base_elapsed + time.perf_counter()-started
        ckpt = path / "checkpoints" / f"step_{state['global_step']:07d}.pt"
        save_checkpoint(ckpt, {**state, "model": model.state_dict(),
                               "optimizer": optimizer.state_dict(), "rng": rng_state()})
        write_json(latest, {"file": ckpt.relative_to(path).as_posix(), "sha256": digest(ckpt)})
        write_json(path / "metrics.json", state["observations"])
        write_csv(path / "train_log.csv", state["train_log"],
                  fields=["phase","epoch","loss","accuracy","num_sources","global_step"])
        write_json(path / "status.json", {"run_id":run_id,
            "training_complete": state["epoch_index"] >= exposure_epochs + args.recovery_epochs,
            "global_step":state["global_step"], "recovery_step":state["recovery_step"],
            "epoch_index":state["epoch_index"],"next_batch":state["next_batch"],"updated_at":now()})
        # Keep each completed epoch and the latest intermediate resume checkpoint.
        # The test phase reads the frozen t=0,5,10,20 checkpoints after training.
        keep = {ckpt.name} | {f"step_{row['global_step']:07d}.pt" for row in state["train_log"]}
        for stale in (path / "checkpoints").glob("step_*.pt"):
            if stale.name not in keep:
                stale.unlink()

    def observe():
        predictions, values, seconds = evaluate(model, source["images"], source["labels"],
            design["validation"], design["palette"], args.device, args.eval_batch_size, digits)
        t = state["recovery_step"]
        total_batches = math.ceil(len(design["recovery"])/args.batch_size)
        rec_epoch = 0 if not t else math.ceil(t/total_batches)
        epoch_batch = t - (rec_epoch-1)*total_batches if t else 0
        # This is the exact cumulative number of training sources, including
        # the smaller final batch; checkpoints preserve it across resumes.
        actual = state["recovery_samples_seen"] / len(design["recovery"])
        if t and not math.isclose(actual, (rec_epoch-1) + min(
                epoch_batch*args.batch_size, len(design["recovery"])) / len(design["recovery"]),
                abs_tol=1e-10):
            raise ValueError("Recovery step and image count disagree.")
        row = {"run_id":run_id,"dataset":name,"seed":seed,"p":p,
               "exposure_epochs":exposure_epochs,"split":"validation","recovery_epoch":rec_epoch,
               "actual_recovery_epoch":actual,"recovery_step":t,
               "global_step":state["global_step"],
               "recovery_epoch_step":epoch_batch,
               "recovery_samples_seen":state["recovery_samples_seen"],
               "exposure_samples_seen":state["exposure_samples_seen"],
               "num_sources":len(design["validation"]),
               "num_colors":2,"num_exposure":len(design["exposure"]),
               "num_recovery":len(design["recovery"]),"initial_model_sha256":initial_hash,
               "design_sha256":design["hash"],"digits":list(digits),"evaluation_seconds":seconds,
               "elapsed_seconds":base_elapsed+time.perf_counter()-started, **values}
        state["observations"].append(row)
        buffer.append((t, predictions))
        print(f"[{run_id}] step {t:4}/{args.recovery_epochs*total_batches} "
              f"Q={values['all_colors_accuracy']:.4f} M={values['mean_color_accuracy']:.4f} "
              f"G={values['shortcut_gap']:+.4f} F={values['flip_rate']:.4f} "
              f"S={values['recovery_score']:.4f}", flush=True)

    if state["epoch_index"] >= exposure_epochs + args.recovery_epochs:
        return path
    print(f"[{run_id}] resume epoch_index={state['epoch_index']}, "
          f"batch={state['next_batch']}, step={state['recovery_step']}", flush=True)
    while state["epoch_index"] < exposure_epochs + args.recovery_epochs:
        index = state["epoch_index"]
        is_exposure = index < exposure_epochs
        phase = "exposure" if is_exposure else "recovery"
        epoch = index+1 if is_exposure else index-exposure_epochs+1
        ids = design[phase]
        order = design[f"{phase}_order_{epoch}"]
        colors = design[f"exposure_{ptag(p)}"] if is_exposure else design[f"recovery_colors_{epoch}"]
        batches = math.ceil(len(ids)/args.batch_size)
        for bi in range(state["next_batch"], batches):
            positions = order[bi*args.batch_size:(bi+1)*args.batch_size]
            ix = ids[positions]
            model.train()
            x = colored_batch(source["images"], ix, colors[positions], design["palette"], args.device)
            targets = torch.as_tensor((source["labels"][ix] == digits[1]).astype(np.int64), device=args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits, targets)
            if not torch.isfinite(loss):
                raise ValueError(f"{run_id}: nonfinite training loss")
            loss.backward()
            optimizer.step()
            state["global_step"] += 1
            state["next_batch"] = bi+1
            state["loss_sum"] += float(loss.detach()) * len(ix)
            state["correct"] += int((logits.argmax(1)==targets).sum())
            state["samples"] += len(ix)
            if is_exposure:
                state["exposure_samples_seen"] += len(ix)
            else:
                state["recovery_step"] += 1
                state["recovery_samples_seen"] += len(ix)
                if should_evaluate_recovery(epoch, bi + 1, batches, args.late_eval_interval):
                    observe()
            end = bi+1 == batches
            if end:
                state["train_log"].append({"phase":phase,"epoch":epoch,
                    "loss":state["loss_sum"]/state["samples"],
                    "accuracy":state["correct"]/state["samples"],
                    "num_sources":state["samples"],"global_step":state["global_step"]})
                state.update(epoch_index=index+1, next_batch=0, loss_sum=0., correct=0, samples=0)
                if is_exposure and epoch == exposure_epochs:
                    observe()  # Baseline t=0: AFTER exactly E biased exposure epochs.
                    before = model_hash(model)
                    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
                    if optimizer.state or model_hash(model) != before:
                        raise ValueError("Adam reset must preserve model weights and drop Adam moments.")
            stop = STOP_REQUESTED or (args.stop_after_steps is not None and state["global_step"] >= args.stop_after_steps)
            if end or stop or (not is_exposure and state["recovery_step"] % args.checkpoint_every_steps == 0) or (
                is_exposure and state["global_step"] % args.checkpoint_every_steps == 0
            ):
                checkpoint_now()
            if stop:
                raise PlannedStop(f"Saved {run_id} at global step {state['global_step']}. Rerun to resume.")
    return path


def evaluate_test_endpoints(root, protocol, path, source, design, args, digits):
    config = read_json(path / "config.json")
    obs = read_json(path / "metrics.json")
    already = read_json(path / "test_metrics.json") if (path / "test_metrics.json").exists() else []
    k = math.ceil(len(design["recovery"])/args.batch_size)
    expected = sorted({epoch*k for epoch in (0, 5, 10, 20, args.recovery_epochs)
                       if epoch <= args.recovery_epochs})
    for t in expected:
        if any(row["recovery_step"] == t for row in already):
            continue
        row = next(row for row in obs if row["recovery_step"] == t)
        checkpoint = root / row["checkpoint_file"] if "checkpoint_file" in row else None
        if checkpoint is None or not checkpoint.exists():
            # Each evaluation is followed by a checkpoint only at t=0 or epoch boundary.
            steps = sorted((int(f.stem.split("_")[-1]), f) for f in (path / "checkpoints").glob("step_*.pt"))
            needed_global = int(row["global_step"])
            matches = [f for step, f in steps if step == needed_global]
            if not matches:
                raise ValueError(f"Missing saved checkpoint for official test step={t}.")
            checkpoint = matches[0]
        state = load_checkpoint(checkpoint)
        model = initial_model(config["seed"]).to(args.device)
        model.load_state_dict(state["model"])
        pred,metrics,seconds = evaluate(model, source["test_images"], source["test_labels"],
            design["test_ids"], design["test_palette"], args.device, args.eval_batch_size, digits)
        predpath = path / "raw" / "predictions" / f"test_step{t:07d}.npz"
        save_npz(predpath, predictions=pred, source_ids=design["test_ids"],
            targets=source["test_labels"][design["test_ids"]], color_ids=np.asarray(COLORS),
            class_ids=(source["test_labels"][design["test_ids"]] == digits[1]).astype(np.uint8),
            digits=np.array(digits), steps=np.array([t], dtype=np.int32))
        already.append({**row, "split":"test", "num_sources":len(design["test_ids"]),
            "predictions_file":predpath.relative_to(root).as_posix(),
            "predictions_index":0,"predictions_sha256":digest(predpath),
            "evaluation_seconds":seconds,"elapsed_seconds":None,**metrics})
        write_json(path / "test_metrics.json", already)
        print(f"[{config['run_id']}] official TEST step={t} Q={metrics['all_colors_accuracy']:.4f}", flush=True)



"""Verified GPU continuation. Only the scheduler may select a production job."""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import math
import os
import shutil
import signal
import sys
import time

from common import (EXT, PARENT, check_anchors, child, ext_protocol, jobs, now,
                    object_hash, read, require, runrel, server_context, sha, write)


def tree_equal(left, right):
    if type(left) != type(right):
        return False
    if isinstance(left, torch.Tensor):
        a, b = left.detach().cpu(), right.detach().cpu()
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(tree_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(tree_equal(a, b) for a, b in zip(left, right))
    return left == right


def rng_valid(rng):
    require(set(rng) == {"cpu", "cuda"} and isinstance(rng["cuda"], list) and
            len(rng["cuda"]) == torch.cuda.device_count() == 1, "missing per-device CUDA RNG")
    for t in [rng["cpu"], *rng["cuda"]]:
        require(isinstance(t, torch.Tensor) and t.dtype == torch.uint8 and t.ndim == 1
                and t.numel() > 0, "malformed RNG state")


def compare_adam(model, saved, step):
    opt = torch.optim.Adam(model.parameters(), lr=e.LR)
    require(tree_equal(opt.state_dict()["param_groups"], saved["param_groups"]),
            "Adam hyperparameters or parameter order differ")
    ids = saved["param_groups"][0]["params"]
    require(len(ids) == len(set(ids)) == len(list(model.parameters()))
            and set(saved["state"]) == set(ids), "Adam parameter coverage differs")
    for index, param in zip(ids, model.parameters()):
        slot = saved["state"][index]
        require(set(slot) == {"step", "exp_avg", "exp_avg_sq"} and
                slot["step"].numel() == 1 and slot["step"].item() == step,
                "missing or incorrect Adam update counter")
        for name in ("exp_avg", "exp_avg_sq"):
            moment = slot[name]
            require(moment.shape == param.shape and moment.dtype == param.dtype == torch.float32
                    and bool(torch.isfinite(moment).all()), "invalid Adam moments")
    opt.load_state_dict(copy.deepcopy(saved))
    require(tree_equal(saved, opt.state_dict()), "Adam restore round trip differs")


def get_state(root, job):
    path = root / runrel(job)
    ptr = read(path / "latest.json")
    ckpt = child(path, ptr["file"])
    require(sha(ckpt) == ptr["sha256"], "committed checkpoint digest differs")
    return e.load_checkpoint(ckpt), ptr


def verify_prediction(root, row, source, design, preds=None):
    path = child(root, row["predictions_file"])
    require(sha(path) == row["predictions_sha256"], "prediction content digest differs")
    ids = design["validation"] if row["split"] == "validation" else design["test_ids"]
    labels = source["labels" if row["split"] == "validation" else "test_labels"][ids]
    with np.load(path, allow_pickle=False) as a:
        require(np.array_equal(a["source_ids"], ids) and np.array_equal(a["targets"], labels)
                and np.array_equal(a["color_ids"], e.COLORS), "prediction design differs")
        stored = a["predictions"]
        if row["split"] == "validation":
            i = row["predictions_index"]
            require(a["steps"][i] == row["recovery_step"], "prediction step differs")
            stored = stored[i]
        if preds is not None:
            require(np.array_equal(stored, preds), "epoch-5 validation predictions differ")
        require(all(e.binary_metrics(stored, labels)[m] == row[m] for m in e.METRICS),
                "raw prediction metrics differ")
        return stored


def prepared(job, args, protocol):
    source, previous = sw.load_inputs(PARENT, protocol, job)
    name = job["dataset"] + "_38"
    shared = EXT / "shared" / name / f"seed{job['seed']}"
    shared.mkdir(parents=True, exist_ok=True)
    with FileLock(str(shared / "design.lock")):
        ids, test_ids = e.binary_ids(source)
        design = e.make_shared_design(EXT, source, ids, test_ids, job["seed"],
                    args.p_values, args.exposure_epochs, 10, name)
        additions = {f"recovery_{k}_{i}" for i in range(6, 11) for k in ("colors", "order")}
        require(set(design) - set(previous) == additions and set(previous) <= set(design),
                "unexpected design fields")
        for k in set(previous) - {"hash"}:
            require(np.array_equal(previous[k], design[k]), f"parent design prefix differs: {k}")
        src = PARENT / "shared" / name / f"seed{job['seed']}" / "initial_model.pt"
        initial = shared / "initial_model.pt"
        if not initial.exists():
            e.atomic(initial, lambda out: out.write(src.read_bytes()))
        require(sha(initial) == sha(src), "initial model file differs")
    return source, previous, design


def boundary(job, source, previous, design, args, protocol, new):
    path = PARENT / runrel(job)
    require(all(g.is_done(PARENT, phase, job, protocol["protocol_hash"]) for phase in ("train", "test")),
            "missing parent completion markers")
    cfg, status = read(path / "config.json"), read(path / "status.json")
    s, ptr = get_state(PARENT, job)
    k = math.ceil(len(design["recovery"]) / args.batch_size)
    n = len(design["recovery"])
    exposure = job["exposure"]
    ek = math.ceil(len(design["exposure"]) / args.batch_size)
    t = 5*k
    counts = dict(epoch_index=exposure + 5, next_batch=0, global_step=exposure*ek+t,
                  recovery_step=t, recovery_samples_seen=5*n,
                  exposure_samples_seen=exposure*len(design["exposure"]),
                  loss_sum=0., correct=0, samples=0)
    run_id = f"{job['dataset']}_38_s{job['seed']}_exp{exposure}_{e.ptag(job['p'])}"
    model = e.initial_model(job["seed"]).to("cuda")
    init_hash = e.model_hash(model)
    expected = dict(protocol_hash=protocol["protocol_hash"], design_hash=previous["hash"],
                    initial_model_sha256=init_hash, run_id=run_id)
    require(all(s[k] == cfg[k] == v for k, v in expected.items()), "parent run metadata differs")
    require(cfg["dataset"] == job["dataset"] + "_38" and cfg["seed"] == job["seed"]
            and cfg["p"] == job["p"] and cfg["exposure_epochs"] == exposure and
            cfg["recovery_epochs"] == 5 and cfg["batch_size"] == 64 and cfg["late_eval_interval"] == 1
            and cfg["checkpoint_every_steps"] == 25 and
            all(cfg["num_" + key] == len(design[key]) for key in ("exposure", "recovery", "validation"))
            and cfg["num_test"] == len(design["test_ids"]), "parent config or denominators differ")
    require(status["training_complete"] is True and all(s[k] == v for k,v in counts.items())
            and all(status[key] == s[key] for key in ("run_id","global_step","recovery_step",
                                                      "epoch_index","next_batch")), "parent counters differ")
    initial = PARENT / "shared" / cfg["dataset"] / f"seed{job['seed']}" / "initial_model.pt"
    require(tree_equal(model.state_dict(), e.load_checkpoint(initial)), "initial model tensor mismatch")
    require(tree_equal(s["observations"], read(path / "metrics.json")) and
            [r["recovery_step"] for r in s["observations"]] == list(range(t+1)),
            "parent observation sequence differs")
    with (path / "train_log.csv").open(encoding="utf-8-sig", newline="") as f:
        log = list(csv.DictReader(f))
    require(len(log) == len(s["train_log"]) == exposure+5 and
            all(all(raw[key] == str(value) for key,value in row.items())
                for raw,row in zip(log,s["train_log"])), "parent epoch log differs")
    model.load_state_dict(s["model"], strict=True)
    require(tree_equal(s["model"], model.state_dict()) and
            all(v.dtype == torch.float32 and bool(torch.isfinite(v).all())
                for v in s["model"].values()), "invalid final model")
    compare_adam(model, s["optimizer"], t)
    rng_valid(s["rng"])
    e.restore_rng(s["rng"])
    require(tree_equal(s["rng"], e.rng_state()), "CPU/CUDA RNG restore differs")
    pred, values, _ = e.evaluate(model, source["images"], source["labels"], design["validation"],
                                 design["palette"], "cuda", args.eval_batch_size)
    final = s["observations"][-1]
    verify_prediction(PARENT, final, source, design, pred)
    require(all(final[key] == values[key] for key in e.METRICS) and
            tree_equal(s["rng"], e.rng_state()), "boundary reproduction or RNG preservation failed")
    link = dict(job=job, parent_run=runrel(job).as_posix(), parent_protocol_hash=protocol["protocol_hash"],
                parent_design_hash=previous["hash"], design_hash=design["hash"],
                parent_latest=ptr, parent_final_model_hash=e.model_hash(model), counters=counts,
                initial_model_hash=init_hash, boundary_prediction_sha256=final["predictions_sha256"],
                adam_step=t, cpu_rng=True, cuda_rng_count=len(s["rng"]["cuda"]),
                validation_prediction_cells=pred.size, new_protocol_hash=new["protocol_hash"],
                parent_observation_count=len(s["observations"]), verified=True)
    # Encode a new protocol identity only after complete verification. The original
    # run_path enforces this identity on every resume and never receives a parent output root.
    s.update(protocol_hash=new["protocol_hash"], design_hash=design["hash"],
             parent_link=link, observations=[], train_log=[], prediction_blocks=[])
    return s, link


class BlindLog(io.TextIOBase):
    def write(self, text):
        # Preserve progress while holding all new metric values behind the scope freeze.
        if text.strip():
            print(text.split(" Q=")[0], file=sys.__stdout__, flush=True)
        return len(text)


def train(root, job, state, link, source, design, args, new, stop=None):
    path = root / runrel(job)
    path.mkdir(parents=True, exist_ok=True)
    final = path / "latest.json"
    if not final.exists():
        bridge = path / "checkpoints" / f"step_{state['global_step']:07d}.pt"
        e.save_checkpoint(bridge, state)
        e.write_json(final, {"file": bridge.relative_to(path).as_posix(), "sha256": sha(bridge)})
    current, _ = get_state(root, job)
    require(tree_equal(current["parent_link"], link) and current["protocol_hash"] == new["protocol_hash"]
            and current["design_hash"] == design["hash"], "extension ancestry mismatch")
    t = current["recovery_step"]
    n, k = len(design["recovery"]), math.ceil(len(design["recovery"]) / 64)
    epoch, bi = divmod(t, k)
    require(5*k <= t <= 10*k and current["global_step"] == link["counters"]["global_step"]+t-5*k
            and current["epoch_index"] == job["exposure"]+epoch and current["next_batch"] == bi
            and current["recovery_samples_seen"] == epoch*n+min(n,bi*64)
            and current["samples"] == min(n,bi*64)
            and current["exposure_samples_seen"] == link["counters"]["exposure_samples_seen"]
            and [r["recovery_step"] for r in current["observations"]] == list(range(5*k+1,t+1)),
            "extension checkpoint counters or observations differ")
    check_model = e.initial_model(job["seed"]).to("cuda")
    check_model.load_state_dict(current["model"], strict=True)
    compare_adam(check_model, current["optimizer"], t)
    rng_valid(current["rng"])
    e.restore_rng(current["rng"])
    require(tree_equal(e.rng_state(), current["rng"]), "extension RNG round trip differs")
    e.verify_predictions(root, current["observations"])
    sw.reconcile_committed_checkpoint(path, job["exposure"], 10)
    shared = root / "shared" / (job["dataset"]+"_38") / f"seed{job['seed']}"
    origin = EXT / "shared" / (job["dataset"]+"_38") / f"seed{job['seed']}" / "initial_model.pt"
    if root != EXT:
        shared.mkdir(parents=True, exist_ok=True)
        dest = shared / "initial_model.pt"
        if not dest.exists():
            e.atomic(dest, lambda out: out.write(origin.read_bytes()))
        require(sha(dest) == sha(origin), "branch initial model differs")
    args = copy.copy(args)
    args.recovery_epochs = 10
    args.stop_after_steps = None if stop is None else link["counters"]["global_step"]+stop
    started = time.monotonic()
    try:
        with contextlib.redirect_stdout(BlindLog()):
            e.run_path(root,new,job["seed"],job["p"],job["exposure"],source,design,args,
                       name=job["dataset"]+"_38")
    except e.PlannedStop:
        if e.STOP_REQUESTED:
            raise SystemExit(130)
        if stop is None:
            raise
    s, _ = get_state(root, job)
    require(s["recovery_step"] == (10*k if stop is None else 5*k+stop), "unexpected saved step")
    return s, time.monotonic()-started


def bench(job, s, link, source, design, args, new):
    root = EXT / "benchmark" / job["id"] / str(time.time_ns())
    a, b = root / "continuous", root / "split"
    x, seconds = train(a,job,s,link,source,design,args,new,25)
    train(b,job,s,link,source,design,args,new,2)
    y, split_seconds = train(b,job,s,link,source,design,args,new,25)
    excluded = {"elapsed_seconds","observations","prediction_blocks"}
    require(tree_equal({k:v for k,v in x.items() if k not in excluded},
                       {k:v for k,v in y.items() if k not in excluded}),
            "split/resume model/Adam/RNG/counters/epoch accumulators differ")
    ignored = {"elapsed_seconds","evaluation_seconds","predictions_file","predictions_index","predictions_sha256"}
    require(len(x["observations"]) == len(y["observations"]) == 25, "benchmark coverage differs")
    for left, right in zip(x["observations"], y["observations"]):
        require({k:v for k,v in left.items() if k not in ignored}
                == {k:v for k,v in right.items() if k not in ignored}, "split validation metadata differs")
        require(np.array_equal(verify_prediction(a,left,source,design),
                               verify_prediction(b,right,source,design)), "split predictions differ")
    return {"job": job, "gate": "passed", "at": now(), "steps": 25, "split_at_step": 2,
            "direct_seconds": seconds, "direct_seconds_per_step": seconds/25,
            "resumed_23_steps_seconds": split_seconds, "includes": ["train","full_validation","save","readback"],
            "model_adam_rng_and_predictions_exact": True, "root": str(root),
            "parent_link": link, "protocol_hash": new["protocol_hash"]}


def final_test(path, job, state, source, design, args):
    row = state["observations"][-1]
    require(row["actual_recovery_epoch"] == 10 and row["recovery_epoch_step"] ==
            math.ceil(len(design["recovery"])/64), "test requested before epoch 10")
    model = e.BinarySmallCNN().to("cuda")
    model.load_state_dict(state["model"])
    ids = design["test_ids"]
    pred,metrics,seconds = e.evaluate(model, source["test_images"],source["test_labels"],
                                      ids,design["test_palette"],"cuda",args.eval_batch_size)
    predpath = path / "raw/predictions" / f"test_step{row['recovery_step']:07d}.npz"
    e.save_npz(predpath,predictions=pred,source_ids=ids,targets=source["test_labels"][ids],
               color_ids=np.asarray(e.COLORS))
    test = {**row, "split":"test", "num_sources":len(ids), "predictions_file":
            predpath.relative_to(EXT).as_posix(), "predictions_index":0,
            "predictions_sha256":sha(predpath), "evaluation_seconds": seconds, "elapsed_seconds":None, **metrics}
    verify_prediction(EXT, test,source,design,pred)
    e.write_json(path / "test_metrics.json", [test])


def main():
    global e, g, sw, np, torch, FileLock
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("benchmark","production"))
    parser.add_argument("job", choices=[j["id"] for j in jobs(include_p090=True)])
    cli = parser.parse_args()
    server_context()
    check_anchors(PARENT)
    require(read(EXT / "parent_audit.json")["job_integrity"][cli.job]["usable"],
            "selected parent content did not pass the full-manifest audit")
    new = ext_protocol()
    require(new == read(EXT / "protocol.json"), "extension code/protocol changed")
    sys.path.insert(0, str(PARENT / "provenance/code"))
    import core_experiment as e, server_worker as sw, gpu_server as g, numpy as np, torch
    from filelock import FileLock
    require(os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-") and
            torch.cuda.device_count() == 1, "one physical UUID must map to local cuda:0")
    args = sw.experiment_args(PARENT,read(PARENT / "config.json"))
    e.configure("cuda", args.num_threads)
    protocol = sw.check_protocol(PARENT,args)
    job = next(j for j in jobs(include_p090=True) if j["id"] == cli.job)
    if cli.mode == "production":
        scope = read(EXT / "scope.json")
        require(scope["sha256"] == object_hash({k:v for k,v in scope.items() if k != "sha256"})
                and scope["protocol_hash"] == new["protocol_hash"] and job in scope["jobs"],
                "job outside frozen scope")
        gate = read(EXT / "gates" / (job["dataset"] + ".json"))
        require(gate["gate"] == "passed" and gate["protocol_hash"] == new["protocol_hash"],
                "dataset split/restart gate missing")
    source, prev, design = prepared(job,args,protocol)
    state, link = boundary(job,source,prev,design,args,protocol,new)
    write(EXT / "parent_links" / (job["id"]+".json"),link)
    if cli.mode == "benchmark":
        report = bench(job,state,link,source,design,args,new)
        write(EXT / "gates" / (job["dataset"]+".json"),report)
        return
    def stop(signum, frame):
        e.STOP_REQUESTED = True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    path = EXT / runrel(job)
    with FileLock(str(EXT / (job["id"]+".lock")), timeout=0):
        state, seconds = train(EXT,job,state,link,source,design,args,new)
        final_test(path,job,state,source,design,args)
        rows = read(path/"metrics.json") + read(path/"test_metrics.json")
        receipt = e.verify_predictions(EXT, rows)
        pointer = read(path/"latest.json")
        names = {x["predictions_file"] for x in rows}
        names.update((runrel(job)/f).as_posix() for f in (
            "latest.json","config.json","status.json","train_log.csv","metrics.json","test_metrics.json",pointer["file"]))
        receipt.update(at=now(), job=job, parent_link=link, protocol_hash=new["protocol_hash"],
                       seconds=seconds, artifacts={n:sha(EXT/n) for n in sorted(names)})
        write(EXT / "done" / (job["id"]+".json"),receipt)


if __name__ == "__main__":
    main()

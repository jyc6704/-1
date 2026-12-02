"""Internal single-GPU worker. Launch through gpu_server.py."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

from filelock import FileLock
import core_experiment as e
from gpu_server import all_jobs, job_path, marker_path, is_done


def experiment_args(root, config):
    return SimpleNamespace(**{k: v for k, v in config.items() if k not in ("version", "data_root")},
        data_root=Path(config["data_root"]), output=root,
        offline=os.environ.get("SSHS_OFFLINE") == "1", analyze_only=False,
        publish=False, no_keep_awake=True, stop_after_steps=None)


def check_protocol(root, args):
    current = e.protocol_for(args)
    stored = e.read_json(root / "protocol.json")
    if current != stored:
        raise ValueError("Code, environment or experiment parameters changed; refusing incompatible resume")
    return stored


def check_ready(root, protocol, dataset=None):
    ready = e.read_json(root / "prepared" / "ready.json")
    if ready["protocol_hash"] != protocol["protocol_hash"]:
        raise ValueError("Prepared sources belong to another protocol")
    for name, sha in ready["artifacts"].items():
        # Each worker verifies its own source and shared seed designs.
        if dataset and name.startswith("prepared/") and name != f"prepared/{dataset}.pt":
            continue
        if e.digest(root / name) != sha:
            raise ValueError("Prepared source/design checksum mismatch: " + name)
    return ready


def prepare(root, args):
    e.configure(args.device, args.num_threads)
    protocol = e.protocol_for(args)
    e.setup(root, protocol)
    if (root / "prepared" / "ready.json").exists():
        check_ready(root, protocol)
        print("Prepared sources and shared designs verified; reusing them.", flush=True)
        return
    artifacts = {}
    for base in args.datasets:
        print(f"Preparing {base} once for all GPU workers...", flush=True)
        source = e.prepare_source(root, base, e.load_source(base, args.data_root, not args.offline),
                                  1000 if args.smoke else None)
        name = base + "_38"
        ids, test_ids = e.binary_ids(source)
        e.source_preview(root, name, source, ids)
        source_path = root / "prepared" / (base + ".pt")
        e.save_checkpoint(source_path, source)
        artifacts[source_path.relative_to(root).as_posix()] = e.digest(source_path)
        for seed in args.seeds:
            e.make_shared_design(root, source, ids, test_ids, seed, args.p_values,
                                 args.exposure_epochs, args.recovery_epochs, name=name)
            folder = root / "shared" / name / f"seed{seed}"
            initial = folder / "initial_model.pt"
            e.save_checkpoint(initial, e.initial_model(seed).state_dict())
            for path in (folder / "design.npz", initial, folder / "manifest.json", folder / "color_counts.json"):
                artifacts[path.relative_to(root).as_posix()] = e.digest(path)
        del source
    e.write_json(root / "prepared" / "ready.json", {"protocol_hash": protocol["protocol_hash"],
                                                   "artifacts": artifacts})
    print("Preparation complete; workers only read shared input files.", flush=True)


def load_inputs(root, protocol, job):
    check_ready(root, protocol, job["dataset"])
    source = e.load_checkpoint(root / "prepared" / (job["dataset"] + ".pt"))
    path = root / "shared" / (job["dataset"] + "_38") / f"seed{job['seed']}" / "design.npz"
    with e.np.load(path) as archive:
        arrays = {k: archive[k].copy() for k in archive.files}
    design = {**arrays, "palette": e.palette(arrays["hue"]),
              "test_palette": e.palette(arrays["test_hue"]), "hash": e.digest(path)}
    return source, design


def reconcile_committed_checkpoint(path, exposure, recovery_epochs):
    """Repair metadata when a kill happened after latest.json but before metrics.json.

    latest.json is the commit point. Ignore uncommitted newer artifacts; replay
    those optimizer steps from the committed model/Adam/RNG state.
    """
    pointer_path = path / "latest.json"
    if not pointer_path.exists():
        return
    pointer = e.read_json(pointer_path)
    checkpoint = path / pointer["file"]
    if e.digest(checkpoint) != pointer["sha256"]:
        raise ValueError("Committed checkpoint checksum mismatch")
    state = e.load_checkpoint(checkpoint)
    e.write_json(path / "metrics.json", state["observations"])
    e.write_csv(path / "train_log.csv", state["train_log"],
                fields=["phase", "epoch", "loss", "accuracy", "num_sources", "global_step"])
    e.write_json(path / "status.json", {"run_id": state["run_id"],
        "training_complete": state["epoch_index"] >= exposure + recovery_epochs,
        "global_step": state["global_step"], "recovery_step": state["recovery_step"],
        "epoch_index": state["epoch_index"], "next_batch": state["next_batch"], "updated_at": e.now()})


def write_done(root, phase, job, protocol):
    path = job_path(root, job)
    latest = e.read_json(path / "latest.json")
    paths = [path / "config.json", path / "latest.json", path / latest["file"],
             path / "metrics.json", path / "train_log.csv"]
    if phase == "test":
        paths += [path / "test_metrics.json"]
    artifacts = {p.relative_to(root).as_posix(): e.digest(p) for p in paths}
    e.write_json(marker_path(root, phase, job), {"status": "complete", "job": job,
        "protocol_hash": protocol["protocol_hash"], "artifacts": artifacts,
        "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "finished_at": e.now()})


def run_job(root, args, phase, job):
    e.configure(args.device, args.num_threads)
    protocol = check_protocol(root, args)
    with FileLock(str(root / "tasks" / (job["id"] + ".lock")), timeout=0):
        if is_done(root, phase, job, protocol["protocol_hash"]):
            return
        source, design = load_inputs(root, protocol, job)
        path = job_path(root, job)
        if phase == "train":
            reconcile_committed_checkpoint(path, job["exposure"], args.recovery_epochs)
            e.run_path(root, protocol, job["seed"], job["p"], job["exposure"],
                       source, design, args, name=job["dataset"] + "_38")
            status = e.read_json(path / "status.json")
            expected = args.recovery_epochs * math.ceil(len(design["recovery"]) / args.batch_size)
            rows = e.read_json(path / "metrics.json")
            if not status["training_complete"] or [r["recovery_step"] for r in rows] != list(range(expected + 1)):
                raise ValueError("Missing recovery steps; training cannot be marked complete")
        else:
            if not is_done(root, "train", job, protocol["protocol_hash"]):
                raise ValueError("Test requested before training completed")
            e.evaluate_test_endpoints(root, protocol, path, source, design, args)
        write_done(root, phase, job, protocol)


def report(root, config):
    protocol = e.read_json(root / "protocol.json")
    # Reporting may run without GPUs. Verify code identity without invoking CUDA.
    for name, checksum in protocol["code_sha256"].items():
        if e.digest(e.HERE / name) != checksum:
            raise ValueError("Reporting code changed: " + name)
    jobs = all_jobs(config)
    complete = all(is_done(root, phase, j, protocol["protocol_hash"])
                   for phase in ("train", "test") for j in jobs)
    e.build_report(root, protocol, complete=complete)
    print(f"Report verified: {'complete' if complete else 'partial'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["prepare", "train", "test", "report"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job")
    cli = parser.parse_args(argv)
    root = cli.output.resolve()
    config = e.read_json(root / "config.json")
    if config["late_eval_interval"] != 1:
        raise ValueError("This server study requires evaluation at EVERY recovery step")
    args = experiment_args(root, config)
    if cli.phase == "report":
        report(root, config)
        return 0
    if cli.phase == "prepare":
        prepare(root, args)
        return 0
    jobs = {j["id"]: j for j in all_jobs(config)}
    if cli.job not in jobs:
        raise ValueError("Unknown experiment job")
    (root / "tasks").mkdir(exist_ok=True)
    def request_stop(signum, frame):
        e.STOP_REQUESTED = True
        print("Stop requested; committing at the next safe optimizer-step boundary.", flush=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    run_job(root, args, cli.phase, jobs[cli.job])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except e.PlannedStop as exc:
        print(str(exc), flush=True)
        sys.exit(130)

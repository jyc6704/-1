"""One command for the complete, four-GPU SSHS recovery study.

Independent experiments are scheduled per GPU. No distributed gradient updates.
Only standard-library imports are used before argument parsing / dry-run.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
WORKER = HERE / "server_worker.py"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def all_jobs(config):
    jobs = [{"dataset": d, "seed": s, "exposure": e, "p": p,
             "id": f"{d}_s{s}_e{e:02d}_p{round(p*100):03d}"}
            for d in config["datasets"] for s in config["seeds"]
            for e in config["exposure_epochs"] for p in config["p_values"]]
    # Larger datasets / longer exposures first, to reduce the final idle tail.
    return sorted(jobs, key=lambda j: (-(4 if j["dataset"] == "emnist_digits" else 1)
                                      * (j["exposure"] + config["recovery_epochs"]),
                                      j["seed"], j["p"], j["id"]))


def job_path(root, job):
    return (root / "runs" / (job["dataset"] + "_38") / f"seed{job['seed']}"
            / f"exp{job['exposure']:02d}" / f"p{round(job['p']*100):03d}")


def marker_path(root, phase, job):
    return root / "tasks" / phase / (job["id"] + ".json")


def is_done(root, phase, job, protocol_hash):
    marker = marker_path(root, phase, job)
    if not marker.exists():
        return False
    data = read_json(marker)
    if data.get("protocol_hash") != protocol_hash or data.get("status") != "complete":
        raise ValueError(f"Incompatible completion marker: {marker}")
    for relative, checksum in data["artifacts"].items():
        path = root / relative
        if not path.is_file() or digest(path) != checksum:
            raise ValueError(f"Completed task artifact changed: {path}")
    return True


def gpu_slots(indices):
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
        check=True, capture_output=True, text=True)
    available = {}
    for row in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
        if len(row) >= 3:
            available[int(row[0])] = {"index": int(row[0]), "uuid": row[1].strip(),
                                      "name": row[2].strip()}
    missing = set(indices) - set(available)
    if missing:
        raise ValueError(f"Requested GPU indices do not exist: {sorted(missing)}")
    selected = [available[i] for i in indices]
    if len({s["name"] for s in selected}) != 1:
        raise ValueError("This reproducible study requires the same GPU model in every slot.")
    return selected


def child_env(slot, threads):
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=slot["uuid"],
               OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", MPLBACKEND="Agg")
    return env


def command(phase, root, job=None):
    result = [sys.executable, "-u", str(WORKER), "--phase", phase,
              "--output", str(root)]
    if job is not None:
        result += ["--job", job["id"]]
    return result


def stop_workers(active, grace=60):
    for item in active.values():
        if item["process"].poll() is None:
            item["process"].terminate()  # Worker defers SIGTERM to its next safe checkpoint.
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and any(
            x["process"].poll() is None for x in active.values()):
        time.sleep(.2)
    for item in active.values():
        if item["process"].poll() is None:
            item["process"].kill()
        item["process"].wait()
        item["stream"].close()


def run_single(phase, root, env=None):
    proc = subprocess.Popen(command(phase, root), cwd=HERE, env=env,
                            start_new_session=os.name != "nt")
    try:
        while proc.poll() is None:
            time.sleep(.5)
        if proc.returncode != 0:
            raise RuntimeError(f"{phase} worker failed (exit {proc.returncode})")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def run_phase(root, config, phase, jobs, slots, protocol_hash):
    remaining = deque(j for j in jobs if not is_done(root, phase, j, protocol_hash))
    completed = len(jobs) - len(remaining)
    active = {}
    print(f"{phase}: {completed}/{len(jobs)} already complete", flush=True)
    try:
        while remaining or active:
            for slot_number, slot in enumerate(slots):
                if slot_number in active or not remaining:
                    continue
                job = remaining.popleft()
                log = root / "logs" / phase / (job["id"] + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                stream = log.open("ab", buffering=0)
                try:
                    proc = subprocess.Popen(command(phase, root, job), cwd=HERE,
                        env=child_env(slot, config["num_threads"]), stdout=stream,
                        stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
                except BaseException:
                    stream.close()
                    raise
                active[slot_number] = {"process": proc, "job": job, "stream": stream}
                print(f"GPU {slot['index']}: {phase} {job['id']} -> {log}", flush=True)
            finished = []
            for slot_number, item in active.items():
                code = item["process"].poll()
                if code is None:
                    continue
                item["stream"].close()
                if code != 0:
                    raise RuntimeError(f"{phase} failed: {item['job']['id']} (exit {code}); see its log")
                if not is_done(root, phase, item["job"], protocol_hash):
                    raise RuntimeError("Worker exited without a committed completion marker")
                completed += 1
                finished.append(slot_number)
                print(f"{phase}: {completed}/{len(jobs)} finished", flush=True)
            for slot_number in finished:
                del active[slot_number]
            write_json(root / "status.json", {"status": "running", "phase": phase,
                "completed": completed, "total": len(jobs),
                "active": [x["job"]["id"] for x in active.values()]})
            if active:
                time.sleep(.5)
    finally:
        stop_workers(active)


def save_manifest(root):
    # Logs and status are operational records, not immutable research artifacts.
    entries = [{"file": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                "sha256": digest(p)} for p in sorted(root.rglob("*"))
               if p.is_file() and p.suffix not in (".tmp", ".lock", ".log")
               and p.name not in ("file_manifest.json", "status.json")]
    write_json(root / "file_manifest.json", entries)


def verify_manifest(root):
    for record in read_json(root / "file_manifest.json"):
        path = root / record["file"]
        if not path.is_file() or path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
            raise ValueError(f"Saved artifact changed: {path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3],
                        help="nvidia-smi indices; each is bound by UUID")
    parser.add_argument("--datasets", nargs="+", choices=["mnist", "emnist_digits"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--p-values", nargs="+", type=float)
    parser.add_argument("--exposure-epochs", nargs="+", type=int)
    parser.add_argument("--recovery-epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--checkpoint-every-steps", type=int, default=25)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--data-root", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="small REAL-data run; not research results")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="show task plan; no GPU/download/training")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="CPU validation / development only")
    parser.add_argument("--cpu-workers", type=int, default=1)
    args = parser.parse_args(argv)
    args.datasets = args.datasets or (["mnist"] if args.smoke else ["mnist", "emnist_digits"])
    args.seeds = sorted(args.seeds if args.seeds is not None else ([42, 43] if args.smoke else [42, 43, 44]))
    args.p_values = sorted(args.p_values if args.p_values is not None else ([.5, .99] if args.smoke else [.5, .8, .9, .99]))
    args.exposure_epochs = sorted(args.exposure_epochs if args.exposure_epochs is not None else ([1, 2] if args.smoke else [4, 8, 16, 24, 32]))
    args.recovery_epochs = args.recovery_epochs if args.recovery_epochs is not None else (2 if args.smoke else 5)
    args.output = (args.output or HERE / "results" / ("smoke" if args.smoke else "full")).resolve()
    for name in ("gpus", "datasets", "seeds", "p_values", "exposure_epochs"):
        values = getattr(args, name)
        if not values or len(values) != len(set(values)):
            parser.error(f"{name}: empty or duplicate values")
    if any(x < 0 for x in args.gpus) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("GPU indices / seeds out of range")
    if .5 not in args.p_values or any(not .5 <= p <= 1 or round(p, 2) != p for p in args.p_values):
        parser.error("p values must include neutral .5 and have two decimal places in [.5, 1]")
    if any(e < 1 for e in args.exposure_epochs) or any(getattr(args, k) < 1 for k in
        ("recovery_epochs", "batch_size", "eval_batch_size", "checkpoint_every_steps", "num_threads", "cpu_workers")):
        parser.error("Counts, intervals and thread numbers must be positive")
    return args


def make_config(args):
    keys = ("datasets", "seeds", "p_values", "exposure_epochs", "recovery_epochs",
            "batch_size", "eval_batch_size", "checkpoint_every_steps", "num_threads", "smoke")
    return {**{k: getattr(args, k) for k in keys}, "version": 1,
            "device": "cpu" if args.cpu else "cuda", "late_eval_interval": 1,
            "data_root": str(args.data_root.resolve())}


def main(argv=None):
    args = parse_args(argv)
    config = make_config(args)
    jobs = all_jobs(config)
    if args.dry_run:
        print(json.dumps({"config": config, "training_runs": len(jobs), "test_runs": len(jobs),
            "gpus": args.gpus, "output": str(args.output), "jobs": jobs}, ensure_ascii=False, indent=2))
        return 0
    def stop_launcher(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_launcher)
    from filelock import FileLock
    root = args.output
    if args.analyze_only and not (root / "config.json").exists():
        raise ValueError("No saved run to analyze")
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".server.lock"), timeout=0):
        if args.analyze_only:
            if (root / "file_manifest.json").exists():
                verify_manifest(root)
            run_single("report", root)
            if read_json(root / "processed" / "verification.json")["status"] == "complete":
                save_manifest(root)
            return 0
        if (root / "config.json").exists():
            if read_json(root / "config.json") != config:
                raise ValueError("Saved experiment configuration differs; use the original settings or a new --output")
        else:
            if any(root.iterdir()) and any(p.name != ".server.lock" for p in root.iterdir()):
                raise ValueError("Output directory is not empty and is not a server run")
            write_json(root / "config.json", config)
        if (root / "status.json").exists() and read_json(root / "status.json").get("status") == "complete":
            verify_manifest(root)
            print(f"Already complete and verified: {root / 'analysis_brief.md'}")
            return 0
        slots = ([{"index": f"cpu-{i}", "uuid": "", "name": "cpu"} for i in range(args.cpu_workers)]
                 if args.cpu else gpu_slots(args.gpus))
        print(f"{len(jobs)} experiments, {len(slots)} independent workers; every recovery step is evaluated.", flush=True)
        try:
            prep_env = child_env(slots[0], config["num_threads"])
            prep_env["SSHS_OFFLINE"] = "1" if args.offline else "0"
            run_single("prepare", root, prep_env)
            protocol_hash = read_json(root / "protocol.json")["protocol_hash"]
            run_phase(root, config, "train", jobs, slots, protocol_hash)
            # No official test observations until ALL training jobs are complete.
            run_phase(root, config, "test", jobs, slots, protocol_hash)
            write_json(root / "status.json", {"status": "verifying", "training_runs": len(jobs)})
            run_single("report", root, prep_env)
            if read_json(root / "processed" / "verification.json")["status"] != "complete":
                raise RuntimeError("Full report was not verified complete")
            save_manifest(root)
            write_json(root / "status.json", {"status": "complete", "training_runs": len(jobs),
                "test_runs": len(jobs), "output": str(root)})
        except BaseException as exc:
            write_json(root / "status.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                              "error": str(exc)})
            raise
    print(f"Complete: {root / 'analysis_brief.md'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("Stopped. Run the SAME command to resume committed checkpoints.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

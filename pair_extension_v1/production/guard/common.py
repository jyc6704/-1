"""11/25 continuation identity, immutable parent and atomic metadata."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PARENT = PROJECT / "results/full"
EXT = PROJECT / "analysis_1125_extension_20261125"
PARENT_PROTOCOL = "476359855c4a918af305551e84d9fb98fe0b0d4a94eb426d8fbc3f2969534e29"
ANCHORS = {
    "file_manifest.json": "23cdc26e0ad455e5f8acab74071ff148df7c78edb9f9b065fa84a224a5617927",
    "protocol.json": "c0e1ad994490986cdee1c6c51c7af718b30b0873da5d6688b7e1669b0fc7e645",
    "prepared/ready.json": "c4fd4b14a9b314b7029588d612fd04dc43638a31281c31584af1898949665718",
    "config.json": "ee7f6e1474c85bb60455896a328a6f389449dd32ceeec2507a01bc8769cf9830",
}
DRIVERS = ("common.py", "continuation.py", "scheduler.py")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(data)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def child(root, rel):
    root = Path(root).resolve()
    path = root / rel
    require(not Path(rel).is_absolute() and path.resolve().is_relative_to(root)
            and path.resolve() == path and path != root, f"unsafe relative path: {rel}")
    return path


def server_context():
    import getpass
    require(getpass.getuser() == "wonjun092" and PARENT.resolve(strict=True) == PARENT
            and EXT.resolve(strict=True) == EXT and HERE == EXT / "code",
            "unexpected account, parent or isolated deployment path")
    require(os.environ.get("PYTHONDONTWRITEBYTECODE") == "1" and
            (EXT / "owner.txt").read_text().strip() == "task_e197e4b7e44b",
            "deployment marker or bytecode protection missing")


def check_anchors(root):
    for rel, expected in ANCHORS.items():
        require(sha(child(root, rel)) == expected, f"parent anchor differs: {rel}")
    protocol = read(root / "protocol.json")
    unhashed = {k: v for k, v in protocol.items() if k != "protocol_hash"}
    require(object_hash(unhashed) == protocol["protocol_hash"] == PARENT_PROTOCOL,
            "parent protocol hash differs")
    for name, expected in protocol["code_sha256"].items():
        require(sha(child(root, "provenance/code/" + name)) == expected, f"source differs: {name}")
    return protocol


def full_audit(root):
    protocol = check_anchors(root)
    manifest = read(root / "file_manifest.json")
    require(len(manifest) == len({r["file"] for r in manifest}) == 6043, "invalid parent manifest")
    by_name = {r["file"]: r["sha256"] for r in manifest}
    missing, invalid = [], []
    checked = 0
    for r in manifest:
        path = child(root, r["file"])
        if not path.is_file():
            missing.append(r["file"])
        elif path.stat().st_size != r["bytes"] or sha(path) != r["sha256"]:
            invalid.append(r["file"])
        else:
            checked += 1
    # Cross-check the nested authorization for all prepared arrays, raw archives,
    # train/test markers, checkpoint pointers and both sets of prediction references.
    nested = 0
    def check(rel, digest):
        nonlocal nested
        require(by_name.get(rel) == digest, f"nested manifest disagrees: {rel}")
        nested += 1
    ready = read(root / "prepared/ready.json")
    require(ready["protocol_hash"] == protocol["protocol_hash"], "prepared protocol differs")
    for path, digest in ready["artifacts"].items():
        check(path, digest)
    for d in ("mnist", "emnist_digits"):
        path = root / f"raw_sources/{d}/manifest.json"
        if path.is_file():
            for rec in read(path)["files"]:
                check(rec["file"], rec["sha256"])
    for marker in sorted((root / "tasks").glob("*/*.json")):
        meta = read(marker)
        require(meta["protocol_hash"] == PARENT_PROTOCOL and meta["status"] == "complete",
                f"parent task not verified: {marker.name}")
        for path, digest in meta["artifacts"].items():
            check(path, digest)
    for pointer in sorted((root / "runs").glob("*/*/*/*/latest.json")):
        ref = read(pointer)
        check((pointer.parent / ref["file"]).relative_to(root).as_posix(), ref["sha256"])
        for typ in ("metrics.json", "test_metrics.json"):
            if not (pointer.parent / typ).is_file():
                continue
            for rec in read(pointer.parent / typ):
                check(rec["predictions_file"], rec["predictions_sha256"])
    absent = set(missing + invalid)
    job_integrity = {}
    for j in jobs(include_p090=True):
        run = runrel(j).as_posix() + "/"
        required = {r for r in by_name if r.startswith((run, "raw_sources/"+j["dataset"]+"/",
                         "provenance/code/", "shared/"))}
        required.update(ANCHORS.keys() - {"file_manifest.json"})
        required.update({f"prepared/{j['dataset']}.pt", f"tasks/train/{j['id']}.json",
                         f"tasks/test/{j['id']}.json"})
        bad = sorted(required & absent)
        if not (root / run / "status.json").is_file():
            bad.append(run+"status.json")
        job_integrity[j["id"]] = {"required_count":len(required), "usable":not bad, "unverified":bad}
    return {"at": now(), "root": str(root), "anchors": ANCHORS, "protocol": PARENT_PROTOCOL,
            "manifest_entries": len(manifest), "verified_files": checked, "missing": missing,
            "mismatch": invalid, "nested_references": nested, "complete": not (missing or invalid),
            "job_integrity": job_integrity}


def jobs(datasets=("emnist_digits", "mnist"), include_p090=False):
    rows = []
    probabilities = (.5,.99,.9) if include_p090 else (.5,.99)
    for d, exposure, seed, p in itertools.product(datasets, (32, 4), (42, 43, 44), probabilities):
        key = f"{d}_s{seed}_e{exposure:02d}_p{round(p*100):03d}"
        rows.append(dict(dataset=d, exposure=exposure, seed=seed, p=p, id=key))
    return rows


def runrel(j):
    return Path("runs") / (j["dataset"] + "_38") / f"seed{j['seed']}" / (
        f"exp{j['exposure']:02d}") / f"p{round(j['p']*100):03d}"


def ext_protocol():
    value = {
        "version": 1, "parent_protocol_hash": PARENT_PROTOCOL, "parent_anchors": ANCHORS,
        "recovery_epochs": 10, "first_new_epoch": 6, "validation_interval": 1,
        "new_test_epochs": [10], "batch_size": 64, "eval_batch_size": 512,
        "checkpoint_every_steps": 25, "adam_reset_on_continuation": False,
        "recovery_design": "original make_shared_design with recovery_epochs=10; exact parent prefix",
        "training": "original run_path; committed optimizer, CPU and CUDA RNG; full float32 evaluation",
        "code_sha256": {f: sha(HERE / f) for f in DRIVERS},
    }
    return {**value, "protocol_hash": object_hash(value)}

"""Extract stable pixel, selection and T0 design evidence once from the audited T0 copy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def array_digest(a):
    a=np.ascontiguousarray(a)
    h=hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(json.dumps(a.shape).encode())
    h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("t0",type=Path)
    root=parser.parse_args().t0
    protocol=json.loads((root/"protocol.json").read_bytes())
    assert protocol["protocol_hash"]=="23c29e8bac1b4d480c07230af3c3f5f0379b16cbf19330d3c2af48250961601a"
    expected={r["file"]:r["sha256"] for r in json.loads((root/"file_manifest.json").read_bytes())}
    def check(p):
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected[p.relative_to(root).as_posix()]
    result={"t0_protocol":protocol["protocol_hash"],"sources":{},"designs":{},"initial":{}}
    for ds in ("mnist","emnist_digits"):
        folder=root/"raw_sources"/ds
        info={}
        for split in ("train","test"):
            xs=[];ys=[]
            for p in sorted(folder.glob(split+"_*.npz")):
                check(p)
                with np.load(p) as a:
                    xs.append(a["images"]);ys.append(a["labels"].astype(np.int64))
            for tag,parts in (("images",xs),("labels",ys)):
                info[f"{split}_{tag}"]=array_digest(np.concatenate(parts))
        with np.load(folder/"selection.npz") as a:
            check(folder/"selection.npz")
            info["eligible_train_ids"]=array_digest(a["train_ids"])
            info["official_test_ids"]=array_digest(a["test_ids"])
        result["sources"][ds]=info
        for seed in (42,43,44):
            d=root/"shared"/ds/f"seed{seed}"/"design.npz"
            check(d)
            with np.load(d) as a:
                result["designs"][f"{ds}/{seed}"]={k:array_digest(a[k]) for k in a.files}
            config=root/"runs"/ds/f"seed{seed}"/"p010/config.json"
            check(config)
            result["initial"][f"{ds}/{seed}"]=json.loads(config.read_bytes())["initial_model_sha256"]
    (HERE/"t0_reference.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print("Verified both datasets, six T0 designs and initial-model hashes.")


if __name__=="__main__":main()

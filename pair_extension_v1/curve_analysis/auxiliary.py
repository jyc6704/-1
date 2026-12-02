"""Recover F, G and R_Q from submitted JSON at actually observed validation/test endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from paths import HERE,KEY,digest
from analyze import save,summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("output",nargs="?",type=Path,default=HERE/"historical_38")
    out=parser.parse_args().output.resolve()
    segments=pd.read_csv(out/"source_segments.csv",dtype={"digits":str})
    rows=[]
    for r in segments.to_dict("records"):
        path=Path(r["path"])
        assert digest(path)==r["sha256"]
        for x in json.loads(path.read_bytes()):
            ep=x["actual_recovery_epoch"]
            if ep not in (0,1,5,10,20):continue
            row={k:r[k] for k in KEY}
            row.update(split=r["split"],epoch=int(ep),step=x["recovery_step"],samples=x["recovery_samples_seen"],
                     n_sources=x["num_sources"],Q=x["all_colors_accuracy"],F=x["flip_rate"],M=x["mean_color_accuracy"],
                     aligned=x["aligned_accuracy"],conflict=x["conflict_accuracy"],G=x["shortcut_gap"])
            assert abs(row["Q"]-(row["M"]-.5*row["F"]))<1e-12 and abs(row["G"]-(row["aligned"]-row["conflict"]))<1e-12
            rows.append(row)
    df=pd.DataFrame(rows)
    assert not df.duplicated(KEY+["split","epoch"]).any()
    tie=KEY+["split"]
    other=[k for k in tie if k!="p"]
    control=df[df.p.eq(.5)]
    df=df.merge(df[df.epoch.eq(0)][tie+["Q"]].rename(columns={"Q":"Q0"}),on=tie,how="left",validate="many_to_one")
    df=df.merge(control[other+["epoch","Q"]].rename(columns={"Q":"Q_neutral_contemporary"}),
                on=other+["epoch"],how="left",validate="many_to_one")
    df["Q_minus_neutral_pp"]=100*(df.Q-df.Q_neutral_contemporary)
    for horizon in [5,20]:
        ref="Qref"+str(horizon);den="denom"+str(horizon);metric="RQ"+str(horizon)
        df=df.merge(control[control.epoch.eq(horizon)][other+["Q"]].rename(columns={"Q":ref}),
                    on=other,how="left",validate="many_to_one")
        df[den]=df[ref]-df.Q0
        df[metric+"_status"]=np.select([df.p.eq(.5),df[ref].isna(),df[den].le(.001)],
                             ["neutral_control","neutral_reference_unobserved","small_or_nonpositive_denominator"],default="defined")
        df[metric]=np.nan
        use=df[metric+"_status"].eq("defined")
        df.loc[use,metric]=100*(df.loc[use,"Q"]-df.loc[use,"Q0"])/df.loc[use,den]
        df["small_positive_"+den+"_le1Qpp"]=df[den].gt(.001)&df[den].le(.01)&df.p.ne(.5)
    assert df.Q0.notna().all()
    save(out/"auxiliary_metrics_by_seed.csv",df)
    seedstats=summary(df,["digits","dataset","p","exposure","split","epoch"],["Q","F","M","G","RQ5","RQ20","Q_minus_neutral_pp"])
    save(out/"auxiliary_metrics_conditions.csv",seedstats)
    status=dict(observations=len(df),expected_statuses=sorted(df.RQ5_status.unique()),fixed_RQ_undefined=int(df.RQ5.isna().sum()),
                validation_20=int((df.epoch.eq(20)&df.split.eq("validation")).sum()),test_20=int((df.epoch.eq(20)&df.split.eq("test")).sum()),
                source_segments=len(segments),table_sha256=digest(out/"auxiliary_metrics_by_seed.csv"),
                condition_table_sha256=digest(out/"auxiliary_metrics_conditions.csv"))
    (out/"auxiliary_checks.json").write_text(json.dumps(status,indent=2),encoding="utf8")
    print(json.dumps(status))


if __name__=="__main__":main()

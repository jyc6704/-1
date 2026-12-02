"""Analyze legacy B paths and optional received binary metric segments on CPU."""
import argparse
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

from models import fit_path
from paths import DS,EXP,HERE,KEY,P,PAIRS,custom,digest,legacy,load_chain

TARGETS=["Q0_pct","delta_Q1_pp","late_width_pp"]


def save(path,df):
    df.to_csv(path,index=False,encoding="utf-8-sig",float_format="%.15g")


def summary(df,group,cols):
    assert not df.duplicated(group+["seed"]).any()
    long=df.melt(id_vars=group+["seed"],value_vars=cols,value_name="value",var_name="metric")
    tab=long.pivot(index=group+["metric"],columns="seed",values="value").reindex(columns=[42,43,44]).add_prefix("seed")
    tab["mean"]=tab.mean(axis=1);seeds=["seed42","seed43","seed44"]
    tab["sample_sd"]=tab[seeds].std(axis=1,ddof=1)
    tab["effective_n"]=tab[seeds].count(axis=1)
    return tab.reset_index()


def append(dest,records,key):
    for r in records: dest.append(dict(zip(KEY,key))|r)


def contrasts(paths,out):
    group=["digits","dataset","exposure","seed","split"]
    baseline=paths[paths.p.eq(.5)][group+TARGETS].rename(columns={m:"neutral_"+m for m in TARGETS})
    a=paths[paths.p.ne(.5)].merge(baseline,on=group,how="left",validate="many_to_one")
    cols=[]
    for m in TARGETS:
        name="biased_minus_neutral_"+m
        a[name]=a[m]-a["neutral_"+m]
        cols.append(name)
    grp=["digits","dataset","exposure","p","split"]
    save(out/"bias_contrasts_seed.csv",a)
    save(out/"bias_contrasts_condition.csv",summary(a,grp,cols))
    idx=["dataset","exposure","seed","p","split"]
    standard=a[a.digits.eq("38")][idx+cols].rename(columns={k:"old38_"+k for k in cols})
    b=a[a.digits.ne("38")].merge(standard,on=idx,how="left",validate="many_to_one")
    second=[]
    for c in cols:
        name="paired_pair_difference_"+c
        b[name]=b[c]-b["old38_"+c];second.append(name)
    save(out/"new_pair_minus_38_seed.csv",b)
    save(out/"new_pair_minus_38_condition.csv",summary(b,grp,second))
    bag=[]
    for metric in cols:
        for (ds,p,e,split),g in a.groupby(["dataset","p","exposure","split"]):
            means=[];n={}
            for pair in PAIRS:
                values=g.loc[g.digits.eq(pair),metric].dropna()
                n[pair]=len(values)
                means.append(values.mean() if len(values)==3 else np.nan)
            signs=np.sign(np.where(np.abs(means)<1e-10,0,np.asarray(means)))
            state="insufficient" if any(np.isnan(signs)) else (
                "all_positive" if all(signs>0) else "all_negative" if all(signs<0) else
                "all_zero" if all(signs==0) else "mixed_or_zero")
            bag.append(dict(dataset=ds,p=p,exposure=e,split=split,metric=metric,state=state,
                     **{f"n_{k}":v for k,v in n.items()},**dict(zip(["mean_38","mean_12","mean_49"],means))))
    direction=pd.DataFrame(bag)
    save(out/"direction_conditions.csv",direction)
    tally=direction.groupby(["dataset","split","metric","state"]).size().rename("conditions").reset_index()
    tally["total_conditions"]=tally.groupby(["dataset","split","metric"]).conditions.transform("sum")
    save(out/"direction_counts.csv",tally)
    exp_rows=[]
    for keys,g in paths.groupby(["digits","dataset","p","seed","split"]):
        g=g.set_index("exposure").reindex(EXP)
        values=dict(zip(["digits","dataset","p","seed","split"],keys))
        for m in TARGETS:
            x=g[m].to_numpy(dtype=float)
            dif=np.diff(x)
            exp_rows.append(values|dict(metric=m,**{f"E{e}":v for e,v in zip(EXP,x)},
                contrast32minus4_pp=x[-1]-x[0],nonmonotonic=bool(np.any(dif>1e-10) and np.any(dif< -1e-10)) if np.isfinite(x).all() else None))
    e=pd.DataFrame(exp_rows)
    save(out/"exposure_shape_seed.csv",e)
    tmp=e.rename(columns={"metric":"outcome"})
    save(out/"exposure_32minus4_condition.csv",summary(tmp,["digits","dataset","p","split","outcome"],["contrast32minus4_pp"]))


def late_variation(data):
    s,samples,t,q,n,k,_,_=data
    if t[-1]!=20: return {},[],[]
    chunks=[];epochs=[];selected=s>10*k;late=q[selected]
    for ep in range(11,21):
        mask=(s>(ep-1)*k)&(s<=ep*k)
        y=q[mask]; x=t[mask]-t[mask].mean()
        slope=(x@(y-y.mean()))/(x@x)
        trend=y.mean()+slope*x
        resid=y-trend
        assert len(y)==k and abs(float(resid.mean()))<1e-13
        chunks.append(pd.DataFrame(dict(epoch=t[mask],step=s[mask],samples=samples[mask],
                     epoch_segment=ep,Q_pct=100*y,trend_pct=100*trend,residual_pp=100*resid)))
        epochs.append(dict(epoch=ep,steps=len(y),first_step=s[mask][0],last_step=s[mask][-1],
                           trend_pp_per_epoch=100*slope,Q_mean_pct=100*y.mean()))
    residual=pd.concat(chunks,ignore_index=True)
    p05,p95=np.percentile(residual.residual_pp,[5,95],method="linear")
    return dict(late_width_pp=p95-p05,residual_p05_pp=p05,residual_p95_pp=p95,
        late_raw_range_pp=100*np.ptp(late),late_raw_p95minus5_pp=100*np.diff(np.percentile(late,[5,95]))[0],
        late_min_Q_pct=100*late.min(),late_max_Q_pct=100*late.max(),late_steps=len(late)),epochs,residual


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,help="Complete replacement chains. See README.md.")
    parser.add_argument("--observations",type=Path,help="Extracted supplement directory containing B/ and manifest.csv")
    parser.add_argument("--output",type=Path,default=HERE/"historical_38")
    args=parser.parse_args()
    out=args.output.resolve()
    out.mkdir(exist_ok=True,parents=True)
    if args.observations and args.manifest:
        parser.error("Choose observations or a legacy manifest")
    if args.observations:
        from paths import published
        groups=published(args.observations)
    else:
        groups=legacy()
    if args.manifest:
        groups.update(custom(args.manifest.resolve()))
    sums=[];fits=[];grid=[];trends=[];resid=[];sources=[];budget=[];cohort=[]
    for key,segments in sorted(groups.items()):
        val,test,refs=load_chain(key,segments)
        append(sources,refs,key)
        sat,grids=fit_path(val[2],val[3]);append(fits,sat,key);append(grid,grids,key)
        width,sub,raw=late_variation(val)
        append(trends,sub,key)
        if width:
            resid.append(raw.assign(**dict(zip(KEY,key))))
        for data,split in ((val,"validation"),(test,"test")):
            step,samples,t,q,n,k,f,g=data
            row={"split":split,"horizon":int(t[-1]),"samples_per_epoch":n,"steps_per_epoch":k,
                 "observations":len(q),"late_width_pp":np.nan}
            for ep in (0,1,5,10,20):
                i=np.flatnonzero(step==ep*k)
                for metric,series in (("Q",q),("F",f),("G",g)):
                    row[f"{metric}{ep}_pct"]=100*series[i[0]] if len(i) else np.nan
            row["delta_Q1_pp"]=row["Q1_pct"]-row["Q0_pct"]
            if split=="validation":
                row.update(width)
                for maximum in (1024,2048,4096):
                    i=np.searchsorted(samples,maximum,side="right")-1
                    d=dict(budget_samples=maximum,observed_samples=samples[i],shortfall=maximum-samples[i],
                           step=step[i],epoch=t[i],Q_pct=100*q[i],delta_Q_pp=100*(q[i]-q[0]))
                    append(budget,[d],key)
            append(sums,[row],key)
        append(cohort,[dict(horizon=int(val[2][-1]),validation=len(val[0]),test=len(test[0]))],key)
    paths=pd.DataFrame(sums)
    save(out/"path_endpoints.csv",paths)
    save(out/"endpoint_conditions.csv",summary(paths,["digits","dataset","p","exposure","split"],
        ["Q0_pct","Q1_pct","delta_Q1_pp","Q5_pct","Q10_pct","Q20_pct","late_width_pp"]))
    save(out/"source_segments.csv",pd.DataFrame(sources))
    save(out/"path_coverage.csv",pd.DataFrame(cohort))
    f=pd.DataFrame(fits)
    save(out/"fit_scores.csv",f)
    save(out/"fit_conditions.csv",summary(f,["digits","dataset","p","exposure","model"],["train_rmse_pp","forecast_rmse_pp"]))
    save(out/"fit_curves.csv.gz",pd.DataFrame(grid))
    del grid
    save(out/"late_epochs.csv",pd.DataFrame(trends))
    save(out/"late_step_residuals.csv.gz",pd.concat(resid,ignore_index=True))
    residual_count=sum(map(len,resid))
    del resid
    b=pd.DataFrame(budget)
    save(out/"early_common_samples.csv",b)
    save(out/"early_common_samples_conditions.csv",summary(b,KEY[:2]+["p","exposure","budget_samples"],["Q_pct","delta_Q_pp"]))
    contrasts(paths,out)
    from plots import make
    make(out)
    receipt=dict(at=datetime.now(timezone.utc).isoformat(),criteria_sha256=digest(HERE/"criteria.json"),
        path_count=len(groups),segments=len(sources),validation=sum(r["validation"] for r in cohort),
        test=sum(r["test"] for r in cohort),complete20=sum(r["horizon"]==20 for r in cohort),
        fit_failures=int(f.status.ne("ok").sum()),forecast_paths=int(f.forecast_points.gt(0).sum()/4),
        residual_rows=residual_count,scientific_repeats="seed 42,43,44 only",
        candidate_report="0–5 fit and (5,20] observed-quarter forecast RMSE",manifest=str(args.observations or args.manifest or "legacy inputs"),
        output_sha256={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file() and p.name.endswith((".csv",".csv.gz",".svg",".png"))})
    (out/"checks.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in receipt.items() if k!="output_sha256"},ensure_ascii=True))


if __name__=="__main__":main()

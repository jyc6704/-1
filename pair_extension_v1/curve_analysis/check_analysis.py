"""Independent CPU checks of reported endpoints, fits and per-epoch detrending."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from paths import HERE,KEY,digest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",nargs="?",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.directory and args.output:
        parser.error("supply a directory either positionally or via --output")
    directory=(args.output or args.directory or HERE/"historical_38").resolve()
    def read(name):
        return pd.read_csv(directory/name,dtype={"digits":str})
    facts=json.loads((directory/"checks.json").read_bytes())
    for f,h in facts["output_sha256"].items():
        assert digest(directory/f)==h,f
    sources=read("source_segments.csv")
    ep=read("path_endpoints.csv").set_index(KEY+["split"])
    scores=read("fit_scores.csv").set_index(KEY+["model"])
    curves=read("fit_curves.csv.gz").set_index(KEY)
    observations=width_count=score_count=endpoint_count=0
    max_error=0.;bound_check=0
    for key,sr in sources.groupby(KEY+["split"]):
        rows=[]
        for path,checksum in zip(sr.sort_values("segment").path,sr.sort_values("segment").sha256):
            path=Path(path)
            assert digest(path)==checksum
            rows.extend(json.loads(path.read_bytes()))
        val=np.array([r["all_colors_accuracy"] for r in rows])
        times=np.array([r["actual_recovery_epoch"] for r in rows])
        observations+=len(val);record=ep.loc[key]
        for e in (0,1,5,10,20):
            match=times==e
            if np.any(match):
                err=abs(float(record[f"Q{e}_pct"])-100*val[match][0]);assert err<1e-11
                max_error=max(max_error,err);endpoint_count+=1
            else: assert pd.isna(record[f"Q{e}_pct"])
        if key[-1]!="validation":continue
        if times[-1]==20:
            residual=[]
            for e in range(11,21):
                z=(e-1<times)&(times<=e)
                design=np.vstack([times[z],np.ones(z.sum())]).T
                w=np.linalg.lstsq(design,val[z],rcond=None)[0]
                residual.extend(val[z]-design@w)
            width=100*np.diff(np.quantile(residual,[.05,.95]))[0]
            err=abs(float(record["late_width_pp"])-width)
            assert err<1e-10;max_error=max(max_error,err);width_count+=1
        else: assert pd.isna(record["late_width_pp"])
        grid=curves.loc[key[:-1]]
        for kind,g in grid.groupby("model"):
            fit=scores.loc[(*key[:-1],kind)]
            assert np.isfinite(g.prediction).all()
            # Direct nearest-time search, independent from the vectorized production index.
            inds=[np.argmin(abs(times-t)) for t in g.target_epoch]
            assert np.array_equal(g.step.to_numpy(),inds)
            for part,rr in g.groupby("partition"):
                idx=rr.step.astype(int).to_numpy()
                rmse=100*np.linalg.norm(val[idx]-rr.prediction)/np.sqrt(len(idx))
                err=abs(rmse-float(fit["train_rmse_pp" if part=="fit" else "forecast_rmse_pp"]))
                assert err<1e-10;max_error=max(max_error,err);score_count+=1
            if kind not in ("exponential","reciprocal"):continue
            assert fit.L<=1+1e-12 and fit.L-fit.A>=-1e-12 and fit.A>=0 and fit.k>0
            # Test the recorded solution against an independently parameterized numerical fit.
            # Run only fixed-path representatives; other paths are checked against their saved grid.
            if key[2:]!=(42,.99,4,"validation"):continue
            fit_rows=g[g.partition=="fit"]
            x=fit_rows.epoch.to_numpy()
            y=fit_rows.Q.to_numpy()
            def cost(theta):
                start,frac,logk=theta
                end=start+(1-start)*frac
                kernel=(np.exp(-np.exp(logk)*x) if kind=="exponential" else 1/(1+np.exp(logk)*x))
                pred=end-(end-start)*kernel
                return np.sum((y-pred)**2)
            init=[(float(y[0]),.95,lk) for lk in (-2,0,2,4)]
            best=min(minimize(cost,z,method="L-BFGS-B",bounds=[(0,1),(0,1),(np.log(1e-6),np.log(1e4))],
                             options={"ftol":1e-14,"gtol":1e-10,"maxiter":1000}).fun for z in init)
            assert fit.train_rmse_pp<=100*np.sqrt(best/len(y))+1e-5
            bound_check+=1
    assert observations==facts["validation"]+facts["test"] and width_count==facts["complete20"]
    report=dict(passed=True,source_metric_observations_reopened=observations,endpoint_values=endpoint_count,
            direct_late_widths=width_count,direct_fit_scores=score_count,max_abs_diff_pp=max_error,
            representative_nonlinear_optimizer_checks=bound_check,verified_output_hashes=len(facts["output_sha256"]))
    (directory/"independent_check.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report))


if __name__=="__main__":main()

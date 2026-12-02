"""Bounded curve fits and evaluation on observed validation steps, in epoch units."""
import numpy as np
from scipy.optimize import minimize_scalar

CANDIDATES=("constant","logarithmic","reciprocal","exponential")
LOG_K=np.linspace(np.log(1e-6),np.log(1e4),121)


def nearest_grid(times, targets):
    hi=np.searchsorted(times, targets).clip(0,len(times)-1)
    lo=(hi-1).clip(0)
    return np.unique(np.where(np.abs(times[hi]-targets)<np.abs(times[lo]-targets),hi,lo))


def shape(t,k,kind):
    if kind=="reciprocal":
        return 1/(1+k*t)
    return np.exp(-k*t)


def predict(t,kind,params):
    if kind=="constant": return np.full_like(t,params["a"])
    if kind=="logarithmic": return params["a"]+params["b"]*np.log1p(t)
    return params["L"]-params["A"]*shape(t,params["k"],kind)


def profile(x,y):
    # Q(t) = starting * x + ceiling * (1-x), 0 <= starting <= ceiling <= 1.
    # Lowest SSE occurs at the interior linear solution or on one of three edges.
    w=1-x
    w2=w@w
    x2=x@x
    mean=y.mean()
    candidates=[(mean,mean),(0,np.clip((w@y)/w2,0,1)),(np.clip((x@(y-w))/x2,0,1),1)]
    xc=x-x.mean()
    variance=xc@xc
    if variance>0:
        slope=(xc@(y-mean))/variance
        ceiling=mean-slope*x.mean()
        initial=ceiling+slope
        if 0<=initial<=ceiling<=1:
            candidates.append((initial,ceiling))
    return min(((float((a*x+b*w-y)@(a*x+b*w-y)),float(a),float(b)) for a,b in candidates),key=lambda r:r[0])


def fit(x,y,kind):
    if kind=="constant": return {"a":float(y.mean())},False
    if kind=="logarithmic":
        z=np.log1p(x)
        xm=z-z.mean()
        raw_b=max(0,float(xm@(y-y.mean())/(xm@xm)))
        a=float(np.clip(y.mean()-raw_b*z.mean(),0,1))
        b=max(0,float(z@(y-a)/(z@z)))
        return {"a":a,"b":b},False
    def solution(v):
        return profile(shape(x,np.exp(v),kind),y)
    costs=np.array([solution(k)[0] for k in LOG_K])
    ids=np.flatnonzero((costs[1:-1]<costs[:-2]) & (costs[1:-1]<=costs[2:]))+1
    points=[LOG_K[0],LOG_K[-1],LOG_K[np.argmin(costs)]]
    for i in ids:
        result=minimize_scalar(lambda v:solution(v)[0],bounds=(LOG_K[i-1],LOG_K[i+1]),method="bounded",
                               options={"xatol":1e-12,"maxiter":200})
        if not result.success: raise ArithmeticError(result.message)
        points.append(result.x)
    loc=min(points,key=lambda v:solution(v)[0])
    _,base,ceil=solution(loc)
    return {"L":ceil,"A":ceil-base,"k":float(np.exp(loc))},loc in (LOG_K[0],LOG_K[-1])


def fit_path(t,q):
    train=nearest_grid(t,np.arange(21)/4)
    assert len(train)==21 and t[train[0]]==0 and np.isclose(t[train[-1]],5)
    late=nearest_grid(t,np.arange(21,81)/4) if t[-1]>=20 else np.empty(0,dtype=int)
    steps=np.r_[train,late]
    ntrain=len(train)
    summaries=[];grid_rows=[]
    for kind in CANDIDATES:
        row=dict(model=kind,fit_points=ntrain,forecast_points=len(late),train_range_pp=100*np.ptp(q[train]),
                 flat_train=bool(np.ptp(q[train])<=.001),train_rmse_pp=np.nan,forecast_rmse_pp=np.nan)
        try:
            params,edge=fit(t[train],q[train],kind)
            pred=predict(t[steps],kind,params)
            row.update(params)
            row.update(status="ok",k_on_boundary=edge,
                       k_unidentified=kind in ("reciprocal","exponential") and (edge or params["A"]<=1e-8),
                       train_rmse_pp=100*np.sqrt(np.mean((q[train]-pred[:ntrain])**2)),
                       forecast_rmse_pp=100*np.sqrt(np.mean((q[late]-pred[ntrain:])**2)) if len(late) else np.nan,
                       train_outside_01=int(np.sum((pred[:ntrain]<0)|(pred[:ntrain]>1))),
                       forecast_outside_01=int(np.sum((pred[ntrain:]<0)|(pred[ntrain:]>1))) if len(late) else np.nan,
                       max_outside_pp=100*max(0,-float(pred.min()),float(pred.max())-1))
            for i,s in enumerate(steps):
                grid_rows.append(dict(model=kind,partition="fit" if i<ntrain else "forecast",target_epoch=i/4,
                     step=int(s),epoch=t[s],Q=q[s],prediction=pred[i],error_pp=100*(pred[i]-q[s])))
        except (ArithmeticError,ValueError,FloatingPointError) as exc:
            row.update(status=type(exc).__name__+": "+str(exc))
        summaries.append(row)
    for part in ("train","forecast"):
        scores=[r[f"{part}_rmse_pp"] for r in summaries if np.isfinite(r[f"{part}_rmse_pp"])]
        for row in summaries:
            row[f"{part}_tied_best"]=row[f"{part}_rmse_pp"]<=min(scores)+.01 if scores and np.isfinite(row[f"{part}_rmse_pp"]) else None
    return summaries,grid_rows

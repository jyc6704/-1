"""Reproduce the retrospective 10-class curve comparison from the two observed tables."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd

def forecasts(t,q,z):
    K=np.geomspace(1e-6,1e4,1201)[:,None]
    out=[np.full(len(z),q.mean())]
    u=np.log1p(t); slope=max(0,np.dot(u-u.mean(),q-q.mean())/np.dot(u-u.mean(),u-u.mean()))
    a=np.clip(q.mean()-slope*u.mean(),0,1); slope=max(0,np.dot(u,q-a)/np.dot(u,u))
    out.append(a+slope*np.log1p(z))
    for f in [lambda x:1/(1+x),lambda x:np.exp(-x)]:
        x=f(K*t); w=1-x; xc=x-x.mean(axis=1,keepdims=True)
        b=np.sum(xc*(q-q.mean()),axis=1)/np.maximum((xc**2).sum(1),1e-30)
        L=q.mean()-b*x.mean(1); init=L+b
        opts=[(np.full(len(K),q.mean()),np.full(len(K),q.mean())),(np.zeros(len(K)),np.clip((w*q).sum(1)/(w*w).sum(1),0,1)),(np.clip((x*(q-w)).sum(1)/(x*x).sum(1),0,1),np.ones(len(K))),(init,L)]
        best=(1e20,None)
        for ini,cap in opts:
            err=((ini[:,None]*x+cap[:,None]*w-q)**2).sum(1)
            err[(ini<0)|(ini>cap)|(cap>1)]=np.inf
            j=np.argmin(err)
            if err[j]<best[0]: best=(err[j],cap[j]+(ini[j]-cap[j])*f(K[j]*z))
        out.append(best[1])
    return np.asarray(out)


def summarize(archive):
    with ZipFile(archive) as z:
        early_study=pd.read_csv(z.open('tables/t0_rows.csv')).rename(columns={'recovery_epoch':'target_epoch'})
        extension=pd.read_csv(z.open('tables/t1_observations.csv'))
    early_study['exposure']=2
    early_study['actual_recovery_epoch']=early_study.recovery_step/early_study.dataset.map({'mnist':375,'emnist_digits':1500})
    results=[]
    for label,frame in [('T0',early_study),('T1',extension)]:
        for key,group in frame[frame.split=='validation'].groupby(['dataset','exposure','p','seed']):
            group=group.sort_values('target_epoch')
            fit=group[group.target_epoch<=5]
            test=group[group.target_epoch>5]
            curves=forecasts(fit.actual_recovery_epoch.to_numpy(),fit.Q.to_numpy(),test.actual_recovery_epoch.to_numpy())[2:]
            errors=100*np.sqrt(np.mean((curves-test.Q.to_numpy())**2,axis=1))
            diff=errors[0]-errors[1]
            result='tie' if abs(diff)<=.01 else ('reciprocal' if diff<0 else 'exponential')
            results.append([label,*key,*errors,result])
    return pd.DataFrame(results,columns=['study','dataset','exposure','p','seed','reciprocal_RMSE_pp','exponential_RMSE_pp','result'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--csv',type=Path)
    options=parser.parse_args()
    table=summarize(options.archive)
    if options.csv:
        table.to_csv(options.csv,index=False)
    print(pd.crosstab(table.study,table.result))

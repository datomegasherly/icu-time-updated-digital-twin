from pathlib import Path
from tempfile import TemporaryDirectory
import json,zipfile,shutil
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from selftest_wave02 import fixture
import run_jkms_wave06 as q
import run_wave02 as w
import run_jkms_wave05 as v

def main():
    tests=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        tests.append(name);print('PASS',name,flush=True)
    def rejects(name,fn):
        try:fn()
        except (RuntimeError,AssertionError):check(name,True)
        else:raise AssertionError(name)
    root=Path(__file__).resolve().parent;out=root/'outputs'
    locks,*_=v.admission(root,out/'jkms_wave02a_20261207-102317.zip',out/'jkms_wave03_20261207-104532.zip',out/'jkms_wave04_20261207-111950.zip',environment=False)
    check('41 historic locks and 28 earlier output digests',len(locks)==41)
    check('protocol bytes',w.sha(root/q.PROTOCOL)==q.PROTOCOL_SHA)
    with TemporaryDirectory() as tmp:
        target=Path(tmp)
        # Local operator has successful output directory already. Container uses original supplied archive.
        prior=out/'jkms_wave05_20261208-100832'
        if not prior.is_dir():
            archive=Path('/mnt/data/outputs(1).zip')
            with zipfile.ZipFile(archive) as z:
                prefix='jkms_wave05_20261208-100832/'
                for name in z.namelist():
                    if name.startswith(prefix) and not name.endswith('/'):(target/Path(name).name).write_bytes(z.read(name))
        else:
            for f in prior.iterdir():
                if f.is_file():shutil.copyfile(f,target/f.name)
        r=q.verify05(root,target,locks);check('Wave05 actual manifest and all 12 digests',len(r)==28)
        with (target/'wave05_a_metrics.csv').open('ab') as f:f.write(b'corruption')
        rejects('corrupt prior output rejected',lambda:q.verify05(root,target,locks))
    for src in ('mimic','eicu'):
        for name,ids in [('hr',[1]),('creatinine',[1] if src=='mimic' else ['creatinine'])]:
            sql=q.window_sql(src,name,ids);check(src+' '+name+' raw/tie/count contract', 'row_number() OVER' in sql and 'rn<=k' in sql and 'ORDER BY ts DESC,val DESC' in sql and ('availability>=ts' in sql)==(name in q.LAB))
    x=pd.DataFrame({'hr_mean':[2.,3.,np.nan],'hr_min':[1.,3.,np.nan],'hr_max':[3.,3.,np.nan],'hr_last':[3.,3.,np.nan]},index=pd.Index([11,22,33],name='stay_id'));states={k:x.copy() for k in q.TAGS}
    f=pd.DataFrame({'stay_id':[22,11]})
    for tag,counts,values in [('early',[1,2],[[3,3,3,3],[2,1,3,3]]),('late',[0,3],[[np.nan]*4,[5,4,6,6]]),('early_matched',[0,2],[[np.nan]*4,[2,1,3,3]]),('late_matched',[0,2],[[np.nan]*4,[5.5,5,6,6]])]:
        f[tag+'_n']=counts
        for i,s in enumerate(q.STATS):f[tag+'_'+s]=np.array(values)[:,i]
    counts=q.apply_window(f,x,states,'hr');check('row alignment, zero-match and no-record stays',counts['early_matched'].tolist()==[2,0,0] and states['late_matched'].loc[22].isna().all() and states['late_matched'].loc[11,'hr_mean']==5.5)
    bad=f.copy();bad.loc[1,'late_matched_n']=1;rejects('unequal matched counts rejected',lambda:q.apply_window(bad,x,states,'hr'))
    bad=f.copy();bad.loc[1,'early_mean']=99;rejects('early summary drift rejected',lambda:q.apply_window(bad,x,states,'hr'))
    bad=f.copy();bad.loc[0,'late_matched_last']=3;rejects('unmatched missingness rejected',lambda:q.apply_window(bad,x,states,'hr'))
    rejects('duplicate stay rejected',lambda:q.apply_window(pd.concat([f,f]),x,states,'hr'))
    with threadpool_limits(limits=1):
        data=fixture();train,y6,ctx,_=w.prepare(data);models,fresh,stale,tr=q.fit_base(data,train,y6);p=q.base_scores(data,ctx,models,fresh,stale)
        check('three frozen models + two matched-target LR fits',len(models)==3 and tr['same_training_cohort_and_target'] and all(len(t)==10 for t in p.values()))
        ref=[]
        for src,pp in p.items():
            y=ctx[src,24]['y']
            for k,val in pp.items():
                if 'staletrain' not in k:ref.append(dict(cohort=ctx[src,24]['cohort'],score=k,n=len(y),events=y.sum(),mean_predicted_risk=val.mean(),**v.point(y,val)))
        ref=pd.DataFrame(ref);g=q.gate05(ctx,p,ref);check('112 prior score checks',len(g)==112 and all(x['status']=='PASS' for x in g))
        ref.loc[0,'auroc']+=.01;check('prior score drift flagged',any(x['status']=='FAIL' for x in q.gate05(ctx,p,ref)))
        rng=np.random.default_rng(6);ps={src:{f'{k}_{tag}':rng.uniform(.01,.9,len(ctx[src,24]['y'])) for k in v.MODELS for tag in q.TAGS} for src in data}
        for lane,sc,shape in [('B',ps,(24,48)),('C',p,(12,32))]:
            m,c=q.infer(ctx,sc,lane,20);check(lane+' full new inference grid and contrast reconciliation',(len(m),len(c))==shape and all(x['valid_replicates']==20 for x in c))
            rejects(lane+' incomplete output rejected',lambda:q.validate(lane,m,c[:-1],20))
            c[0]['delta']+=1;rejects(lane+' arithmetic drift rejected',lambda:q.validate(lane,m,c,20))
    print(f'WAVE06 {len(tests)}/{len(tests)} PASS — archive + synthetic Python; no clinical execution')
    try:import duckdb
    except ImportError:print('SYNTHETIC_DUCKDB_SQL NOT_RUN — dependency unavailable here; mandatory operator preflight before clinical data')
    else:q.sql_preflight()
if __name__=='__main__':main()

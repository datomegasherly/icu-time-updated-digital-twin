#!/usr/bin/env python3
"""Wave06 exploratory controlled-window and matched-training sensitivity. Aggregate only."""
from __future__ import annotations
import argparse,json,hashlib,warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_wave02 as w
import run_jkms_wave05 as v
from icu_stage7b_frozen_model import VITAL,LAB,STATS,design,features_sql,hash_holdout,make_model
from icu_stage8b_availability_aware import available_sql
from icu_stage7c_prospective_landmarks import risk_labels

PROTOCOL='JKMS_Wave06_PROTOCOL.md'
PROTOCOL_SHA='f3a1d9fd568ebb8c798856c9dd392c16f6b5dcc045e66461d756a53d57791f3a'
W05_MANIFEST='6419e2a049635bad576d7e70841b31a77415ce8db65fe114d32791c558764dbf'
W05_RUNNER='fac9516e123b704f5367de21e6b69fa32ffe7da6ed855d82da41dc85c0bda0ce'
TAGS=('early','late','early_matched','late_matched')
M=v.METRICS

def verify05(root,p,locks):
    if w.sha(root/'run_jkms_wave05.py')!=W05_RUNNER or w.sha(root/v.PROTOCOL)!=v.PROTOCOL_SHA:raise RuntimeError('W05_SOURCE_DRIFT')
    if w.sha(p/'manifest.json')!=W05_MANIFEST or (p/'failure_manifest.json').exists():raise RuntimeError('W05_MANIFEST_DRIFT')
    m=json.loads((p/'manifest.json').read_text(encoding='utf-8-sig'))
    if m['input_locks']!=locks or m['completed_lanes']!=list('ABCD') or m['bootstrap']!=1000 or len(m['outputs_sha256'])!=12:raise RuntimeError('W05_ADMISSION')
    for name,sha in m['outputs_sha256'].items():
        if Path(name).name!=name or w.sha(p/name)!=sha:raise RuntimeError('W05_OUTPUT_DRIFT')
    a=pd.read_csv(p/'wave05_a_metrics.csv'); c=pd.read_csv(p/'wave05_c_metrics.csv')
    return pd.concat([a,c[c.score.str.startswith('lr_refit_')]],ignore_index=True)

def window_sql(src,feature,ids):
    # Use locked SQL raw CTE exactly, changing only post-raw aggregation.
    sql=available_sql(src,feature,ids,'exclude') if feature in LAB else features_sql(src,feature,ids)
    raw,sep,_=sql.partition(') SELECT stay_id, ')
    if not sep or not raw.startswith('WITH raw AS ('):raise RuntimeError('RAW_SQL_CONTRACT')
    early='ts < anchor+INTERVAL 360 MINUTE' if src=='mimic' else 'ts < 360'
    late='ts >= anchor+INTERVAL 1080 MINUTE' if src=='mimic' else 'ts >= 1080'
    a6='availability < anchor+INTERVAL 360 MINUTE' if src=='mimic' else 'availability < 360'
    a24='availability < anchor+INTERVAL 1440 MINUTE' if src=='mimic' else 'availability < 1440'
    if feature in LAB:
        early=f'({early} AND availability>=ts AND {a6})';late=f'({late} AND availability>=ts AND {a24})'
    expr=[]
    for tag,condition in [('early','win=0'),('late','win=1'),('early_matched','win=0 AND rn<=k'),('late_matched','win=1 AND rn<=k')]:
        for stat,fn in [('mean','avg'),('min','min'),('max','max')]:expr.append(f'{fn}(val) FILTER (WHERE {condition}) AS {tag}_{stat}')
        expr.append(f'arg_max(val,ts ORDER BY val DESC) FILTER (WHERE {condition}) AS {tag}_last')
        expr.append(f'count(*) FILTER (WHERE {condition}) AS {tag}_n')
    return raw+f'''), valid AS (SELECT stay_id,ts,val,CASE WHEN {early} THEN 0 ELSE 1 END AS win FROM raw WHERE val IS NOT NULL AND (({early}) OR ({late}))),
    ranked AS (SELECT *,row_number() OVER(PARTITION BY stay_id,win ORDER BY ts DESC,val DESC) AS rn FROM valid),
    sizes AS (SELECT stay_id,least(count(*) FILTER (WHERE win=0),count(*) FILTER (WHERE win=1)) AS k FROM valid GROUP BY stay_id)
    SELECT stay_id, {', '.join(expr)} FROM ranked JOIN sizes USING(stay_id) GROUP BY stay_id'''

def apply_window(frame,x6,states,feature):
    if frame.stay_id.duplicated().any() or not frame.stay_id.isin(x6.index).all():raise RuntimeError('WINDOW_JOIN')
    f=frame.set_index('stay_id').reindex(x6.index)
    counts={k:f[k+'_n'].fillna(0).to_numpy(float) for k in TAGS}
    if not all(np.isfinite(c).all() and (c>=0).all() and (c==np.floor(c)).all() for c in counts.values()):raise RuntimeError('WINDOW_COUNTS')
    if not np.array_equal(counts['early_matched'],np.minimum(counts['early'],counts['late'])) or not np.array_equal(counts['early_matched'],counts['late_matched']):raise RuntimeError('MATCHED_COUNT_GATE')
    cols=[f'{feature}_{s}' for s in STATS]
    for tag in TAGS:
        x=f[[tag+'_'+s for s in STATS]].to_numpy(float)
        if np.isinf(x).any() or not np.array_equal(np.isnan(x),np.broadcast_to((counts[tag]==0)[:,None],x.shape)):raise RuntimeError('WINDOW_MISSINGNESS')
        if tag=='early' and not np.allclose(x,x6[cols].to_numpy(float),equal_nan=True,rtol=1e-8,atol=1e-8):raise RuntimeError('EARLY_STATE_DRIFT')
        states[tag].loc[:,cols]=x
    return counts

def windows(root,db,data,ctx):
    import duckdb
    cfg=json.loads((root/'item_mapping_stage3c.json').read_text(encoding='utf-8-sig'));out={};coverage=[]
    con=duckdb.connect(str(db),read_only=True)
    try:
        con.execute('SET threads=1')
        for src in ('mimic','eicu'):
            mask=ctx[src,24]['mask'];d=data[src].loc[mask];x6=design(d,'integrated',360);x6.index=pd.Index(d.stay_id.to_numpy(),name='stay_id')
            states={k:x6.copy() for k in TAGS}; totals={k:0. for k in TAGS}; present=totals.copy()
            con.register('window_ids',d[['stay_id']]);con.execute(f'CREATE TEMP TABLE {src[0]}_cohort AS SELECT * FROM window_ids');con.unregister('window_ids')
            for feature in VITAL+LAB:
                ids=cfg[src]['vitals' if feature in VITAL else 'labs'][feature];f=con.execute(window_sql(src,feature,ids)).df()
                counts=apply_window(f,x6,states,feature)
                for k,c in counts.items():totals[k]+=c.sum();present[k]+=(c>0).sum()
                print('WINDOW',src,feature,'PASS',flush=True)
            for k in TAGS:
                coverage.append(dict(cohort=ctx[src,24]['cohort'],state=k,n=len(d),mean_observations_per_stay_variable=float(totals[k]/(len(d)*10)),fraction_stay_variables_observed=float(present[k]/(len(d)*10))))
                states[k].index=d.index
            out[src]=states
    finally:con.close()
    return out,coverage

def fit_base(data,train,y6):
    d=data['mimic'];x6=design(d,'integrated',360);x24=design(d,'integrated',1440)
    models=v.models6(x6.loc[train],y6[train]);hold=np.array([hash_holdout(g,w.SEED) for g in d.group_id],bool)
    ok,y=risk_labels(d,'mimic',24);tr=ok&~hold
    if not w.enough(y[tr]) or np.any(tr&hold) or set(d.loc[tr,'group_id']) & set(d.loc[hold,'group_id']):raise RuntimeError('TRAINING_GATE')
    fresh=make_model(w.SEED).fit(x24.loc[tr],y[tr]);stale=make_model(w.SEED).fit(x6.loc[tr],y[tr]);return models,fresh,stale,{'n':int(tr.sum()),'events':int(y[tr].sum()),'source':'MIMIC_DEVELOPMENT_ONLY','same_training_cohort_and_target':True}

def base_scores(data,ctx,models,fresh,stale):
    out={}
    for src in ('mimic','eicu'):
        d=data[src].loc[ctx[src,24]['mask']];p={}
        for h in (6,24):
            x=design(d,'integrated',h*60)
            for k,m in models.items():p[f'{k}_h{h}']=m.predict_proba(x)[:,1]
            p[f'lr_refit_h{h}']=fresh.predict_proba(x)[:,1];p[f'lr_staletrain_h{h}']=stale.predict_proba(x)[:,1]
        out[src]=p
    return out

def gate05(ctx,p,ref):
    rows=[]
    for src,pp in p.items():
        c=ctx[src,24];y=c['y']
        for k,pred in pp.items():
            if 'staletrain' in k:continue
            f=ref[(ref.cohort==c['cohort'])&(ref.score==k)]
            if len(f)!=1:raise RuntimeError('W05_SCORE_GRID')
            r=f.iloc[0];val={**v.point(y,pred),'mean_predicted_risk':pred.mean(),'n':len(y),'events':y.sum()}
            for field,obs in val.items():
                delta=abs(float(obs)-float(r[field]));tol=0 if field in ('n','events') else w.TOL
                rows.append(dict(cohort=c['cohort'],score=k,metric=field,current=float(obs),reference=float(r[field]),absolute_difference=delta,tolerance=tol,status='PASS' if np.isfinite(delta) and delta<=tol else 'FAIL'))
    if len(rows)!=112:raise RuntimeError('W05_GATE_GRID')
    return rows

def specs(lane):
    if lane=='B':return {f'{k}_{a}':{f'{k}_{hi}':1,f'{k}_{lo}':-1} for k in v.MODELS for a,hi,lo in [('equal_window','late','early'),('matched_count','late_matched','early_matched')]}
    if lane=='C':return {'lr_target_cohort_change_on_stale':{'lr_staletrain_h6':1,'lr_h6':-1},'lr_freshtrain_minus_staletrain_stale':{'lr_refit_h6':1,'lr_staletrain_h6':-1},'lr_freshtrain_minus_staletrain_fresh':{'lr_refit_h24':1,'lr_staletrain_h24':-1},'lr_matched_training_interaction':{'lr_refit_h24':1,'lr_refit_h6':-1,'lr_staletrain_h24':-1,'lr_staletrain_h6':1}}
    raise ValueError('lane')

def infer(ctx,ps,lane,n):
    s=specs(lane);names=sorted({k for t in s.values() for k in t}|({'lr_h24'} if lane=='C' else set()));matrix=np.array([[t.get(k,0) for k in names] for t in s.values()]);metrics=[];ci=[]
    for j,src in enumerate(('mimic','eicu')):
        c=ctx[src,24];y=c['y'];p=ps[src];ops=[]
        for k in names:
            q=p[k];
            if q.shape!=y.shape or not np.isfinite(q).all() or np.any((q<0)|(q>1)):raise RuntimeError('BAD_SCORE')
            ops.append(v.OrderedScores(y,q))
        full=np.stack([op.metrics(np.ones(len(y))) for op in ops]);obs=matrix@full
        for k,m in zip(names,full):
            cal=w.calibration(y,p[k]);metrics.append(dict(cohort=c['cohort'],score=k,landmark_h=24,n=len(y),events=int(y.sum()),**dict(zip(M,map(float,m))),mean_predicted_risk=float(p[k].mean()),**{a:cal[a] for a in ('cal_slope','cal_intercept','calibration_in_large')}))
        _,inv=np.unique(np.asarray(c['groups'],dtype=str),return_inverse=True);nc=int(inv.max())+1;rng=np.random.default_rng(w.SEED+16000+100*ord(lane)+j);draws=[]
        for i in range(n):
            wt=np.bincount(rng.integers(nc,size=nc),minlength=nc)[inv].astype(float)
            if wt[y==1].sum()==0 or wt[y==0].sum()==0:continue
            draws.append(matrix@np.stack([op.metrics(wt) for op in ops]))
            if (i+1)%200==0:print(lane,src,'bootstrap',i+1,'/',n,flush=True)
        if len(draws)<.9*n:raise RuntimeError('BOOTSTRAP_GATE')
        b=np.stack(draws);sd=b[:,:,0].std(axis=0,ddof=1);nz=sd>1e-14;z=np.max(np.abs((b[:,:,0][:,nz]-obs[:,0][nz])/sd[nz]),axis=1) if nz.any() else np.zeros(len(b));crit=float(np.quantile(z,1-.05/4,method='higher'))
        for i,k in enumerate(s):
            for t,metric in enumerate(M):
                lo,hi=np.quantile(b[:,i,t],[.025,.975]);d=float(obs[i,t]);ci.append(dict(cohort=c['cohort'],contrast=k,metric=metric,delta=d,ci_low=float(lo),ci_high=float(hi),valid_replicates=len(b),adjusted_low=d-crit*sd[i] if t==0 else None,adjusted_high=d+crit*sd[i] if t==0 else None,adjustment='MAX_STANDARDIZED_BOOTSTRAP_BONFERRONI_4_FAMILIES' if t==0 else 'NONE_SECONDARY_EXPLORATORY'))
    validate(lane,metrics,ci,n);return metrics,ci

def validate(lane,metrics,ci,n):
    s=specs(lane);names={k for t in s.values() for k in t}|({'lr_h24'} if lane=='C' else set());lookup={(r['cohort'],r['score']):r for r in metrics};co=('internal','external');keys={(c,k,m) for c in co for k in s for m in M}
    if len(metrics)!=len(names)*2 or set(lookup)!={(c,k) for c in co for k in names} or len(ci)!=len(keys) or {(r['cohort'],r['contrast'],r['metric']) for r in ci}!=keys:raise RuntimeError('OUTPUT_GRID')
    for r in metrics:
        if not all(np.isfinite(r[k]) for k in (*M,'mean_predicted_risk','cal_slope','cal_intercept','calibration_in_large')):raise RuntimeError('NONFINITE_METRIC')
    for c in co:
        if len({(r['n'],r['events']) for r in metrics if r['cohort']==c})!=1:raise RuntimeError('RISK_SET_DRIFT')
    for r in ci:
        f=('delta','ci_low','ci_high')+(('adjusted_low','adjusted_high') if r['metric']=='auroc' else ());want=sum(a*lookup[r['cohort'],k][r['metric']] for k,a in s[r['contrast']].items())
        if not all(np.isfinite(r[k]) for k in f) or r['ci_low']>r['ci_high'] or (r['metric']=='auroc' and r['adjusted_low']>r['adjusted_high']) or abs(r['delta']-want)>1e-10 or not .9*n<=r['valid_replicates']<=n:raise RuntimeError('CONTRAST_GATE')

def sql_preflight():
    import duckdb
    con=duckdb.connect(':memory:')
    try:
        con.execute('CREATE TABLE e_cohort(stay_id BIGINT); INSERT INTO e_cohort VALUES (1),(2); CREATE TABLE eicu_lab(patientunitstayid BIGINT,labresultoffset DOUBLE,labresultrevisedoffset DOUBLE,labresult DOUBLE,labname VARCHAR)')
        con.execute("INSERT INTO eicu_lab VALUES (1,0,1,1,'creatinine'),(1,359,359,2,'creatinine'),(1,359,360,9,'creatinine'),(1,1080,1081,3,'creatinine'),(1,1100,1101,4,'creatinine'),(1,1439,1439,5,'creatinine'),(1,1439,1439,6,'creatinine'),(1,1439,1440,9,'creatinine'),(1,1440,1440,10,'creatinine'),(1,1200,1199,8,'creatinine'),(1,1200,NULL,7,'creatinine'),(2,50,51,2,'creatinine')")
        f=con.execute(window_sql('eicu','creatinine',['creatinine'])).df().set_index('stay_id');r=f.loc[1]
        assert r.early_n==2 and r.late_n==4 and r.early_matched_n==r.late_matched_n==2 and r.late_matched_mean==5.5 and r.late_last==6 and f.loc[2,'early_matched_n']==0
        con.execute("CREATE TABLE m_cohort(stay_id BIGINT); INSERT INTO m_cohort VALUES (1); CREATE TABLE mimic_icustays(stay_id BIGINT,intime TIMESTAMP,hadm_id BIGINT); INSERT INTO mimic_icustays VALUES (1,'2020-01-01 00:00:30',1); CREATE TABLE mimic_chartevents(stay_id BIGINT,itemid BIGINT,charttime TIMESTAMP,valuenum DOUBLE); INSERT INTO mimic_chartevents VALUES (1,1,'2020-01-01 06:00:29',70),(1,1,'2020-01-01 06:00:30',99),(1,1,'2020-01-01 18:00:29',99),(1,1,'2020-01-01 18:00:30',80),(1,1,'2020-01-02 00:00:30',99)")
        r=con.execute(window_sql('mimic','hr',[1])).df().iloc[0];assert r.early_n==r.late_n==1 and r.early_last==70 and r.late_last==80
        con.execute("CREATE TABLE mimic_labevents(hadm_id BIGINT,itemid BIGINT,charttime TIMESTAMP,storetime TIMESTAMP,valuenum DOUBLE); INSERT INTO mimic_labevents VALUES (1,1,'2020-01-01 06:00:29','2020-01-01 06:00:30',2),(1,1,'2020-01-01 00:00:31','2020-01-01 00:00:32',1),(1,1,'2020-01-01 18:00:30','2020-01-01 18:00:31',3)")
        r=con.execute(window_sql('mimic','creatinine',[1])).df().iloc[0];assert r.early_n==r.late_n==1 and r.early_last==1 and r.late_last==3
        con.execute('CREATE TABLE eicu_vital(patientunitstayid BIGINT,observationoffset DOUBLE,heartrate DOUBLE); INSERT INTO eicu_vital VALUES (1,359.99,70),(1,360,100),(1,1079.99,100),(1,1080,80),(1,1440,100)')
        r=con.execute(window_sql('eicu','hr',[1])).df().iloc[0];assert r.early_n==r.late_n==1 and r.early_last==70 and r.late_last==80
    finally:con.close()
    print('SYNTHETIC_DUCKDB_SQL_4_BRANCHES PASS',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('project','db','prior02','prior03','prior04','prior05','out'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--threads',type=int,default=2);ap.add_argument('--bootstrap',type=int,default=1000);a=ap.parse_args()
    if a.threads not in (1,2) or a.bootstrap!=1000:ap.error('threads 1–2, bootstrap exactly 1000')
    root=a.project.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise RuntimeError('USE_NEW_OUTPUT_DIRECTORY')
    stage='ADMISSION';completed=[]
    warnings.filterwarnings('ignore',message=r"'penalty' was deprecated in version 1\.8.*",category=FutureWarning,module=r'sklearn\.linear_model\._logistic')
    try:
        if not a.db.is_file():raise FileNotFoundError('DB_MISSING')
        if w.sha(root/PROTOCOL)!=PROTOCOL_SHA:raise RuntimeError('PROTOCOL_DRIFT')
        locks,*_=v.admission(root,a.prior02,a.prior03,a.prior04);ref=verify05(root,a.prior05,locks)
        stage='SQL_PREFLIGHT';sql_preflight()
        stage='REFERENCE';data,_,counts=w.extract(root,a.db,1);pd.DataFrame(counts).to_csv(out/'wave06_cohort_counts.csv',index=False)
        train,y6,ctx,base=w.prepare(data);w.gate(base,pd.read_csv(root/'outputs/stage8b_availability_aware/stage8b_metrics.csv').query("scenario=='exclude'"),out)
        stage='SCORE_REPLAY'
        with threadpool_limits(limits=1):
            models,fresh,stale,tr=fit_base(data,train,y6);p=base_scores(data,ctx,models,fresh,stale);g=gate05(ctx,p,ref);pd.DataFrame(g).to_csv(out/'wave06_wave05_gate.csv',index=False)
            if not all(r['status']=='PASS' for r in g) or (tr['n'],tr['events'])!=(41410,660):raise RuntimeError('W05_REFERENCE_DRIFT')
            w.write_json(out/'wave06_training.json',tr);print('REFERENCE_AND_WAVE05_GATES PASS',flush=True)
            stage='NEW_LANES'
            def lane_b():
                states,cov=windows(root,a.db,data,ctx);ps={src:{f'{k}_{tag}':m.predict_proba(x)[:,1] for k,m in models.items() for tag,x in st.items()} for src,st in states.items()}
                for src in ps:
                    for k in models:
                        if not np.allclose(ps[src][k+'_early'],p[src][k+'_h6'],atol=1e-10,rtol=0):raise RuntimeError('EARLY_SCORE_DRIFT')
                metrics,ci=infer(ctx,ps,'B',a.bootstrap);return metrics,ci,cov
            with ThreadPoolExecutor(max_workers=a.threads) as pool:
                b=pool.submit(lane_b);c=pool.submit(infer,ctx,p,'C',a.bootstrap)
                tasks={b:'B',c:'C'}
                for f in as_completed(tasks):
                    lane=tasks[f];res=f.result();pd.DataFrame(res[0]).to_csv(out/f'wave06_{lane.lower()}_metrics.csv',index=False);pd.DataFrame(res[1]).to_csv(out/f'wave06_{lane.lower()}_contrasts.csv',index=False)
                    if lane=='B':pd.DataFrame(res[2]).to_csv(out/'wave06_window_coverage.csv',index=False)
                    completed.append(lane);print('LANE',lane,'COMPLETE',flush=True)
        w.write_json(out/'manifest.json',dict(status='JKMS_WAVE06_EXPLORATORY_COMPLETE_REVIEW_REQUIRED',completed_lanes=sorted(completed),runner_sha256=w.sha(Path(__file__)),protocol_sha256=PROTOCOL_SHA,input_locks=locks,prior05_manifest_sha256=W05_MANIFEST,prior02_sha256=w.sha(a.prior02),prior03_sha256=w.sha(a.prior03),prior04_sha256=w.sha(a.prior04),seed=w.SEED,bootstrap=a.bootstrap,db_size_bytes=a.db.stat().st_size,db_content_sha256=None,read_only_db=True,patient_level_export=False,independent_validation=False,submission_ready=False,outputs_sha256={p.name:w.sha(p) for p in out.iterdir() if p.is_file()}))
    except Exception as exc:
        w.write_json(out/'failure_manifest.json',dict(status='FAIL_CLOSED_NOT_ACCEPTED',stage=stage,error_type=type(exc).__name__,completed_lanes=completed,patient_level_export=False,submission_ready=False));raise
    print('COMPLETE — aggregate review required',flush=True)
if __name__=='__main__':main()

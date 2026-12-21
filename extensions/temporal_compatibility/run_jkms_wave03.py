#!/usr/bin/env python3
"""JKMS Wave03: new paired temporal comparisons, benchmark utility, paired site distributions and raw header feasibility. No patient-level export."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, io, json, sys, warnings, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
import run_wave02 as w
PRIOR_SHA='64dcd42f5ba78acbd54a3ac58e6fc821246dac541715e0775d735df61b29adc7'
RUNNER_SHA='401c3bd630d7b64f345b6bf87c8b212f50fb430297871794879f37b64be07427'
MODELS=('integrated_lr','static6_integrated','demographics_lr','random_forest','xgboost')
HOURS=(6,12,18,24)
THRESHOLDS=(.005,.01,.02,.03,.05,.075,.1,.15,.2)
RAW_FILES=('MIMIC/icu/chartevents','MIMIC/icu/inputevents','MIMIC/icu/outputevents','MIMIC/icu/d_items','MIMIC/icu/procedureevents','MIMIC/hosp/labevents','MIMIC/hosp/d_labitems','MIMIC/hosp/admissions','MIMIC/hosp/patients','eICU/patient','eICU/lab','eICU/vitalPeriodic','eICU/vitalAperiodic','eICU/nurseCharting','eICU/respiratoryCharting','eICU/infusionDrug','eICU/intakeOutput','eICU/apacheApsVar','eICU/apachePredVar','eICU/apachePatientResult')
# Only expected schema names are emitted; never arbitrary file paths or patient values.
SCHEMA_FIELDS=set('subject_id hadm_id stay_id itemid charttime storetime starttime endtime amount amountuom rate rateuom value valuenum valueuom label unitname patientunitstayid uniquepid hospitalid unittype labname labresult labresultoffset labresultrevisedoffset observationoffset nursingchartoffset nursingchartentryoffset nursingchartcelltypecat nursingchartcelltypevallabel respiratorychartoffset respiratorychartentryoffset respcharttypecat respchartvaluelabel infusionoffset drugname drugrate infusionrate intakeoutputoffset intakeoutputentryoffset celllabel cellvaluenumeric outputtotal urine bilirubin creatinine fio2 pao2 platelet gcs eyes motor verbal apacheversion acutephysiologyscore apachescore predictedicumortality predictedhospitalmortality actualicumortality actualhospitalmortality vent dialysis intubated'.split())

def prior_reference(path):
    if w.sha(path)!=PRIOR_SHA:raise RuntimeError('PRIOR_ARCHIVE_SHA_MISMATCH')
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))
        if m['runner_sha256']!=RUNNER_SHA or m['status']!='JKMS_WAVE02_REAL_EXPLORATORY_EXECUTION_COMPLETE_REVIEW_REQUIRED':raise RuntimeError('PRIOR_STATUS')
        for k,v in m['outputs_sha256'].items():
            if hashlib.sha256(z.read(k)).hexdigest()!=v:raise RuntimeError('PRIOR_OUTPUT_SHA')
        return pd.read_csv(io.BytesIO(z.read('benchmark_metrics.csv'))),m

def benchmark_gate(cur,ref):
    keys=['cohort','landmark_h','model']; fields=['n','events','auroc','auprc','brier','mean_pred_risk']
    expected={(c,h,m) for c in ('internal','external') for h in HOURS for m in MODELS}
    for d in (cur,ref):
        if len(d)!=40 or set(d[keys].itertuples(index=False,name=None))!=expected or not np.isfinite(d[fields].to_numpy(float)).all():raise RuntimeError('BENCHMARK_GRID_OR_FINITE')
    j=cur.merge(ref,on=keys,validate='one_to_one',suffixes=('_now','_ref')); report=[]
    for f in fields:
        delta=float((j[f+'_now']-j[f+'_ref']).abs().max());tol=0 if f in ('n','events') else w.TOL
        report.append(dict(metric=f,max_abs_difference=delta,tolerance=tol,status='PASS' if delta<=tol else 'FAIL'))
    return report

def train_benchmarks(data,train,y6,contexts):
    from icu_stage7b_frozen_model import design,make_model
    imp=lambda:SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    models={'demographics_lr':make_model(w.SEED),
      'random_forest':Pipeline([('imputer',imp()),('model',RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=20,random_state=w.SEED,n_jobs=1))]),
      'xgboost':Pipeline([('imputer',imp()),('model',XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.05,subsample=1,colsample_bytree=1,random_state=w.SEED,n_jobs=1,tree_method='hist',eval_metric='logloss'))])}
    x=design(data['mimic'],'integrated',360)
    for name,m in models.items():m.fit((x[['age','sex_numeric']] if name=='demographics_lr' else x).loc[train],y6[train])
    rows=[];scores={}
    for (src,h),ctx in contexts.items():
        mask=ctx['mask'];x=design(data[src],'integrated',h*60);x6=design(data[src],'integrated',360)
        p={'integrated_lr':ctx['p']['integrated'],'static6_integrated':ctx['p']['static6_integrated'],'lab':ctx['p']['lab']}
        for name,m in models.items():
            p[name]=m.predict_proba((x[['age','sex_numeric']] if name=='demographics_lr' else x).loc[mask])[:,1]
            if name!='demographics_lr':p['static6_'+name]=m.predict_proba(x6.loc[mask])[:,1]
        for name in MODELS:
            s=p[name];y=ctx['y'];rows.append(dict(cohort=ctx['cohort'],landmark_h=h,model=name,n=len(y),events=int(y.sum()),auroc=roc_auc_score(y,s),auprc=average_precision_score(y,s),brier=brier_score_loss(y,s),mean_pred_risk=float(s.mean())))
        scores[src,h]=p
    return pd.DataFrame(rows),scores

def temporal(contexts,scores,bootstrap):
    from icu_stage7e_unified_dynamic_audit import paired_bootstrap
    rows=[];cis=[]
    pairs=(('integrated_lr','static6_integrated'),('random_forest','static6_random_forest'),('xgboost','static6_xgboost'))
    for i,((src,h),ctx) in enumerate(contexts.items()):
        y=ctx['y'];p=scores[src,h]
        for j,(a,b) in enumerate(pairs):
            if h==6 and not np.array_equal(p[a],p[b]):raise RuntimeError('STATIC_UPDATED_6H_MISMATCH')
            # LR metrics and its 24h CI already accepted; do not recompute those outputs.
            if a!='integrated_lr':
                for name in (a,b):
                    s=p[name];rows.append(dict(cohort=ctx['cohort'],landmark_h=h,model=name,auroc=roc_auc_score(y,s),auprc=average_precision_score(y,s),brier=brier_score_loss(y,s),mean_pred_risk=float(s.mean())))
            if (a=='integrated_lr' and h in (12,18)) or (a!='integrated_lr' and h==24):
                for r in paired_bootstrap(y,p[a],p[b],ctx['groups'],bootstrap,w.SEED+5000+i*10+j):cis.append(dict(cohort=ctx['cohort'],landmark_h=h,contrast=a+'_minus_'+b,**r))
    return {'wave03_temporal_metrics':rows,'wave03_temporal_paired_ci':cis}

def utility(contexts,scores):
    rows=[]
    # Novel comparison only; original integrated/lab/vital DCA already exists.
    for key,ctx in contexts.items():
        y=ctx['y'];p=scores[key]
        for name in ('static6_integrated','random_forest','xgboost','static6_random_forest','static6_xgboost'):
            for t in THRESHOLDS:
                pos=p[name]>=t;tp=int(np.sum(pos&(y==1)));fp=int(np.sum(pos&(y==0)))
                # Conservative cell protection in new outputs; no counts released.
                ok=min(tp,fp,int(y.sum())-tp,int((y==0).sum())-fp)>=20
                nb=float((tp-fp*t/(1-t))/len(y)) if ok else None
                rows.append(dict(cohort=ctx['cohort'],landmark_h=key[1],model=name,threshold=t,net_benefit=nb,status='EXPLORATORY' if ok else 'SUPPRESSED',interpretation='NO_CLINICAL_THRESHOLD_VALIDATED'))
    return {'wave03_benchmark_dca':rows}

def site_pairs(data,contexts,scores):
    rows=[]
    for (src,h),ctx in contexts.items():
        if src!='eicu':continue
        d=data[src].loc[ctx['mask']]; hosp=d.hospital.astype('string').str.strip().replace('',pd.NA);p=scores[src,h];y=ctx['y']
        for a,b in [('integrated_lr','static6_integrated'),('integrated_lr','lab'),('xgboost','static6_xgboost'),('random_forest','static6_random_forest')]:
            dif=[]
            for _,loc in hosp.dropna().groupby(hosp.dropna()).groups.items():
                mask=d.index.isin(loc);yy=y[mask]
                if w.enough(yy):dif.append(roc_auc_score(yy,p[a][mask])-roc_auc_score(yy,p[b][mask]))
            row=dict(landmark_h=h,contrast=a+'_minus_'+b,status='DESCRIPTIVE' if len(dif)>=5 else 'SUPPRESSED')
            if len(dif)>=5:row.update(eligible_sites=len(dif),delta_auroc_p25=float(np.quantile(dif,.25)),delta_auroc_median=float(np.median(dif)),delta_auroc_p75=float(np.quantile(dif,.75)))
            rows.append(row)
    return {'wave03_paired_site_distribution':rows}

def inventory(raw_root):
    rows=[]
    for rel in RAW_FILES:
        row=dict(source_table=rel,status='NOT_FOUND',recognized_columns=[])
        for ext in ('.csv.gz','.csv'):
            p=raw_root/(rel+ext)
            if not p.is_file():continue
            try:
                opener=gzip.open if ext.endswith('.gz') else open
                with opener(p,'rt',encoding='utf-8-sig',newline='') as f:
                    # Bounded header only; do not read or export records.
                    header=f.readline(65537)
                if len(header)>65536 or not header.endswith(('\n','\r')):raise ValueError('HEADER_LIMIT')
                cols=next(csv.reader([header]));row.update(status='HEADER_ONLY',recognized_columns=sorted(set(c.strip().casefold() for c in cols)&SCHEMA_FIELDS))
            except (OSError,UnicodeError,ValueError,StopIteration,csv.Error):row['status']='HEADER_UNREADABLE'
            break
        rows.append(row)
    return {'status':'FEASIBILITY_ONLY_NO_SCORE_CALCULATED','raw_root_exists':raw_root.is_dir(),'tables':rows,'scope':'Header presence is not variable completeness, timing, score implementation, or endpoint alignment. No raw records read for analysis or exported.'}

def selftest():
    from tempfile import TemporaryDirectory
    n=300;y=np.tile([0,0,1],100);p=np.linspace(.001,.4,n);p2=p+.01
    ctx={('eicu',6):{'cohort':'external','y':y,'mask':np.ones(n,bool),'groups':np.arange(n)},('eicu',24):{'cohort':'external','y':y,'mask':np.ones(n,bool),'groups':np.arange(n)}}
    scores={k:{'integrated_lr':p,'static6_integrated':p,'lab':p2,'random_forest':p,'static6_random_forest':p,'xgboost':p,'static6_xgboost':p} for k in ctx}
    tests=[]
    def check(name,b):
        assert b,name;tests.append(name);print('PASS:',name)
    ref=pd.DataFrame([dict(cohort=c,landmark_h=h,model=m,n=300,events=100,auroc=.7,auprc=.2,brier=.12,mean_pred_risk=.2) for c in ('internal','external') for h in HOURS for m in MODELS]);check('exact benchmark gate',all(r['status']=='PASS' for r in benchmark_gate(ref,ref)))
    bad=ref.copy();bad.loc[0,'auprc']+=.000138;check('AUPRC drift still rejected',any(r['status']=='FAIL' for r in benchmark_gate(bad,ref)))
    try:benchmark_gate(ref.iloc[:-1],ref);raise AssertionError('missing grid accepted')
    except RuntimeError:check('missing grid rejected',True)
    check('DCA protects rare cells',any(r['status']=='SUPPRESSED' and r['net_benefit'] is None for r in utility(ctx,scores)['wave03_benchmark_dca']))
    d=pd.DataFrame({'hospital':np.repeat(np.arange(3),100)});r=site_pairs({'eicu':d},ctx,scores)['wave03_paired_site_distribution'];check('site group suppression',all(x['status']=='SUPPRESSED' and 'eligible_sites' not in x for x in r))
    with TemporaryDirectory() as tmp:
        root=Path(tmp);f=root/'eICU/apacheApsVar.csv.gz';f.parent.mkdir();
        with gzip.open(f,'wt') as g:g.write('patientunitstayid,creatinine,arbitrary_name\n123,42,SECRET\n')
        v=inventory(root);t=next(r for r in v['tables'] if r['source_table']=='eICU/apacheApsVar');check('raw header only allowlist',t['recognized_columns']==['creatinine','patientunitstayid'] and 'SECRET' not in json.dumps(v))
    r=temporal(ctx,scores,10);check('identical predictions yield zero contrast',len(r['wave03_temporal_paired_ci'])==6 and all(x['delta']==0 for x in r['wave03_temporal_paired_ci']))
    scores[('eicu',6)]['static6_xgboost']=p2
    try:temporal(ctx,scores,10);raise AssertionError('6h mismatch accepted')
    except RuntimeError:check('6h identity gate',True)
    from selftest_wave02 import fixture
    data=fixture();train,y6,contexts,base=w.prepare(data)
    with threadpool_limits(limits=1):
        current,ps=train_benchmarks(data,train,y6,contexts)
        check('synthetic full model fit and 40-cell grid',len(current)==40 and all(r['status']=='PASS' for r in benchmark_gate(current,current)))
        result=temporal(contexts,ps,10)
        check('synthetic full paired temporal grid',len(result['wave03_temporal_metrics'])==32 and len(result['wave03_temporal_paired_ci'])==24 and all(r['valid_replicates']>=9 for r in result['wave03_temporal_paired_ci']))
        sites=site_pairs(data,contexts,ps)['wave03_paired_site_distribution']
        check('paired site output no identifiers',len(sites)==16 and all('hospital' not in r and 'stay_id' not in r for r in sites))
    print(f'WAVE03 SYNTHETIC_ONLY {len(tests)}/{len(tests)} PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',type=Path,default=Path('.'));ap.add_argument('--db',type=Path);ap.add_argument('--prior',type=Path);ap.add_argument('--raw-root',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--bootstrap',type=int,default=300);ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    if a.selftest:selftest();return
    if not a.db or not a.db.is_file() or not a.prior or not a.out or not a.raw_root or a.threads not in range(1,5) or a.bootstrap<300:ap.error('existing db, prior ZIP, raw-root, new out, threads 1-4, bootstrap >=300 required')
    if w.sha(Path(w.__file__))!=RUNNER_SHA:raise RuntimeError('WAVE02A_RUNNER_SHA_MISMATCH')
    root=a.project.resolve();locks=w.verify(root);ref,prior=prior_reference(a.prior)
    if locks!=prior['input_locks']:raise RuntimeError('PRIOR_INPUT_LOCKS_MISMATCH')
    import importlib.metadata as md, platform
    if platform.python_version()!=prior['python'] or any(md.version(k)!=v for k,v in prior['versions'].items()):raise RuntimeError('USE_ACCEPTED_WAVE02A_ENVIRONMENT_NO_PACKAGE_UPGRADE')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise RuntimeError('USE_NEW_OUTPUT_DIRECTORY')
    warnings.filterwarnings('ignore',message=r"'penalty' was deprecated in version 1\.8.*",category=FutureWarning,module=r'sklearn\.linear_model\._logistic')
    stage='EXTRACT';completed=[]
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f=pool.submit(inventory,a.raw_root);data,_,_=w.extract(root,a.db,1);w.write_json(out/'wave03_raw_header_feasibility.json',f.result());completed.append('A_HEADER_ONLY')
        stage='REPLAY';train,y6,contexts,base=w.prepare(data)
        w.gate(base,pd.read_csv(root/'outputs/stage8b_availability_aware/stage8b_metrics.csv').query("scenario=='exclude'"),out)
        with threadpool_limits(limits=1):
            cur,scores=train_benchmarks(data,train,y6,contexts);g=benchmark_gate(cur,ref);pd.DataFrame(g).to_csv(out/'wave03_benchmark_gate.csv',index=False)
            if any(r['status']=='FAIL' for r in g):raise RuntimeError('BENCHMARK_REPLAY_DRIFT')
            stage='NEW_LANES';print('STAGE8B_AND_WAVE02A_BENCHMARK_GATE PASS',flush=True)
            with ThreadPoolExecutor(max_workers=min(3,a.threads)) as pool:
                futures={pool.submit(temporal,contexts,scores,a.bootstrap):'B_TEMPORAL',pool.submit(utility,contexts,scores):'C_DCA',pool.submit(site_pairs,data,contexts,scores):'E_SITE_PAIRS'}
                for f in as_completed(futures):
                    key=futures[f]
                    for name,rows in f.result().items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
                    completed.append(key);print(key,'COMPLETE',flush=True)
        # Do not export patient-level features, fitted models or scores.
        import importlib.metadata as md
        w.write_json(out/'manifest.json',dict(status='JKMS_WAVE03_REAL_EXPLORATORY_EXECUTION_COMPLETE_REVIEW_REQUIRED',completed_lanes=sorted(completed),prior_zip_sha256=PRIOR_SHA,runner_sha256=w.sha(Path(__file__)),input_locks=locks,bootstrap=a.bootstrap,seed=w.SEED,versions={k:md.version(k) for k in ['numpy','pandas','scipy','scikit-learn','xgboost','duckdb','threadpoolctl']},read_only_db=True,patient_level_export=False,independent_validation=False,submission_ready=False,outputs_sha256={p.name:w.sha(p) for p in out.iterdir() if p.is_file()}))
    except Exception as e:
        w.write_json(out/'failure_manifest.json',dict(status='FAIL_CLOSED_NOT_ACCEPTED',stage=stage,error_type=type(e).__name__,completed_lanes=sorted(completed),submission_ready=False));raise
    print('COMPLETE; aggregate results require scientific/privacy review',flush=True)
if __name__=='__main__':main()

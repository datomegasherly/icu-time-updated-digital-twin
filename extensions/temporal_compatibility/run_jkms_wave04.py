#!/usr/bin/env python3
"""Post-hoc exploratory extension: landmark-specific LR vs frozen LR; optional archived APACHE IVa ranking; no patient-level exports."""
from __future__ import annotations
import argparse, hashlib, io, json, os, zipfile, warnings, platform
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
import run_wave02 as w
import run_jkms_wave03 as w3

SHA03='48e2d8004647508d32a1fd52c631480389483c33793c0f69152d6f5b89c166f3'
RUN03='42ddc5be5ee9d6f73d61248af13d32959e589ffa2115286acdc1786d8c8adb87'
EXPECTED03={'reference_gate.csv','reference_gate_cells.csv','wave03_benchmark_dca.csv','wave03_benchmark_gate.csv','wave03_paired_site_distribution.csv','wave03_raw_header_feasibility.json','wave03_temporal_metrics.csv','wave03_temporal_paired_ci.csv'}
APACHE_FIELDS={'patientunitstayid','apacheversion','apachescore','predictedicumortality'}
RAW_STEMS={'inputevents','outputevents','procedureevents','vitalaperiodic','nursecharting','respiratorycharting','infusiondrug','intakeoutput','apacheapsvar','apachepredvar','apachepatientresult'}

def verify03(path,locks):
    if w.sha(path)!=SHA03: raise RuntimeError('WAVE03_ARCHIVE_SHA_MISMATCH')
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))
        if (m['status']!='JKMS_WAVE03_REAL_EXPLORATORY_EXECUTION_COMPLETE_REVIEW_REQUIRED' or m['runner_sha256']!=RUN03 or m['input_locks']!=locks or m['prior_zip_sha256']!=w3.PRIOR_SHA or set(m['outputs_sha256'])!=EXPECTED03 or set(z.namelist())!=EXPECTED03|{'manifest.json'} or len(z.namelist())!=9): raise RuntimeError('WAVE03_MANIFEST_MISMATCH')
        for n,digest in m['outputs_sha256'].items():
            if hashlib.sha256(z.read(n)).hexdigest()!=digest: raise RuntimeError('WAVE03_OUTPUT_SHA_MISMATCH')
        for name in ['reference_gate.csv','wave03_benchmark_gate.csv']:
            if not pd.read_csv(io.BytesIO(z.read(name))).status.eq('PASS').all(): raise RuntimeError('PRIOR_GATE_NOT_PASS')
        return m

def discover(root,explicit=None):
    if not root.is_dir(): raise RuntimeError('RAW_ROOT_NOT_FOUND')
    candidates={n:[] for n in RAW_STEMS}
    def walk_error(exc): raise RuntimeError('RAW_DISCOVERY_INCOMPLETE') from exc
    for folder,dirs,files in os.walk(root,onerror=walk_error,followlinks=False):
        for name in files:
            key=name.casefold()
            for suffix in ('.csv.gz','.csv'):
                if key.endswith(suffix):
                    stem=key[:-len(suffix)]
                    if stem in candidates: candidates[stem].append(Path(folder)/name)
                    break
    ap=candidates['apachepatientresult']
    report={n:('NOT_FOUND' if not v else 'UNIQUE_FILENAME' if len(v)==1 else 'MULTIPLE_CANDIDATES') for n,v in sorted(candidates.items())}
    if explicit is not None:
        if not explicit.is_file() or explicit.name.casefold() not in ('apachepatientresult.csv','apachepatientresult.csv.gz'): raise RuntimeError('INVALID_EXPLICIT_APACHE_FILE')
        selected=explicit;status='EXPLICIT_OPERATOR_SOURCE'
    else:
        selected=ap[0] if len(ap)==1 else None;status=report['apachepatientresult']
    return selected,{'source_discovery':report,'apache_selection':status,'scope':'Filename discovery only; no paths or patient records exported; operator must confirm full eICU v2.0 source, not demo or alternate export.'}

def refit(data,contexts,bootstrap):
    from icu_stage7b_frozen_model import design,make_model,hash_holdout
    from icu_stage7c_prospective_landmarks import risk_labels,assess
    from icu_stage7e_unified_dynamic_audit import paired_bootstrap
    d=data['mimic'];hold=np.array([hash_holdout(x,w.SEED) for x in d.group_id],bool)
    metrics=[];cis=[];training=[]
    for h in (12,18,24):
        eligible,y=risk_labels(d,'mimic',h);train=eligible&~hold
        if not w.enough(y[train]) or set(d.loc[train,'group_id'])&set(d.loc[hold,'group_id']): raise RuntimeError('REFIT_TRAINING_GATE')
        training.append(dict(landmark_h=h,n=int(train.sum()),events=int(y[train].sum()),source='MIMIC_DEVELOPMENT_ONLY'))
        mdl=make_model(w.SEED).fit(design(d,'integrated',h*60).loc[train],y[train])
        for j,source in enumerate(('mimic','eicu')):
            ctx=contexts[source,h]; yy=ctx['y']; p=mdl.predict_proba(design(data[source],'integrated',h*60).loc[ctx['mask']])[:,1]; base=ctx['p']['integrated']
            for name,s in [('landmark_specific_lr',p),('frozen6_lr',base)]:
                a=assess(yy,s);cal=w.calibration(yy,s)
                # Do not export risk_gt50_n or rare threshold cells.
                metrics.append(dict(cohort=ctx['cohort'],landmark_h=h,model=name,**{k:a[k] for k in ('n','events','prevalence','auroc','auprc','brier','mean_predicted_risk')},**{k:cal[k] for k in ('cal_slope','cal_intercept','calibration_in_large')}))
            if h==24:
                for r in paired_bootstrap(yy,p,base,ctx['groups'],bootstrap,w.SEED+7400+j):cis.append(dict(cohort=ctx['cohort'],landmark_h=h,contrast='landmark_specific_lr_minus_frozen6_lr',**r))
    return {'wave04_refit_training':training,'wave04_refit_metrics':metrics,'wave04_refit_paired_24h':cis}

def apache_series(path):
    header=pd.read_csv(path,nrows=0).columns
    names={str(c).strip().casefold():c for c in header}
    if len(names)!=len(header) or not APACHE_FIELDS<=names.keys(): raise RuntimeError('APACHE_SCHEMA_MISMATCH')
    df=pd.read_csv(path,usecols=[names[k] for k in sorted(APACHE_FIELDS)],dtype=str).rename(columns={v:k for k,v in names.items() if k in APACHE_FIELDS})
    df=df[df.apacheversion.str.strip().str.casefold().eq('iva').fillna(False)].copy()
    # Use explicit IVa rows only. No choosing versions by performance.
    ids=pd.to_numeric(df.patientunitstayid,errors='coerce');score=pd.to_numeric(df.apachescore,errors='coerce');risk=pd.to_numeric(df.predictedicumortality,errors='coerce')
    ok_id=ids.notna()&np.isfinite(ids)&(ids>0)&(ids%1==0)&(ids<2**53)
    duplicates=ids[ok_id].duplicated(keep=False);ambiguous=set(ids[ok_id][duplicates])
    ok=ok_id&~ids.isin(ambiguous)&np.isfinite(score)&(score>=0)&(score%1==0)&np.isfinite(risk)&risk.between(0,1)
    # Predicted mortality only eligibility flag; never a probability comparator.
    return pd.Series(score[ok].to_numpy(float),index=ids[ok].astype('int64').to_numpy())

def rank_ci(y,a,b,groups,n,seed):
    from sklearn.metrics import roc_auc_score
    _,idx=np.unique(np.asarray(groups,dtype=str),return_inverse=True);nc=int(idx.max())+1;rng=np.random.default_rng(seed);vals=[]
    for _ in range(n):
        wt=np.bincount(rng.integers(nc,size=nc),minlength=nc)[idx]
        if wt[y==1].sum()==0 or wt[y==0].sum()==0:continue
        vals.append(roc_auc_score(y,a,sample_weight=wt)-roc_auc_score(y,b,sample_weight=wt))
    if len(vals)<.9*n:raise RuntimeError('APACHE_BOOTSTRAP_INSUFFICIENT')
    return dict(delta=float(roc_auc_score(y,a)-roc_auc_score(y,b)),ci_low=float(np.quantile(vals,.025)),ci_high=float(np.quantile(vals,.975)),valid_replicates=len(vals))

def apache_compare(path,data,contexts,bootstrap):
    status={'scope':'Retrospective archived APACHE IVa severity ranking only; original APACHE endpoint and clinical availability differ; no probability or live landmark validation.'}
    if path is None:return {'apache_status':{**status,'status':'BLOCKED_SOURCE_NOT_UNIQUE_OR_NOT_FOUND'}}
    series=apache_series(path);ctx=contexts['eicu',24];ids=data['eicu'].loc[ctx['mask'],'stay_id'].astype('int64');a=ids.map(series).to_numpy(float);ok=np.isfinite(a);y=ctx['y']
    # Suppress if any nonempty complementary outcome cell is small; prevent inference from full published cohort totals.
    excluded=y[~ok];safe=all(k==0 or k>=w.MIN_EVENTS for k in (int(excluded.sum()),len(excluded)-int(excluded.sum())))
    if not w.enough(y[ok]) or not safe:return {'apache_status':{**status,'status':'SUPPRESSED_INSUFFICIENT_OR_COMPLEMENTARY_SMALL_CELL'}}
    y=y[ok];a=a[ok];p=ctx['p']['integrated'][ok];groups=ctx['groups'][ok]
    rows=[dict(landmark_h=24,model=name,n=len(y),events=int(y.sum()),auroc=float(roc_auc_score(y,s)),auprc=float(average_precision_score(y,s)),scope='ARCHIVED_SCORE_COMMON_SUBSET_EXPLORATORY') for name,s in [('apache_iva_archived_score',a),('frozen6_integrated_lr',p)]]
    ci=rank_ci(y,p,a,groups,bootstrap,w.SEED+7500)
    return {'apache_status':{**status,'status':'ARCHIVED_SCORE_RANKING_COMPLETE_REVIEW_REQUIRED','coverage_fraction':float(ok.mean())},'wave04_apache_common_metrics':rows,'wave04_apache_paired_auroc':[dict(landmark_h=24,contrast='frozen6_integrated_lr_minus_archived_apache_iva',**ci)]}

def selftest():
    from tempfile import TemporaryDirectory
    from selftest_wave02 import fixture
    tests=[]
    def check(n,b):
        assert b,n;tests.append(n);print('PASS:',n)
    with TemporaryDirectory() as td:
        root=Path(td);d=root/'nested'/'eICU';d.mkdir(parents=True);p=d/'apachePatientResult.csv'
        pd.DataFrame({'patientunitstayid':[1,1,2,3,3,4,5,6,7],'apacheversion':['IV','IVa','IVa','IVa','IVa','IVa','IVa','IVa','IVa'],'apachescore':[10,12,24,20,21,-1,50,0,11],'predictedicumortality':[.1,.1,.2,.3,.3,.2,-1,.01,.1],'actualicumortality':['SECRET']*9}).to_csv(p,index=False)
        selected,report=discover(root);check('recursive exact name discovery without paths',selected==p and str(root) not in json.dumps(report))
        s=apache_series(p);check('IVa only, duplicate and sentinel exclusion, zero valid',s.to_dict()=={1:12.,2:24.,6:0.,7:11.})
        other=root/'apachepatientresult.csv';other.write_bytes(p.read_bytes());check('multiple candidates fail closed',discover(root)[0] is None);check('explicit file disambiguation',discover(root,p)[0]==p)
        data=fixture()
        with threadpool_limits(limits=1):
            _,_,ctx,_=w.prepare(data);res=refit(data,ctx,10)
            check('six same-risk-set comparisons and 24h paired CI',len(res['wave04_refit_metrics'])==12 and len(res['wave04_refit_paired_24h'])==6 and all(r['valid_replicates']>=9 for r in res['wave04_refit_paired_24h']))
            for row in res['wave04_refit_metrics']:
                c=ctx['mimic' if row['cohort']=='internal' else 'eicu',row['landmark_h']];assert row['n']==len(c['y']) and row['events']==int(c['y'].sum())
            check('same cohort and outcome counts',True)
            ids=data['eicu'].stay_id.to_numpy(); pd.DataFrame({'patientunitstayid':ids,'apacheversion':'IVa','apachescore':ids%100,'predictedicumortality':.1}).to_csv(p,index=False)
            a=apache_compare(p,data,ctx,10);check('synthetic APACHE common-subset metrics and rank CI',len(a['wave04_apache_common_metrics'])==2 and a['wave04_apache_paired_auroc'][0]['valid_replicates']>=9)
            check('missing APACHE explicitly blocked',apache_compare(None,data,ctx,10)['apache_status']['status'].startswith('BLOCKED'))
            # Exclude exactly one event: the complement is inferable from full cohort and must be suppressed.
            cx=ctx['eicu',24];one=data['eicu'].loc[cx['mask'],'stay_id'].to_numpy()[np.flatnonzero(cx['y']==1)[0]]
            f=pd.read_csv(p);f=f[f.patientunitstayid!=one];f.to_csv(p,index=False)
            check('complementary small cell protected',apache_compare(p,data,ctx,10)['apache_status']['status'].startswith('SUPPRESSED'))
    print(f'WAVE04 SYNTHETIC_ONLY {len(tests)}/{len(tests)} PASS')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',type=Path,default=Path('.'));ap.add_argument('--db',type=Path);ap.add_argument('--prior02',type=Path);ap.add_argument('--prior03',type=Path);ap.add_argument('--raw-root',type=Path);ap.add_argument('--apache-file',type=Path);ap.add_argument('--confirm-apache-full-v2',action='store_true');ap.add_argument('--out',type=Path);ap.add_argument('--threads',type=int,default=2);ap.add_argument('--bootstrap',type=int,default=300);ap.add_argument('--selftest',action='store_true');a=ap.parse_args()
    if a.selftest:selftest();return
    if not all([a.db,a.prior02,a.prior03,a.raw_root,a.out]) or not a.db.is_file() or a.bootstrap<300 or a.threads not in range(1,5):ap.error('existing db, prior02/03, raw-root, new out, threads 1-4, bootstrap>=300 required')
    if w.sha(Path(w.__file__))!=w3.RUNNER_SHA or w.sha(Path(w3.__file__))!=RUN03:raise RuntimeError('PRIOR_RUNNER_MISMATCH')
    root=a.project.resolve();locks=w.verify(root);_,prior=w3.prior_reference(a.prior02);m3=verify03(a.prior03,locks)
    if prior['input_locks']!=locks:raise RuntimeError('PRIOR_LOCK_MISMATCH')
    import importlib.metadata as md
    if platform.python_version()!=prior['python'] or any(md.version(k)!=v for k,v in prior['versions'].items()):raise RuntimeError('USE_ACCEPTED_ENVIRONMENT')
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise RuntimeError('USE_NEW_OUTPUT_DIRECTORY')
    warnings.filterwarnings('ignore',message=r"'penalty' was deprecated in version 1\.8.*",category=FutureWarning,module=r'sklearn\.linear_model\._logistic')
    completed=[];stage='EXTRACTION'
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f=pool.submit(discover,a.raw_root,a.apache_file);data,_,_=w.extract(root,a.db,1);path,inventory=f.result();w.write_json(out/'wave04_raw_discovery.json',inventory)
        stage='REFERENCE';_,_,ctx,base=w.prepare(data);w.gate(base,pd.read_csv(root/'outputs/stage8b_availability_aware/stage8b_metrics.csv').query("scenario=='exclude'"),out)
        print('STAGE8B_REFERENCE_GATE PASS',flush=True)
        stage='NEW_LANES'
        with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=min(a.threads,2)) as pool:
            fr=pool.submit(refit,data,ctx,a.bootstrap)
            fa=pool.submit(apache_compare,path if a.confirm_apache_full_v2 else None,data,ctx,a.bootstrap)
            for fut,name in [(fr,'B_LANDMARK_REFIT'),(fa,'A_APACHE')]:
                result=fut.result()
                if name=='A_APACHE' and path is not None and not a.confirm_apache_full_v2:result['apache_status']['status']='BLOCKED_OPERATOR_SOURCE_CONFIRMATION'
                for k,v in result.items():
                    if isinstance(v,dict):w.write_json(out/(k+'.json'),v)
                    else:pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False)
                completed.append(name if name!='A_APACHE' else result['apache_status']['status']);print(completed[-1],flush=True)
        w.write_json(out/'manifest.json',dict(status='JKMS_WAVE04_EXPLORATORY_EXECUTION_COMPLETE_REVIEW_REQUIRED',completed_lanes=completed,prior02_sha256=w3.PRIOR_SHA,prior03_sha256=SHA03,runner_sha256=w.sha(Path(__file__)),input_locks=locks,bootstrap=a.bootstrap,seed=w.SEED,read_only_db=True,patient_level_export=False,independent_validation=False,submission_ready=False,outputs_sha256={p.name:w.sha(p) for p in out.iterdir() if p.is_file()}))
    except Exception as e:
        w.write_json(out/'failure_manifest.json',dict(status='FAIL_CLOSED_NOT_ACCEPTED',stage=stage,error_type=type(e).__name__,completed_lanes=completed,submission_ready=False));raise
    print('COMPLETE; aggregate results require scientific/privacy review',flush=True)
if __name__=='__main__':main()

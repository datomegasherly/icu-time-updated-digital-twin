#!/usr/bin/env python3
"""JKMS Wave02: read-only replay of the conservative Stage8B reference, followed by exploratory extensions.
No patient-level data, hospital identifiers, fitted models or credentials are exported.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, os, platform, warnings, importlib.metadata as md
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits, threadpool_info
HOURS=(6,12,18,24)
SEED=2026
TOL=1e-4
MIN_N=100
MIN_EVENTS=20
KEY=['cohort','model','landmark_h']
FIELDS=['n','events','auroc','auprc','brier','mean_predicted_risk','pct_risk_gt_50']
LOCKS={'icu_stage8b_availability_aware.py':'fd6b0174aa1af2810b333188c969917c01b6b0c792bfeb261161929d2bdeb146',
'icu_stage7b_frozen_model.py':'dd89823f6321ee0c43f46bfe02bfc80a973c375c47db3f89ea861f75c72e8229',
'icu_stage7c_prospective_landmarks.py':'7397f475a2ec103fab2c4a277c1a0da9a9c3c616323bc824b9bb583a0b4992d2',
'icu_stage7e_unified_dynamic_audit.py':'4321d2a25e11c22d1487de5e5d5b534632af0a0ca217b893af3796f6bfe70719',
'item_mapping_stage3c.json':'c0cf0141da50e9ab1a2cfdb313ac30d010bb2c02acd80778ce2b585d01909a0a',
'outputs/stage8b_availability_aware/stage8b_metrics.csv':'a53b6f8fe01ca5abf2856e949f3c31676b3f15c6dc69169d6fce60a13c74882e',
'outputs/stage8c_endpoint_adjudication/stage8c_primary_counts.csv':'39b39c71588933cd2e5de88121b3206f4113ed727f39d098d67f6afb4b744ece',
'outputs/stage8g_feasibility_claim_audit/stage8g_manifest.json':'480056e3dc28081c1b5e4a13a11d26b37ce79d55f5f1d8fdeb71559c38144008',
'outputs/stage9a_manuscript_evidence_integration/stage9a_manifest.json':'b7dd8b18b821bcbe63f7a5128d9f0d34fa7be629f3d6ed2b330da44e63343535',
'outputs/stage8f_frozen_validation_protocol/stage8f_lock_manifest.json':'04d025babf6f7f748fedb5257369af3ca32c8028d612e7832e275da5e78d0d07',
'outputs/stage8f_frozen_validation_protocol/stage8f_protocol.json':'2144fb493b2b044556a7231075da352e34dde7fe03730c9b51c4c2e65695d827'}

def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def verify(root):
    for p,expected in LOCKS.items():
        if sha(root/p)!=expected:raise RuntimeError('LOCK_MISMATCH: '+p)
    lock=json.loads((root/'outputs/stage8f_frozen_validation_protocol/stage8f_lock_manifest.json').read_text(encoding='utf-8-sig'))
    dirs={'s7e':'stage7e_unified_dynamic_audit','s8a':'stage8a_lab_availability','s8b':'stage8b_availability_aware','s8c':'stage8c_endpoint_adjudication','s8d':'stage8d_endpoint_robustness'}
    all_locks=dict(LOCKS)
    all_locks.update(lock['project_code_sha256'])
    for key,value in lock['stage8e_upstream_file_sha256'].items():
        stage,name=key.split('/');all_locks['outputs/'+dirs[stage]+'/'+name]=value
    all_locks.update({'outputs/stage8e_scientific_evidence_lock/'+k:v for k,v in lock['stage8e_file_sha256'].items()})
    for p,expected in all_locks.items():
        if sha(root/p)!=expected:raise RuntimeError('HISTORICAL_LOCK_MISMATCH: '+p)
    sys.path.insert(0,str(root))
    return all_locks

def write_json(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def gate(current,ref,out=None):
    expected={(c,m,h) for c in ('internal','external') for m in ('vital','lab','integrated') for h in HOURS}
    for frame in (current,ref):
        if len(frame)!=24 or set(frame[KEY].itertuples(index=False,name=None))!=expected or frame[KEY].duplicated().any():raise RuntimeError('REFERENCE_GRID_MISMATCH')
        if not np.isfinite(frame[FIELDS].to_numpy(dtype=float)).all():raise RuntimeError('NONFINITE_REFERENCE')
    joined=current.merge(ref,on=KEY,suffixes=('_new','_ref'),validate='one_to_one')
    rows=[]; cells=[]
    for k in FIELDS:
        diff=(joined[k+'_new']-joined[k+'_ref']).abs(); limit=0 if k in ('n','events') else TOL
        status='FAIL' if (diff>limit).any() else 'PASS'
        rows.append({'metric':k,'max_abs_difference':float(diff.max()),'tolerance':limit,'status':status})
        for i,r in joined.iterrows():
            cells.append(dict(cohort=r.cohort,model=r.model,landmark_h=int(r.landmark_h),metric=k,
                reference=float(r[k+'_ref']),current=float(r[k+'_new']),absolute_difference=float(diff.loc[i]),
                tolerance=limit,status='FAIL' if diff.loc[i]>limit else 'PASS'))
    if out is not None:
        pd.DataFrame(rows).to_csv(out/'reference_gate.csv',index=False)
        pd.DataFrame(cells).to_csv(out/'reference_gate_cells.csv',index=False)
    failed=[r for r in rows if r['status']=='FAIL']
    if failed:
        raise RuntimeError('REFERENCE_DRIFT '+ '; '.join(r['metric']+' max='+str(r['max_abs_difference']) for r in failed))
    return rows

def extract(root,db,threads):
    # Reproduce Stage8D's accepted replay order (measured base, strict lab overlay).
    # No new schema/metadata query before historical feature extraction.
    import duckdb
    from icu_stage7c_prospective_landmarks import cohorts,risk_labels
    from icu_stage7b_frozen_model import VITAL,LAB,features_sql
    from icu_stage8b_availability_aware import available_sql,attach,build_scenario
    cfg=json.loads((root/'item_mapping_stage3c.json').read_text(encoding='utf-8-sig'))
    con=duckdb.connect(str(db),read_only=True)
    try:
        con.execute('SET threads=1')
        print('HISTORICAL_REPLAY_SQL_THREADS=1',flush=True)
        m,e=cohorts(con); data={}; counts=[]
        for source,raw in [('mimic',m),('eicu',e)]:
            con.register('ids_'+source,raw[['stay_id']]);con.execute(f'CREATE TEMP TABLE {"m" if source=="mimic" else "e"}_cohort AS SELECT * FROM ids_{source}')
            base=raw.reset_index(drop=True)
            alt=raw[['stay_id']].reset_index(drop=True)
            for v in VITAL+LAB:
                ids=cfg[source]['vitals' if v in VITAL else 'labs'][v]
                base=attach(base,con.execute(features_sql(source,v,ids)).df())
                if v in LAB:
                    alt=attach(alt,con.execute(available_sql(source,v,ids,'exclude')).df())
                print('extracted',source,v,flush=True)
            data[source]=build_scenario(base,alt)
            for h in HOURS:
                mask,y=risk_labels(raw,source,h);counts.append(dict(source=source,landmark_h=h,n=int(mask.sum()),events=int(y[mask].sum())))
        # Non-model metadata only after both historical feature extractions.
        tables=con.execute("SELECT table_name,column_name FROM information_schema.columns WHERE table_schema NOT IN ('information_schema','pg_catalog') ORDER BY table_name,column_name").fetchall()
        inventory=[{'table':t,'column':c} for t,c in tables if any(x in (t+' '+c).lower() for x in ('sofa','apache','saps','gcs','glasgow','bilirubin','platelet','vasopressor','fio2','pao2','urine','unittype'))]
        columns={c.lower() for t,c in tables if t.lower()=='eicu_patient'}
        if 'hospitalid' not in columns:raise RuntimeError('MISSING_EICU_HOSPITALID')
        extra=', CAST(unittype AS VARCHAR) AS unit_type' if 'unittype' in columns else ''
        meta=con.execute('SELECT TRY_CAST(patientunitstayid AS BIGINT) AS stay_id, CAST(hospitalid AS VARCHAR) AS hospital'+extra+' FROM eicu_patient').df()
        if meta.stay_id.isna().any() or meta.stay_id.duplicated().any():raise RuntimeError('HOSPITAL_JOIN_IDENTITY')
        if not data['eicu'].stay_id.isin(meta.stay_id).all():raise RuntimeError('MISSING_HOSPITAL_METADATA_ROWS')
        data['eicu']=attach(data['eicu'],meta)
        ref=pd.read_csv(root/'outputs/stage8c_endpoint_adjudication/stage8c_primary_counts.csv')
        j=pd.DataFrame(counts).merge(ref,on=['source','landmark_h'],how='outer',indicator=True,suffixes=('_new','_ref'),validate='one_to_one')
        if len(j)!=8 or not j['_merge'].eq('both').all() or any((j[x+'_new']!=j[x+'_ref']).any() for x in ('n','events')):raise RuntimeError('STAGE8C_COHORT_GATE_FAILED')
        return data,inventory,counts
    finally:con.close()

def prepare(data):
    from icu_stage7b_frozen_model import hash_holdout, design, make_model, ARM
    from icu_stage7c_prospective_landmarks import risk_labels,assess
    hold=np.array([hash_holdout(x,SEED) for x in data['mimic'].group_id],bool)
    m6,y6=risk_labels(data['mimic'],'mimic',6);train=m6 & ~hold
    if set(data['mimic'].loc[train,'group_id']) & set(data['mimic'].loc[hold,'group_id']):raise RuntimeError('PATIENT_OVERLAP')
    if not train.any() or not hold.any():raise RuntimeError('EMPTY_PARTITION')
    models={}; contexts={};rows=[]
    for arm in ARM:
        models[arm]=make_model(SEED).fit(design(data['mimic'],arm,360).loc[train],y6[train])
    for source,d in data.items():
        for h in HOURS:
            ok,y=risk_labels(d,source,h);mask=ok & (hold if source=='mimic' else True)
            groups=d.loc[mask,'group_id' if source=='mimic' else 'person'].astype(str).to_numpy()
            if not np.isin(y[mask],[0,1]).all():raise RuntimeError('BAD_LABEL')
            cohort='internal' if source=='mimic' else 'external'
            pred={}
            for arm,model in models.items():
                pred[arm]=model.predict_proba(design(d,arm,h*60).loc[mask])[:,1]
                rows.append(dict(cohort=cohort,model=arm,landmark_h=h,**assess(y[mask],pred[arm])))
            # Admission-time fixed baseline: same exact later risk set and new rolling outcome.
            pred['static6_integrated']=models['integrated'].predict_proba(design(d,'integrated',360).loc[mask])[:,1]
            contexts[source,h]={'mask':mask,'y':y[mask],'groups':groups,'p':pred,'cohort':cohort}
    return train,y6,contexts,pd.DataFrame(rows)

def enough(y):return len(y)>=MIN_N and int(y.sum())>=MIN_EVENTS and len(y)-int(y.sum())>=MIN_EVENTS

def calibration(y,p):
    from icu_stage7e_unified_dynamic_audit import calib
    p=np.clip(p,1e-8,1-1e-8); z=logit(p)
    out=calib(y,p);out['calibration_in_large']=float(brentq(lambda a:expit(z+a).mean()-y.mean(),-60,60));return out

def metrics(y,p):
    from icu_stage7c_prospective_landmarks import assess
    return {**assess(y,p),**calibration(y,p)}

def lane_b(data,train,y6,contexts,bootstrap):
    from icu_stage7b_frozen_model import design,make_model
    from icu_stage7e_unified_dynamic_audit import paired_bootstrap
    from xgboost import XGBClassifier
    # Fixed benchmark configuration, not tuned on eICU or MIMIC holdout.
    imp=lambda:SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    x=design(data['mimic'],'integrated',360)
    models={
      'demographics_lr':make_model(SEED),
      'random_forest':Pipeline([('imputer',imp()),('model',RandomForestClassifier(n_estimators=200,max_depth=8,min_samples_leaf=20,random_state=SEED,n_jobs=1))]),
      'xgboost':Pipeline([('imputer',imp()),('model',XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.05,subsample=1,colsample_bytree=1,random_state=SEED,n_jobs=1,tree_method='hist',eval_metric='logloss'))])}
    for name,model in models.items():
        model.fit((x[['age','sex_numeric']] if name=='demographics_lr' else x).loc[train],y6[train])
    rows=[];ci=[]
    for (source,h),ctx in contexts.items():
        y=ctx['y']; mask=ctx['mask']; x=design(data[source],'integrated',h*60)
        p={'integrated_lr':ctx['p']['integrated'],'static6_integrated':ctx['p']['static6_integrated']}
        for name,model in models.items():p[name]=model.predict_proba((x[['age','sex_numeric']] if name=='demographics_lr' else x).loc[mask])[:,1]
        for name,score in p.items():rows.append(dict(cohort=ctx['cohort'],landmark_h=h,model=name,**metrics(y,score)))
        if h==24:
            for k,name in enumerate(['static6_integrated','demographics_lr','random_forest','xgboost']):
                ci.extend(dict(cohort=ctx['cohort'],landmark_h=h,contrast='integrated_lr_minus_'+name,**r) for r in paired_bootstrap(y,p['integrated_lr'],p[name],ctx['groups'],bootstrap,SEED+100*k+(1000 if source=='eicu' else 0)))
    return {'benchmark_metrics':rows,'benchmark_paired_24h':ci}

def lane_c(contexts):
    rows=[];bins=[];dca=[]
    edges=[0,.005,.01,.02,.05,.1,.2,.5,1.000001]
    for (_,h),ctx in contexts.items():
        y=ctx['y']; common=dict(cohort=ctx['cohort'],landmark_h=h)
        for arm,p in ctx['p'].items():
            if arm=='static6_integrated':continue
            rows.append(dict(**common,model=arm,**metrics(y,p)))
            for lo,hi in zip(edges[:-1],edges[1:]):
                mask=(p>=lo)&(p<hi); yy=y[mask]
                row=dict(**common,model=arm,bin_low=lo,bin_high=min(1.,hi),status='REPORTABLE' if enough(yy) else 'SUPPRESSED')
                if enough(yy):row.update(n=len(yy),events=int(yy.sum()),observed=float(yy.mean()),mean_predicted=float(p[mask].mean()))
                bins.append(row)
            for t in [.005,.01,.02,.03,.05,.075,.1,.15,.2]:
                pos=p>=t; w=t/(1-t); nb=float(np.mean(pos & (y==1))-w*np.mean(pos & (y==0)))
                dca.append(dict(**common,model=arm,threshold=t,net_benefit=nb,treat_none=0.,treat_all=float(y.mean()-w*(1-y.mean())),interpretation='EXPLORATORY_NO_CLINICAL_THRESHOLD_VALIDATED'))
    return {'calibration_metrics':rows,'calibration_bins':bins,'decision_curve':dca}

def lane_de(data,contexts,bootstrap):
    from icu_stage7c_prospective_landmarks import assess
    from icu_stage7b_frozen_model import design
    from icu_stage7e_unified_dynamic_audit import paired_bootstrap
    subgroup=[]; site=[]; subgroup_ci=[]
    for (source,h),ctx in contexts.items():
        d=data[source].loc[ctx['mask']];y=ctx['y'];p=ctx['p']; common=dict(cohort=ctx['cohort'],landmark_h=h)
        age=pd.cut(d.age,[18,45,65,80,np.inf],right=False,labels=['18-44','45-64','65-79','80+']).astype('string').fillna('unknown')
        sex=d.sex.astype('string').str.lower().str.strip().map({'m':'male','male':'male','f':'female','female':'female'}).fillna('unknown')
        obs=design(d,'integrated',h*60).drop(columns=['age','sex_numeric']).notna().sum(axis=1)
        availability=pd.cut(obs,[-1,10,25,40],labels=['0-10','11-25','26-40']).astype('string').fillna('unknown')
        categories={'age':age,'sex':sex,'feature_summary_availability':availability}
        if source=='eicu' and 'unit_type' in d:
            # Only predeclared broad ICU categories; rare values are pooled.
            unit=d.unit_type.astype('string').str.lower().str.strip()
            categories['icu_type']=unit.where(unit.isin(['med-surg icu','micu','sicu','ccu-cticu','neuro icu','cardiac icu','csicu']), 'other_or_unknown').fillna('other_or_unknown')
        for dimension,values in categories.items():
            for level in sorted(values.unique()):
                mask=(values==level).to_numpy(dtype=bool); yy=y[mask]
                for arm in ('integrated','lab','vital'):
                    row=dict(**common,dimension=dimension,level=str(level),model=arm,status='REPORTABLE_DESCRIPTIVE' if enough(yy) else 'SUPPRESSED')
                    if enough(yy):row.update(metrics(yy,p[arm][mask]))
                    subgroup.append(row)
                if h==24 and enough(yy):
                    for r in paired_bootstrap(yy,p['integrated'][mask],p['lab'][mask],ctx['groups'][mask],bootstrap,SEED+len(subgroup_ci)):
                        subgroup_ci.append(dict(**common,dimension=dimension,level=str(level),contrast='integrated_minus_lab',**r))
        if source=='eicu':
            hosp=d.hospital.astype('string').str.strip().replace('',pd.NA)
            for arm in ('integrated','lab','vital'):
                vals=[]
                for _,loc in hosp.dropna().groupby(hosp.dropna()).groups.items():
                    mask=d.index.isin(loc); yy=y[mask]
                    if enough(yy):vals.append(metrics(yy,p[arm][mask]))
                row=dict(**common,model=arm,eligible_sites=len(vals),known_site_count=int(hosp.nunique()),status='REPORTABLE' if len(vals)>=5 else 'SUPPRESSED')
                if len(vals)>=5:
                    for k in ('auroc','auprc','brier','mean_predicted_risk','prevalence','cal_slope','calibration_in_large'):
                        a=[v[k] for v in vals];row.update({k+'_p25':float(np.quantile(a,.25)),k+'_median':float(np.median(a)),k+'_p75':float(np.quantile(a,.75))})
                site.append(row)
    return {'subgroup_metrics':subgroup,'subgroup_paired_24h':subgroup_ci,'hospital_distribution':site}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project',type=Path,required=True);ap.add_argument('--db',type=Path);ap.add_argument('--out',type=Path);ap.add_argument('--selftest',action='store_true');ap.add_argument('--threads',type=int,default=2);ap.add_argument('--bootstrap',type=int,default=300)
    a=ap.parse_args(); root=a.project.resolve(); locks=verify(root)
    # Only the repetitive sklearn deprecation warning from frozen calibration is filtered.
    warnings.filterwarnings('ignore',message=r"'penalty' was deprecated in version 1\.8.*",category=FutureWarning,module=r'sklearn\.linear_model\._logistic')
    if a.selftest:
        from selftest_wave02 import run
        run();return
    if not a.db or not a.db.is_file() or not a.out:ap.error('--db existing file and --out required')
    if a.threads not in range(1,5) or a.bootstrap<300:ap.error('threads 1-4; bootstrap >=300')
    import xgboost,duckdb
    out=a.out.resolve()
    if out.exists() and any(out.iterdir()):raise RuntimeError('USE_NEW_OUTPUT_DIRECTORY')
    out.mkdir(parents=True,exist_ok=True)
    versions={k:md.version(k) for k in ['numpy','pandas','scipy','scikit-learn','xgboost','duckdb','threadpoolctl']}
    env={'versions':versions,'python':platform.python_version(),'platform':platform.system(),
         'sql_threads':1,'replay_native_threadpools':[{'internal_api':p.get('internal_api'),'version':p.get('version'),'num_threads':p.get('num_threads'),'architecture':p.get('architecture')} for p in threadpool_info()],
         'parallel_lane_workers':min(3,a.threads),'lane_native_threads':1}
    write_json(out/'runtime_environment.json',env)
    print('LOCKS MATCHED; shared read-only extraction',flush=True)
    stage='EXTRACTION'; gates=None; completed=[]
    try:
        # No new BLAS limit during historical refit: Stage8B/8D did not set one.
        data,inventory,counts=extract(root,a.db,1)
        pd.DataFrame(counts).to_csv(out/'cohort_gate_counts.csv',index=False)
        write_json(out/'clinical_score_feasibility.json',{'status':'SCHEMA_HINTS_ONLY_NO_VALIDATED_CLINICAL_SCORE','schema_hints':inventory,'reason':'Standard SOFA/APACHE/SAPS require full definitions, availability windows and target alignment. 24h scores cannot be used at 6h. No partial score reported.'})
        stage='REFERENCE_REPLAY'
        train,y6,contexts,ref_current=prepare(data)
        ref=pd.read_csv(root/'outputs/stage8b_availability_aware/stage8b_metrics.csv').query("scenario=='exclude'")
        gates=gate(ref_current,ref,out);print('STAGE8B_REFERENCE_GATE PASS',flush=True)
        stage='PARALLEL_LANES'
        with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=min(3,a.threads)) as pool:
            futures={pool.submit(lane_b,data,train,y6,contexts,a.bootstrap):'B',pool.submit(lane_c,contexts):'C',pool.submit(lane_de,data,contexts,a.bootstrap):'DE'}
            for f in as_completed(futures):
                key=futures[f]
                for name,rows in f.result().items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
                completed.append(key);print('LANE',key,'COMPLETE',flush=True)
        stage='MANIFEST'
        write_json(out/'manifest.json',{'status':'JKMS_WAVE02_REAL_EXPLORATORY_EXECUTION_COMPLETE_REVIEW_REQUIRED','revision':'02a','seed':SEED,'bootstrap':a.bootstrap,'read_only_db':True,'db_content_sha256':None,'db_size_bytes':a.db.stat().st_size,'patient_level_export':False,'input_locks':locks,'runner_sha256':sha(Path(__file__)),'versions':versions,'python':platform.python_version(),'replay_sql_threads':1,'reference_tolerance':TOL,'completed_lanes':sorted(completed),'independent_validation':False,'submission_ready':False,'protocol_boundary_mismatch':'Stage8F text [t,t+24h) versus executed (t,t+24h]; amendment required before independent validation','outputs_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()},'scope':'All new results exploratory; no tuning or selection on eICU/holdout; no clinical benefit established; subgroup metrics descriptive; site summaries unweighted quantiles; missing site excluded; no site IDs exported.'})
    except Exception as exc:
        # Error text may contain raw values or paths in unexpected third-party exceptions.
        # Only emit safe error type/stage and aggregate gate reports in the shareable failure manifest.
        write_json(out/'failure_manifest.json',{'status':'FAIL_CLOSED_NOT_ACCEPTED','revision':'02a','stage':stage,'error_type':type(exc).__name__,'reference_gate_passed':gates is not None,'reference_tolerance':TOL,'completed_lanes':sorted(completed),'versions':versions,'input_locks':locks,'runner_sha256':sha(Path(__file__)),'patient_level_export':False,'submission_ready':False,'outputs_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()}})
        raise
    print('COMPLETE: aggregate outputs only; scientific review required',flush=True)
if __name__=='__main__':main()

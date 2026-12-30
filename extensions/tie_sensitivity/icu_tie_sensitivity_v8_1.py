#!/usr/bin/env python3
"""Focused, post-hoc LR tie-policy sensitivity V8.1; owner executes locally.
No patient-level exports, no change to locked source, no Wave05/06 replay.
Scope: strict availability clock, rolling 6/24-hour integrated/lab LR, fixed
hour-24 cumulative refresh and matched-training interaction. Does not evaluate
RF/XGB, other clocks, or matched-count window selection sensitivity.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, re, sys
from pathlib import Path
from importlib.metadata import version

SEED=2026
NBOOT=300
TOL=1e-4
DB_BYTES=7321694208
POLICIES=('max','min','mean')
LOCKS={
    'icu_stage7b_frozen_model.py':'dd89823f6321ee0c43f46bfe02bfc80a973c375c47db3f89ea861f75c72e8229',
    'icu_stage7c_prospective_landmarks.py':'7397f475a2ec103fab2c4a277c1a0da9a9c3c616323bc824b9bb583a0b4992d2',
    'icu_stage8b_availability_aware.py':'fd6b0174aa1af2810b333188c969917c01b6b0c792bfeb261161929d2bdeb146',
    'icu_stage7e_unified_dynamic_audit.py':'4321d2a25e11c22d1487de5e5d5b534632af0a0ca217b893af3796f6bfe70719',
    'item_mapping_stage3c.json':'c0cf0141da50e9ab1a2cfdb313ac30d010bb2c02acd80778ce2b585d01909a0a',
    'run_wave02.py':'401c3bd630d7b64f345b6bf87c8b212f50fb430297871794879f37b64be07427',
    'outputs/stage8c_endpoint_adjudication/stage8c_primary_counts.csv':'39b39c71588933cd2e5de88121b3206f4113ed727f39d098d67f6afb4b744ece',
    'outputs/stage8b_availability_aware/stage8b_metrics.csv':'a53b6f8fe01ca5abf2856e949f3c31676b3f15c6dc69169d6fce60a13c74882e',
    'outputs/jkms_wave05_20261208-100832/manifest.json':'6419e2a049635bad576d7e70841b31a77415ce8db65fe114d32791c558764dbf',
    'outputs/jkms_wave06_20261208-105254/manifest.json':'f05b5101df6eefb2302673d56020d830894a0b55783cc178f14e025c24982551'
}
ENV={'numpy':'2.5.1','pandas':'3.0.5','scipy':'1.18.0','scikit-learn':'1.9.0','duckdb':'2.0.0','threadpoolctl':'3.6.0'}
def sha(p):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
        return h.hexdigest()
def locked_inputs(root):
    locks=dict(LOCKS)
    for rel,h in locks.items():
        if sha(root/rel)!=h:raise RuntimeError('INPUT_LOCK_MISMATCH: '+rel)
    for wave,filename in [('05_20261208-100832','wave05_a_metrics.csv'),('06_20261208-105254','wave06_c_metrics.csv')]:
        folder='outputs/jkms_wave'+wave
        mf=json.loads((root/folder/'manifest.json').read_text(encoding='utf-8-sig'))
        if (root/folder/'failure_manifest.json').exists():raise RuntimeError('FAILED_REFERENCE_MANIFEST')
        p=folder+'/'+filename
        h=mf['outputs_sha256'][filename]
        if sha(root/p)!=h:raise RuntimeError('OUTPUT_LOCK_MISMATCH: '+p)
        locks[p]=h
    return locks

def tie_sql(sql,feature):
    # Locked raw/eligibility SQL. Extract only shadow historical last and two alternative
    # last values. Mean uses only records eligible for each cutoff, including repeats.
    raw,sep,tail=sql.partition(') SELECT stay_id, ')
    if not sep or not raw.startswith('WITH raw AS ('):raise RuntimeError('RAW_SQL_CONTRACT')
    extra=[];enriched=[];shadow=[]
    for h in (6,24):
        # Restrict regex to the individual arg_max expression for this alias.
        hits=re.findall(r'arg_max\(val,ts ORDER BY val DESC\) FILTER \(WHERE (.*?)\) AS ([a-z0-9_]+)(?=,| FROM)',tail)
        matches=[pred for pred,alias in hits if alias==f'{feature}_last_t{h}']
        if len(matches)!=1:raise RuntimeError('LAST_ELIGIBILITY_CONTRACT: '+feature)
        pred=matches[0]
        shadow.append(f'arg_max(val,ts ORDER BY val DESC) FILTER (WHERE {pred}) AS {feature}_last_t{h}')
        av=f'tie_avg_t{h}'
        enriched.append(f'avg(val) FILTER (WHERE {pred}) OVER (PARTITION BY stay_id,ts) AS {av}')
        extra.append(f'arg_max(val,ts ORDER BY val ASC) FILTER (WHERE {pred}) AS {feature}_last_min_t{h}')
        extra.append(f'arg_max({av},ts ORDER BY val DESC) FILTER (WHERE {pred}) AS {feature}_last_mean_t{h}')
    expr,sep2,end=tail.rpartition(' FROM raw GROUP BY stay_id')
    if not sep2 or end:raise RuntimeError('SQL_TAIL_CONTRACT')
    return raw+'), enriched AS (SELECT *, '+', '.join(enriched)+' FROM raw) SELECT stay_id, '+', '.join(shadow+extra)+' FROM enriched GROUP BY stay_id'

def synthetic_sql_check(duckdb):
    # No patient data: latest tie has 2 and 8, plus a future record and late-revised value.
    raw="SELECT * FROM (VALUES (1,10,1,2.),(1,10,2,8.),(1,10,100,100.),(1,30,30,20.),(1,1,1,1.)) AS t(stay_id,ts,availability,val)"
    preds={6:'ts<15 AND availability<15 AND val IS NOT NULL',24:'ts<40 AND availability<40 AND val IS NOT NULL'}
    sql='WITH raw AS ('+raw+') SELECT stay_id, '+', '.join(f'arg_max(val,ts ORDER BY val DESC) FILTER (WHERE {v}) AS x_last_t{k}' for k,v in preds.items())+' FROM raw GROUP BY stay_id'
    with duckdb.connect(':memory:') as con:
        a=con.execute(tie_sql(sql,'x')).fetchone()
    # stay, max6, max24; min6, mean6, min24, mean24
    if tuple(map(float,a))!=(1.,8.,20.,2.,5.,20.,20.):raise RuntimeError('SYNTHETIC_TIE_SQL_FAILED')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True);ap.add_argument('--db',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();root=a.project.resolve();db=a.db.resolve();out=a.out.resolve()
    if out.exists():raise FileExistsError('OUTPUT_ALREADY_EXISTS')
    if not db.is_file() or db.stat().st_size!=DB_BYTES:raise RuntimeError('DB_SIZE_MISMATCH')
    if platform.python_version()!='3.14.3' or any(version(k)!=v for k,v in ENV.items()):raise RuntimeError('ACCEPTED_ENVIRONMENT_MISMATCH')
    locks=locked_inputs(root)
    sys.path.insert(0,str(root))
    import numpy as np
    import pandas as pd
    import duckdb
    from sklearn.metrics import roc_auc_score
    from threadpoolctl import threadpool_limits
    from icu_stage7b_frozen_model import VITAL,LAB,design,hash_holdout,make_model,features_sql
    from icu_stage7c_prospective_landmarks import risk_labels,assess
    from icu_stage8b_availability_aware import available_sql,attach
    synthetic_sql_check(duckdb)
    print('SYNTHETIC_TIE_SQL_PASS',flush=True)
    cfg=json.loads((root/'item_mapping_stage3c.json').read_text(encoding='utf-8-sig'))
    ref8=pd.read_csv(root/'outputs/stage8b_availability_aware/stage8b_metrics.csv').query("scenario=='exclude'")
    ref5=pd.read_csv(root/'outputs/jkms_wave05_20261208-100832/wave05_a_metrics.csv')
    ref6=pd.read_csv(root/'outputs/jkms_wave06_20261208-105254/wave06_c_metrics.csv')
    # Execute only the historically accepted read-only extraction helper, NOT
    # Wave02 main or any Wave05/06 run. The baseline SQL plan/order, all four
    # cutoffs, measured base and strict lab overlay must remain unchanged.
    import run_wave02 as historical
    if Path(historical.__file__).resolve()!=(root/'run_wave02.py').resolve():raise RuntimeError('HISTORICAL_MODULE_IDENTITY')
    print('BASELINE_EXTRACTION_UNMODIFIED',flush=True)
    data,_,_=historical.extract(root,db,1)
    hold=np.array([hash_holdout(g,SEED) for g in data['mimic'].group_id],bool)
    labels={};masks={};groups={}
    for src,d in data.items():
        for h in (6,24):
            ok,y=risk_labels(d,src,h)
            mask=ok&(hold if src=='mimic' else True)
            masks[src,h]=mask;labels[src,h]=y[mask];groups[src,h]=d.loc[mask,'group_id' if src=='mimic' else 'person'].astype(str).to_numpy()
    ok6,y6=risk_labels(data['mimic'],'mimic',6);ok24,y24=risk_labels(data['mimic'],'mimic',24)
    tr6=ok6&~hold;tr24=ok24&~hold
    if (int(tr6.sum()),int(y6[tr6].sum()),int(tr24.sum()),int(y24[tr24].sum()))!=(51730,944,41410,660):raise RuntimeError('TRAINING_RISK_SET_DRIFT')
    if set(data['mimic'].loc[tr6|tr24,'group_id'])&set(data['mimic'].loc[hold,'group_id']):raise RuntimeError('PATIENT_PARTITION_OVERLAP')
    def x(src,arm,h,rule):
        d=data[src];xx=design(d,arm,h*60)
        if rule!='max':
            for v in (VITAL+LAB if arm=='integrated' else LAB):
                xx[v+'_last']=pd.to_numeric(d[f'{v}_last_{rule}_t{h}'],errors='coerce').to_numpy()
        return xx
    # Each policy trains using only identical MIMIC development stays/labels.
    # Rolling uses the accepted prepare path outside the threadpool context;
    # fixed-target LR uses the accepted Wave05/06 one-thread path.
    scores={};metricrows=[];gates=[];coverage=[];alignment=[]
    def gate(cohort,score,current,ref,fields,origin):
        for k in fields:
            l=float(current[k]);r=float(ref[k]);diff=abs(l-r);tol=0 if k in ('n','events') else TOL
            gates.append(dict(cohort=cohort,score=score,metric=k,reference_source=origin,current=l,reference=r,absolute_difference=diff,tolerance=tol,status='PASS' if np.isfinite(diff) and np.isfinite(r) and diff<=tol else 'FAIL'))
    def unique_ref(d,**keys):
        for k,v in keys.items():d=d[d[k]==v]
        if len(d)!=1:raise RuntimeError('REFERENCE_GRID_MISMATCH')
        return d.iloc[0]
    def fail_closed(stage):
        # Keep aggregate diagnostics, explicitly labelled failure. No patient IDs,
        # predictions, feature arrays, or accepted result files are written.
        out.mkdir(parents=True,exist_ok=False)
        if gates:
            pd.DataFrame(gates).to_csv(out/'reference_gate.csv',index=False)
            bad=[r for r in gates if r['status']=='FAIL']
            for r in bad:print('REFERENCE_FAIL',json.dumps(r,allow_nan=True),flush=True)
            print('REFERENCE_FAILURES=',len(bad),'OF',len(gates),flush=True)
        if alignment:
            pd.DataFrame(alignment).to_csv(out/'shadow_alignment.csv',index=False)
            for r in alignment:
                if r['status']!='PASS':print('SHADOW_FAIL',json.dumps(r),flush=True)
        (out/'failure_manifest.json').write_text(json.dumps(dict(status='FAIL_CLOSED_NOT_ACCEPTED',stage=stage,read_only_db=True,patient_level_export=False,submission_ready=False,runner_sha256=sha(Path(__file__)),source_hashes=locks,output_hashes={p.name:sha(p) for p in sorted(out.iterdir())}),indent=2),encoding='utf-8')
        raise RuntimeError(stage+' (no accepted sensitivity results)')
    train_check,y_check,histctx,histmetrics=historical.prepare(data)
    if not np.array_equal(train_check,tr6) or not np.array_equal(y_check,y6):raise RuntimeError('HISTORICAL_TRAINING_IDENTITY')
    # Store max rolling metrics and predictions from the exact historical helper.
    for src in data:
        cohort='internal' if src=='mimic' else 'external'
        for h in (6,24):
            ctx=histctx[src,h];y=labels[src,h]
            if not np.array_equal(ctx['mask'],masks[src,h]) or not np.array_equal(ctx['y'],y):raise RuntimeError('HISTORICAL_RISK_SET_IDENTITY')
            for arm in ('integrated','lab'):
                pred=ctx['p'][arm];arow=assess(y,pred);name=f'rolling_{arm}_h{h}'
                metricrows.append(dict(policy='max',cohort=cohort,score=name,landmark_h=h,**arow))
                gate(cohort,name,arow,unique_ref(ref8,cohort=cohort,model=arm,landmark_h=h),('n','events','auroc','auprc','brier','mean_predicted_risk','pct_risk_gt_50'),'Stage8B')
                if h==24:scores[src,'max',name]=pred
    if len(gates)!=56 or any(r['status']!='PASS' for r in gates):fail_closed('MAX_ROLLING_REFERENCE_DRIFT')
    print('MAX_ROLLING_REFERENCE_PASS',len(gates),flush=True)

    def fit_fixed(rule):
        # Exact fixed-target model fit order and thread scope for LR from Wave06.
        with threadpool_limits(limits=1):
            x6=x('mimic','integrated',6,rule);x24=x('mimic','integrated',24,rule)
            fitted=make_model(SEED).fit(x6.loc[tr6],y6[tr6])
            fresh=make_model(SEED).fit(x24.loc[tr24],y24[tr24])
            stale=make_model(SEED).fit(x6.loc[tr24],y24[tr24])
            for src in data:
                cohort='internal' if src=='mimic' else 'external'
                y=labels[src,24];mask=masks[src,24]
                for name,model,h,rf,origin in [
                    ('lr_h6',fitted,6,ref5,'Wave05-A'),('lr_h24',fitted,24,ref6,'Wave06-C'),
                    ('lr_staletrain_h6',stale,6,ref6,'Wave06-C'),('lr_staletrain_h24',stale,24,ref6,'Wave06-C'),
                    ('lr_refit_h6',fresh,6,ref6,'Wave06-C'),('lr_refit_h24',fresh,24,ref6,'Wave06-C')]:
                    pred=model.predict_proba(x(src,'integrated',h,rule).loc[mask])[:,1]
                    arow=assess(y,pred)
                    metricrows.append(dict(policy=rule,cohort=cohort,score=name,landmark_h=24,**arow));scores[src,rule,name]=pred
                    if rule=='max':
                        gate(cohort,name,arow,unique_ref(rf,cohort=cohort,score=name),('n','events','auroc','auprc','brier','mean_predicted_risk'),origin)
                        if name in ('lr_h6','lr_h24'):
                            expected=histctx[src,24]['p']['static6_integrated' if name=='lr_h6' else 'integrated']
                            dd=float(np.max(np.abs(pred-expected)))
                            gates.append(dict(cohort=cohort,score=name,metric='max_abs_score_drift',reference_source='historical_prepare_same_run',current=dd,reference=0.,absolute_difference=dd,tolerance=1e-10,status='PASS' if np.isfinite(dd) and dd<=1e-10 else 'FAIL'))
        print('POLICY_FITTED',rule,flush=True)

    fit_fixed('max')
    if len(gates)!=132 or any(r['status']!='PASS' for r in gates):fail_closed('MAX_FIXED_REFERENCE_DRIFT')
    print('MAX_REFERENCE_PASS',len(gates),flush=True)
    # Only after the max reference is proven, extract alternative last values.
    # Reuse the exact admitted cohort order; do not recompute any other feature.
    con=duckdb.connect(str(db),read_only=True)
    try:
        con.execute('SET threads=1')
        for src,d in data.items():
            con.register('ids_'+src,d[['stay_id']])
            con.execute(f'CREATE TEMP TABLE {"m" if src=="mimic" else "e"}_cohort AS SELECT * FROM ids_{src}')
            for v in VITAL+LAB:
                ids=cfg[src]['vitals' if v in VITAL else 'labs'][v]
                sql=available_sql(src,v,ids,'exclude') if v in LAB else features_sql(src,v,ids)
                chunk=con.execute(tie_sql(sql,v)).df()
                alt=attach(d[['stay_id']].reset_index(drop=True),chunk)
                for h in (6,24):
                    ref=pd.to_numeric(d[f'{v}_last_t{h}'],errors='coerce').to_numpy(float)
                    shadow=pd.to_numeric(alt[f'{v}_last_t{h}'],errors='coerce').to_numpy(float)
                    low=pd.to_numeric(alt[f'{v}_last_min_t{h}'],errors='coerce').to_numpy(float)
                    mid=pd.to_numeric(alt[f'{v}_last_mean_t{h}'],errors='coerce').to_numpy(float)
                    # Last maximum from alternate SQL must exactly match historical
                    # feature values and missingness on every admitted stay.
                    mismatch=~((ref==shadow)|(np.isnan(ref)&np.isnan(shadow)))
                    miss=(np.isnan(ref)!=np.isnan(low))|(np.isnan(ref)!=np.isnan(mid))
                    valid=~np.isnan(ref)
                    badrange=valid&((~np.isfinite(low))|(~np.isfinite(mid))|(low>mid+1e-10)|(mid>ref+1e-10))
                    r=dict(source=src,feature=v,landmark_h=h,n=len(ref),shadow_max_mismatch=int(mismatch.sum()),alternative_missingness_mismatch=int(miss.sum()),alternative_range_violation=int(badrange.sum()))
                    r['status']='PASS' if not (mismatch.any() or miss.any() or badrange.any()) else 'FAIL'
                    alignment.append(r)
                    if r['status']!='PASS':fail_closed('ALTERNATE_SQL_ALIGNMENT_DRIFT')
                    for rule,arr in [('min',low),('mean',mid)]:d[f'{v}_last_{rule}_t{h}']=arr
                print('ALTERNATIVE_EXTRACTED',src,v,flush=True)
    finally:con.close()
    if len(alignment)!=40:fail_closed('ALTERNATE_ALIGNMENT_GRID')
    print('ALTERNATE_ALIGNMENT_PASS',len(alignment),flush=True)
    for rule in ('min','mean'):
        # Same boundary as historical.prepare: rolling LR outside threadpool limits.
        fitted={arm:make_model(SEED).fit(x('mimic',arm,6,rule).loc[tr6],y6[tr6]) for arm in ('lab','integrated')}
        for src in data:
            cohort='internal' if src=='mimic' else 'external'
            for h in (6,24):
                y=labels[src,h];mask=masks[src,h]
                for arm in ('integrated','lab'):
                    pred=fitted[arm].predict_proba(x(src,arm,h,rule).loc[mask])[:,1]
                    arow=assess(y,pred);name=f'rolling_{arm}_h{h}'
                    metricrows.append(dict(policy=rule,cohort=cohort,score=name,landmark_h=h,**arow))
                    if h==24:scores[src,rule,name]=pred
        fit_fixed(rule)
    # Aggregate extent of changed last values, only whole risk sets.
    for src,d in data.items():
        for h in (6,24):
            q=d.loc[masks[src,h]]
            for rule in ('min','mean'):
                anychange=np.zeros(len(q),bool)
                for v in VITAL+LAB:
                    v0=q[f'{v}_last_t{h}'].to_numpy(float);v1=q[f'{v}_last_{rule}_t{h}'].to_numpy(float)
                    if not np.array_equal(np.isnan(v0),np.isnan(v1)):raise RuntimeError('LAST_MISSINGNESS_CHANGED')
                    anychange|=~np.isclose(v0,v1,rtol=0,atol=1e-12,equal_nan=True)
                coverage.append(dict(cohort='internal' if src=='mimic' else 'external',landmark_h=h,policy=rule,n=len(q),stays_with_any_last_change=int(anychange.sum())))
    # Shared patient-cluster resampling for all policies, AUROC only. Tie-grouped
    # weighted AUC evaluated from presorted predictions; direct sklearn cross-check.
    class OrderedAUC:
        def __init__(self,y,p):
            self.order=np.argsort(p,kind='mergesort');sp=p[self.order];self.y=y[self.order]
            self.starts=np.r_[0,np.flatnonzero(sp[1:]!=sp[:-1])+1]
        def calc(self,w):
            w=w[self.order];pos=np.add.reduceat(w*self.y,self.starts);neg=np.add.reduceat(w*(1-self.y),self.starts)
            return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))
    spec={'integrated_minus_lab':{'rolling_integrated_h24':1,'rolling_lab_h24':-1},'cumulative_refresh':{'lr_h24':1,'lr_h6':-1},'matched_training_interaction':{'lr_refit_h24':1,'lr_refit_h6':-1,'lr_staletrain_h24':-1,'lr_staletrain_h6':1}}
    ci=[]
    for src in data:
        y=labels[src,24];cohort='internal' if src=='mimic' else 'external';_,inv=np.unique(groups[src,24],return_inverse=True);ng=int(inv.max())+1
        keys=[(rule,name) for rule in POLICIES for name in sorted({k for z in spec.values() for k in z})]
        pred=[scores[src,*k] for k in keys];ops=[OrderedAUC(y,p) for p in pred]
        ones=np.ones(len(y),float);point=np.array([op.calc(ones) for op in ops])
        if not np.allclose(point,[roc_auc_score(y,p) for p in pred],rtol=0,atol=1e-12):raise RuntimeError('AUC_POINT_CHECK_FAILED')
        rng=np.random.default_rng(SEED+(0 if src=='mimic' else 1))
        mat=[];names=[]
        for rule in POLICIES:
            for contrast,terms in spec.items():
                mat.append([terms.get(k,0) if r==rule else 0 for r,k in keys]);names.append((rule,contrast,'policy_contrast'))
        for rule in ('min','mean'):
            for contrast,terms in spec.items():
                mat.append([terms.get(k,0)*(1 if r==rule else -1 if r=='max' else 0) for r,k in keys]);names.append((rule,contrast,'difference_vs_max'))
        C=np.asarray(mat);observed=C@point;draws=[]
        for b in range(NBOOT):
            w=np.bincount(rng.integers(ng,size=ng),minlength=ng)[inv].astype(float)
            if w[y==1].sum()==0 or w[y==0].sum()==0:continue
            auc=np.array([op.calc(w) for op in ops])
            if not draws and not np.allclose(auc,[roc_auc_score(y,p,sample_weight=w) for p in pred],rtol=0,atol=1e-12):raise RuntimeError('WEIGHTED_AUC_CHECK_FAILED')
            draws.append(C@auc)
        if len(draws)<.9*NBOOT:raise RuntimeError('BOOTSTRAP_VALIDITY')
        lo,hi=np.quantile(np.stack(draws),[.025,.975],axis=0)
        for j,(rule,contrast,typ) in enumerate(names):
            ci.append(dict(cohort=cohort,policy=rule,estimand=contrast,comparison_type=typ,metric='auroc',estimate=float(observed[j]),ci_low=float(lo[j]),ci_high=float(hi[j]),valid_replicates=len(draws),interval='ordinary_paired_patient_cluster_percentile_95_exploratory'))
        print('BOOTSTRAP_COMPLETE',cohort,flush=True)
    # No writes until reference and numerical checks pass. Export only nonidentifying aggregates.
    if not np.isfinite(pd.DataFrame(ci)[['estimate','ci_low','ci_high']].to_numpy()).all():raise RuntimeError('NONFINITE_INTERVAL')
    if any(r['ci_low']>r['ci_high'] for r in ci):raise RuntimeError('REVERSED_INTERVAL')
    out.mkdir(parents=True,exist_ok=False)
    for filename,rows in [('reference_gate.csv',gates),('metrics.csv',metricrows),('auroc_contrasts.csv',ci),('last_value_coverage.csv',coverage),('shadow_alignment.csv',alignment)]:
        pd.DataFrame(rows).to_csv(out/filename,index=False)
    manifest=dict(status='TIE_SENSITIVITY_COMPLETE_REVIEW_REQUIRED',read_only_db=True,patient_level_export=False,independent_validation=False,submission_ready=False,scope=__doc__.strip(),seed=SEED,bootstrap=NBOOT,policies=list(POLICIES),baseline_extraction='locked_run_wave02_extract_then_prepare',shadow_alignment_rows=len(alignment),reference_gate_rows=len(gates),db_size_bytes=db.stat().st_size,db_content_sha256=None,source_hashes=locks,runner_sha256=sha(Path(__file__)),python=platform.python_version(),versions={k:version(k) for k in ENV},output_hashes={p.name:sha(p) for p in sorted(out.iterdir())})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    print('TIE_SENSITIVITY_COMPLETE_REVIEW_REQUIRED',flush=True)
if __name__=='__main__':main()

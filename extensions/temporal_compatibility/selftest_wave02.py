"""Synthetic-only tests; never use historical patient-level exports."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from run_wave02 import prepare,gate,lane_b,lane_c,lane_de,HOURS,calibration,enough

def fixture():
    rng=np.random.default_rng(2026); out={}
    for source in ['mimic','eicu']:
        n=1500; ids=np.arange(1,n+1); age=rng.integers(18,95,n); event=rng.random(n)<.32
        t=rng.uniform(25,46,n); t=np.where(event,t,60.)
        d=pd.DataFrame(dict(stay_id=ids,group_id=ids,age=age,sex=np.where(ids%2,'M','F')))
        if source=='mimic':
            d['intime']=pd.Timestamp('2020-01-01');d['outtime']=d.intime+pd.to_timedelta(t,unit='h');d['death_ts']=(d.intime+pd.to_timedelta(t,unit='h')).where(event)
        else:
            d['person']=np.where(ids%4==0,ids-1,ids).astype(str);d['discharge_min']=t*60;d['discharge_status']=np.where(event,'expired','alive');d['hospital']=(ids%6).astype(str);d['unit_type']=np.where(ids%2,'MICU','SICU')
        columns={}
        for v in ['hr','rr','spo2','map','creatinine','sodium','potassium','bun','glucose','lactate']:
            for s in ['mean','min','max','last']:
                for h in HOURS:
                    x=rng.normal(0,1,n)+event*(h/24)*.7;x[rng.random(n)<.1]=np.nan;columns[f'{v}_{s}_t{h}']=x
        out[source]=pd.concat([d,pd.DataFrame(columns,index=d.index)],axis=1)
    return out

def run():
    d=fixture(); train,y6,ctx,current=prepare(d); tests=[]
    assert len(current)==24; tests.append('24-cell model/cohort/landmark grid')
    assert len(gate(current,current.copy()))==7;tests.append('reference gate accepts exact match')
    for field,delta in [('events',1),('auroc',.01)]:
        bad=current.copy();bad.loc[0,field]+=delta
        try:gate(current,bad)
        except RuntimeError:tests.append('reject drift '+field)
        else:raise AssertionError('gate accepted drift')
    # Reproduce the operator's precise AUPRC error without weakening the threshold.
    bad=current.copy();bad.loc[0,'auprc']+=0.0001381574716746714
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        try:gate(current,bad,dest)
        except RuntimeError as exc:assert 'REFERENCE_DRIFT auprc' in str(exc)
        else:raise AssertionError('gate accepted reported AUPRC drift')
        report=pd.read_csv(dest/'reference_gate_cells.csv');summary=pd.read_csv(dest/'reference_gate.csv')
        assert len(report)==168 and report.status.eq('FAIL').sum()==1
        assert summary.loc[summary.metric.eq('auprc'),'status'].item()=='FAIL'
        assert summary.loc[summary.metric.eq('auprc'),'tolerance'].item()==1e-4
    tests.append('reported AUPRC drift fails closed; all 168 cells saved')
    try:gate(current,current.iloc[:-1])
    except RuntimeError:tests.append('reject missing cell')
    else:raise AssertionError('gate accepted missing cell')
    bad=current.copy();bad.loc[0,'brier']=np.nan
    try:gate(current,bad)
    except RuntimeError:tests.append('reject NaN reference')
    else:raise AssertionError('gate accepted NaN')
    assert np.array_equal(ctx['mimic',6]['p']['integrated'],ctx['mimic',6]['p']['static6_integrated']);tests.append('static and updated identical at six hours')
    assert not enough(np.array([0]*100+[1]*19));tests.append('rare-event suppression')
    c=lane_c(ctx);assert len(c['calibration_metrics'])==24 and len(c['decision_curve'])==216
    assert all('n' not in r for r in c['calibration_bins'] if r['status']=='SUPPRESSED');tests.append('calibration, DCA and suppressed bins')
    de=lane_de(d,ctx,10);assert len(de['hospital_distribution'])==12
    assert all('hospital' not in r and 'stay_id' not in r for r in de['hospital_distribution']);assert de['subgroup_paired_24h'];tests.append('subgroups, paired 24h intervals and anonymous hospital quantiles')
    b=lane_b(d,train,y6,ctx,10);assert len(b['benchmark_metrics'])==40 and len(b['benchmark_paired_24h'])==24;tests.append('LR/static/RF/XGBoost and paired cluster bootstrap (10 synthetic draws)')
    from icu_stage7c_prospective_landmarks import risk_labels
    e=pd.DataFrame({'discharge_min':[360,1800,1800.1,1799,1800],'discharge_status':['expired','expired','expired','alive','unknown']})
    m,y=risk_labels(e,'eicu',6);assert m.tolist()==[False,True,True,True,True] and y.tolist()==[0,1,0,0,0];tests.append('executed eICU endpoint boundaries (t,t+24h]')
    for test in tests:print('PASS:',test)
    print('SYNTHETIC_ONLY',len(tests),'/',len(tests),'PASS')

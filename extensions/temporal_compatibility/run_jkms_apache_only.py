#!/usr/bin/env python3
"""Wave04b: optional archived APACHE IVa ranking only. Reuses frozen replay; never refits landmark-specific or nonlinear benchmarks."""
from __future__ import annotations
import argparse, hashlib, io, json, platform, warnings, zipfile
from pathlib import Path
from importlib import metadata
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import run_wave02 as w
import run_jkms_wave03 as w3
import run_jkms_wave04 as w4
SHA04='06d2533e95411d365a3bb6ae1ba9133f0373b3c5b5a6cf2adcab23ef384165f3'
RUN04='6f0a496feca1fbc52d52037a574330e9a0e1b283858bab37d18b8924f1ee3741'
EXPECTED04={'apache_status.json','reference_gate.csv','reference_gate_cells.csv','wave04_raw_discovery.json','wave04_refit_metrics.csv','wave04_refit_paired_24h.csv','wave04_refit_training.csv'}

def verify04(path,locks):
    if w.sha(path)!=SHA04: raise RuntimeError('WAVE04_ARCHIVE_SHA_MISMATCH')
    with zipfile.ZipFile(path) as z:
        m=json.loads(z.read('manifest.json'))
        if (m['status']!='JKMS_WAVE04_EXPLORATORY_EXECUTION_COMPLETE_REVIEW_REQUIRED' or m['runner_sha256']!=RUN04 or m['input_locks']!=locks or m['prior02_sha256']!=w3.PRIOR_SHA or m['prior03_sha256']!=w4.SHA03 or set(m['outputs_sha256'])!=EXPECTED04 or set(z.namelist())!=EXPECTED04|{'manifest.json'} or len(z.namelist())!=8 or 'B_LANDMARK_REFIT' not in m['completed_lanes'] or m['patient_level_export'] is not False or m['independent_validation'] is not False):
            raise RuntimeError('WAVE04_MANIFEST_MISMATCH')
        for name, expected in m['outputs_sha256'].items():
            if hashlib.sha256(z.read(name)).hexdigest()!=expected: raise RuntimeError('WAVE04_OUTPUT_SHA_MISMATCH')
        gate=pd.read_csv(io.BytesIO(z.read('reference_gate_cells.csv')))
        if len(gate)!=168 or not gate.status.eq('PASS').all(): raise RuntimeError('WAVE04_GATE_NOT_PASS')
        return m

def preflight(path,confirmed):
    if not confirmed: raise RuntimeError('EXPLICIT_FULL_EICU_V2_CONFIRMATION_REQUIRED')
    if not path.is_file() or path.name.casefold() not in ('apachepatientresult.csv','apachepatientresult.csv.gz'): raise RuntimeError('EXPLICIT_APACHE_SOURCE_NOT_FOUND_OR_WRONG_FILENAME')
    before=w.sha(path)
    series=w4.apache_series(path)
    if w.sha(path)!=before: raise RuntimeError('APACHE_SOURCE_CHANGED')
    # Sanity check, not proof of provenance. Do not export record counts or identifiers.
    if len(series)<10000: raise RuntimeError('APACHE_SOURCE_TOO_SMALL_FOR_FULL_DATABASE')
    return before

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('project','db','prior02','prior03','prior04','apache-file','out'): ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--confirm-apache-full-v2',action='store_true'); a=ap.parse_args()
    out=a.out.resolve()
    if out.exists() and any(out.iterdir()): raise RuntimeError('USE_NEW_OUTPUT_DIRECTORY')
    out.mkdir(parents=True,exist_ok=True)
    stage='ADMISSION'
    try:
        if not a.db.is_file(): raise RuntimeError('DATABASE_NOT_FOUND')
        if any(w.sha(Path(mod.__file__))!=expected for mod,expected in ((w,w3.RUNNER_SHA),(w3,w4.RUN03),(w4,RUN04))): raise RuntimeError('PRIOR_RUNNER_MISMATCH')
        root=a.project.resolve(); locks=w.verify(root); _,m2=w3.prior_reference(a.prior02);w4.verify03(a.prior03,locks);verify04(a.prior04,locks)
        if m2['input_locks']!=locks: raise RuntimeError('PRIOR_LOCK_MISMATCH')
        if platform.python_version()!=m2['python'] or any(metadata.version(k)!=v for k,v in m2['versions'].items()): raise RuntimeError('USE_ACCEPTED_ENVIRONMENT')
        stage='SOURCE_PREFLIGHT'; digest=preflight(a.apache_file,a.confirm_apache_full_v2)
        print('PRIOR_LOCKS_AND_APACHE_SOURCE_PREFLIGHT PASS',flush=True)
        warnings.filterwarnings('ignore',message=r"'penalty' was deprecated in version 1\.8.*",category=FutureWarning,module=r'sklearn\.linear_model\._logistic')
        stage='REFERENCE_REPLAY'; data,_,_=w.extract(root,a.db,1);_,_,ctx,base=w.prepare(data)
        w.gate(base,pd.read_csv(root/'outputs/stage8b_availability_aware/stage8b_metrics.csv').query("scenario=='exclude'"),out)
        print('STAGE8B_REFERENCE_GATE PASS',flush=True)
        stage='APACHE_ONLY'
        with threadpool_limits(limits=1): result=w4.apache_compare(a.apache_file,data,ctx,300)
        if w.sha(a.apache_file)!=digest: raise RuntimeError('APACHE_SOURCE_CHANGED')
        if w.verify(root)!=locks: raise RuntimeError('HISTORICAL_LOCK_CHANGED')
        for k,v in result.items():
            if isinstance(v,dict): w.write_json(out/(k+'.json'),v)
            else: pd.DataFrame(v).to_csv(out/(k+'.csv'),index=False)
        status=result['apache_status']['status']
        w.write_json(out/'manifest.json',dict(status='JKMS_WAVE04B_APACHE_ONLY_REVIEW_REQUIRED' if status=='ARCHIVED_SCORE_RANKING_COMPLETE_REVIEW_REQUIRED' else 'JKMS_WAVE04B_APACHE_NOT_COMPLETED',apache_status=status,prior02_sha256=w3.PRIOR_SHA,prior03_sha256=w4.SHA03,prior04_sha256=SHA04,runner_sha256=w.sha(Path(__file__)),input_locks=locks,bootstrap=300,seed=w.SEED,read_only_db=True,patient_level_export=False,independent_validation=False,submission_ready=False,scope='Archived severity score ranking; not probability validation, same target or proven real-time availability; explicit operator confirmation of full eICU v2.0; no refit of previous benchmarks.',outputs_sha256={p.name:w.sha(p) for p in out.iterdir() if p.is_file()}))
        print(status,flush=True)
    except Exception as exc:
        w.write_json(out/'failure_manifest.json',dict(status='FAIL_CLOSED_NOT_ACCEPTED',stage=stage,error_type=type(exc).__name__,submission_ready=False,patient_level_export=False));raise
if __name__=='__main__':main()

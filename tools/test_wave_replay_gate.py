#!/usr/bin/env python3
"""Regression tests using private, already-authorized aggregate directories only."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
from audit_wave_replay import main


def modify_csv(folder, name, change, rehash=True):
    p=folder/name
    with p.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    change(rows)
    with p.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n"); writer.writeheader(); writer.writerows(rows)
    if rehash:
        manifest=folder/"manifest.json"
        m=json.loads(manifest.read_text())
        m["outputs_sha256"][name]=hashlib.sha256(p.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(m),encoding="utf-8")


def run(ref5,ref6):
    passed=0
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        a,b=root/"r5",root/"r6"
        base=["--reference05",str(ref5),"--reference06",str(ref6)]
        args=base+["--replay05",str(a),"--replay06",str(b)]
        def reset():
            for source,target in ((ref5,a),(ref6,b)):
                if target.exists():shutil.rmtree(target)
                shutil.copytree(source,target)
        def expect(name,arguments,code):
            nonlocal passed
            with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                status=main(arguments)
            if status!=code:
                raise RuntimeError(f"{name}: expected {code}, got {status}: {out.getvalue()} {err.getvalue()}")
            passed+=1; print("PASS",name)
        expect("historical pinned archives",base,0)
        reset(); expect("identical aggregate replay",args,0)
        reset(); modify_csv(a,"wave05_a_contrasts.csv",lambda r:r[0].update(delta="0.5"),False); expect("file hash tampering",args,1)
        reset(); modify_csv(a,"wave05_a_contrasts.csv",lambda r:r[0].update(delta="0.5")); expect("rehashed scientific delta tampering",args,1)
        reset(); modify_csv(a,"wave05_a_contrasts.csv",lambda r:r.pop()); expect("incomplete contrast grid",args,1)
        reset(); modify_csv(b,"wave06_c_contrasts.csv",lambda r:r.append(r[0].copy())); expect("duplicate contrast",args,1)
        reset(); modify_csv(a,"wave05_a_contrasts.csv",lambda r:r[0].update(adjusted_low="0.9",adjusted_high="-0.9")); expect("reversed adjusted bounds",args,1)
        reset(); modify_csv(b,"wave06_c_metrics.csv",lambda r:r[0].update(n="9999")); expect("fixed risk-set drift",args,1)
        reset(); modify_csv(b,"wave06_wave05_gate.csv",lambda r:r[0].update(status="FAIL")); expect("prior score gate failure",args,1)
        reset(); (a/"unexpected.txt").write_text("test"); expect("unexpected artifact",args,1)
        reset(); p=b/"manifest.json"; m=json.loads(p.read_text()); m["prior05_manifest_sha256"]="0"*64; p.write_text(json.dumps(m)); expect("wrong historical Wave05 lineage",args,1)
        reset(); modify_csv(b,"wave06_c_contrasts.csv",lambda r:r[0].update(ci_low=str(float(r[0]["ci_low"])-0.00001))); expect("valid but nonidentical replay requires review",args,2)
        expect("reference path masquerading as replay",base+["--replay05",str(ref5),"--replay06",str(ref6)],1)
    print(f"POSTRUN_GATE_REGRESSION={passed}/{passed} PASS; no clinical database or patient rows")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--reference05",type=Path,required=True);p.add_argument("--reference06",type=Path,required=True);a=p.parse_args();run(a.reference05,a.reference06)

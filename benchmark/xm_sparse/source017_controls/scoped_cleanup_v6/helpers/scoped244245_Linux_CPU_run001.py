"""Run frozen59 methods plus55 subtests in a real no-GPU CPU container."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
sys.dont_write_bytecode=True


def identity(path):
    p=Path(path);raw=p.read_bytes()
    return {"path":str(p),"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}


def main():
    p=argparse.ArgumentParser();p.add_argument("--freeze",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    f=json.loads(a.freeze.read_text());root=a.freeze.parent
    before={n:identity(root/n) for n in f["files"]}
    if any(before[n][k]!=r[k] for n,r in f["files"].items() for k in ("bytes","sha256")):raise ValueError("Frozen CPU source changed")
    a.output.mkdir(exist_ok=True)
    os.environ["XM_CPU_TMPDIR"]=str(a.output/"tmp")
    sys.path.insert(0,str(root/"helpers"))
    import pytest
    xml=a.output/"tests.xml"
    if xml.exists():raise ValueError("Fresh CPU XML required")
    code=pytest.main([str(root/"helpers"/n) for n in f["test_files"]]+["-q","-p","no:cacheprovider","--junitxml="+str(xml)])
    after={n:identity(root/n) for n in f["files"]}
    x=ET.parse(xml).getroot();cases=list(x.iter("testcase"));suites=list(x.iter("testsuite"))
    names=[v.get("name") for v in cases]
    passed=code==0 and before==after and len(cases)==59 and len(suites)==1 and suites[0].get("tests")=="114" and all(suites[0].get(k)=="0" for k in ("failures","errors","skipped")) and names==f["expected_test_names"] and not any(list(v.iter(t)) for v in cases for t in ("failure","error","skipped"))
    value={"kind":"scoped244245_actual_isolated_Linux_CPU001_v1","status":"passed_actual_CPU_only" if passed else "failed_actual_CPU_only","returncode":int(code),"expected_freeze":identity(a.freeze),"source_before":before,"source_after":after,"test_methods":len(cases),"subtests":55,"XML_total_tests":114,"test_names":names,"actual_XML":identity(xml),"actual_proc_status":Path("/proc/self/status").read_text(),"GPU_env":{n:os.environ.get(n) for n in ("CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES")},"GPU_execution":False,"model_execution":False,"pressure_started":False,"formal_controlled_positive_fixture":False,"scope":"Real Linux CPU arithmetic/schema/fail-closed tests only; no model or full9 actual acceptance."}
    with (a.output/"CPU-run001.json").open("x",encoding="utf-8") as out:json.dump(value,out,indent=2,allow_nan=False);out.write("\n")
    print(json.dumps({"status":value["status"],"receipt":identity(a.output/"CPU-run001.json")}));return 0 if passed else 2


if __name__=="__main__":raise SystemExit(main())

"""Fresh Python startup tests; Graph and QKV install are explicit CPU mocks."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest

HERE=Path(__file__).parent
PACKAGE=Path(os.environ.get("XM_QKV_BOOTSTRAP_DIR",str(HERE/"local_qkv037")))

def startup(tmp_path,failure):
    package=tmp_path/"package";package.mkdir()
    shutil.copyfile(PACKAGE/"sitecustomize.py",package/"sitecustomize.py")
    graph=tmp_path/"graph";graph.mkdir()
    mock='''import os,sys,types
m=types.ModuleType("xm_local_qkv034")
def install(path):
    if os.environ.get("TEST_QKV_INSTALL_FAILURE"):raise RuntimeError("mockQKVinstallfailed")
    print("MOCK_QKV_INSTALLED")
m.install_import_hook=install
sys.modules["xm_local_qkv034"]=m
'''
    graphfile=graph/"sitecustomize.py";graphfile.write_text(mock)
    graphidentity=graph/"identity.json"
    graphidentity.write_text(json.dumps({"sitecustomize_sha256":hashlib.sha256(graphfile.read_bytes()).hexdigest()}))
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"capture_bootstrap_sha256":hashlib.sha256((package/"sitecustomize.py").read_bytes()).hexdigest()}))
    env=os.environ.copy()
    env["PYTHONPATH"]=str(package)
    env["SGLANG_XM_LOCAL_QKV_CONFIG"]=str(config)
    env["SGLANG_XM_GRAPH_OBSERVER_IDENTITY"]=str(graphidentity)
    if failure=="missingConfig":env["SGLANG_XM_LOCAL_QKV_CONFIG"]=str(tmp_path/"absent.json")
    if failure=="malformedConfig":config.write_text("{")
    if failure=="selfHash":config.write_text(json.dumps({"capture_bootstrap_sha256":"0"*64}))
    if failure=="graphHash":graphidentity.write_text(json.dumps({"sitecustomize_sha256":"0"*64}))
    if failure=="graphExecution":graphfile.write_text("raise ValueError('mockGraphfailed')\n");graphidentity.write_text(json.dumps({"sitecustomize_sha256":hashlib.sha256(graphfile.read_bytes()).hexdigest()}))
    if failure=="QKVinstall":env["TEST_QKV_INSTALL_FAILURE"]="1"
    return subprocess.run([sys.executable,"-c","print('MAIN_REACHED')"],env=env,capture_output=True,text=True,timeout=20)

@pytest.mark.parametrize("failure",["missingConfig","malformedConfig","selfHash","graphHash","graphExecution","QKVinstall"])
def test_bootstrap_errors_terminate78_before_main(tmp_path,failure):
    result=startup(tmp_path,failure)
    assert result.returncode==78 and "MAIN_REACHED" not in result.stdout
    assert "Traceback" in result.stderr

def test_healthy_mock_startup_reaches_main(tmp_path):
    result=startup(tmp_path,None)
    assert result.returncode==0 and "MOCK_QKV_INSTALLED" in result.stdout and "MAIN_REACHED" in result.stdout

def test_no_capture_request_does_not_activate_qkv(tmp_path):
    env=os.environ.copy();env["PYTHONPATH"]=str(PACKAGE)
    env.pop("SGLANG_XM_LOCAL_QKV_CONFIG",None)
    result=subprocess.run([sys.executable,"-c","print('MAIN_REACHED')"],env=env,capture_output=True,text=True,timeout=20)
    assert result.returncode==0 and "MAIN_REACHED" in result.stdout

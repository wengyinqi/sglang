"""Independent synthetic CPU gates; never creates a formal ninepoint receipt."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import source017_scoped_cleanup_controlled_review244 as R
import source017_scoped_cleanup_request_builder245 as B


class Reader:
    def __init__(self, values):
        self.values = values
        self.refs = {name:{"path":"/fixture/" + name,"bytes":1,"sha256":"a" * 64} for name in values}
        if "cleanup_worker214" in self.refs:self.refs["cleanup_worker214"]["sha256"] = R.WORKER_SHA
    def name(self,value):
        key = value.get("path") if isinstance(value,dict) else value
        if key in self.values: return key
        names = [name for name,row in self.refs.items() if row["path"] == key]
        R.require(len(names) == 1,"Missing CPU fixture identity")
        if isinstance(value,dict):
            R.require(all(value[k] == self.refs[names[0]][k] for k in ("bytes","sha256")),"CPU fixture ref changed")
        return names[0]
    def json(self,value): return self.values[self.name(value)]
    def rows(self,value): return self.values[self.name(value)]
    def record(self,value): return self.refs[self.name(value)]


def fixture():
    values = {key:{} for key in ("cleanup_model_FD_binding","cleanup_model_manifest","cleanup_worker214","cleanup_advice_controller","cleanup_advice_result","cleanup_advice_events")}
    reader = Reader(values)
    binding = {"kind":"frozen_verified_model_file_FD_binding214_v1","expected_weights":16,"model_root":"/models/qwen","model_revision":"fixture","model_payload_read":False,"fresh_weight_SHA_computed":False,"worker":reader.record("cleanup_worker214"),"source_manifest":reader.record("cleanup_model_manifest"),"files":[]}
    manifest = {"status":"full-content-fingerprint","full_checksum":True,"revision":"fixture","files":{}}
    events=[]
    for i in range(16):
        name = f"model-{i:05d}.safetensors"
        fd={"dev":1,"ino":100+i,"size":64,"mtime_ns":1,"ctime_ns":1,"mode":33152}
        row={"path":"/models/qwen/"+name,"historical_content_sha256":"a"*64,"actual_FD_identity":fd}
        binding["files"].append(row)
        manifest["files"][name]={"role":"weight","size":64,"mtime_ns":1,"sha256":"a"*64}
        events.append({**row,"post_advice_FD_identity":copy.deepcopy(fd),"advice":"POSIX_FADV_DONTNEED","offset":0,"length":64,"return_code":0,"started_monotonic":2.1+i*.1,"completed_monotonic":2.12+i*.1})
    argv=["/opt/mpu/ci-stage01/runtime/bin/python",reader.record("cleanup_worker214")["path"],"worker","--binding",reader.record("cleanup_model_FD_binding")["path"],"--events",reader.record("cleanup_advice_events")["path"],"--result",reader.record("cleanup_advice_result")["path"],"--deadline","61.0"]
    advice={key:reader.record(name) for key,name in (("binding","cleanup_model_FD_binding"),("result","cleanup_advice_result"),("events","cleanup_advice_events"),("controller","cleanup_advice_controller"),("worker","cleanup_worker214"))}
    advice.update(deadline_monotonic=61.0,timeout_seconds=59.0,returncode=0,exact_argv=argv,NUMA_gate_still_required=True)
    controller={"kind":"bounded_advice214_controller_v1","status":"passed_worker_advice_pending_unchanged_NUMA_gate","returncode":0,"new_GPU_execution":False,"model_file_modified":False,"exact_argv":argv,"started_monotonic":2.0,"ended_monotonic":4.0,"deadline_monotonic":61.0,"timeout_seconds":59.0}
    worker={"kind":"bounded_frozen_model_file_FADV_DONTNEED_worker214_v1","status":"advised_all_frozen_files_within_original_deadline_pending_NUMA_gate","binding":reader.record("cleanup_model_FD_binding"),"started_monotonic":2.1,"deadline_monotonic":61.0,"elapsed_seconds":1.6,"events":events,"model_payload_read":False,"model_file_modified":False,"unrelated_file_advised":False,"global_drop_cache_called":False}
    qualify={"observed_monotonic_seconds":2.0,"non_zombie_owned_pids":[],"GPU":{"returncode":0,"processes":[],"stdout":""},"NUMA_capacity":{"fixture":"context"}}
    teardown={"scoped_advice_attempted":True,"cache_binding_path":reader.record("cleanup_model_FD_binding")["path"],"NUMA_before_scoped_advice":qualify["NUMA_capacity"],"scoped_advice":advice,"deadline_monotonic":61.0,"after_original_stop_monotonic":1.0,"timeout_seconds":60.0,"terminal_observation":{"observed_monotonic_seconds":5.0}}
    values.update(cleanup_model_FD_binding=binding,cleanup_model_manifest=manifest,cleanup_advice_controller=controller,cleanup_advice_result=worker,cleanup_advice_events=events)
    return reader,teardown,qualify


def projected_fixture():
    reader,_,_=fixture()
    mounted=copy.deepcopy(reader.json("cleanup_model_FD_binding"))
    host=copy.deepcopy(mounted)
    host["model_root"]=R.HOST_MODEL_ROOT
    host["source_manifest"]["path"]="/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001/tools/manifest.json"
    host["worker"]["path"]="/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001/tools/worker.py"
    mounted["source_manifest"]["path"]="/results/tools/manifest.json"
    mounted["worker"]["path"]="/results/tools/worker.py"
    for row in host["files"]: row["path"]=R.HOST_MODEL_ROOT+"/"+Path(row["path"]).name
    mounted["original_host_binding224"]={"path":"/fixture/host","bytes":1,"sha256":"a"*64}
    mounted["mount_path_adaptation"]="CPU fixture path-only adaptation"
    return mounted,host


class Independent244245(unittest.TestCase):
    @unittest.skipUnless(Path("/proc/self/cmdline").exists(),"Actual Linux proc semantics fixture")
    def test_actual_Linux_Python_sysargv_and_proc_positive_negative(self):
        base=Path(os.environ["XM_CPU_TMPDIR"]);base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as folder:
            script=Path(folder)/"actual_python_argv.py"
            script.write_text("import json,sys\nfrom pathlib import Path\nprint(json.dumps({'sys_argv':list(sys.argv),'proc_hex':Path('/proc/self/cmdline').read_bytes().hex()}))\n",encoding="utf-8")
            command=[sys.executable,str(script),"--scoped-cleanup-plan","/fixture/plan","--","--execute"]
            child=subprocess.run(command,text=True,capture_output=True,timeout=5)
            self.assertEqual(child.returncode,0)
            actual=json.loads(child.stdout)
            self.assertEqual(actual["sys_argv"],command[1:])
            self.assertEqual(bytes.fromhex(actual["proc_hex"]).split(b"\0")[:-1],[v.encode() for v in command])
            values={name:{} for name in ("cleanup_runtime_entry","cleanup_wrapper227","cleanup_execution_plan230","root_authorization")};r=Reader(values)
            external={"exact_external_argv":["env","X=1","Y=2","bash","/host/run_h800.sh",*actual["sys_argv"]],"exact_native_argv":["--execute"],"cleanup_dependencies":{},"exact_external_argv_sha256":"b"*64}
            invocation={"actual_container_sys_argv":actual["sys_argv"],"actual_container_proc_cmdline_hex":actual["proc_hex"],"executing_wrapper227":r.record("cleanup_wrapper227"),"verified_forwarded_native_argv":["--execute"],"declared_host_external_argv":external["exact_external_argv"],"declared_host_external_argv_sha256":"b"*64,"host_execution_proof_required_from_outer_supervisor":True}
            entry={"kind":"scoped227_actual_verified_runtime_entry_v1","cleanup_dependencies":{},"invocation":invocation,"authorization":r.record("root_authorization"),"scoped_cleanup_plan":r.record("cleanup_execution_plan230")};values["cleanup_runtime_entry"]=entry
            wrapper={"actual_runtime_entry":r.record("cleanup_runtime_entry"),"invocation":copy.deepcopy(invocation)}
            R.review_runtime_entry(r,external,{},wrapper)
            for field,bad in (("actual_container_sys_argv",command),("actual_container_proc_cmdline_hex",b"\0".join(v.encode() for v in command[1:]).hex()+"00")):
                with self.subTest(field=field):
                    old=entry["invocation"][field];entry["invocation"][field]=bad
                    with self.assertRaises(ValueError):R.review_runtime_entry(r,external,{}, {**wrapper,"invocation":copy.deepcopy(entry["invocation"])})
                    entry["invocation"][field]=old

    def test_only_actual_Docker_default_nullable_transition_allowed(self):
        before={"OomKillDisable":False,"Memory":4<<30,"CpusetMems":"1"}
        after={**before,"OomKillDisable":None}
        self.assertTrue(R.same_created_terminal_HostConfig(before,after))
        self.assertTrue(R.same_created_terminal_HostConfig(before,before))
        for key,bad in (("OomKillDisable",True),("Memory",8<<30),("CpusetMems","0")):
            with self.subTest(key=key):self.assertFalse(R.same_created_terminal_HostConfig(before,{**after,key:bad}))

    def test_runtime_exact_sysargv_rawproc_and_terminal_join(self):
        values={name:{} for name in ("cleanup_runtime_entry","cleanup_wrapper227","cleanup_execution_plan230","root_authorization")}
        r=Reader(values)
        external={"exact_external_argv":["env","X=1","Y=2","bash","/host/run_h800.sh","/results/tools/wrapper227.py","--scoped-cleanup-plan","/results/plan230.json","--","--execute"],"exact_native_argv":["--execute"],"cleanup_dependencies":{},"exact_external_argv_sha256":"b"*64}
        expected=external["exact_external_argv"][5:]
        expected_proc=["/opt/mpu/ci-stage01/runtime/bin/python",*expected]
        invocation={"actual_container_sys_argv":expected,"actual_container_proc_cmdline_hex":b"\0".join(v.encode() for v in expected_proc).hex()+"00","executing_wrapper227":r.record("cleanup_wrapper227"),"verified_forwarded_native_argv":["--execute"],"declared_host_external_argv":external["exact_external_argv"],"declared_host_external_argv_sha256":"b"*64,"host_execution_proof_required_from_outer_supervisor":True}
        entry={"kind":"scoped227_actual_verified_runtime_entry_v1","cleanup_dependencies":{},"invocation":invocation,"authorization":r.record("root_authorization"),"scoped_cleanup_plan":r.record("cleanup_execution_plan230")}
        values["cleanup_runtime_entry"]=entry
        wrapper={"actual_runtime_entry":r.record("cleanup_runtime_entry"),"invocation":copy.deepcopy(invocation)}
        self.assertEqual(R.review_runtime_entry(r,external,{},wrapper)["status"],"passed_independent_actual227_runtime_entry_binding")
        for field,bad in (("actual_container_sys_argv",["/other/python"]),("actual_container_sys_argv",expected_proc),("actual_container_proc_cmdline_hex",b"\0".join(v.encode() for v in expected).hex()+"00"),("actual_container_proc_cmdline_hex","00"),("verified_forwarded_native_argv",[]),("host_execution_proof_required_from_outer_supervisor",False)):
            with self.subTest(field=field):
                original=entry["invocation"][field];entry["invocation"][field]=bad
                changed={**wrapper,"invocation":copy.deepcopy(entry["invocation"])}
                with self.assertRaises(ValueError):R.review_runtime_entry(r,external,{},changed)
                entry["invocation"][field]=original

    def test_actual_host_proc_fields_recomputed_from_raw(self):
        fields=["S","10","11","12"]+["0"]*15+["100"]
        raw=b"bash\0/fixture/launcher\0"
        value={"pid":20,"ppid":10,"pgid":11,"session_id":12,"state":"S","starttime_clock_ticks":100,"raw_stat":"20 (bash) "+" ".join(fields),"raw_cmdline_hex":raw.hex(),"raw_cmdline_sha256":R.hashlib.sha256(raw).hexdigest(),"observed_cmdline_tokens":["bash","/fixture/launcher"],"observed_monotonic":1.0}
        self.assertEqual(R.validate_host_proc239(value,pid=20,parent=10),["bash","/fixture/launcher"])
        for key,bad in (("pid",21),("ppid",11),("pgid",99),("session_id",99),("state","Z"),("starttime_clock_ticks",101),("raw_cmdline_sha256","a"*64),("observed_cmdline_tokens",["other"]),("observed_monotonic",float("nan"))):
            with self.subTest(key=key):
                changed=copy.deepcopy(value);changed[key]=bad
                with self.assertRaises(ValueError):R.validate_host_proc239(changed,pid=20,parent=10,starttime=100)

    def test_legacy_outer_cannot_replace_actual239_proof(self):
        reader=Reader({"cleanup_actual_host_outer239":{"kind":"source017_samecap_controlled_cohort_R14_execution_v1"}})
        with self.assertRaises(ValueError):R.review_host_outer239(reader,{}, {})

    def test_all_original140_code_objects_preserved(self):
        self.assertTrue(R._CORE)
        for name,clone in R._CORE.items(): self.assertIs(clone.__code__,getattr(R.ORIGINAL,name).__code__)
        self.assertIs(B.OLD.build.__code__,B.OLD.build.__code__)

    def test_original_frozen140141_source_unchanged(self):
        self.assertEqual(R.RAW.identity(Path(R.ORIGINAL.__file__))["sha256"],"e77ba4b97fd372c80179e5893d6c23eae8aef69f8c31ff4ef520c5e795eca469")
        self.assertEqual(R.RAW.identity(Path(B.OLD.__file__))["sha256"],"ac4be571d1061af311c0ae681d6680af56437264ee0104ce298bc4d49f65f6a3")

    def test_twelve_dependencies_and_actual_runtime_outer_required(self):
        self.assertEqual(len(R.CLEANUP_KEYS),12)
        self.assertEqual(set(R.CLEANUP_SHA),R.CLEANUP_KEYS)
        self.assertTrue(R.ORIGINAL.REQUIRED <= R.REQUIRED)
        self.assertTrue({"cleanup_runtime_entry","cleanup_actual_host_outer239","cleanup_native_CPU_prepare228","cleanup_native_CPU_host229"} <= R.REQUIRED)

    def test_original_incomplete_request_and_partial_manifest_rejected(self):
        with self.assertRaises(ValueError): R.validate_request({"kind":R.ORIGINAL.REQUEST_KIND,"GPU_model_measurement":True,"synthetic_CPU_fixture":False,"R":14,"source_tree":str(Path(__file__).parent),"artifact_bindings":[]})
        with self.assertRaises(ValueError): R.validate_manifest({"kind":R.MANIFEST_KIND,"accepted_controlled_points_count":7},open_reviews=False)

    def test_samecap_graph_and_8GiB_original_gates_retained(self):
        plan=R.RAW.decode_json((Path(__file__).parent/"controlled140141-fixtures/prepared190-plan-only.json").read_text())
        R._CORE["validate_controlled_point"](plan["points"][0])
        for key,bad in (("requested_Graph",False),("max_total_tokens_cap",98304),("cache_budget_bytes",1),("cohort_barrier",False),("client_C",13)):
            with self.subTest(key=key):
                row=copy.deepcopy(plan["points"][0]); row[key]=bad
                with self.assertRaises(ValueError): R._CORE["validate_controlled_point"](row)

    def test_exact_synthetic16_single_advice_chain(self):
        reader,teardown,qualify=fixture()
        value=R.review_advice_chain(reader,teardown,qualify)
        self.assertEqual(value["file_count"],16)
        self.assertEqual(value["advice_per_file"],1)
        self.assertFalse(value["global_drop_cache_called"])

    def test_advice_fd_count_policy_and_failure_tampering_rejected(self):
        mutations=[("preFD",lambda r,t,q:r.values["cleanup_advice_events"][0]["actual_FD_identity"].update(ino=99)),("postFD",lambda r,t,q:r.values["cleanup_advice_events"][0]["post_advice_FD_identity"].update(ino=99)),("missing",lambda r,t,q:r.values["cleanup_advice_events"].pop()),("double",lambda r,t,q:r.values["cleanup_advice_events"].append(copy.deepcopy(r.values["cleanup_advice_events"][0]))), ("payload_read",lambda r,t,q:r.values["cleanup_advice_result"].update(model_payload_read=True)),("global",lambda r,t,q:r.values["cleanup_advice_result"].update(global_drop_cache_called=True)),("unrelated",lambda r,t,q:r.values["cleanup_advice_result"].update(unrelated_file_advised=True)),("workerfailure",lambda r,t,q:r.values["cleanup_advice_result"].update(failure="failure")),("controllerfailure",lambda r,t,q:r.values["cleanup_advice_controller"].update(failure="failure")),("negativeelapsed",lambda r,t,q:r.values["cleanup_advice_result"].update(elapsed_seconds=-1)),("shortelapsed",lambda r,t,q:r.values["cleanup_advice_result"].update(elapsed_seconds=.1)),("nanelapsed",lambda r,t,q:r.values["cleanup_advice_result"].update(elapsed_seconds=float("nan"))), ("argv",lambda r,t,q:t["scoped_advice"]["exact_argv"].__setitem__(0,"/other/python"))]
        for name,mutation in mutations:
            with self.subTest(name=name):
                r,t,q=fixture(); mutation(r,t,q)
                with self.assertRaises(ValueError):R.review_advice_chain(r,t,q)

    def test_original_deadline_and_exit_precondition_tampering_rejected(self):
        mutations=[("extended",lambda r,t,q:t.update(deadline_monotonic=62.0)),("newtimeout",lambda r,t,q:r.values["cleanup_advice_controller"].update(timeout_seconds=60.0)),("late",lambda r,t,q:r.values["cleanup_advice_controller"].update(ended_monotonic=62.0)),("stillowned",lambda r,t,q:q.update(non_zombie_owned_pids=[99])),("GPU",lambda r,t,q:q["GPU"].update(processes=[{}])),("oldterminal",lambda r,t,q:t.update(terminal_observation=copy.deepcopy(q))), ("precomplete",lambda r,t,q:t["terminal_observation"].update(observed_monotonic_seconds=3.0))]
        for name,mutation in mutations:
            with self.subTest(name=name):
                r,t,q=fixture();mutation(r,t,q)
                with self.assertRaises(ValueError):R.review_advice_chain(r,t,q)

    def test_exact_host224_mount230_projection(self):
        mounted,host=projected_fixture()
        self.assertEqual(R.validate_FD_projection(mounted,host)["file_count"],16)

    def test_projection_stat_hash_order_path_and_extra_tampering_rejected(self):
        for field,bad in (("ino",99),("dev",99),("ctime_ns",99),("size",99),("mtime_ns",99)):
            with self.subTest(field=field):
                m,h=projected_fixture();m["files"][0]["actual_FD_identity"][field]=bad
                with self.assertRaises(ValueError):R.validate_FD_projection(m,h)
        for field in ("hash","order","root","extra","worker"):
            with self.subTest(field=field):
                m,h=projected_fixture()
                if field=="hash":m["files"][0]["historical_content_sha256"]="b"*64
                if field=="order":m["files"].reverse()
                if field=="root":m["model_root"]="/models/other"
                if field=="extra":m["unreviewed"]=True
                if field=="worker":m["worker"]["path"]="/results/other.py"
                with self.assertRaises(ValueError):R.validate_FD_projection(m,h)


if __name__ == "__main__":unittest.main()

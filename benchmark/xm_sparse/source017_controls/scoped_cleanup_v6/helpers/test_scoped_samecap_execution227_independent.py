"""Independent CPU dispatch and authorization tests; no model/GPU entry."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import scoped_samecap_execution227 as W


class StopBeforeRuntime(RuntimeError): pass


class DispatchTests(unittest.TestCase):
    def test_only_exact_old043_load_is_substituted_and_fixed_binding_forwarded(self):
        old = Path(__file__).parent / "source017_owned_teardown043.py"
        calls = []
        original = lambda path,name: calls.append((path,name)) or "original"
        stopped = []
        successor = SimpleNamespace(capture_owned_identity="new215-capture", stop_and_wait_owned=lambda *a,**k: stopped.append((a,k)) or "new215-stop")
        dispatch = W.teardown_proxy(original,old,successor,"frozen-binding")
        self.assertEqual(dispatch(old.parent / "unrelated.py","unrelated"),"original")
        self.assertEqual(len(calls),1)
        replacement = dispatch(old,"owned043")
        self.assertEqual(replacement.capture_owned_identity,"new215-capture")
        self.assertEqual(replacement.stop_and_wait_owned("original-stop","owned-process",timeout_seconds=60),"new215-stop")
        self.assertEqual(stopped,[(('original-stop','owned-process'),{"cache_binding_path":"frozen-binding","timeout_seconds":60})])
        self.assertEqual(len(calls),1)

    def test_caller_cannot_replace_frozen_binding(self):
        old = Path(__file__).parent / "source017_owned_teardown043.py"
        successor = SimpleNamespace(stop_and_wait_owned=lambda *a,**k: self.fail("untrusted binding reached successor"))
        replacement=W.teardown_proxy(lambda *a:self.fail("original loader called"),old,successor,"frozen")(old,"owned")
        with self.assertRaisesRegex(ValueError,"may not replace"):
            replacement.stop_and_wait_owned(None,None,cache_binding_path="other")


class AuthorizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.plan_path=self.root / "plan.json"
        self.auth_path=self.root / "auth.json"
        self.native=["--root-authorization",str(self.auth_path),"--execute"]
        self.plan={"kind":"scoped_cleanup215_controlled_samecap_ninepoint_plan230_v1","status":"prepared_pending_fresh_exact_root_GPU_authorization","exact_native_argv":self.native,"points":[{} for _ in range(9)],"future_authorization_path":str(self.auth_path),"cleanup_dependencies":{"worker214":{"path":"explicit_CPU_no_model_dependency","bytes":1,"sha256":"a"*64}},"executing_wrapper227":W.identity(W.__file__),"exact_external_argv_sha256":"b"*64,"native_plan":{"path":"native-plan","bytes":1,"sha256":"c"*64},"native_runner190":{"path":"native190","bytes":1,"sha256":"d"*64},"native_contract191":{"path":"native191","bytes":1,"sha256":"e"*64},"native_import_closure":{"exact-original-import":{"path":"native-import","bytes":1,"sha256":"f"*64}}}
        self.plan_path.write_text(json.dumps(self.plan),encoding="utf-8")
        self.auth={"scoped_cleanup_plan":W.identity(self.plan_path),"executing_wrapper227":W.identity(W.__file__),"cleanup_dependencies":copy.deepcopy(self.plan["cleanup_dependencies"]),"exact_external_argv_sha256":self.plan["exact_external_argv_sha256"],"gpu_execution_allowed":True,"stop_on_failure":True,"accept_without_final_independent_raw_review":False}
        self.auth_path.write_text(json.dumps(self.auth),encoding="utf-8")

    def argv(self): return ["--scoped-cleanup-plan",str(self.plan_path),"--",*self.native]

    def test_exact_authorized_argv_checks_all_frozen_imports_before_any_runtime(self):
        seen=[]
        def verify(row):
            seen.append(row["path"])
            if row["path"] == "native-import": raise StopBeforeRuntime("CPU boundary before worker import/model")
        with patch.object(W,"verify",side_effect=verify),patch.object(W,"load",side_effect=AssertionError("runtime imported")):
            with self.assertRaises(StopBeforeRuntime): W.main(self.argv())
        self.assertEqual(seen,["explicit_CPU_no_model_dependency","native-plan","native190","native191","native-import"])

    def test_native_argv_or_ninepoint_plan_drift_fails_before_dependency_read(self):
        for mode in ("argv","points"):
            with self.subTest(mode=mode):
                plan=copy.deepcopy(self.plan)
                if mode == "argv": plan["exact_native_argv"]=[*self.native,"unapproved"]
                else: plan["points"].pop()
                self.plan_path.write_text(json.dumps(plan),encoding="utf-8")
                with patch.object(W,"verify",side_effect=AssertionError("unapproved plan reached dependency")):
                    with self.assertRaisesRegex(ValueError,"Exact native9"): W.main(self.argv())

    def test_missing_fresh_root_authorization_is_rejected(self):
        self.auth_path.unlink()
        with patch.object(W,"verify",side_effect=AssertionError("no auth reached dependency")):
            with self.assertRaisesRegex(ValueError,"Fresh scoped root"): W.main(self.argv())

    def test_authorization_identity_dependency_argv_and_policy_tampering(self):
        changes=(("scoped_cleanup_plan",{}),("executing_wrapper227",{}),("cleanup_dependencies",{}),("exact_external_argv_sha256","wrong"),("gpu_execution_allowed",False),("stop_on_failure",False),("accept_without_final_independent_raw_review",True))
        for key,value in changes:
            with self.subTest(key=key):
                auth=copy.deepcopy(self.auth);auth[key]=value
                self.auth_path.write_text(json.dumps(auth),encoding="utf-8")
                with patch.object(W,"verify",side_effect=AssertionError("tampered auth reached dependency")):
                    with self.assertRaises(ValueError): W.main(self.argv())

    def test_boundary_is_required_before_parser_or_any_runtime(self):
        with self.assertRaisesRegex(ValueError,"native-argv boundary"): W.main([])


if __name__ == "__main__": unittest.main()

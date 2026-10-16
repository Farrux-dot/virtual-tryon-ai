"""Offline tests: no installs, network, torch imports or GPU operations."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('checks', ROOT / 'notebooks/catvton_kaggle_checks.py')
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)


class KaggleChecksTests(unittest.TestCase):
    def test_notebook_structure_and_code(self):
        nb = json.loads((ROOT / 'notebooks/catvton_kaggle_checks.ipynb').read_text())
        self.assertEqual(nb['nbformat'], 4)
        self.assertEqual(len({c['id'] for c in nb['cells']}), len(nb['cells']))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])
                compile(''.join(cell['source']), cell['id'], 'exec')

    def test_probes_have_no_weights_or_inference(self):
        for source in (C.CPU_PROBE, C.FP16_PROBE):
            compile(source, 'probe', 'exec')
            self.assertNotIn('from_pretrained', source)
            self.assertNotIn('snapshot_download', source)
            self.assertNotIn('CatVTONPipeline(', source)
        self.assertIn('torch.full_like(y,32)', C.FP16_PROBE)

    def test_no_top_level_execution_or_installer(self):
        source = (ROOT / 'notebooks/catvton_kaggle_checks.py').read_text()
        for node in ast.parse(source).body:
            if isinstance(node, ast.Expr):
                self.assertIsInstance(node.value, ast.Constant)
        self.assertNotIn('"install"', source)
        self.assertNotIn('os.kill', source)
        self.assertNotIn('run_case(', source)

    def test_dependency_graph_extras_cycles_and_outside(self):
        def dist(version, *requires):
            return SimpleNamespace(version=version, requires=requires)
        d = {'core':dist('1','bridge[fast]>=1'), 'bridge':dist('1','core','native>=2; extra == "fast"'),
             'native':dist('1'), 'unrelated':dist('1','absent>=1')}
        result = C.dependency_report(d, ['core'])
        self.assertEqual(len(result['blockers']), 1)
        self.assertIn('native>=2', result['blockers'][0])
        self.assertEqual(len(result['outside_declared_graph']), 1)
        self.assertEqual(set(result['resolved']), {'core','bridge','native'})
        self.assertIn('Required distribution missing: missing', C.dependency_report({}, ['missing'])['blockers'])

    def test_failed_or_interrupted_run_stops_before_subprocess(self):
        for marker in ('cpu-failed.json', 'cpu-started.json'):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root/marker).write_text('{}')
                with patch.object(C.subprocess, 'Popen') as popen:
                    with self.assertRaisesRegex(RuntimeError, 'Prior failed/interrupted'):
                        C.probe(root, 'unused', 'fp16')
                    popen.assert_not_called()

    def test_core_conflict_stops_before_source_or_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            C.save(root/'dependency-audit.json', {'blockers':['bad'], 'version_drift':[]})
            with patch.object(C, 'check_source') as check:
                with self.assertRaisesRegex(RuntimeError, 'did not pass'):
                    C.probe(root, 'unused', 'cpu')
                check.assert_not_called()

    def test_loading_plan_reuses_helper_without_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = C.loading_plan(directory, ROOT/'notebooks/catvton_quality_experiments.py')
            self.assertEqual(plan['order'], ['A','B','C'])
            self.assertEqual(plan['configuration']['seed'], 555)
            self.assertEqual(plan['configuration']['dtype'], 'fp16')
            self.assertEqual(plan['status'], 'prepared_not_executed')
            self.assertTrue(plan['approval_required'])

    def test_export_excludes_photographs_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = C.new_run(directory)
            (root/'person.png').write_bytes(b'private')
            (root/'model.bin').write_bytes(b'weights')
            (root/'cpu.log').write_text('test log')
            with zipfile.ZipFile(C.export(root)) as z:
                self.assertNotIn('person.png', z.namelist())
                self.assertNotIn('model.bin', z.namelist())
                self.assertIn('cpu.log', z.namelist())

    def setup_report(self, root, **updates):
        report = dict(blockers=[], version_drift=[], outside_declared_graph=[], pip_check_returncode=0, resolved={})
        report.update(updates)
        C.save(root/'dependency-audit.json', report)

    def test_outside_warning_and_unclassified_pip_failure_gates(self):
        for report, message in [({'outside_declared_graph':['unrelated warning']}, 'Review outside'),
                                ({'pip_check_returncode':2}, 'Unclassified')]:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.setup_report(root, **report)
                with patch.object(C.subprocess, 'Popen') as popen:
                    with self.assertRaisesRegex(RuntimeError, message):
                        C.probe(root, 'unused', 'cpu')
                    popen.assert_not_called()

    def test_gpu_requires_cpu_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.setup_report(root)
            with patch.object(C, 'check_source'), patch.object(C.subprocess, 'Popen') as popen:
                with self.assertRaisesRegex(RuntimeError, 'CPU imports must pass'):
                    C.probe(root, 'unused', 'fp16')
                popen.assert_not_called()

    def test_child_failure_persists_error_and_stops_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.setup_report(root)
            def failed_child(*args, **kwargs):
                kwargs['stdout'].write('ImportError: synthetic failure\n')
                return SimpleNamespace(poll=lambda:1, returncode=1)
            with patch.object(C, 'check_source'), patch.object(C.subprocess, 'Popen', side_effect=failed_child):
                with self.assertRaisesRegex(RuntimeError, 'exited 1'):
                    C.probe(root, 'unused', 'cpu')
            self.assertIn('synthetic failure', (root/'cpu.log').read_text())
            self.assertTrue((root/'cpu-failed.json').is_file())
            with self.assertRaisesRegex(RuntimeError, 'Prior failed/interrupted'):
                C.probe(root, 'unused', 'cpu')

    def test_child_success_offline_and_single_gpu_environment(self):
        for kind in ('cpu', 'fp16'):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.setup_report(root)
                if kind == 'fp16':
                    C.save(root/'cpu-passed.json', {'status':'passed'})
                def success(*args, **kwargs):
                    self.assertEqual(kwargs['env']['HF_HUB_OFFLINE'], '1')
                    self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '' if kind == 'cpu' else '0')
                    kwargs['stdout'].write('{"status":"passed","model_loaded":false}\n')
                    return SimpleNamespace(poll=lambda:0, returncode=0)
                with patch.object(C, 'check_source'), patch.object(C.subprocess, 'Popen', side_effect=success):
                    result = C.probe(root, 'unused', kind)
                self.assertFalse(result['model_loaded'])
                self.assertFalse((root/(kind+'-started.json')).exists())
                self.assertTrue((root/(kind+'-passed.json')).exists())


if __name__ == '__main__':
    unittest.main()

"""Offline model-loading adapter tests. Never download or import torch."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch, Mock
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('load', ROOT/'notebooks/catvton_kaggle_load.py')
L = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(L)


class KaggleLoadingTests(unittest.TestCase):
    def test_notebook_structure_and_python(self):
        nb = json.loads((ROOT/'notebooks/catvton_kaggle_loading.ipynb').read_text())
        self.assertEqual(nb['nbformat'], 4)
        self.assertEqual(len({c['id'] for c in nb['cells']}), len(nb['cells']))
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
                compile(''.join(cell['source']), cell['id'], 'exec')
        code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        self.assertIn('CONFIRM_MODEL_DOWNLOAD = False', code)
        self.assertIn('CONFIRM_MODEL_LOADING = False', code)

    def test_approval_before_io(self):
        with self.assertRaises(PermissionError):
            L.download('missing')
        with self.assertRaises(PermissionError):
            L.run_load('missing')

    def test_exact_revisions_match_existing_experiments(self):
        q = runpy.run_path(str(ROOT/'notebooks/catvton_quality_experiments.py'))
        self.assertEqual(L.CODE_SHA, q['CODE_SHA'])
        self.assertEqual({k:v['revision'] for k,v in L.MODELS.items()}, q['REVISIONS'])
        self.assertEqual(sum(len(v['files']) for v in L.MODELS.values()), 6)
        self.assertGreater(sum(f[0] for m in L.MODELS.values() for f in m['files'].values()), 3_900_000_000)

    def test_streamed_hashes_reject_corruption_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            f = Path(directory)/'file'
            f.write_bytes(b'known')
            for algorithm, digest in [('sha256',hashlib.sha256(b'known').hexdigest()),
                                      ('git-blob-sha1',hashlib.sha1(b'blob 5\0known').hexdigest())]:
                result = L.verify_file(f, [5,algorithm,digest])
                self.assertEqual(result['sha256'], hashlib.sha256(b'known').hexdigest())
                with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                    L.verify_file(f, [5,algorithm,'0'*len(digest)])
            with self.assertRaisesRegex(RuntimeError, 'size'):
                L.verify_file(f, [4,'sha256','unused'])

    def test_failed_stage_blocks_retry_and_preserves_traceback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, 'synthetic error'):
                with L.stage(root, '01-test'):
                    raise ValueError('synthetic error')
            self.assertIn('synthetic error',(root/'01-test-traceback.txt').read_text())
            with self.assertRaisesRegex(RuntimeError, 'Prior failure'):
                with L.stage(root, '02-next'):
                    self.fail('must not run')

    def test_success_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            with L.stage(directory, 'test'):
                pass
            with self.assertRaisesRegex(RuntimeError, 'already completed'):
                with L.stage(directory, 'test'):
                    self.fail('must not run')

    def fake_module(self, bad_info=False):
        calls = []
        def model_factory(key):
            def load(path, **kwargs):
                calls.append((key,path,kwargs))
                return NS(to=lambda *a,**k: None), {'missing_keys':['bad']} if bad_info else {}
            return NS(from_pretrained=load)
        vae, unet = model_factory('vae'), model_factory('base')
        scheduler = NS(from_pretrained=lambda path,**kw: calls.append(('scheduler',path,kw)))
        attention = lambda model,path,**kw: calls.append(('attention',path,kw))
        module = NS(AutoencoderKL=vae, UNet2DConditionModel=unet, DDIMScheduler=scheduler, load_checkpoint_in_model=attention)
        def pipeline(**kwargs):
            calls.append(('pipeline',kwargs))
            module.AutoencoderKL.from_pretrained('stabilityai/sd-vae-ft-mse')
            module.UNet2DConditionModel.from_pretrained(kwargs['base_ckpt'],subfolder='unet')
            module.DDIMScheduler.from_pretrained(kwargs['base_ckpt'],subfolder='scheduler')
            module.load_checkpoint_in_model(NS(state_dict=lambda:{'weight':None}), str(Path(kwargs['attn_ckpt'])/'mix-48k-1024/attention'))
            return 'constructed'
        module.CatVTONPipeline = pipeline
        return module,calls

    def test_local_vae_override_and_strict_attention_restored_after_success(self):
        module,calls = self.fake_module()
        original = module.AutoencoderKL
        records, validator = {}, Mock()
        paths = {k:Path(k)/v['revision'] for k,v in L.MODELS.items()}
        self.assertEqual(L.construct_pipeline(module,paths,'FP16',records,validator), 'constructed')
        self.assertIs(module.AutoencoderKL,original)
        vae = next(c for c in calls if c[0]=='vae')
        self.assertEqual(vae[1],str(paths['vae']))
        self.assertTrue(vae[2]['local_files_only'])
        self.assertTrue(vae[2]['use_safetensors'])
        self.assertEqual(vae[2]['torch_dtype'],'FP16')
        base = next(c for c in calls if c[0]=='base')
        self.assertFalse(base[2]['use_safetensors'])
        attention = next(c for c in calls if c[0]=='attention')
        self.assertTrue(attention[2]['strict'])
        validator.assert_called_once()
        self.assertEqual(records['attention']['keys'],1)

    def test_loading_key_mismatch_fails_and_restores_adapters(self):
        module,_ = self.fake_module(bad_info=True)
        original = module.AutoencoderKL
        with self.assertRaisesRegex(RuntimeError,'Non-exact checkpoint'):
            L.construct_pipeline(module,{k:Path(k) for k in L.MODELS},'FP16',{},Mock())
        self.assertIs(module.AutoencoderKL,original)

    def test_preflight_requires_real_pass_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'run'; root.mkdir()
            diag = Path(directory)/'diag'; diag.mkdir()
            L.save(diag/'dependency-audit.json',dict(blockers=[],version_drift=[],pip_check_returncode=0,outside_declared_graph=[]))
            L.save(diag/'cpu-passed.json',{'status':'failed'})
            with self.assertRaisesRegex(RuntimeError,'Missing successful cpu'):
                L.preflight(root,diag,'unused')
            self.assertEqual(L.read(root/'stage-01-preflight.json')['status'],'failed')

    def test_version_drift_does_not_install(self):
        with patch.object(L.metadata,'version',return_value='different'):
            with self.assertRaisesRegex(RuntimeError,'Environment changed'):
                L.verify_versions({'torch':'expected'})

    def test_manifest_revision_cannot_be_substituted(self):
        manifest = {k:dict(repo=v['repo'],revision='wrong') for k,v in L.MODELS.items()}
        with self.assertRaisesRegex(RuntimeError,'revision mismatch'):
            L.verify_checkpoints(manifest)

    def setup_load(self, root):
        L.save(root/'run.json', {'inventory':{},'repo':'mock'})
        L.save(root/'stage-02-download.json',{'status':'completed'})

    def test_worker_error_is_preserved_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.setup_load(root)
            def fail(*args,**kwargs):
                self.assertEqual(kwargs['env']['HF_HUB_OFFLINE'],'1')
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'0')
                self.assertEqual(kwargs['env']['TORCH_FORCE_WEIGHTS_ONLY_LOAD'],'1')
                kwargs['stdout'].write('RuntimeError: synthetic GPU failure\n')
                return NS(poll=lambda:1,returncode=1)
            with patch.object(L,'source_revision'),patch.object(L.subprocess,'Popen',side_effect=fail) as process:
                with self.assertRaisesRegex(RuntimeError,'exited 1'):
                    L.run_load(root,approved=True)
                process.assert_called_once()
            self.assertIn('synthetic GPU failure',(root/'load.log').read_text())
            self.assertEqual(L.read(root/'stage-03-load.json')['status'],'failed')

    def test_worker_zero_exit_without_success_is_not_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.setup_load(root)
            L.save(root/'load-metrics.json',{'status':'started','model_loaded':False,'inference_run':False})
            with patch.object(L,'source_revision'),patch.object(L.subprocess,'Popen',return_value=NS(poll=lambda:0,returncode=0)):
                with self.assertRaisesRegex(RuntimeError,'did not confirm'):
                    L.run_load(root,approved=True)

    def test_timeout_terminates_only_child_and_records_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); self.setup_load(root)
            child = NS(poll=lambda:None,kill=Mock(),wait=Mock())
            with patch.object(L,'source_revision'),patch.object(L.subprocess,'Popen',return_value=child),patch.object(L.time,'monotonic',side_effect=[0,601,601]):
                with self.assertRaises(TimeoutError):
                    L.run_load(root,approved=True)
            child.kill.assert_called_once(); child.wait.assert_called_once()
            self.assertEqual(L.read(root/'stage-03-load.json')['status'],'failed')

    def test_export_excludes_models_and_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = L.new_run(directory)
            (root/'model.bin').write_bytes(b'private weights')
            (root/'photo.png').write_bytes(b'private photo')
            L.save(root/'load-metrics.json',{'status':'not_executed'})
            with zipfile.ZipFile(L.export(root)) as archive:
                self.assertNotIn('model.bin',archive.namelist())
                self.assertNotIn('photo.png',archive.namelist())
                self.assertIn('load-metrics.json',archive.namelist())

    def test_no_inference_call_or_installer(self):
        source = (ROOT/'notebooks/catvton_kaggle_load.py').read_text()
        tree = ast.parse(source)
        self.assertNotIn('run_case(',source)
        self.assertNotIn('"install"',source)
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name):
                self.assertNotEqual(node.func.id,'pipeline')


if __name__ == '__main__':
    unittest.main()

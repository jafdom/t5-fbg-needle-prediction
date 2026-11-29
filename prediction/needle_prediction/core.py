"""Verify original bytes before importing the minimal original dependency tree."""
from pathlib import Path
import hashlib, importlib, importlib.util, json, sys
from .errors import PredictionError

FROZEN = Path(__file__).resolve().parent / '_frozen'

def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def verify_frozen():
    manifest = json.loads((FROZEN/'manifest.json').read_text(encoding='utf-8'))
    for rel, expected in manifest['files'].items():
        p = FROZEN/rel
        if not p.is_file() or file_sha(p) != expected:
            raise PredictionError('FROZEN_CORE_HASH_MISMATCH', rel, status='INVALID')
    return manifest

def load_core():
    verify_frozen()
    paths = [FROZEN/'baseline/code', FROZEN/'baseline/legacy/code']
    names = ['sim_c_filter','sim_b_model','legacy_mechanics','joint_filter',
             'study_filter','physical_reference','run_experiment']
    for name in names:
        module = sys.modules.get(name)
        if module is not None and Path(getattr(module, '__file__', '')).resolve() not in [p/(name+'.py') for p in paths]:
            raise PredictionError('CORE_IMPORT_NAMESPACE_COLLISION', name, status='INVALID')
    for p in reversed(paths):
        if str(p) not in sys.path: sys.path.insert(0, str(p))
    return importlib.import_module('sim_c_filter')

def load_osa_parser():
    verify_frozen()
    name = '_needle_prediction_frozen_osa_bridge'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FROZEN/'osa/bridge.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]

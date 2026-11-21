"""Strict runtime identity/device checks shared by official tests and benchmarks."""
from contextlib import ExitStack, contextmanager
from importlib import metadata
import os
import platform
import sys
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def framework_source_for_device(config, device):
    return config.get('framework_sources', {}).get(device, config['framework_source'])


def require_identity(torch, backend, jt=None):
    candidate = jt is not None and issubclass(torch.Tensor, jt.Var)
    if candidate != (backend == 'jittor'):
        raise RuntimeError('requested backend does not match tensor owner; use separate candidate/reference environments')

def require_platform(backend,device,jt=None):
    if backend=='jittor' and device=='cuda':
        if jt.capability.accelerator('cuda').evidence.get('build_backend')!='cuda':
            raise RuntimeError('CUDA requires a native CUDA build, not another accelerator family')
    if backend == 'jittor' and device == 'ascend':
        if getattr(getattr(jt.compiler, 'build_config', None), 'backend', None) != 'acl':
            raise RuntimeError('Ascend requires a Jittor ACL build (JT_BACKEND=acl)')

def payload_hashes(package_root):
    hashes={}
    for path in package_root.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:continue
        if path.suffix=='.pyc':raise RuntimeError('unexpected sourceless bytecode in runtime package')
        hashes[path.relative_to(package_root.parent).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes

def configure(backend):
    if backend=='jittor':
        os.environ['JITTOR_TORCH_SHIM']='1'
    elif os.environ.get('JITTOR_TORCH_SHIM')=='1':
        raise RuntimeError('reference environment inherits the Jittor shim')

@contextmanager
def runtime_context(backend, device):
    if device not in ('cpu', 'cuda', 'ascend'):
        raise ValueError('runner currently supports CPU/CUDA/Ascend only')
    configure(backend)
    import torch
    jt=None
    if backend=='jittor':
        import jittor as jt
    else:
        if device == 'ascend':
            import torch_npu
        jt=sys.modules.get('jittor')
    require_identity(torch,backend,jt)
    require_platform(backend,device,jt)
    with ExitStack() as stack:
        before=None
        if backend=='jittor':
            stack.enter_context(jt.runtime.scope(use_cuda=int(device != 'cpu'),backend_fallback='error'))
            before=int(jt.core.backend_fallback_count())
        torch,selected,identity=prepare(backend,device)
        identity['placement_scope']='Probe/workload and parent fallback counters; not all official tests or subprocesses.'
        identity['fallback_before']=before
        try:
            yield torch,selected,identity
        finally:
            synchronize(torch,device)
            if backend=='jittor':
                jt.sync_all()
                identity['fallback_after']=int(jt.core.backend_fallback_count())
                if identity['fallback_after']!=before:
                    raise RuntimeError('Jittor backend fallback occurred')


def synchronize(torch, device):
    jt = sys.modules.get('jittor')
    if jt is not None and issubclass(torch.Tensor, jt.Var):
        jt.sync_all()
    if device == 'cpu':
        return
    owner = torch.npu if device == 'ascend' else torch.cuda
    owner.synchronize()

def prepare(backend, device):
    import torch
    config = json.loads((ROOT/'compatibility.json').read_text())
    library = config['upstream']['package']
    version = metadata.version(library)
    for name,expected in config.get('companions',{}).items():
        if metadata.version(name)!=expected:raise RuntimeError('companion version differs: '+name)
    import trl
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    installed_root=Path(trl.__file__).parent.parent
    upstream_hashes=payload_hashes(installed_root/'trl')
    expected={path:digest for path,digest in lock['files'].items() if path.startswith('trl/')}
    if upstream_hashes!=expected:raise RuntimeError('installed TRL complete source inventory differs')
    if version != config['upstream']['default_version']:
        raise RuntimeError('installed upstream version differs from pinned snapshot: '+version)
    if device == 'cuda' and getattr(torch.version, 'hip', None):
        raise RuntimeError('CUDA requested but runtime reports HIP; ROCm runner is not implemented')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('requested CUDA backend is unavailable')
    selected = 'npu' if device == 'ascend' else device
    if device == 'ascend' and not torch.npu.is_available():
        raise RuntimeError('requested Ascend backend is unavailable')
    probe = torch.ones(4, device=selected)
    if probe.device.type != selected:
        raise RuntimeError('device probe fell back to another device')
    if (probe+probe).sum().item() != 8:
        raise RuntimeError('device probe computation failed')
    synchronize(torch, device)
    versions = {library:version, 'torch':str(torch.__version__), **{n:metadata.version(n) for n in config.get('companions',{})}}
    if backend == 'jittor':
        for name in ('jittor','jittor-compat',config['package']):
            versions[name] = metadata.version(name)
    runtime_hashes={}
    if backend == 'jittor':
        framework_commit=framework_source_for_device(config, device)['commit']
        for name in ('jittor','jittor-compat'):
            direct=json.loads(metadata.distribution(name).read_text('direct_url.json') or '{}')
            if framework_commit not in direct.get('url','') and direct.get('vcs_info',{}).get('commit_id')!=framework_commit:
                raise RuntimeError('framework installation is not pinned to the declared source: '+name)
        dist=metadata.distribution(config['package'])
        expected_paths={p.relative_to(ROOT/config['module']).as_posix() for p in (ROOT/config['module']).rglob('*.py')}
        installed_package=Path(dist.locate_file(config['module']))
        if {p.relative_to(installed_package).as_posix() for p in installed_package.rglob('*.py')}!=expected_paths:
            raise RuntimeError('installed integration runtime file set differs')
        for path in (ROOT/config['module']).rglob('*.py'):
            installed=Path(dist.locate_file(path.relative_to(ROOT)))
            runtime_hashes[path.relative_to(ROOT).as_posix()]=hashlib.sha256(installed.read_bytes()).hexdigest()
            if not installed.is_file() or hashlib.sha256(installed.read_bytes()).digest()!=hashlib.sha256(path.read_bytes()).digest():
                raise RuntimeError('installed integration differs from this checkout: '+path.name)
    if device == 'ascend':
        if backend == 'jittor':
            import jittor as jt
            hardware = jt.core.backend_device_name('acl')
        else:
            hardware = torch.npu.get_device_name(torch.npu.current_device())
    elif device == 'cuda':
        hardware = torch.cuda.get_device_name(torch.cuda.current_device())
    else:
        hardware = platform.processor() or platform.machine()
    identity = dict(upstream_files_sha256=upstream_hashes,torch_file=str(torch.__file__),hardware=hardware,runtime_files_sha256=runtime_hashes,backend=backend, device=device, tensor_device=str(probe.device), versions=versions,
                    upstream_commit=json.loads((ROOT/'upstream/lock.json').read_text())['commit'],
                    framework_source_commit=framework_source_for_device(config, device)['commit'] if backend=='jittor' else None)
    return torch, selected, identity

def check_tensor_device(tensor, selected):
    if tensor.device.type != selected:
        raise RuntimeError('workload tensor is not on requested device')

def outside_output(path):
    path = Path(path).expanduser().resolve()
    if ROOT == path or ROOT in path.parents:
        raise ValueError('write raw results outside the checkout')
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path

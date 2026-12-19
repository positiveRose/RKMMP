"""Backend checks are independent: torch CUDA success does not validate CT2."""
import os
from pathlib import Path
import importlib.util

_DLL_HANDLES = []


def configure_cuda_dlls():
    if os.name == 'nt':
        spec = importlib.util.find_spec('torch')
        if spec and spec.origin:
            directory = Path(spec.origin).parent / 'lib'
            if directory.is_dir():
                os.environ['PATH'] = str(directory) + os.pathsep + os.environ.get('PATH', '')
                _DLL_HANDLES.append(os.add_dll_directory(str(directory)))


def torch_probe():
    import torch
    report = {'torch': torch.__version__, 'cuda_build': torch.version.cuda,
              'available': torch.cuda.is_available(), 'gpu_test': False}
    if report['available']:
        report.update(name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                      architectures=torch.cuda.get_arch_list(), vram_bytes=torch.cuda.get_device_properties(0).total_memory)
        try:
            a = torch.randn(128, 128, device='cuda')
            b = a @ a.T
            conv = torch.nn.Conv1d(1, 4, 5).cuda()
            c = conv(torch.randn(1, 1, 16000, device='cuda'))
            torch.cuda.synchronize()
            report['gpu_test'] = bool(torch.isfinite(b).all() and torch.isfinite(c).all())
        except Exception as exc:
            report['error'] = f'{type(exc).__name__}: {exc}'
    return report

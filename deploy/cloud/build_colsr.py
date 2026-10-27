"""Build pinned CoLSR CUDA ops without requiring a GPU on the image builder.

Never edits the checkout/submodule: only a temporary copy of ops/src is patched.
The old upstream dispatch API predates torch 2.8; only API spelling changes here.
"""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def compatible_source(source):
    source = re.sub(r'(\b\w+)\.type\(\)\.is_cuda\(\)', r'\1.is_cuda()', source)
    source = re.sub(r'(AT_DISPATCH_\w+\(\s*\w+)\.type\(\)', r'\1.scalar_type()', source)
    return source.replace('.data<', '.data_ptr<')


def main():
    root = Path(__file__).resolve().parents[2]
    upstream = root / 'colsr/CoLSR/models/GroundingDINO/ops/src'
    if not (upstream / 'vision.cpp').is_file():
        raise SystemExit('Initialize pinned colsr/CoLSR submodule before building')
    with tempfile.TemporaryDirectory(prefix='holomed-colsr-') as tmp:
        tmp = Path(tmp)
        shutil.copytree(upstream, tmp / 'src')
        for path in (tmp / 'src').rglob('*'):
            if path.suffix in ('.cpp', '.cu', '.cuh', '.h'):
                path.write_text(compatible_source(path.read_text()))
        (tmp / 'setup.py').write_text('''from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
root = Path(__file__).parent / 'src'
sources = list(root.glob('*.cpp')) + list(root.glob('cpu/*.cpp')) + list(root.glob('cuda/*.cu'))
setup(name='MultiScaleDeformableAttention', version='1.0',
      ext_modules=[CUDAExtension('MultiScaleDeformableAttention',
          sources=[str(p) for p in sources], include_dirs=[str(root)],
          define_macros=[('WITH_CUDA', None)],
          extra_compile_args={'cxx': [], 'nvcc': ['-DCUDA_HAS_FP16=1',
              '-D__CUDA_NO_HALF_OPERATORS__', '-D__CUDA_NO_HALF_CONVERSIONS__',
              '-D__CUDA_NO_HALF2_OPERATORS__']})],
      cmdclass={'build_ext': BuildExtension})
''')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-build-isolation',
                        '--no-deps', str(tmp)], check=True)


if __name__ == '__main__':
    main()

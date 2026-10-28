"""CPU-only import/dependency check for the optional SAM3.1 image layer."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys


def inventory():
    return {d.metadata['Name'].lower().replace('_', '-'): d.version
            for d in importlib.metadata.distributions()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-baseline', type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    versions = inventory()
    if args.write_baseline:
        args.write_baseline.write_text(json.dumps(versions, sort_keys=True))
        return
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        changed = {name: (version, versions.get(name)) for name, version in baseline.items()
                   if versions.get(name) != version}
        if changed:
            raise RuntimeError(f'Base dependencies changed: {changed}')
    expected = {'torch': '2.8.0+cu128', 'torchvision': '0.23.0+cu128',
                'numpy': '1.26.4', 'timm': '0.9.16', 'transformers': '4.39.1',
                'sam3': '0.1.0+git7f473cf.hm2', 'einops': '0.8.1',
                'ftfy': '6.1.1', 'iopath': '0.1.10', 'portalocker': '4.4.1', 'wcwidth': '0.9.3'}
    for name, version in expected.items():
        if versions.get(name) != version:
            raise RuntimeError(f'{name}: expected {version}, found {versions.get(name)}')
    check = subprocess.run([sys.executable, '-m', 'pip', 'check'], text=True,
                           capture_output=True)
    allowed = ('sam3 0.1.0+git7f473cf.hm2 has requirement timm>=1.0.17, '
               'but you have timm 0.9.16.')
    if check.returncode != 1 or check.stdout.strip() != allowed or check.stderr.strip():
        raise RuntimeError(f'Unexpected pip check result: {check.stdout}\n{check.stderr}')
    print(f'Documented upstream metadata exception: {allowed}', flush=True)
    from sam3.model_builder import build_sam3_predictor  # noqa: F401
    from sam3.model.sam3_image_processor import Sam3Processor  # noqa: F401
    from timm.layers import DropPath, trunc_normal_  # noqa: F401
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('Import verification unexpectedly initialized CUDA')
    print('SAM3.1 imports passed; base packages unchanged; no model or GPU loaded.')


if __name__ == '__main__':
    main()

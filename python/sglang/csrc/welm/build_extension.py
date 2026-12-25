import os
from pathlib import Path
import shlex
import subprocess
import sys


def main(source, name, output):
    here = Path(__file__).resolve().parent
    compiler = os.environ.get('AICC', '/opt/dtk/bin/aicc')
    flags = shlex.split((here / 'flags.txt').read_text())
    link = shlex.split((here / 'lflags.txt').read_text())
    if name.startswith('welm_fa256'):
        headers = Path(os.environ['WELM_FA_SOURCE']).resolve() / 'csrc/flash_attn_hipc'
        flags.extend(f'-I{headers / folder}' for folder in ('.', 'include', 'src'))
    else:
        flags.extend(['-x', 'hip', f'-I{source.parent}'])
    output.mkdir(parents=True, exist_ok=True)
    obj = output / f'{name}.o'
    subprocess.run([compiler, *flags, '-c', source, '-o', obj,
                    f'-DTORCH_EXTENSION_NAME={name}', '-fvisibility=hidden'], check=True)
    subprocess.run([compiler, '-shared', '-o', output / f'{name}.so', obj, *link], check=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve())

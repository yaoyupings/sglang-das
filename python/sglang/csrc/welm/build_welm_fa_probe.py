from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shlex
import subprocess
import sys


def build(name, flags):
    source = Path(os.environ['WELM_FA_SOURCE']).resolve()
    os.environ.setdefault('ROCM_PATH', '/opt/dtk')
    sys.path.insert(0, str(source))
    from tools.build_welm_fp8_wheel import descriptor

    allowed = {f'WELM_FA_LEAD_READS={count}' for count in (2, 4, 8)}
    allowed.update(f'WELM_FA_STREAM_PV={count}' for count in (2, 4))
    if not flags or not all((flag.isidentifier() and flag.startswith('WELM_FA_')) or flag in allowed for flag in flags):
        raise ValueError(flags)
    output = Path(name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    desc = descriptor(source, output, 'gfx938')
    compiler = desc['compiler']
    options = [f'-D{flag}' for flag in flags] + shlex.split(desc['compile_flags'])

    def compile_object(src, obj):
        Path(obj).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([compiler, '-c', src, '-o', obj, *options], cwd=output, check=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(compile_object, desc['sources'], desc['objects']))
    subprocess.run([compiler, '-shared', '-o', desc['out_so'], *desc['objects'],
                    *shlex.split(desc['link_flags'])], cwd=output, check=True)


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2:])

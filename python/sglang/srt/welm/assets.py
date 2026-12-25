import os
from pathlib import Path


def library_dir():
    return Path(os.environ.get('WELM_ASSETS_DIR', '/opt/welm')) / 'lib' / 'gfx938'


def library_path(name, source):
    deployed = library_dir() / name
    if deployed.is_file() or 'WELM_ASSETS_DIR' in os.environ:
        return str(deployed)
    return str(Path(source).with_name(name))

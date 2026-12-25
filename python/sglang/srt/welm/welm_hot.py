import json
import os
from pathlib import Path


CONFIG = os.environ.get('WELM_HOT_CONFIG')
LIMITS = {
    'MAXPF': (4096, 24576), 'WELM_PDI_PER_TOKENS': (500, 2000),
    'WELM_PDI_QUEUE_STEP': (0, 32), 'WELM_PDI_MAX': (8, 64),
    'WELM_DP_PAGE_REQUEST_COST': (1, 10000), 'WELM_DP_PAGE_OWN_BACKLOG': (1000, 50000),
    'WELM_DP_CONTEXT_PERCENT': (0, 100), 'WELM_DP_MISS_WEIGHT': (0.1, 10),
    'WELM_DP_QUEUE_COST': (0, 10000), 'WELM_LPM_AGE_BONUS': (0, 32768),
    'WELM_SHORTEST_EXTEND_MAX_WAIT': (1, 32),
}
active = {}


def validate(settings):
    values = {}
    for key, (low, high) in LIMITS.items():
        cast = float if key == 'WELM_DP_MISS_WEIGHT' else int
        value = cast(settings[key])
        if not low <= value <= high:
            raise ValueError(f'Invalid {key}: {value}')
        values[key] = value
    return values


def reload_config(role, apply):
    path = Path(CONFIG)
    if not path.exists():
        return
    settings = validate(json.loads(path.read_text()))
    apply(settings)
    active.update(settings)
    target = path.with_name(f'{role}-{os.getpid()}.json')
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(settings))
    temporary.replace(target)

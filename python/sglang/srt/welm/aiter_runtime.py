import os


def configure_aiter():
    from importlib import import_module

    from .welm_moe_tiles import patch_moe

    module = import_module('aiter.fused_moe_c')
    if getattr(module, '_sglang_welm_configured', False):
        return
    patch_moe(module)
    if os.environ.get('WELM_PEER_SUM_LIB'):
        from .welm_peer_sum import patch_peer_sum

        patch_peer_sum(module)
    if os.environ.get('WELM_PREFILL_MOE_LIB'):
        from .welm_prefill_moe import patch_prefill

        patch_prefill(module)
    if os.environ.get('WELM_SORT11_LIB'):
        from .welm_sort11 import patch_sort

        patch_sort(module)
    module._sglang_welm_configured = True

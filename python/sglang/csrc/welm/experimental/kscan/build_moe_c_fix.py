# Build module_moe_c_kernel.so from the patched moe_c (c0aec5d + 17ab8bc) into AITER_JIT_DIR.
import os
assert os.environ.get("AITER_JIT_DIR") and os.environ.get("MOE_C_DIR")
from aiter.jit import core
a = core.get_args_of_build("module_moe_c_kernel")
a.pop("skip_if", None)
print({k: v for k, v in a.items() if k != "srcs"}, a["srcs"])
core.build_module("module_moe_c_kernel", a["srcs"], a["flags_extra_cc"], a["flags_extra_hip"],
                  a["blob_gen_cmd"], a["extra_include"], a["extra_ldflags"], a["verbose"],
                  a["is_python_module"], a["is_standalone"], a["torch_exclude"],
                  hipify=a["hipify"], prefer_hipcc=a["prefer_hipcc"])

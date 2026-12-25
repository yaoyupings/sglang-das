#!/bin/bash
# usage: build.sh NAME "extra flags"  -> var/NAME/flash_attn_hg_cuda.so (hdim256 bf16 prefix object recompiled)
set -e
B=${WELM_FA_LEGACY_BUILD:?legacy build directory}; V=${1:?output directory}; mkdir -p "$V"
FLAGS=$(sed -n 's/^FLAGS = //p' $B/build.ninja); LF=$(sed -n 's/^LINK_FLAGS = //p' $B/build.ninja)
SRC=${WELM_FA_SOURCE:?legacy FA checkout}/csrc/flash_attn_hipc/src/target/flash_fp8_fwd_hdim256_prefix_prefill_bf16.cpp
O=$B/objs/src_target_flash_fp8_fwd_hdim256_prefix_prefill_bf16.cpp.o
[ -n "$SKIPC" ] || eval /opt/dtk/bin/aicc -c $SRC -o $V/k.o $FLAGS $2
sed "s#$O#$V/k.o#" "${WELM_FA_LINK_RSP:?legacy link response file}" > "$V/rsp"
eval /opt/dtk/bin/aicc -shared -o $V/flash_attn_hg_cuda.so @$V/rsp $LF
cd $V && /opt/dtk/aillvm/bin/llvm-objcopy --dump-section=.hip_fatbin=fb k.o && /opt/dtk/aillvm/bin/clang-offload-bundler --unbundle --type=o --input=fb --output=g.co --targets=hipv4-amdgcn-amd-amdhsa--gfx938 2>/dev/null || true
/opt/dtk/aillvm/bin/llvm-readelf --notes g.co 2>/dev/null | grep -A30 "Flash_fwd_kernel_traitsILi256ELi256ELi128ELi64" | grep -E "vgpr_count|vgpr_spill|private_segment_fixed" | head -3

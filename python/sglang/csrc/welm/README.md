# WeLM 算子源码与构建

在 SGLang 仓库根目录执行，输出目录必须尚不存在。使用与部署一致的 DTK、Python 3.10、PyTorch ABI 和 gfx938 环境，需安装 Ninja。可用 `HIPCC`、`AICC` 指定独立算子编译器；HG 使用 FA 工具从 `ROCM_PATH` 选择 aicc。

```bash
export WELM_FA_SOURCE=/model/yyp/flash-attention-cutlass
out=$(mktemp -d)/gfx938
bash csrc/welm/build_gfx938.sh "$out"
sha256sum "$out"/*.so
```

入口只编译，不安装、启动模型或执行双卡测试。输出根目录对应 `lib/gfx938` 的 14 个动态库；`hg/` 和 `.o` 是中间文件。不要直接覆盖线上库。历史二进制和当前源码不保证逐字节相同，替换前需要重新验证精度、端到端 QPS 和延迟。

- `srt/layers/` 保留 Decode、ARN、OE、FA256、BF16 PA 和 Triton 实现。`srt/welm/` 提供运行时适配和 Triton 算子。
- `build_decode.sh` 从同一 HIP 源文件构建 Full、SWA、Prefix 及通用库。Full 使用 DenseAhead、Single LDS、Peel Reduce 与 Row Max Vector；SWA 另开 Lane Sum。
- `build_welm_*.sh` 可传输出目录单独编译。`build_welm_arn_input.sh` 默认还会调用双卡测试，传第二个参数 `--build-only` 跳过。`build_extension.py` 共用 `flags.txt`、`lflags.txt`。
- `pa_part_fp8/` 支持 BF16、E4M3 和 E5M2。旧的 `srt/layers/attention/welm_pa_part_src/build.sh` 只构建 BF16 版本，不要将其覆盖到 FP8 部署目录。
- `experimental/` 归档历史试验，不参与以上构建。旧的单目标 FA 重链探针需要已有构建目录、源码和链接响应文件；AITER JIT 探针需要另备 `MOE_C_DIR` 和 `AITER_JIT_DIR`。实验文件 `welm_verify_pair.hip` 需加 `-Isrt/layers`。

## FlashAttention

FlashAttention 和 CUTLASS 由算子团队独立维护，不随 SGLang 分发。构建 FA256 和 HG 时，将 `WELM_FA_SOURCE` 指向团队提供的完整源码目录，需包含 `csrc/flash_attn_hipc` 和提供 `descriptor()` 的 `tools/build_welm_fp8_wheel.py`。仅部署已有动态库时不需要该变量或源码。

`build_gfx938.sh` 构建独立的 `flash_attn_hg_cuda.so`，对应 `WELM_FA_OVERLAP_RESCALE`、`WELM_FA_STREAM_PV=4`。主 FA 扩展和 `libflash_attention.so` 不在这 14 个库中，由算子团队提供。

线上主 FA 的 Python 包和开发树不是同一版，不能直接互换。部署配置及运行时依赖见 `welm_assets/README.md`。

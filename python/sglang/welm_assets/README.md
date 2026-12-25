# WeLM 部署配置

- `gemm/tuned_r.csv` 和 `tuned_r0.csv` 至 `tuned_r7.csv` 是 TunableOp 配置。
- `kvfp8/welm_kv_fp8_scales.json` 是模型 KV Cache 的逐层量化尺度。
- `vendor_fa/flash_attn/` 只保留部署版 Python 接口。FA 开发源码及 CUTLASS 依赖由算子团队独立维护，构建说明见 `csrc/welm/README.md`。

线上启动配置仍从 `WELM_ASSETS_DIR`（默认 `/opt/welm`）加载。部署时将 `gemm/` 和 `kvfp8/` 按同名目录复制到资源根目录。保留匹配的 `vendor_fa/` 动态库、`lib/gfx938/`、rocBLAS 调优库、启动脚本和配置，不要用源码目录做带删除的整目录同步。仓库不含这些二进制依赖。

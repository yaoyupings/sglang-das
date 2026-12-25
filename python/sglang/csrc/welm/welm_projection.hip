#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

struct Projection {
    hipblasLtHandle_t handle = nullptr;
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    hipblasLtMatrixLayout_t weight = nullptr;
    hipblasLtMatrixLayout_t input = nullptr;
    hipblasLtMatrixLayout_t result = nullptr;
    int rows = 0;
    int device = -1;
    hipblasLtMatmulHeuristicResult_t choice{};

    ~Projection() {
        if (result) hipblasLtMatrixLayoutDestroy(result);
        if (input) hipblasLtMatrixLayoutDestroy(input);
        if (weight) hipblasLtMatrixLayoutDestroy(weight);
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (handle) hipblasLtDestroy(handle);
    }

    template<class Value>
    bool attribute(hipblasLtMatmulDescAttributes_t key, Value value) {
        return hipblasLtMatmulDescSetAttribute(desc, key, &value, sizeof(value)) == HIPBLAS_STATUS_SUCCESS;
    }

    bool init(int current) {
        uint64_t workspace = 0;
        device = current;
        return !hipblasLtCreate(&handle) && !hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F)
            && !hipblasLtMatmulPreferenceCreate(&pref)
            && !hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace))
            && !hipblasLtMatrixLayoutCreate(&weight, HIP_R_8F_E4M3, 3072, 2048, 3072)
            && attribute(HIPBLASLT_MATMUL_DESC_TRANSA, HIPBLAS_OP_T)
            && attribute(HIPBLASLT_MATMUL_DESC_TRANSB, HIPBLAS_OP_N)
            && attribute(HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F)
            && attribute(HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F);
    }

    bool select(int count) {
        if (rows == count) return true;
        rows = 0;
        if (input) hipblasLtMatrixLayoutDestroy(input);
        if (result) hipblasLtMatrixLayoutDestroy(result);
        input = nullptr;
        result = nullptr;
        int found = 0;
        if (hipblasLtMatrixLayoutCreate(&input, HIP_R_8F_E4M3, 3072, count, 3072)
            || hipblasLtMatrixLayoutCreate(&result, HIP_R_16BF, 2048, count, 2048)
            || hipblasLtMatmulAlgoGetHeuristic(handle, desc, weight, input, result, result, pref, 1, &choice, &found)
            || found != 1 || choice.workspaceSize != 0) return false;
        rows = count;
        return true;
    }
};

extern "C" int welm_project(void* inputs, void* weights, void* scales, void* factors, void* output,
                            int rows, hipStream_t stream) {
    static thread_local Projection plan;
    int device = -1;
    if (hipGetDevice(&device) || rows < 1 || rows > 32768) return -1;
    if (!plan.handle && !plan.init(device)) return -2;
    if (plan.device != device) return -3;
    if (!plan.attribute(HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, factors)
        || !plan.attribute(HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, scales)) return -4;
    if (!plan.select(rows)) return -5;
    float alpha = 1.f, beta = 0.f;
    return hipblasLtMatmul(plan.handle, plan.desc, &alpha, weights, plan.weight, inputs, plan.input,
                           &beta, output, plan.result, output, plan.result, &plan.choice.algo, nullptr, 0, stream);
}

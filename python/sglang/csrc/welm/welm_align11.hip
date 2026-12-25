#include <hip/hip_runtime.h>

struct Layout {
    int* slots;
    int* experts;
    int* length;
    int tile;
};

struct Workspace {
    int counts[513];
    int ranks[513];
    int2 starts[513];
};

template<typename Index>
__global__ void histogram(const Index* routes, int size, Workspace* work, Layout first, Layout second) {
    __shared__ int counts[513];
    const int lane = threadIdx.x;
    const int start = blockIdx.x * 256 + lane;
    const int stride = gridDim.x * 256;
    counts[lane] = counts[lane + 256] = 0;
    if (!lane) counts[512] = 0;
    __syncthreads();
    for (int index = start; index < size; index += stride) {
        const unsigned expert = routes[index];
        if (expert < 513) atomicAdd(counts + expert, 1);
    }
    for (int index = start; index < size + 513 * (first.tile - 1); index += stride) first.slots[index] = size;
    for (int index = start; index < size + 513 * (second.tile - 1); index += stride) second.slots[index] = size;
    __syncthreads();
    for (int expert = lane; expert < 513; expert += 256)
        if (counts[expert]) atomicAdd(work->counts + expert, counts[expert]);
}

__device__ __forceinline__ int blocks(int count, int tile) {
    return (count + tile - 1) >> (__ffs(tile) - 1);
}

__device__ __forceinline__ void emit(Layout layout, int size, int expert, int begin, int count,
                                     int shared_start, int shared_count) {
    for (int index = 0; index < count; ++index) layout.experts[begin + index] = expert;
    const int total = shared_start + shared_count;
    const int capacity = blocks(size + 513 * (layout.tile - 1), layout.tile);
    for (int index = shared_start + expert; index < capacity; index += 512)
        layout.experts[index] = index < total ? 512 : 0;
    if (expert == 0) *layout.length = total * layout.tile;
}

__global__ __launch_bounds__(512) void prefix(Workspace* work, int size, Layout first, Layout second) {
    __shared__ unsigned totals[8];
    const int expert = threadIdx.x;
    const int wave = expert / 64;
    const int lane = expert % 64;
    const int count = work->counts[expert];
    const int shared = work->counts[512];
    const unsigned first_count = blocks(count, first.tile);
    const unsigned second_count = blocks(count, second.tile);
    const unsigned local = first_count | (second_count << 16);
    unsigned inclusive = local;
#pragma unroll
    for (int offset = 1; offset < 64; offset *= 2) {
        const unsigned prior = __shfl_up(inclusive, offset, 64);
        if (lane >= offset) inclusive += prior;
    }
    if (lane == 63) totals[wave] = inclusive;
    __syncthreads();
    unsigned begin = inclusive - local;
    unsigned total = 0;
#pragma unroll
    for (int group = 0; group < 8; ++group) {
        if (group < wave) begin += totals[group];
        total += totals[group];
    }
    work->starts[expert] = make_int2((begin & 65535) * first.tile, (begin >> 16) * second.tile);
    if (!expert) work->starts[512] = make_int2((total & 65535) * first.tile, (total >> 16) * second.tile);
    emit(first, size, expert, begin & 65535, first_count, total & 65535, blocks(shared, first.tile));
    emit(second, size, expert, begin >> 16, second_count, total >> 16, blocks(shared, second.tile));
}

template<typename Index>
__global__ void distribute(const Index* routes, int size, Workspace* work, Layout first, Layout second) {
    __shared__ int ranges[513];
    const int lane = threadIdx.x;
    const int start = blockIdx.x * 1024 + lane;
    ranges[lane] = ranges[lane + 256] = 0;
    if (!lane) ranges[512] = 0;
    __syncthreads();
    unsigned experts[4];
    int offsets[4];
#pragma unroll
    for (int part = 0; part < 4; ++part) {
        const int slot = start + 256 * part;
        const unsigned expert = slot < size ? unsigned(routes[slot]) : 513u;
        experts[part] = expert;
        if (expert < 513) offsets[part] = atomicAdd(ranges + expert, 1);
    }
    __syncthreads();
    for (int expert = lane; expert < 513; expert += 256)
        if (ranges[expert]) ranges[expert] = atomicAdd(work->ranks + expert, ranges[expert]);
    __syncthreads();
#pragma unroll
    for (int part = 0; part < 4; ++part) {
        const unsigned expert = experts[part];
        if (expert >= 513) continue;
        const int2 base = work->starts[expert];
        const int offset = ranges[expert] + offsets[part];
        first.slots[base.x + offset] = start + 256 * part;
        second.slots[base.y + offset] = start + 256 * part;
    }
}

template<typename Index>
int align_routes(const Index* routes, int size, Workspace* work, Layout first, Layout second, hipStream_t stream) {
    histogram<<<192, 256, 0, stream>>>(routes, size, work, first, second);
    prefix<<<1, 512, 0, stream>>>(work, size, first, second);
    distribute<<<(size + 1023) / 1024, 256, 0, stream>>>(routes, size, work, first, second);
    return hipGetLastError();
}

extern "C" int launch_align11(const void* routes, int wide, int size, Workspace* work,
                               int* slots, int* experts, int* length, int tile,
                               int* slots2, int* experts2, int* length2, int tile2, hipStream_t stream) {
    static_assert(sizeof(Workspace) <= 2064 * sizeof(int));
    if (size < 1 || size > 32768 * 11 || tile < 16 || tile2 < 16 || (tile & (tile - 1)) || (tile2 & (tile2 - 1))) return -1;
    Layout first{slots, experts, length, tile}, second{slots2, experts2, length2, tile2};
    if (wide) return align_routes(static_cast<const int64_t*>(routes), size, work, first, second, stream);
    return align_routes(static_cast<const int*>(routes), size, work, first, second, stream);
}

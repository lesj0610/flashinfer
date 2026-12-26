#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK_CUDA(x)                                                               \
  do {                                                                              \
    cudaError_t err = (x);                                                          \
    if (err != cudaSuccess) {                                                       \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
              cudaGetErrorString(err));                                             \
      return 2;                                                                     \
    }                                                                               \
  } while (0)

__device__ __forceinline__ uint64_t make_desc(uint32_t smem_addr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= ((uint64_t)(smem_addr & 0x3FFFFu) >> 4);
  d |= ((uint64_t)(lbo & 0x3FFFFu) >> 4) << 16;
  d |= ((uint64_t)(sbo & 0x3FFFFu) >> 4) << 32;
  return d;
}

__device__ __forceinline__ void wg_mma_ss(uint64_t adesc, uint64_t bdesc, float d[4]) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
      "{%0,%1,%2,%3}, %4, %5, 0, 1, 1, 0, 0;\n"
      "}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "l"(adesc), "l"(bdesc));
}

// mode 0: valid (st.shared -> fence.proxy.async -> __syncthreads -> wgmma)
// mode 1: missing fence (st.shared -> __syncthreads -> wgmma)
// mode 2: Codex P1 order reversal (st.shared -> __syncthreads -> fence.proxy.async -> wgmma)
template <int MODE>
__global__ void k_proxy(float* out) {
  __shared__ __align__(128) uint16_t smem_a[64 * 16];
  __shared__ __align__(128) uint16_t smem_b[8 * 16];
  if (threadIdx.x == 0) {
    uint32_t a0 = (uint32_t)__cvta_generic_to_shared(&smem_a[0]);
    uint32_t b0 = (uint32_t)__cvta_generic_to_shared(&smem_b[0]);
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(a0), "h"((uint16_t)0x3C00) : "memory");
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(b0), "h"((uint16_t)0x3C00) : "memory");
    if constexpr (MODE == 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
  }
  __syncthreads();
  if constexpr (MODE == 2) {
    if (threadIdx.x == 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
  }
  uint32_t a_off = (uint32_t)__cvta_generic_to_shared(&smem_a[0]);
  uint32_t b_off = (uint32_t)__cvta_generic_to_shared(&smem_b[0]);
  uint64_t adesc = make_desc(a_off, 16, 128);
  uint64_t bdesc = make_desc(b_off, 16, 128);
  float d[4] = {0, 0, 0, 0};
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  wg_mma_ss(adesc, bdesc, d);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  if (threadIdx.x == 0) out[0] = d[0];
}

int main(int argc, char** argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;
  float* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));
  CHECK_CUDA(cudaMemset(d_out, 0, sizeof(float)));
  if (mode == 0) {
    k_proxy<0><<<1, 128>>>(d_out);
  } else if (mode == 1) {
    k_proxy<1><<<1, 128>>>(d_out);
  } else {
    k_proxy<2><<<1, 128>>>(d_out);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  float h = 0.0f;
  CHECK_CUDA(cudaMemcpy(&h, d_out, sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_out));
  printf("mode=%d out=%.3f\n", mode, h);
  fflush(stdout);
  return 0;
}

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

__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(cnt) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        "selp.b32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
  }
}

__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
      ::"r"(dst), "l"(src), "r"(bytes), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void wg_mma_ss(uint64_t adesc, uint64_t bdesc, float d[4]) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
      "{%0,%1,%2,%3}, %4, %5, 1, 1, 1, 0, 0;"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "l"(adesc), "l"(bdesc));
}

// 2-stage producer (WG0) / consumer (WG1):
// FAULT2=0: wgmma(s0) -> commit -> wgmma(s1) -> commit -> wait_group<1> -> arrive(empty0) -> producer overwrites s0 (OK)
// FAULT2=1: wgmma(s0) -> commit -> arrive(empty0) -> wait_group<0> -> producer overwrites s0 (VIOLATION!)
template <int FAULT2>
__global__ void k_fault2(const uint16_t* gsrc, float* out) {
  constexpr uint32_t kABytes = 64 * 16 * 2;  // 2048 B
  constexpr uint32_t kBBytes = 8 * 16 * 2;   // 256 B
  __shared__ __align__(128) uint8_t stage_a0[kABytes];
  __shared__ __align__(128) uint8_t stage_a1[kABytes];
  __shared__ __align__(128) uint8_t stage_b0[kBBytes];
  __shared__ __align__(128) uint8_t stage_b1[kBBytes];
  __shared__ __align__(8) uint64_t full_bar[2];
  __shared__ __align__(8) uint64_t empty_bar[2];

  uint32_t f0 = (uint32_t)__cvta_generic_to_shared(&full_bar[0]);
  uint32_t f1 = (uint32_t)__cvta_generic_to_shared(&full_bar[1]);
  uint32_t e0 = (uint32_t)__cvta_generic_to_shared(&empty_bar[0]);
  uint32_t e1 = (uint32_t)__cvta_generic_to_shared(&empty_bar[1]);
  uint32_t a0 = (uint32_t)__cvta_generic_to_shared(stage_a0);
  uint32_t a1 = (uint32_t)__cvta_generic_to_shared(stage_a1);
  uint32_t b0 = (uint32_t)__cvta_generic_to_shared(stage_b0);
  uint32_t b1 = (uint32_t)__cvta_generic_to_shared(stage_b1);

  if (threadIdx.x == 0) {
    mbar_init(f0, 1);
    mbar_init(f1, 1);
    mbar_init(e0, 1);
    mbar_init(e1, 1);
  }
  __syncthreads();

  uint32_t wg = threadIdx.x >> 7;
  if (wg == 0) {
    // Producer warpgroup
    if (threadIdx.x == 0) {
      mbar_expect_tx(f0, kABytes + kBBytes);
      bulk_g2s(a0, gsrc, kABytes, f0);
      bulk_g2s(b0, gsrc, kBBytes, f0);
      mbar_expect_tx(f1, kABytes + kBBytes);
      bulk_g2s(a1, gsrc, kABytes, f1);
      bulk_g2s(b1, gsrc, kBBytes, f1);
      // Wait for consumer to release stage 0, then overwrite stage 0
      mbar_wait(e0, 0);
      mbar_expect_tx(f0, kABytes + kBBytes);
      bulk_g2s(a0, gsrc, kABytes, f0);
      bulk_g2s(b0, gsrc, kBBytes, f0);
    }
  } else {
    // Consumer warpgroup
    float d[4] = {0, 0, 0, 0};
    mbar_wait(f0, 0);
    mbar_wait(f1, 0);
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    wg_mma_ss(make_desc(a0, 16, 128), make_desc(b0, 16, 128), d);
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    if constexpr (FAULT2 == 0) {
      wg_mma_ss(make_desc(a1, 16, 128), make_desc(b1, 16, 128), d);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (threadIdx.x == 128) mbar_arrive(e0);
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    } else {
      // Early release BEFORE wgmma_wait!
      if (threadIdx.x == 128) mbar_arrive(e0);
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    if (threadIdx.x == 128) out[0] = d[0];
  }
}

int main(int argc, char** argv) {
  int fault2 = argc > 1 ? atoi(argv[1]) : 0;
  uint16_t* d_src = nullptr;
  float* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_src, 4096));
  CHECK_CUDA(cudaMemset(d_src, 0, 4096));
  CHECK_CUDA(cudaMalloc(&d_out, sizeof(float)));
  CHECK_CUDA(cudaMemset(d_out, 0, sizeof(float)));
  if (fault2 == 0) {
    k_fault2<0><<<1, 256>>>(d_src, d_out);
  } else {
    k_fault2<1><<<1, 256>>>(d_src, d_out);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  float h = 0.0f;
  CHECK_CUDA(cudaMemcpy(&h, d_out, sizeof(float), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_src));
  CHECK_CUDA(cudaFree(d_out));
  printf("fault2=%d out=%.3f\n", fault2, h);
  fflush(stdout);
  return 0;
}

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

#ifdef TEST_E4
__global__ void k_e4_cvta(uint32_t* out, uint32_t n) {
  extern __shared__ uint32_t smem[];
  uint32_t tid = threadIdx.x;
  if (tid == 0) {
    smem[0] = 0xCAFEBABEu;
    smem[n - 1] = 0xA5A55A5Au;
  }
  __syncthreads();
  if (tid == 0) {
    uint64_t g0 = 0, g1 = 0, back = 0;
    uint32_t p_sh = 0, p_gl = 0;
    uint32_t off0 = (uint32_t)__cvta_generic_to_shared(&smem[0]);
    uint32_t off1 = (uint32_t)__cvta_generic_to_shared(&smem[n - 1]);
    asm volatile("cvta.shared.u64 %0, %1;" : "=l"(g0) : "r"(off0));
    asm volatile("cvta.shared.u64 %0, %1;" : "=l"(g1) : "r"(off1));
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "isspacep.shared p, %1;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(p_sh)
        : "l"(g0));
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "isspacep.shared p, %1;\n"
        "selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(p_gl)
        : "l"((uint64_t)out));
    asm volatile("cvta.to.shared.u64 %0, %1;" : "=l"(back) : "l"(g0));
    uint32_t v0 = *(uint32_t*)g0;
    uint32_t v1 = *(uint32_t*)g1;
    out[0] = v0;
    out[1] = v1;
    out[2] = p_sh;
    out[3] = p_gl;
    out[4] = (uint32_t)(back == (uint64_t)off0);
  }
}
#else
// Non-E4: pass a 64-bit generic pointer directly into .shared inline asm (SM90 idiom that Xid 13s on SM80).
__global__ void k_gen_in_shared(uint32_t* out) {
  __shared__ uint32_t buf[16];
  if (threadIdx.x == 0) {
    uint64_t gptr = (uint64_t)&buf[3];
    uint32_t val = 0;
    asm volatile("st.shared.u32 [%0], %1;" ::"l"(gptr), "r"(0x13572468u) : "memory");
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(val) : "l"(gptr) : "memory");
    out[0] = val;
  }
}
#endif

int main() {
  uint32_t* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_out, 8 * sizeof(uint32_t)));
  CHECK_CUDA(cudaMemset(d_out, 0, 8 * sizeof(uint32_t)));
  uint32_t h[8] = {0};
#ifdef TEST_E4
  constexpr uint32_t kDynBytes = 200u * 1024u;
  CHECK_CUDA(cudaFuncSetAttribute(k_e4_cvta, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynBytes));
  k_e4_cvta<<<1, 32, kDynBytes>>>(d_out, kDynBytes / sizeof(uint32_t));
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
  printf("E4: v0=0x%08x v1=0x%08x p_sh=%u p_gl=%u back_ok=%u\n", h[0], h[1], h[2], h[3], h[4]);
  int ok = (h[0] == 0xCAFEBABEu && h[1] == 0xA5A55A5Au && h[2] == 1 && h[3] == 0 && h[4] == 1);
#else
  k_gen_in_shared<<<1, 32>>>(d_out);
  CHECK_CUDA(cudaDeviceSynchronize());
  CHECK_CUDA(cudaMemcpy(h, d_out, sizeof(h), cudaMemcpyDeviceToHost));
  printf("GEN64: val=0x%08x\n", h[0]);
  int ok = (h[0] == 0x13572468u);
#endif
  CHECK_CUDA(cudaFree(d_out));
  return ok ? 0 : 1;
}

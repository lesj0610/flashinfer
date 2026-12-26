#include <cuda.h>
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

#ifdef TEST_E4_MATRIX
__global__ void k_e4_matrix(uint32_t* out_nt, uint32_t* out_tr) {
  extern __shared__ __align__(128) uint16_t smem[];
  uint32_t lane = threadIdx.x;
  // Populate 32 rows x 8 uint16 (512 B) with unique deterministic values
  for (uint32_t i = lane; i < 32 * 8; i += 32) {
    smem[i] = (uint16_t)(i + 1u);
  }
  __syncthreads();

  uint32_t row_off = (uint32_t)__cvta_generic_to_shared(&smem[lane * 8]);
  uint32_t d[4] = {0, 0, 0, 0};
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(row_off));
  for (int i = 0; i < 4; ++i) out_nt[lane * 4 + i] = d[i];

  uint32_t t[2] = {0, 0};
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
      : "=r"(t[0]), "=r"(t[1])
      : "r"(row_off));
  for (int i = 0; i < 2; ++i) out_tr[lane * 2 + i] = t[i];

  // Round-trip via stmatrix into a high offset (>180 KiB) inside the 200 KiB E4 window
  uint32_t dst_off = (uint32_t)__cvta_generic_to_shared(&smem[96 * 1024 + lane * 8]);
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
      ::"r"(dst_off), "r"(d[0]), "r"(d[1]), "r"(d[2]), "r"(d[3])
      : "memory");
  __syncthreads();
  uint32_t d2[4] = {0, 0, 0, 0};
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(d2[0]), "=r"(d2[1]), "=r"(d2[2]), "=r"(d2[3])
      : "r"(dst_off));
  for (int i = 0; i < 4; ++i) {
    if (d2[i] != d[i]) out_nt[lane * 4 + i] = 0xDEADDEADu;
  }
}

int main() {
  uint32_t *d_nt = nullptr, *d_tr = nullptr;
  CHECK_CUDA(cudaMalloc(&d_nt, 128 * sizeof(uint32_t)));
  CHECK_CUDA(cudaMalloc(&d_tr, 64 * sizeof(uint32_t)));
  CHECK_CUDA(cudaMemset(d_nt, 0, 128 * sizeof(uint32_t)));
  CHECK_CUDA(cudaMemset(d_tr, 0, 64 * sizeof(uint32_t)));
  constexpr uint32_t kDyn = 200u * 1024u;
  CHECK_CUDA(cudaFuncSetAttribute(k_e4_matrix, cudaFuncAttributeMaxDynamicSharedMemorySize, kDyn));
  k_e4_matrix<<<1, 32, kDyn>>>(d_nt, d_tr);
  CHECK_CUDA(cudaDeviceSynchronize());
  uint32_t h_nt[128], h_tr[64];
  CHECK_CUDA(cudaMemcpy(h_nt, d_nt, sizeof(h_nt), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_tr, d_tr, sizeof(h_tr), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_nt));
  CHECK_CUDA(cudaFree(d_tr));

  // Verify against exact m8n8 non-trans and trans specifications
  int bad = 0;
  for (int lane = 0; lane < 32; ++lane) {
    int g = lane / 4;
    int q = lane % 4;
    for (int m = 0; m < 4; ++m) {
      int r = 8 * m + g;
      uint16_t lo = (uint16_t)(r * 8 + 2 * q + 1);
      uint16_t hi = (uint16_t)(r * 8 + 2 * q + 2);
      uint32_t want = (uint32_t)lo | ((uint32_t)hi << 16);
      if (h_nt[lane * 4 + m] != want) {
        if (bad < 5) fprintf(stderr, "NT mismatch lane=%d m=%d got=0x%08x want=0x%08x\n", lane, m, h_nt[lane * 4 + m], want);
        ++bad;
      }
    }
    for (int m = 0; m < 2; ++m) {
      int r0 = 8 * m + 2 * q;
      int r1 = r0 + 1;
      uint16_t lo = (uint16_t)(r0 * 8 + g + 1);
      uint16_t hi = (uint16_t)(r1 * 8 + g + 1);
      uint32_t want = (uint32_t)lo | ((uint32_t)hi << 16);
      if (h_tr[lane * 2 + m] != want) {
        if (bad < 5) fprintf(stderr, "TR mismatch lane=%d m=%d got=0x%08x want=0x%08x\n", lane, m, h_tr[lane * 2 + m], want);
        ++bad;
      }
    }
  }
  printf("E4_MATRIX bad=%d\n", bad);
  return bad == 0 ? 0 : 1;
}
#else
// Test tensormap::generic proxy ordering in check mode:
// MODE 0: replace -> release -> acquire -> tma_load (0 violations)
// MODE 1: replace -> tma_load (tensormap-proxy-release-missing)
// MODE 2: replace -> release -> tma_load (tensormap-proxy-acquire-missing)
template <int MODE>
__global__ void k_tmap_proxy(CUtensorMap* tmap, void* g_alt, uint32_t* out) {
  __shared__ __align__(128) uint8_t smem[256];
  __shared__ __align__(8) uint64_t bar;
  uint32_t sbar = (uint32_t)__cvta_generic_to_shared(&bar);
  uint32_t sdst = (uint32_t)__cvta_generic_to_shared(smem);
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(sbar) : "memory");
    asm volatile(
        "tensormap.replace.tile.global_address.global.b1024.b64 [%0], %1;"
        ::"l"(tmap), "l"(g_alt)
        : "memory");
    if constexpr (MODE == 0 || MODE == 2) {
      asm volatile("fence.proxy.tensormap::generic.release.gpu;" ::: "memory");
    }
    if constexpr (MODE == 0) {
      asm volatile("fence.proxy.tensormap::generic.acquire.gpu [%0], 128;" ::"l"(tmap) : "memory");
    }
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 64;" ::"r"(sbar) : "memory");
    asm volatile(
        "cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2}], [%3];"
        ::"r"(sdst), "l"(tmap), "r"(0), "r"(sbar)
        : "memory");
    out[0] = 1;
  }
}

int main(int argc, char** argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;
  uint32_t *d_buf = nullptr, *d_alt = nullptr, *d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_buf, 256));
  CHECK_CUDA(cudaMalloc(&d_alt, 256));
  CHECK_CUDA(cudaMemset(d_alt, 0x11, 256));
  CHECK_CUDA(cudaMalloc(&d_out, sizeof(uint32_t)));
  CUtensorMap* d_tmap = nullptr;
  CHECK_CUDA(cudaMalloc(&d_tmap, sizeof(CUtensorMap)));
  alignas(64) CUtensorMap h_tmap;
  uint64_t gdim[1] = {64};
  uint32_t bdim[1] = {16};
  uint32_t estride[1] = {1};
  CUresult cr = cuTensorMapEncodeTiled(
      &h_tmap, CU_TENSOR_MAP_DATA_TYPE_UINT32, 1, d_buf, gdim, nullptr, bdim, estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (cr != CUDA_SUCCESS) {
    fprintf(stderr, "cuTensorMapEncodeTiled failed: %d\n", (int)cr);
    return 2;
  }
  CHECK_CUDA(cudaMemcpy(d_tmap, &h_tmap, sizeof(h_tmap), cudaMemcpyHostToDevice));
  if (mode == 0) k_tmap_proxy<0><<<1, 32>>>(d_tmap, d_alt, d_out);
  else if (mode == 1) k_tmap_proxy<1><<<1, 32>>>(d_tmap, d_alt, d_out);
  else k_tmap_proxy<2><<<1, 32>>>(d_tmap, d_alt, d_out);
  CHECK_CUDA(cudaDeviceSynchronize());
  printf("TMAP_PROXY mode=%d done\n", mode);
  CHECK_CUDA(cudaFree(d_tmap));
  CHECK_CUDA(cudaFree(d_buf));
  CHECK_CUDA(cudaFree(d_alt));
  CHECK_CUDA(cudaFree(d_out));
  return 0;
}
#endif

// E2E test for check-mode general 1-byte-resolution SMEM RAW/WAR/WAW race detection.
// Positive modes (0, 1, 2, 6): 0 WGEMU-VIOLATION lines.
// Negative modes: 3 -> smem-raw-race, 4 -> smem-waw-race, 5 -> smem-war-race.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__device__ __forceinline__ uint32_t smem_u32_ptr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

template <int MODE>
__global__ void k_smem_race(uint32_t* out, uint32_t seed) {
  __shared__ uint32_t data[64];
  __shared__ uint8_t bytes[128];
  __shared__ uint64_t mbar;
  __shared__ uint32_t flag;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  if (tid == 0u) {
    uint32_t f_addr = smem_u32_ptr(&flag);
    asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(f_addr), "r"(0u) : "memory");
    if (MODE == 6) {
      uint32_t mb_addr = smem_u32_ptr(&mbar);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(mb_addr) : "memory");
    }
  }
  __syncthreads();

  if (MODE == 0) {
    // Positive: bar.sync ordered RAW + WAR + WAW across warps
    if (tid == 0u) data[0] = seed + 0x1234u;
    __syncthreads();
    uint32_t v = 0u;
    if (tid == 32u) v = data[0];
    __syncthreads();
    if (tid == 32u) data[0] = v + 1u;
    __syncthreads();
    if (tid == 0u) out[0] = data[0];
  } else if (MODE == 1) {
    // Positive: intra-warp __syncwarp ordered RAW + WAR + WAW
    if (warp == 0u) {
      if (lane == 0u) data[1] = seed + 0x5678u;
      __syncwarp();
      uint32_t v = 0u;
      if (lane == 1u) v = data[1];
      __syncwarp();
      if (lane == 1u) data[1] = v + 2u;
      __syncwarp();
      if (lane == 0u) out[0] = data[1];
    }
  } else if (MODE == 2) {
    // Positive: disjoint byte writes/reads with NO barrier (1-byte resolution proof)
    bytes[tid] = static_cast<uint8_t>((tid + seed + 3u) & 0xFFu);
    uint8_t v = bytes[tid];
    bytes[tid] = static_cast<uint8_t>(v + 1u);
    if (tid == 7u) out[0] = bytes[7];
  } else if (MODE == 3) {
    // Negative: cross-warp RAW without barrier (ordered via acquire/release flag only)
    uint32_t f_addr = smem_u32_ptr(&flag);
    uint32_t d_addr = smem_u32_ptr(&data[2]);
    if (tid == 0u) {
      uint32_t val = seed + 0xAAu;
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(d_addr), "r"(val) : "memory");
      asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(f_addr), "r"(1u) : "memory");
    } else if (tid == 32u) {
      uint32_t r = 0u;
      while (r == 0u) {
        asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(f_addr) : "memory");
      }
      uint32_t v = 0u;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(d_addr) : "memory");
      out[0] = v;
    }
  } else if (MODE == 4) {
    // Negative: cross-warp WAW on same byte without barrier
    uint32_t d_addr = smem_u32_ptr(&data[3]);
    if (tid == 0u) {
      uint32_t v = seed + 1u;
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(d_addr), "r"(v) : "memory");
    } else if (tid == 32u) {
      uint32_t v = seed + 2u;
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(d_addr), "r"(v) : "memory");
    }
    __syncthreads();
    if (tid == 0u) out[0] = data[3];
  } else if (MODE == 5) {
    // Negative: cross-warp WAR without barrier
    if (tid == 0u) data[4] = seed + 0x55u;
    __syncthreads();
    uint32_t f_addr = smem_u32_ptr(&flag);
    uint32_t d_addr = smem_u32_ptr(&data[4]);
    if (tid == 0u) {
      uint32_t v = 0u;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(d_addr) : "memory");
      out[0] = v;
      asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(f_addr), "r"(1u) : "memory");
    } else if (tid == 32u) {
      uint32_t r = 0u;
      while (r == 0u) {
        asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(r) : "r"(f_addr) : "memory");
      }
      uint32_t nv = seed + 0x99u;
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(d_addr), "r"(nv) : "memory");
    }
  } else if (MODE == 6) {
    // Positive: asymmetric mbarrier wait followed by full-CTA __syncthreads() join
    uint32_t mb_addr = smem_u32_ptr(&mbar);
    if (tid == 0u) {
      data[5] = seed + 0x777u;
      uint64_t state;
      asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(state) : "r"(mb_addr)
                   : "memory");
    } else if (tid == 32u) {
      uint32_t ok = 0u;
      while (!ok) {
        asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;\n\t"
            "selp.u32 %0, 1, 0, p;\n\t"
            "}"
            : "=r"(ok)
            : "r"(mb_addr)
            : "memory");
      }
      data[6] = data[5] + 1u;  // Warp 1 is now at higher epoch than Warp 0!
    }
    __syncthreads();  // Must join Warp 1's higher epoch into Warp 0!
    if (tid == 0u) {
      out[0] = data[6];
    }
  } else if (MODE == 7) {
    // Negative: intra-warp RAW without __syncwarp()
    uint32_t d_addr = smem_u32_ptr(&data[7]);
    if (warp == 0u) {
      if (lane == 0u) {
        uint32_t v = seed + 0x33u;
        asm volatile("st.shared.u32 [%0], %1;" ::"r"(d_addr), "r"(v) : "memory");
      }
      if (lane == 1u) {
        uint32_t v = 0u;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(d_addr) : "memory");
        out[0] = v;
      }
    }
  }
}

int main(int argc, char** argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;
  uint32_t seed = argc > 2 ? (uint32_t)atoi(argv[2]) : 0u;
  uint32_t* d_out = nullptr;
  cudaMalloc(&d_out, sizeof(uint32_t));
  cudaMemset(d_out, 0, sizeof(uint32_t));
  switch (mode) {
    case 0: k_smem_race<0><<<1, 64>>>(d_out, seed); break;
    case 1: k_smem_race<1><<<1, 64>>>(d_out, seed); break;
    case 2: k_smem_race<2><<<1, 64>>>(d_out, seed); break;
    case 3: k_smem_race<3><<<1, 64>>>(d_out, seed); break;
    case 4: k_smem_race<4><<<1, 64>>>(d_out, seed); break;
    case 5: k_smem_race<5><<<1, 64>>>(d_out, seed); break;
    case 6: k_smem_race<6><<<1, 64>>>(d_out, seed); break;
    case 7: k_smem_race<7><<<1, 64>>>(d_out, seed); break;
    default: fprintf(stderr, "bad mode %d\n", mode); return 2;
  }
  cudaError_t e = cudaDeviceSynchronize();
  uint32_t h = 0;
  cudaMemcpy(&h, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost);
  cudaFree(d_out);
  printf("MODE=%d rc=%d out=0x%x\n", mode, (int)e, h);
  return e == cudaSuccess ? 0 : 1;
}

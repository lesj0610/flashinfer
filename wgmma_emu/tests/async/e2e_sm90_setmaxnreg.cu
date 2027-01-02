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

__global__ __launch_bounds__(384, 2) void k_setmaxnreg_ok(uint32_t* out) {
  uint32_t wg = threadIdx.x >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
  }
  __syncthreads();
  if (wg == 1 || wg == 2) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 96;" ::: "memory");
  }
  if (threadIdx.x == 0) out[0] = 0x12345678u;
}

__global__ __launch_bounds__(384, 2) void k_setmaxnreg_bad(uint32_t* out) {
  uint32_t wg = threadIdx.x >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
  }
  __syncthreads();
  if (wg == 1 || wg == 2) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;" ::: "memory");
  }
  if (threadIdx.x == 0) out[0] = 0xDEAD0001u;
}

int main(int argc, char** argv) {
  int mode = argc > 1 ? atoi(argv[1]) : 0;  // 0 = ok, 1 = bad (pool exceeded)
  uint32_t* d_out = nullptr;
  CHECK_CUDA(cudaMalloc(&d_out, sizeof(uint32_t)));
  CHECK_CUDA(cudaMemset(d_out, 0, sizeof(uint32_t)));
  if (mode == 0) {
    k_setmaxnreg_ok<<<1, 384>>>(d_out);
  } else {
    k_setmaxnreg_bad<<<1, 384>>>(d_out);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  uint32_t h = 0;
  CHECK_CUDA(cudaMemcpy(&h, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(d_out));
  printf("mode=%d out=0x%08x\n", mode, h);
  fflush(stdout);
  return 0;
}

#ifndef VIRA_GPU_H
#define VIRA_GPU_H

#ifndef _WIN32
#include <dlfcn.h>
#endif

#include "vira_rt.h"
#include "vira_cuda_ptx.h"
#include "vira_cuda_mmvq2_ptx.h"
#include "vira_cuda_fused_ptx.h"
#include "vira_cuda_mmq_ptx.h"
#include "vira_cuda_mmqt_ptx.h"
#include "vira_cuda_attn_ptx.h"
#include "vira_cuda_attnt_ptx.h"
#include "vira_cuda_paged_ptx.h"
#if defined(_WIN32) && !defined(_WIN64)
#define VIRA_CL_API __stdcall
#else
#define VIRA_CL_API
#endif

typedef int32_t vira_cl_int;
typedef uint32_t vira_cl_uint;
typedef uint64_t vira_cl_ulong;
typedef uint64_t vira_cl_bitfield;
typedef void *vira_cl_platform_id;
typedef void *vira_cl_device_id;
typedef void *vira_cl_context;
typedef void *vira_cl_command_queue;
typedef void *vira_cl_mem;
typedef void *vira_cl_program;
typedef void *vira_cl_kernel;
typedef void *vira_cl_event;

#define VIRA_CL_SUCCESS 0
#define VIRA_CL_DEVICE_TYPE_GPU (1ULL << 2)
#define VIRA_CL_DEVICE_TYPE_ALL 0xFFFFFFFFULL

#define VIRA_CL_PLATFORM_NAME 0x0902
#define VIRA_CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define VIRA_CL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004
#define VIRA_CL_DEVICE_GLOBAL_MEM_SIZE 0x101F
#define VIRA_CL_DEVICE_NAME 0x102B
#define VIRA_CL_DEVICE_VENDOR 0x102C
#define VIRA_CL_DEVICE_HOST_UNIFIED_MEMORY 0x1035
#define VIRA_CL_PROGRAM_BUILD_LOG 0x1183

#define VIRA_CL_MEM_READ_WRITE (1ULL << 0)
#define VIRA_CL_MEM_WRITE_ONLY (1ULL << 1)
#define VIRA_CL_MEM_READ_ONLY (1ULL << 2)
#define VIRA_CL_MEM_USE_HOST_PTR (1ULL << 3)
#define VIRA_CL_MEM_ALLOC_HOST_PTR (1ULL << 4)
#define VIRA_CL_MEM_COPY_HOST_PTR (1ULL << 5)

#define VIRA_CL_MAP_READ (1ULL << 0)
#define VIRA_CL_MAP_WRITE (1ULL << 1)

typedef vira_cl_int(VIRA_CL_API *pfn_clGetPlatformIDs)(vira_cl_uint,
                                                       vira_cl_platform_id *,
                                                       vira_cl_uint *);
typedef vira_cl_int(VIRA_CL_API *pfn_clGetPlatformInfo)(vira_cl_platform_id,
                                                        vira_cl_uint, size_t,
                                                        void *, size_t *);
typedef vira_cl_int(VIRA_CL_API *pfn_clGetDeviceIDs)(vira_cl_platform_id,
                                                     vira_cl_bitfield,
                                                     vira_cl_uint,
                                                     vira_cl_device_id *,
                                                     vira_cl_uint *);
typedef vira_cl_int(VIRA_CL_API *pfn_clGetDeviceInfo)(vira_cl_device_id,
                                                      vira_cl_uint, size_t,
                                                      void *, size_t *);
typedef vira_cl_context(VIRA_CL_API *pfn_clCreateContext)(
    const void *, vira_cl_uint, const vira_cl_device_id *, void *, void *,
    vira_cl_int *);
typedef vira_cl_int(VIRA_CL_API *pfn_clReleaseContext)(vira_cl_context);
typedef vira_cl_command_queue(VIRA_CL_API *pfn_clCreateCommandQueue)(
    vira_cl_context, vira_cl_device_id, vira_cl_bitfield, vira_cl_int *);
typedef vira_cl_int(VIRA_CL_API *pfn_clReleaseCommandQueue)(
    vira_cl_command_queue);
typedef vira_cl_program(VIRA_CL_API *pfn_clCreateProgramWithSource)(
    vira_cl_context, vira_cl_uint, const char **, const size_t *,
    vira_cl_int *);
typedef vira_cl_int(VIRA_CL_API *pfn_clBuildProgram)(
    vira_cl_program, vira_cl_uint, const vira_cl_device_id *, const char *,
    void *, void *);
typedef vira_cl_int(VIRA_CL_API *pfn_clGetProgramBuildInfo)(
    vira_cl_program, vira_cl_device_id, vira_cl_uint, size_t, void *,
    size_t *);
typedef vira_cl_int(VIRA_CL_API *pfn_clReleaseProgram)(vira_cl_program);
typedef vira_cl_kernel(VIRA_CL_API *pfn_clCreateKernel)(vira_cl_program,
                                                        const char *,
                                                        vira_cl_int *);
typedef vira_cl_int(VIRA_CL_API *pfn_clReleaseKernel)(vira_cl_kernel);
typedef vira_cl_mem(VIRA_CL_API *pfn_clCreateBuffer)(vira_cl_context,
                                                     vira_cl_bitfield, size_t,
                                                     void *, vira_cl_int *);
typedef vira_cl_int(VIRA_CL_API *pfn_clReleaseMemObject)(vira_cl_mem);
typedef vira_cl_int(VIRA_CL_API *pfn_clEnqueueWriteBuffer)(
    vira_cl_command_queue, vira_cl_mem, vira_cl_uint, size_t, size_t,
    const void *, vira_cl_uint, const vira_cl_event *, vira_cl_event *);
typedef vira_cl_int(VIRA_CL_API *pfn_clEnqueueReadBuffer)(
    vira_cl_command_queue, vira_cl_mem, vira_cl_uint, size_t, size_t, void *,
    vira_cl_uint, const vira_cl_event *, vira_cl_event *);
typedef void *(VIRA_CL_API *pfn_clEnqueueMapBuffer)(
    vira_cl_command_queue, vira_cl_mem, vira_cl_uint, vira_cl_bitfield, size_t,
    size_t, vira_cl_uint, const vira_cl_event *, vira_cl_event *, vira_cl_int *);
typedef vira_cl_int(VIRA_CL_API *pfn_clEnqueueUnmapMemObject)(
    vira_cl_command_queue, vira_cl_mem, void *, vira_cl_uint,
    const vira_cl_event *, vira_cl_event *);
typedef vira_cl_int(VIRA_CL_API *pfn_clSetKernelArg)(vira_cl_kernel,
                                                     vira_cl_uint, size_t,
                                                     const void *);
typedef vira_cl_int(VIRA_CL_API *pfn_clEnqueueNDRangeKernel)(
    vira_cl_command_queue, vira_cl_kernel, vira_cl_uint, const size_t *,
    const size_t *, const size_t *, vira_cl_uint, const vira_cl_event *,
    vira_cl_event *);
typedef vira_cl_int(VIRA_CL_API *pfn_clFlush)(vira_cl_command_queue);
typedef vira_cl_int(VIRA_CL_API *pfn_clFinish)(vira_cl_command_queue);
typedef vira_cl_int(VIRA_CL_API *pfn_clWaitForEvents)(vira_cl_uint,
                                                      const vira_cl_event *);
typedef vira_cl_int(VIRA_CL_API *pfn_clReleaseEvent)(vira_cl_event);
typedef vira_cl_int(VIRA_CL_API *pfn_clEnqueueCopyBuffer)(
    vira_cl_command_queue, vira_cl_mem, vira_cl_mem, size_t, size_t, size_t,
    vira_cl_uint, const vira_cl_event *, vira_cl_event *);

#define VIRA_GPU_WEIGHT_CACHE_CAP 4096
#define VIRA_GPU_WEIGHT_PROBE_LEN 64
#define VIRA_GPU_ACT_RING_CAP 512
#define VIRA_GPU_ACT_HASH_BUCKETS 1024
#define VIRA_GPU_NUM_KERNELS 35
#define VIRA_GPU_NUM_REQUIRED_KERNELS 12
#define VIRA_GPU_UPLOAD_CHUNK_ELEMS (1u << 22)

#define VIRA_CL_ERR_NO_ROOM (-4)
#define VIRA_CL_ERR_FP16_RANGE (-5)


// ============================================================================
// ZERO-SDK NVIDIA CUDA DRIVER API DYNAMIC TYPEDEFS & SYMBOLS
// ============================================================================
typedef int vira_cu_result;
typedef int vira_cu_device;
typedef void *vira_cu_context;
typedef void *vira_cu_module;
typedef void *vira_cu_function;
typedef unsigned long long vira_cu_deviceptr;
typedef void *vira_cu_stream;

#define VIRA_CUDA_SUCCESS 0
#define VIRA_CUDA_ERROR_OUT_OF_MEMORY 2
#define VIRA_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define VIRA_CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK 1
#define VIRA_CU_DEVICE_ATTRIBUTE_WARP_SIZE 10
#define VIRA_CU_DEVICE_ATTRIBUTE_INTEGRATED 18
#define VIRA_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define VIRA_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76

typedef vira_cu_result(VIRA_CL_API *pfn_cuInit)(unsigned int);
typedef vira_cu_result(VIRA_CL_API *pfn_cuDriverGetVersion)(int *);
typedef vira_cu_result(VIRA_CL_API *pfn_cuDeviceGetCount)(int *);
typedef vira_cu_result(VIRA_CL_API *pfn_cuDeviceGet)(vira_cu_device *, int);
typedef vira_cu_result(VIRA_CL_API *pfn_cuDeviceGetName)(char *, int, vira_cu_device);
typedef vira_cu_result(VIRA_CL_API *pfn_cuDeviceTotalMem_v2)(size_t *, vira_cu_device);
typedef vira_cu_result(VIRA_CL_API *pfn_cuDeviceGetAttribute)(int *, int, vira_cu_device);
typedef vira_cu_result(VIRA_CL_API *pfn_cuCtxCreate_v2)(vira_cu_context *, unsigned int, vira_cu_device);
typedef vira_cu_result(VIRA_CL_API *pfn_cuCtxDestroy_v2)(vira_cu_context);
typedef vira_cu_result(VIRA_CL_API *pfn_cuCtxSetCurrent)(vira_cu_context);
typedef vira_cu_result(VIRA_CL_API *pfn_cuCtxSynchronize)(void);
typedef vira_cu_result(VIRA_CL_API *pfn_cuModuleLoadData)(vira_cu_module *, const void *);
typedef vira_cu_result(VIRA_CL_API *pfn_cuModuleUnload)(vira_cu_module);
typedef vira_cu_result(VIRA_CL_API *pfn_cuModuleGetFunction)(vira_cu_function *, vira_cu_module, const char *);
typedef vira_cu_result(VIRA_CL_API *pfn_cuFuncSetAttribute)(vira_cu_function, int, int);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemAlloc_v2)(vira_cu_deviceptr *, size_t);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemFree_v2)(vira_cu_deviceptr);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemcpyHtoD_v2)(vira_cu_deviceptr, const void *, size_t);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemcpyDtoH_v2)(void *, vira_cu_deviceptr, size_t);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemcpyHtoDAsync_v2)(vira_cu_deviceptr, const void *, size_t, vira_cu_stream);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemcpyDtoHAsync_v2)(void *, vira_cu_deviceptr, size_t, vira_cu_stream);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemcpyDtoD_v2)(vira_cu_deviceptr, vira_cu_deviceptr, size_t);
typedef vira_cu_result(VIRA_CL_API *pfn_cuMemcpyDtoDAsync_v2)(vira_cu_deviceptr, vira_cu_deviceptr, size_t, vira_cu_stream);
typedef vira_cu_result(VIRA_CL_API *pfn_cuStreamCreate)(vira_cu_stream *, unsigned int);
typedef vira_cu_result(VIRA_CL_API *pfn_cuStreamDestroy_v2)(vira_cu_stream);
typedef vira_cu_result(VIRA_CL_API *pfn_cuStreamSynchronize)(vira_cu_stream);
typedef vira_cu_result(VIRA_CL_API *pfn_cuLaunchKernel)(vira_cu_function,
                                                        unsigned int, unsigned int, unsigned int,
                                                        unsigned int, unsigned int, unsigned int,
                                                        unsigned int, vira_cu_stream,
                                                        void **, void **);
typedef void *vira_cu_graph;
typedef void *vira_cu_graph_exec;
typedef vira_cu_result(VIRA_CL_API *pfn_cuStreamBeginCapture)(vira_cu_stream, int);
typedef vira_cu_result(VIRA_CL_API *pfn_cuStreamEndCapture)(vira_cu_stream, vira_cu_graph *);
typedef vira_cu_result(VIRA_CL_API *pfn_cuGraphInstantiateWithFlags)(vira_cu_graph_exec *, vira_cu_graph, unsigned long long);
typedef vira_cu_result(VIRA_CL_API *pfn_cuGraphInstantiate)(vira_cu_graph_exec *, vira_cu_graph, void *, char *, size_t);
typedef vira_cu_result(VIRA_CL_API *pfn_cuGraphLaunch)(vira_cu_graph_exec, vira_cu_stream);
typedef vira_cu_result(VIRA_CL_API *pfn_cuGraphDestroy)(vira_cu_graph);
typedef vira_cu_result(VIRA_CL_API *pfn_cuGraphExecDestroy)(vira_cu_graph_exec);

typedef enum {
  VIRA_GPU_BACKEND_CPU = 0,
  VIRA_GPU_BACKEND_OPENCL = 1,
  VIRA_GPU_BACKEND_CUDA = 2,
} _vira_gpu_backend_type;

typedef enum {
  VIRA_WFMT_F32 = 0,
  VIRA_WFMT_F16 = 1,
  VIRA_WFMT_Q4_0 = 2,
  VIRA_WFMT_Q4_1 = 3,
  VIRA_WFMT_Q5_0 = 6,
  VIRA_WFMT_Q5_1 = 7,
  VIRA_WFMT_Q8_0 = 8,
  VIRA_WFMT_Q4_K = 12,
  VIRA_WFMT_Q5_K = 13,
  VIRA_WFMT_Q6_K = 14,
} _vira_gpu_wfmt;

typedef struct {
  const vira_f32 *host_ptr;
  size_t elems;
  size_t bytes;
  vira_cl_mem dev_buf;
  vira_cu_deviceptr cu_buf;
  uint64_t last_used;
  _vira_gpu_wfmt fmt;
  bool uncacheable;
  bool resident; // placed MoE expert tensor: never evicted (vira_gpu_moe_layer)
} _vira_gpu_cache_entry;

typedef struct {
  const vira_f32 *host_ptr;
  size_t bytes;
  uint64_t epoch;
  vira_cl_mem dev_buf;
  vira_cu_deviceptr cu_buf;
  size_t buf_cap;
  vira_cu_deviceptr cu_q8_buf;
  size_t q8_buf_cap;
  size_t q8_bytes;
  uint64_t q8_epoch;
  uint64_t last_used;
  int16_t hash_next_plus1;
  uint16_t hash_bucket_plus1;
  bool dev_dirty;
  bool persistent;
} _vira_gpu_act_entry;

typedef struct {
  volatile int32_t initialized;
  bool available;
  bool enabled;
  bool unified_mem;
  bool has_tensor_cores;
  bool has_dp4a;
  char cuda_fail[384]; // why CUDA setup failed (empty if it was not tried or succeeded)
  int cuda_devices;    // CUDA devices the driver reported (0 if none / no driver)
  int compute_capability_major;
  int compute_capability_minor;
  bool vram_saturated;
  volatile bool simulate_oom;
  _vira_gpu_backend_type active_backend;
  char requested_backend[64];
  char requested_device[256];
  char device_name[256];
  char backend_name[64];
  int64_t vram_bytes;
  int64_t vram_budget_bytes;
  volatile int64_t allocated_bytes;
  volatile int64_t oom_fallbacks;
  int32_t compute_units;
  size_t max_wg_size;
  int32_t warp_size;
  int32_t rows_per_wg;
  int32_t wg_size;
  int32_t tile_dim;
  uint64_t access_clock;
  volatile uint64_t act_epoch;
  volatile int32_t dev_dirty_count;
  uint8_t ptr_bloom[4096];
  pthread_mutex_t lock;

  // OpenCL Driver API & handles
  void *lib_handle;
  pfn_clGetPlatformIDs clGetPlatformIDs;
  pfn_clGetPlatformInfo clGetPlatformInfo;
  pfn_clGetDeviceIDs clGetDeviceIDs;
  pfn_clGetDeviceInfo clGetDeviceInfo;
  pfn_clCreateContext clCreateContext;
  pfn_clReleaseContext clReleaseContext;
  pfn_clCreateCommandQueue clCreateCommandQueue;
  pfn_clReleaseCommandQueue clReleaseCommandQueue;
  pfn_clCreateProgramWithSource clCreateProgramWithSource;
  pfn_clBuildProgram clBuildProgram;
  pfn_clGetProgramBuildInfo clGetProgramBuildInfo;
  pfn_clReleaseProgram clReleaseProgram;
  pfn_clCreateKernel clCreateKernel;
  pfn_clReleaseKernel clReleaseKernel;
  pfn_clCreateBuffer clCreateBuffer;
  pfn_clReleaseMemObject clReleaseMemObject;
  pfn_clEnqueueWriteBuffer clEnqueueWriteBuffer;
  pfn_clEnqueueReadBuffer clEnqueueReadBuffer;
  pfn_clEnqueueCopyBuffer clEnqueueCopyBuffer;
  pfn_clEnqueueMapBuffer clEnqueueMapBuffer;
  pfn_clEnqueueUnmapMemObject clEnqueueUnmapMemObject;
  pfn_clSetKernelArg clSetKernelArg;
  pfn_clEnqueueNDRangeKernel clEnqueueNDRangeKernel;
  pfn_clFlush clFlush;
  pfn_clFinish clFinish;
  pfn_clWaitForEvents clWaitForEvents;
  pfn_clReleaseEvent clReleaseEvent;

  vira_cl_device_id device;
  vira_cl_context context;
  vira_cl_command_queue queue;
  vira_cl_command_queue xfer_queue;
  vira_cl_program program;

  // OpenCL Compute kernels
  vira_cl_kernel kernel_gemv_q4_0;
  vira_cl_kernel kernel_gemv_q4_1;
  vira_cl_kernel kernel_gemv_q5_0;
  vira_cl_kernel kernel_gemv_q5_1;
  vira_cl_kernel kernel_gemv_q8_0;
  vira_cl_kernel kernel_gemv_q4_k;
  vira_cl_kernel kernel_gemv_q5_k;
  vira_cl_kernel kernel_gemv_q6_k;
  vira_cl_kernel kernel_gemv_vec8;
  vira_cl_kernel kernel_gemv_vec4;
  vira_cl_kernel kernel_gemv_scalar;
  vira_cl_kernel kernel_linear_tiled_h;
  vira_cl_kernel kernel_linear_tiled_f32;
  vira_cl_kernel kernel_matmul_tiled;
  vira_cl_kernel kernel_rmsnorm;
  vira_cl_kernel kernel_rope;
  vira_cl_kernel kernel_softmax;
  vira_cl_kernel kernel_silu;
  vira_cl_kernel kernel_add;
  vira_cl_kernel kernel_elemwise_mul;
  vira_cl_kernel kernel_scale;
  vira_cl_kernel kernel_gqa_attention;
  vira_cl_kernel kernel_argmax_partial;
  vira_cl_kernel kernel_gemm_q4_0;
  vira_cl_kernel kernel_gemm_q4_1;
  vira_cl_kernel kernel_gemm_q5_0;
  vira_cl_kernel kernel_gemm_q5_1;
  vira_cl_kernel kernel_gemm_q8_0;
  vira_cl_kernel kernel_gemm_q4_k;
  vira_cl_kernel kernel_gemm_q5_k;
  vira_cl_kernel kernel_gemm_q6_k;
  vira_cl_kernel kernel_rope_seq;
  vira_cl_kernel kernel_gqa_prefill;
  vira_cl_kernel kernel_rope_norm;
  vira_cl_kernel kernel_rope_seq_norm;

  // NVIDIA CUDA Driver API & handles
  void *cuda_lib_handle;
  pfn_cuInit cuInit;
  pfn_cuDriverGetVersion cuDriverGetVersion;
  pfn_cuDeviceGetCount cuDeviceGetCount;
  pfn_cuDeviceGet cuDeviceGet;
  pfn_cuDeviceGetName cuDeviceGetName;
  pfn_cuDeviceTotalMem_v2 cuDeviceTotalMem;
  pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
  pfn_cuCtxCreate_v2 cuCtxCreate;
  pfn_cuCtxDestroy_v2 cuCtxDestroy;
  pfn_cuCtxSetCurrent cuCtxSetCurrent;
  pfn_cuCtxSynchronize cuCtxSynchronize;
  pfn_cuModuleLoadData cuModuleLoadData;
  pfn_cuModuleUnload cuModuleUnload;
  pfn_cuModuleGetFunction cuModuleGetFunction;
  pfn_cuFuncSetAttribute cuFuncSetAttribute; // optional
  pfn_cuMemAlloc_v2 cuMemAlloc;
  pfn_cuMemFree_v2 cuMemFree;
  pfn_cuMemcpyHtoD_v2 cuMemcpyHtoD;
  pfn_cuMemcpyDtoH_v2 cuMemcpyDtoH;
  pfn_cuMemcpyHtoDAsync_v2 cuMemcpyHtoDAsync;
  pfn_cuMemcpyDtoHAsync_v2 cuMemcpyDtoHAsync;
  pfn_cuMemcpyDtoD_v2 cuMemcpyDtoD;
  pfn_cuMemcpyDtoDAsync_v2 cuMemcpyDtoDAsync;
  pfn_cuStreamCreate cuStreamCreate;
  pfn_cuStreamDestroy_v2 cuStreamDestroy;
  pfn_cuStreamSynchronize cuStreamSynchronize;
  pfn_cuLaunchKernel cuLaunchKernel;
  pfn_cuStreamBeginCapture cuStreamBeginCapture;
  pfn_cuStreamEndCapture cuStreamEndCapture;
  pfn_cuGraphInstantiateWithFlags cuGraphInstantiateWithFlags;
  pfn_cuGraphInstantiate cuGraphInstantiate;
  pfn_cuGraphLaunch cuGraphLaunch;
  pfn_cuGraphDestroy cuGraphDestroy;
  pfn_cuGraphExecDestroy cuGraphExecDestroy;

  vira_cu_device cu_device;
  vira_cu_context cu_context;
  uint64_t cu_ctx_gen;
  vira_cu_stream cu_stream;
  vira_cu_module cu_module;
  vira_cu_module cu_wmma_module;
  vira_cu_module cu_dp4a_module;
  vira_cu_module cu_mmvq2_module; // runtime/cuda/mmvq2.cu
  vira_cu_module cu_fused_module; // runtime/cuda/fused.cu
  vira_cu_module cu_attn_module;  // runtime/cuda/attn.cu: FP16 KV cache (vira_gpu_kv_f16)
  vira_cu_function cu_k_kv_store, cu_k_kv_store_dpos, cu_k_kv_load, cu_k_kv_zero, cu_k_attn_f16kv, cu_k_attn_f16kv_dpos;
  vira_cu_function cu_k_rope_dpos, cu_k_rope_norm_dpos;
  vira_cu_deviceptr cu_graph_pos; // 4-byte int32 pos on device for CUDA Graph decode replay
  vira_cu_graph_exec cu_graph_exec;
  uint64_t cu_graph_key, cu_graph_warmup_key, cu_graph_failed_key;
  vira_cu_deviceptr cu_graph_in_buf, cu_graph_out_buf;
  size_t cu_graph_in_bytes, cu_graph_out_bytes;
  bool cu_graph_ready, cu_graph_capturing, cu_graph_aborted;
  vira_cu_function cu_k_attn_tile; // prompt rows (M > 4): 16 rows per block share each K/V tile
  vira_cu_module cu_attnt_module;  // runtime/cuda/attnt.cu: prompt attention on tensor cores (sm_75+)
  vira_cu_function cu_k_attn_fa64, cu_k_attn_fa128; // VIRA_GPU_FA=0 disables
  vira_cu_module cu_mmq_module;   // runtime/cuda/mmq.cu: prompt-size products (M > 4); VIRA_GPU_MMQ=0 disables
  vira_cu_function cu_k_mmq[8];   // q4_0 q4_1 q5_0 q5_1 q8_0 q4_k q5_k q6_k
  vira_cu_module cu_mmqt_module;  // runtime/cuda/mmqt.cu: the same on int8 tensor cores (sm_75+); VIRA_GPU_MMQ=1 keeps dp4a
  vira_cu_function cu_k_mmqt[8];
  vira_cu_function cu_k_quantize_x4; // mmqt.cu: Q8_1 in the x4 layout the mmqt kernels read
  vira_cu_function cu_k_mmqb128[8];  // mmqt.cu: big tile, 128 weight rows x 128 activation rows
  vira_cu_function cu_k_mmqb64[8];   // the same with 64 activation rows
  vira_cu_function cu_k_mmqg128[8];  // mmqt.cu: gate + up + SwiGLU in one launch (gpu_linear_swiglu)
  bool mmqb_bad;                     // a big-tile kernel disagreed in the self-test
  vira_cu_function cu_k_rmsnorm_q8_1; // rmsnorm + Q8_1 copy for decode; VIRA_GPU_FUSE=0 disables
  vira_cu_function cu_k_moe_act;      // MoE expert activation (runtime/cuda/fused.cu)
  vira_cu_function cu_k_silu_mul;     // fused.cu: silu(g) * u in one launch (gpu_silu_mul)
  vira_cu_function cu_k_rmsnorm_x4;   // fused.cu: prompt-row RMSNorm + the x4 copy for mmqt
  vira_cu_function cu_k_moe_sum;      // MoE weighted sum of the pairs (runtime/cuda/fused.cu)
  vira_cu_function cu_k_relu_sqr;     // fused.cu: max(x, 0)^2 in place (Nemotron-H MLP)
  vira_cu_function cu_k_mamba2_conv;  // fused.cu: Mamba-2 causal 1D depthwise conv + SiLU
  vira_cu_function cu_k_mamba2_ssm;   // fused.cu: Mamba-2 SSM scan + D skip + z gate
  vira_cu_function cu_k_mamba2_norm;  // fused.cu: Mamba-2 grouped RMSNorm
  vira_cu_deviceptr cu_m2_scratch;    // scratch buffer for xbc_act [M, d_conv_ch]
  size_t cu_m2_scratch_cap;
  vira_cu_function cu_k_mla_kv_store; // fused.cu: DeepSeek MLA cache RMSNorm + YaRN RoPE
  vira_cu_function cu_k_mla_q_split;  // fused.cu: DeepSeek MLA Q split + YaRN RoPE
  vira_cu_function cu_k_mla_proj_f32; // fused.cu: DeepSeek MLA F32 per-head batched GEMV
  vira_cu_function cu_k_mla_attn;     // fused.cu: DeepSeek MLA online-softmax latent attention
  vira_cu_function cu_k_mla_hmd_to_mhd; // fused.cu: transpose [nh, M, D] -> [M, nh, D]
  vira_cu_deviceptr cu_mla_scratch;
  size_t cu_mla_scratch_cap;
  vira_cu_module cu_paged_module;       // runtime/cuda/paged.cu: PagedAttention, Paged MLA & ragged batching
  vira_cu_function cu_k_paged_rope_write, cu_k_paged_copy_block, cu_k_paged_gather_rows, cu_k_paged_attn;
  vira_cu_function cu_k_paged_mla_kv_store, cu_k_paged_mla_q_split, cu_k_paged_mla_attn;
  vira_cu_deviceptr cu_paged_scratch;
  size_t cu_paged_scratch_cap;
  size_t cu_paged_off_pos, cu_paged_off_slot, cu_paged_off_seq, cu_paged_off_maxkv, cu_paged_off_bt, cu_paged_off_rows;
  int32_t cu_paged_T, cu_paged_B, cu_paged_max_blocks;
  vira_cu_function cu_k_mmvq_id[8];   // MoE pair kernels q4_0 q4_1 q5_0 q5_1 q8_0 q4_k q5_k q6_k (mmvq2.cu)
  vira_cu_function cu_k_mmvqb[8];     // 2..4 activation rows, weights read once (mmvq2.cu); VIRA_GPU_MMVQB=0 off
  vira_cu_deviceptr moe_scratch;      // vira_gpu_moe_layer buffers
  size_t moe_scratch_cap;
  int64_t moe_budget;                 // bytes of expert tensors to keep on the GPU; -1 = not planned yet
  int64_t moe_placed;

  // CUDA Compute kernels
  vira_cu_function cu_k_gemv_q4_0;
  vira_cu_function cu_k_gemv_q4_1;
  vira_cu_function cu_k_gemv_q5_0;
  vira_cu_function cu_k_gemv_q5_1;
  vira_cu_function cu_k_gemv_q8_0;
  vira_cu_function cu_k_gemv_q4_k;
  vira_cu_function cu_k_gemv_q5_k;
  vira_cu_function cu_k_gemv_q6_k;
  vira_cu_function cu_k_gemv_vec8;
  vira_cu_function cu_k_gemv_vec4;
  vira_cu_function cu_k_gemv_scalar;
  vira_cu_function cu_k_linear_tiled_h;
  vira_cu_function cu_k_linear_tiled_f32;
  vira_cu_function cu_k_wmma_linear_h;
  vira_cu_function cu_k_matmul_tiled;
  vira_cu_function cu_k_wmma_matmul;
  vira_cu_function cu_k_wmma_gemm_q4_0;
  vira_cu_function cu_k_wmma_gemm_q4_1;
  vira_cu_function cu_k_wmma_gemm_q5_0;
  vira_cu_function cu_k_wmma_gemm_q5_1;
  vira_cu_function cu_k_wmma_gemm_q8_0;
  vira_cu_function cu_k_wmma_gemm_q4_k;
  vira_cu_function cu_k_wmma_gemm_q5_k;
  vira_cu_function cu_k_wmma_gemm_q6_k;
  vira_cu_function cu_k_rmsnorm;
  vira_cu_function cu_k_rope;
  vira_cu_function cu_k_softmax;
  vira_cu_function cu_k_silu;
  vira_cu_function cu_k_add;
  vira_cu_function cu_k_elemwise_mul;
  vira_cu_function cu_k_scale;
  vira_cu_function cu_k_gqa_attention;
  vira_cu_function cu_k_argmax_partial;
  vira_cu_function cu_k_gemm_q4_0;
  vira_cu_function cu_k_gemm_q4_1;
  vira_cu_function cu_k_gemm_q5_0;
  vira_cu_function cu_k_gemm_q5_1;
  vira_cu_function cu_k_gemm_q8_0;
  vira_cu_function cu_k_gemm_q4_k;
  vira_cu_function cu_k_gemm_q5_k;
  vira_cu_function cu_k_gemm_q6_k;
  vira_cu_function cu_k_quantize_q8_1;
  vira_cu_function cu_k_mmvq_q4_0;
  vira_cu_function cu_k_mmvq_q4_1;
  vira_cu_function cu_k_mmvq_q5_0;
  vira_cu_function cu_k_mmvq_q5_1;
  vira_cu_function cu_k_mmvq_q8_0;
  vira_cu_function cu_k_mmvq2_q8_0; // runtime/cuda/mmvq2.cu; VIRA_GPU_MMVQ=old disables
  vira_cu_function cu_k_mmvq2w_q4_0, cu_k_mmvq2w_q4_1, cu_k_mmvq2w_q5_0, cu_k_mmvq2w_q5_1;
  vira_cu_function cu_k_mmvq2w_q4_k, cu_k_mmvq2w_q5_k, cu_k_mmvq2w_q6_k; // warp per row, other formats
  bool mmvq2_two; // default: two rows per warp for the formats other than Q8_0; VIRA_GPU_MMVQ=w1: one
  int mmvq2_rows; // rows per warp for those formats: 2 (default), 1 (w1) or 4 (w4)
  bool mmvq2_warp;                  // default: one warp per row, 4 rows per block; VIRA_GPU_MMVQ=row: 128 threads per row
  vira_cu_function cu_k_mmvq_q4_k;
  vira_cu_function cu_k_mmvq_q5_k;
  vira_cu_function cu_k_mmvq_q6_k;
  vira_cu_function cu_k_rope_seq;
  vira_cu_function cu_k_gqa_prefill;
  vira_cu_function cu_k_rope_norm;
  vira_cu_function cu_k_rope_seq_norm;

  // Argmax scratch buffers
  vira_cl_mem cl_argmax_vals;
  vira_cl_mem cl_argmax_idxs;
  vira_cu_deviceptr cu_argmax_vals;
  vira_cu_deviceptr cu_argmax_idxs;
  float *argmax_host_vals;
  int32_t *argmax_host_idxs;
  int32_t argmax_cap;

  // Activation Residency Ring & O(1) Host-Pointer Hash Index
  int16_t act_buckets[VIRA_GPU_ACT_HASH_BUCKETS];
  _vira_gpu_act_entry act_ring[VIRA_GPU_ACT_RING_CAP];

  // Persistent weight cache
  _vira_gpu_cache_entry weight_cache[VIRA_GPU_WEIGHT_CACHE_CAP];
} _vira_gpu_state;

static __thread vira_cu_context _vira_tls_cu_ctx = NULL;
static __thread uint64_t _vira_tls_cu_ctx_gen = 0;

static _vira_gpu_state _vira_gpu = {
    .initialized = 0,
    .available = false,
    .enabled = true,
    .unified_mem = false,
    .has_tensor_cores = false,
    .has_dp4a = false,
    .compute_capability_major = 0,
    .compute_capability_minor = 0,
    .vram_saturated = false,
    .simulate_oom = false,
    .active_backend = VIRA_GPU_BACKEND_CPU,
    .requested_backend = {0},
    .requested_device = {0},
    .device_name = "Multi-Threaded CPU SIMD Fallback",
    .backend_name = "CPU-SIMD",
    .vram_bytes = 0,
    .vram_budget_bytes = 0,
    .allocated_bytes = 0,
    .oom_fallbacks = 0,
    .compute_units = 0,
    .max_wg_size = 256,
    .warp_size = 32,
    .rows_per_wg = 8,
    .wg_size = 256,
    .tile_dim = 16,
    .access_clock = 0,
    .act_epoch = 1,
    .dev_dirty_count = 0,
    .ptr_bloom = {0},
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .lib_handle = NULL,
    .cuda_lib_handle = NULL,
};

static inline void vira_gpu_init(void);
static inline void vira_gpu_sync(void);
static inline void vira_gpu_wait(void);
static inline void vira_gpu_shutdown(void);
static inline void _vira_gpu_evict_all_locked(void);
static inline void _vira_gpu_evict_ptr_locked(const vira_f32 *host_ptr);
static inline bool _vira_gpu_kv_sync_host(const vira_f32 *ptr);
static inline void _vira_gpu_kv_host_newer_locked(const vira_f32 *ptr);
static inline void _vira_gpu_kv_sync_all_locked(void);
static inline void _vira_gpu_kv_reset_locked(void);
static inline void _vira_gpu_evict_weight_ptr_locked(const vira_f32 *host_ptr);
static inline void _vira_gpu_evict_lru_bytes_locked(size_t needed_bytes);
static inline void _vira_gpu_invalidate_activations(const void *arena_ptr);
static inline bool _vira_gpu_is_ptr_dirty(const vira_f32 *ptr);
static inline void _vira_gpu_sync_host(const vira_f32 *ptr);
static inline void _vira_gpu_clone_quant(const vira_f32 *dst_ptr,
                                         const vira_f32 *src_ptr);
static inline vira_tensor_f32 vira_gpu_rmsnorm(vira_arena *opt_arena,
                                               vira_tensor_f32 x,
                                               vira_tensor_f32 weight,
                                               float eps);
static inline vira_tensor_f32 vira_gpu_rope(vira_arena *opt_arena,
                                            vira_tensor_f32 q, int64_t pos,
                                            float freq_base);
static inline vira_tensor_f32 vira_gpu_rope_norm(vira_arena *opt_arena,
                                                 vira_tensor_f32 q, int64_t pos,
                                                 float freq_base);
static inline vira_tensor_f32 vira_gpu_rope_seq(vira_arena *opt_arena,
                                                vira_tensor_f32 q,
                                                int64_t start_pos,
                                                int32_t n_heads,
                                                float freq_base);
static inline vira_tensor_f32 vira_gpu_rope_seq_norm(vira_arena *opt_arena,
                                                     vira_tensor_f32 q,
                                                     int64_t start_pos,
                                                     int32_t n_heads,
                                                     float freq_base);
static inline vira_tensor_f32 vira_gpu_softmax(vira_arena *opt_arena,
                                               vira_tensor_f32 logits);
static inline vira_tensor_f32 vira_gpu_silu(vira_arena *opt_arena,
                                            vira_tensor_f32 x);
static inline vira_tensor_f32 vira_gpu_add(vira_arena *opt_arena,
                                           vira_tensor_f32 a,
                                           vira_tensor_f32 b);
static inline vira_tensor_f32 vira_gpu_elemwise_mul(vira_arena *opt_arena,
                                                    vira_tensor_f32 a,
                                                    vira_tensor_f32 b);
static inline vira_tensor_f32 vira_gpu_scale(vira_arena *opt_arena,
                                             vira_tensor_f32 t,
                                             vira_f32 scale);
static inline vira_tensor_f32 vira_gpu_gqa_attention(
    vira_arena *opt_arena, vira_tensor_f32 q_heads, vira_tensor_f32 k_cache,
    vira_tensor_f32 v_cache, int64_t kv_pos, float scale);
static inline vira_tensor_f32 vira_gpu_gqa_prefill(
    vira_arena *opt_arena, vira_tensor_f32 q_seq, vira_tensor_f32 k_cache,
    vira_tensor_f32 v_cache, int64_t start_pos, int32_t seq_len,
    int32_t n_heads, float scale);
static inline bool _vira_gpu_copy_row(vira_tensor_f32 dst, int32_t dst_row,
                                      vira_tensor_f32 src);
static inline bool _vira_gpu_copy_rows(vira_tensor_f32 dst,
                                       int32_t dst_row_start,
                                       vira_tensor_f32 src);
static inline bool _vira_gpu_slice_rows(vira_arena *opt_arena,
                                        vira_tensor_f32 src,
                                        int32_t start_row, int32_t end_row,
                                        vira_tensor_f32 *out_tensor);
static inline int64_t _vira_gpu_argmax_f32(vira_tensor_f32 logits);
static const char *_vira_opencl_kernel_src =
    "#ifndef WARP_SIZE\n"
    "#define WARP_SIZE 32\n"
    "#endif\n"
    "#ifndef ROWS_PER_WG\n"
    "#define ROWS_PER_WG 8\n"
    "#endif\n"
    "#ifndef WG_SIZE\n"
    "#define WG_SIZE (WARP_SIZE * ROWS_PER_WG)\n"
    "#endif\n"
    "#ifndef TILE_DIM\n"
    "#define TILE_DIM 16\n"
    "#endif\n"
    "#define VIRA_GQA_REGS ((256 + WARP_SIZE - 1) / WARP_SIZE)\n"
    "#define VIRA_PREFILL_H_TILE ((ROWS_PER_WG >= 2) ? 2 : 1)\n"
    "#define VIRA_PREFILL_Q_TILE (ROWS_PER_WG / VIRA_PREFILL_H_TILE)\n"
    "\n"
    "// 1. Native GGUF Q4_0 Multi-Row Warp GEMV (18 bytes per 32 weights)\n"
    "__kernel void vira_cl_gemv_q4_0(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_blocks_k * 32;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 18ULL;\n"
    "    for (int b = lane; b < num_blocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 18ULL;\n"
    "      const float scale = vload_half(0, (__global const half*)blk);\n"
    "      __global const uchar* qs = blk + 2;\n"
    "      __global const float* xb = x_row + (size_t)b * 32ULL;\n"
    "      float bsum = 0.0f;\n"
    "      #pragma unroll 4\n"
    "      for (int j = 0; j < 16; ++j) {\n"
    "        const uchar byte = qs[j];\n"
    "        const float v0 = (float)((int)(byte & 0x0Fu) - 8);\n"
    "        const float v1 = (float)((int)(byte >> 4) - 8);\n"
    "        bsum = fma(xb[j],      v0, bsum);\n"
    "        bsum = fma(xb[j + 16], v1, bsum);\n"
    "      }\n"
    "      sum = fma(scale, bsum, sum);\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 2. Native GGUF Q4_1 Multi-Row Warp GEMV (20 bytes per 32 weights)\n"
    "__kernel void vira_cl_gemv_q4_1(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_blocks_k * 32;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 20ULL;\n"
    "    for (int b = lane; b < num_blocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 20ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const float m_val = vload_half(1, (__global const half*)blk);\n"
    "      __global const uchar* qs = blk + 4;\n"
    "      __global const float* xb = x_row + (size_t)b * 32ULL;\n"
    "      float bsum = 0.0f;\n"
    "      float xsum = 0.0f;\n"
    "      #pragma unroll 4\n"
    "      for (int j = 0; j < 16; ++j) {\n"
    "        const uchar byte = qs[j];\n"
    "        const float v0 = (float)(byte & 0x0Fu);\n"
    "        const float v1 = (float)(byte >> 4);\n"
    "        bsum = fma(xb[j],      v0, bsum);\n"
    "        bsum = fma(xb[j + 16], v1, bsum);\n"
    "        xsum += xb[j] + xb[j + 16];\n"
    "      }\n"
    "      sum = fma(d, bsum, fma(m_val, xsum, sum));\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 3. Native GGUF Q5_0 Multi-Row Warp GEMV (22 bytes per 32 weights)\n"
    "__kernel void vira_cl_gemv_q5_0(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_blocks_k * 32;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 22ULL;\n"
    "    for (int b = lane; b < num_blocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 22ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);\n"
    "      __global const uchar* qs = blk + 6;\n"
    "      __global const float* xb = x_row + (size_t)b * 32ULL;\n"
    "      float bsum = 0.0f;\n"
    "      #pragma unroll 4\n"
    "      for (int j = 0; j < 16; ++j) {\n"
    "        const uchar byte = qs[j];\n"
    "        const float v0 = (float)((int)((byte & 0x0Fu) | (((qh >> j) & 1u) << 4)) - 16);\n"
    "        const float v1 = (float)((int)((byte >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16);\n"
    "        bsum = fma(xb[j],      v0, bsum);\n"
    "        bsum = fma(xb[j + 16], v1, bsum);\n"
    "      }\n"
    "      sum = fma(d, bsum, sum);\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 4. Native GGUF Q5_1 Multi-Row Warp GEMV (24 bytes per 32 weights)\n"
    "__kernel void vira_cl_gemv_q5_1(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_blocks_k * 32;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 24ULL;\n"
    "    for (int b = lane; b < num_blocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 24ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const float m_val = vload_half(1, (__global const half*)blk);\n"
    "      const uint qh = (uint)blk[4] | ((uint)blk[5] << 8) | ((uint)blk[6] << 16) | ((uint)blk[7] << 24);\n"
    "      __global const uchar* qs = blk + 8;\n"
    "      __global const float* xb = x_row + (size_t)b * 32ULL;\n"
    "      float bsum = 0.0f;\n"
    "      float xsum = 0.0f;\n"
    "      #pragma unroll 4\n"
    "      for (int j = 0; j < 16; ++j) {\n"
    "        const uchar byte = qs[j];\n"
    "        const float v0 = (float)((byte & 0x0Fu) | (((qh >> j) & 1u) << 4));\n"
    "        const float v1 = (float)((byte >> 4) | (((qh >> (j + 16)) & 1u) << 4));\n"
    "        bsum = fma(xb[j],      v0, bsum);\n"
    "        bsum = fma(xb[j + 16], v1, bsum);\n"
    "        xsum += xb[j] + xb[j + 16];\n"
    "      }\n"
    "      sum = fma(d, bsum, fma(m_val, xsum, sum));\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 5. Native GGUF Q8_0 Multi-Row Warp GEMV (34 bytes per 32 weights)\n"
    "__kernel void vira_cl_gemv_q8_0(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_blocks_k * 32;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 34ULL;\n"
    "    for (int b = lane; b < num_blocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 34ULL;\n"
    "      const float scale = vload_half(0, (__global const half*)blk);\n"
    "      __global const char* qs = (__global const char*)(blk + 2);\n"
    "      __global const float* xb = x_row + (size_t)b * 32ULL;\n"
    "      float bsum = 0.0f;\n"
    "      #pragma unroll 8\n"
    "      for (int j = 0; j < 32; ++j) {\n"
    "        bsum = fma(xb[j], (float)qs[j], bsum);\n"
    "      }\n"
    "      sum = fma(scale, bsum, sum);\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 6. Native GGUF Q4_K Multi-Row Warp GEMV (144 bytes per 256 weights)\n"
    "__kernel void vira_cl_gemv_q4_k(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_superblocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_superblocks_k * 256;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_superblocks_k * 144ULL;\n"
    "    for (int b = lane; b < num_superblocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 144ULL;\n"
    "      const float d    = vload_half(0, (__global const half*)blk);\n"
    "      const float dmin = vload_half(1, (__global const half*)blk);\n"
    "      __global const uchar* scales = blk + 4;\n"
    "      __global const uchar* qs     = blk + 16;\n"
    "      __global const float* xb     = x_row + (size_t)b * 256ULL;\n"
    "\n"
    "      float sb_sum = 0.0f;\n"
    "      for (int ib = 0; ib < 8; ++ib) {\n"
    "        uchar sc_raw, m_raw;\n"
    "        if (ib < 4) {\n"
    "          sc_raw = scales[ib] & 63u;\n"
    "          m_raw  = scales[ib + 4] & 63u;\n"
    "        } else {\n"
    "          sc_raw = (scales[ib + 4] & 0x0Fu) | ((scales[ib - 4] >> 6) << 4);\n"
    "          m_raw  = (scales[ib + 4] >> 4)    | ((scales[ib]     >> 6) << 4);\n"
    "        }\n"
    "        const float d_sub   = d * (float)sc_raw;\n"
    "        const float min_sub = dmin * (float)m_raw;\n"
    "        __global const uchar* qs_sub = qs + ((ib >> 1) * 32);\n"
    "        const int shift = (ib & 1) * 4;\n"
    "        __global const float* xb_sub = xb + ib * 32;\n"
    "\n"
    "        float sub_acc = 0.0f;\n"
    "        float sub_xsum = 0.0f;\n"
    "        #pragma unroll 8\n"
    "        for (int l = 0; l < 32; ++l) {\n"
    "          const float q = (float)((qs_sub[l] >> shift) & 0x0Fu);\n"
    "          sub_acc = fma(xb_sub[l], q, sub_acc);\n"
    "          sub_xsum += xb_sub[l];\n"
    "        }\n"
    "        sb_sum = fma(d_sub, sub_acc, sb_sum - min_sub * sub_xsum);\n"
    "      }\n"
    "      sum += sb_sum;\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 7. Native GGUF Q5_K Multi-Row Warp GEMV (176 bytes per 256 weights)\n"
    "__kernel void vira_cl_gemv_q5_k(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_superblocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_superblocks_k * 256;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_superblocks_k * 176ULL;\n"
    "    for (int b = lane; b < num_superblocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 176ULL;\n"
    "      const float d    = vload_half(0, (__global const half*)blk);\n"
    "      const float dmin = vload_half(1, (__global const half*)blk);\n"
    "      __global const uchar* scales = blk + 4;\n"
    "      __global const uchar* qh     = blk + 16;\n"
    "      __global const uchar* qs     = blk + 48;\n"
    "      __global const float* xb     = x_row + (size_t)b * 256ULL;\n"
    "\n"
    "      float sb_sum = 0.0f;\n"
    "      for (int ib = 0; ib < 8; ++ib) {\n"
    "        uchar sc_raw, m_raw;\n"
    "        if (ib < 4) {\n"
    "          sc_raw = scales[ib] & 63u;\n"
    "          m_raw  = scales[ib + 4] & 63u;\n"
    "        } else {\n"
    "          sc_raw = (scales[ib + 4] & 0x0Fu) | ((scales[ib - 4] >> 6) << 4);\n"
    "          m_raw  = (scales[ib + 4] >> 4)    | ((scales[ib]     >> 6) << 4);\n"
    "        }\n"
    "        const float d_sub   = d * (float)sc_raw;\n"
    "        const float min_sub = dmin * (float)m_raw;\n"
    "        __global const uchar* qs_sub = qs + ((ib >> 1) * 32);\n"
    "        const int shift = (ib & 1) * 4;\n"
    "        const uchar u_mask = (uchar)(1u << ib);\n"
    "        __global const float* xb_sub = xb + ib * 32;\n"
    "\n"
    "        float sub_acc = 0.0f;\n"
    "        float sub_xsum = 0.0f;\n"
    "        #pragma unroll 8\n"
    "        for (int l = 0; l < 32; ++l) {\n"
    "          const float q = (float)(((qs_sub[l] >> shift) & 0x0Fu) | ((qh[l] & u_mask) ? 16u : 0u));\n"
    "          sub_acc = fma(xb_sub[l], q, sub_acc);\n"
    "          sub_xsum += xb_sub[l];\n"
    "        }\n"
    "        sb_sum = fma(d_sub, sub_acc, sb_sum - min_sub * sub_xsum);\n"
    "      }\n"
    "      sum += sb_sum;\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 8. Native GGUF Q6_K Multi-Row Warp GEMV (210 bytes per 256 weights)\n"
    "__kernel void vira_cl_gemv_q6_k(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_superblocks_k, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K    = num_superblocks_k * 256;\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    __global const uchar* w_row = w + (size_t)n * (size_t)num_superblocks_k * 210ULL;\n"
    "    for (int b = lane; b < num_superblocks_k; b += WARP_SIZE) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 210ULL;\n"
    "      const float d = vload_half(0, (__global const half*)(blk + 208));\n"
    "      __global const float* xb = x_row + (size_t)b * 256ULL;\n"
    "      float sb_sum = 0.0f;\n"
    "\n"
    "      for (int h = 0; h < 2; ++h) {\n"
    "        __global const uchar* ql_h = blk + h * 64;\n"
    "        __global const uchar* qh_h = blk + 128 + h * 32;\n"
    "        __global const char*  sc_h = (__global const char*)(blk + 192) + h * 8;\n"
    "        __global const float* xb_h = xb + h * 128;\n"
    "\n"
    "        #pragma unroll 4\n"
    "        for (int l = 0; l < 32; ++l) {\n"
    "          const int is = l >> 4;\n"
    "          const float q1 = (float)((int)((ql_h[l + 0]  & 0x0Fu) | (((qh_h[l] >> 0) & 3u) << 4)) - 32);\n"
    "          const float q2 = (float)((int)((ql_h[l + 32] & 0x0Fu) | (((qh_h[l] >> 2) & 3u) << 4)) - 32);\n"
    "          const float q3 = (float)((int)((ql_h[l + 0]  >> 4)    | (((qh_h[l] >> 4) & 3u) << 4)) - 32);\n"
    "          const float q4 = (float)((int)((ql_h[l + 32] >> 4)    | (((qh_h[l] >> 6) & 3u) << 4)) - 32);\n"
    "\n"
    "          const float w1 = d * (float)sc_h[is + 0] * q1;\n"
    "          const float w2 = d * (float)sc_h[is + 2] * q2;\n"
    "          const float w3 = d * (float)sc_h[is + 4] * q3;\n"
    "          const float w4 = d * (float)sc_h[is + 6] * q4;\n"
    "\n"
    "          sb_sum = fma(xb_h[l + 0],  w1, sb_sum);\n"
    "          sb_sum = fma(xb_h[l + 32], w2, sb_sum);\n"
    "          sb_sum = fma(xb_h[l + 64], w3, sb_sum);\n"
    "          sb_sum = fma(xb_h[l + 96], w4, sb_sum);\n"
    "        }\n"
    "      }\n"
    "      sum += sb_sum;\n"
    "    }\n"
    "  }\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 9. FP16-weight Multi-Row Warp GEMV, float4 loads (K % 8 == 0)\n"
    "__kernel void vira_cl_gemv_vec8_h(\n"
    "    __global const float4* restrict x,\n"
    "    __global const half* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int K8, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "  const int K4   = K8 * 2;\n"
    "\n"
    "  float4 acc0 = (float4)(0.0f);\n"
    "  float4 acc1 = (float4)(0.0f);\n"
    "  if (n < N && m < M) {\n"
    "    __global const float4* x_row = x + (size_t)m * (size_t)K4;\n"
    "    const size_t w_off = (size_t)n * (size_t)K4;\n"
    "    int k = lane;\n"
    "    for (; k + WARP_SIZE < K4; k += (WARP_SIZE * 2)) {\n"
    "      acc0 = fma(x_row[k],             vload_half4(w_off + (size_t)k, w),             acc0);\n"
    "      acc1 = fma(x_row[k + WARP_SIZE], vload_half4(w_off + (size_t)(k + WARP_SIZE), w), acc1);\n"
    "    }\n"
    "    if (k < K4) {\n"
    "      acc0 = fma(x_row[k], vload_half4(w_off + (size_t)k, w), acc0);\n"
    "    }\n"
    "  }\n"
    "  const float4 s4 = acc0 + acc1;\n"
    "  const float sum = (s4.x + s4.y) + (s4.z + s4.w);\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 10. FP16-weight Multi-Row Warp GEMV, float4 loads (K % 4 == 0)\n"
    "__kernel void vira_cl_gemv_vec4_h(\n"
    "    __global const float4* restrict x,\n"
    "    __global const half* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int K4, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "\n"
    "  float4 acc0 = (float4)(0.0f);\n"
    "  if (n < N && m < M) {\n"
    "    __global const float4* x_row = x + (size_t)m * (size_t)K4;\n"
    "    const size_t w_off = (size_t)n * (size_t)K4;\n"
    "    for (int k = lane; k < K4; k += WARP_SIZE) {\n"
    "      acc0 = fma(x_row[k], vload_half4(w_off + (size_t)k, w), acc0);\n"
    "    }\n"
    "  }\n"
    "  const float sum = (acc0.x + acc0.y) + (acc0.z + acc0.w);\n"
    "\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 11. Scalar FP16-weight Multi-Row Warp GEMV fallback\n"
    "__kernel void vira_cl_gemv_scalar_h(\n"
    "    __global const float* restrict x,\n"
    "    __global const half* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int K, const int N) {\n"
    "  const int lane = (int)get_local_id(0);\n"
    "  const int sg   = (int)get_local_id(1);\n"
    "  const int n    = (int)get_group_id(0) * ROWS_PER_WG + sg;\n"
    "  const int m    = (int)get_group_id(1);\n"
    "\n"
    "  float sum = 0.0f;\n"
    "  if (n < N && m < M) {\n"
    "    __global const float* x_row = x + (size_t)m * (size_t)K;\n"
    "    const size_t w_off = (size_t)n * (size_t)K;\n"
    "    for (int k = lane; k < K; k += WARP_SIZE) {\n"
    "      sum = fma(x_row[k], vload_half(w_off + (size_t)k, w), sum);\n"
    "    }\n"
    "  }\n"
    "  __local float sdata[ROWS_PER_WG][WARP_SIZE];\n"
    "  sdata[sg][lane] = sum;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#if WARP_SIZE >= 64\n"
    "  if (lane < 32) sdata[sg][lane] += sdata[sg][lane + 32];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "#endif\n"
    "  if (lane < 16) sdata[sg][lane] += sdata[sg][lane + 16];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 8)  sdata[sg][lane] += sdata[sg][lane + 8];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane < 4)  sdata[sg][lane] += sdata[sg][lane + 4];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  if (lane == 0 && n < N && m < M) {\n"
    "    y[(size_t)m * (size_t)N + (size_t)n] =\n"
    "        (sdata[sg][0] + sdata[sg][1]) + (sdata[sg][2] + sdata[sg][3]);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 12. Tiled linear projection with FP16 weights\n"
    "__kernel void vira_cl_linear_tiled_h(\n"
    "    __global const float* restrict x,\n"
    "    __global const half* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int K, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int col = (int)get_group_id(0) * TILE_DIM + tx;\n"
    "  const int row = (int)get_group_id(1) * TILE_DIM + ty;\n"
    "  __local float tile_x[TILE_DIM][TILE_DIM];\n"
    "  __local float tile_w[TILE_DIM][TILE_DIM + 1];\n"
    "  float acc = 0.0f;\n"
    "  const int num_tiles = (K + TILE_DIM - 1) / TILE_DIM;\n"
    "  for (int t = 0; t < num_tiles; ++t) {\n"
    "    const int kx = t * TILE_DIM + tx;\n"
    "    tile_x[ty][tx] = (row < M && kx < K) ? x[(size_t)row * (size_t)K + (size_t)kx] : 0.0f;\n"
    "    const int w_row_idx = (int)get_group_id(0) * TILE_DIM + ty;\n"
    "    const int w_col_idx = t * TILE_DIM + tx;\n"
    "    tile_w[ty][tx] = (w_row_idx < N && w_col_idx < K)\n"
    "                         ? vload_half((size_t)w_row_idx * (size_t)K + (size_t)w_col_idx, w)\n"
    "                         : 0.0f;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < TILE_DIM; ++k) {\n"
    "      acc = fma(tile_x[ty][k], tile_w[tx][k], acc);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  if (row < M && col < N) {\n"
    "    y[(size_t)row * (size_t)N + (size_t)col] = acc;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 13. Tiled linear projection with FP32 weights (for dynamic activation matmul x @ w^T)\n"
    "__kernel void vira_cl_linear_tiled_f32(\n"
    "    __global const float* restrict x,\n"
    "    __global const float* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int K, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int col = (int)get_group_id(0) * TILE_DIM + tx;\n"
    "  const int row = (int)get_group_id(1) * TILE_DIM + ty;\n"
    "  __local float tile_x[TILE_DIM][TILE_DIM];\n"
    "  __local float tile_w[TILE_DIM][TILE_DIM + 1];\n"
    "  float acc = 0.0f;\n"
    "  const int num_tiles = (K + TILE_DIM - 1) / TILE_DIM;\n"
    "  for (int t = 0; t < num_tiles; ++t) {\n"
    "    const int kx = t * TILE_DIM + tx;\n"
    "    tile_x[ty][tx] = (row < M && kx < K) ? x[(size_t)row * (size_t)K + (size_t)kx] : 0.0f;\n"
    "    const int w_row_idx = (int)get_group_id(0) * TILE_DIM + ty;\n"
    "    const int w_col_idx = t * TILE_DIM + tx;\n"
    "    tile_w[ty][tx] = (w_row_idx < N && w_col_idx < K)\n"
    "                         ? w[(size_t)w_row_idx * (size_t)K + (size_t)w_col_idx]\n"
    "                         : 0.0f;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < TILE_DIM; ++k) {\n"
    "      acc = fma(tile_x[ty][k], tile_w[tx][k], acc);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  if (row < M && col < N) {\n"
    "    y[(size_t)row * (size_t)N + (size_t)col] = acc;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 14. Tiled FP32 matmul (c = a @ b)\n"
    "__kernel void vira_cl_matmul_tiled_f32(\n"
    "    __global const float* restrict a,\n"
    "    __global const float* restrict b,\n"
    "    __global float* restrict c,\n"
    "    const int M, const int K, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int col = (int)get_group_id(0) * TILE_DIM + tx;\n"
    "  const int row = (int)get_group_id(1) * TILE_DIM + ty;\n"
    "  __local float tile_a[TILE_DIM][TILE_DIM];\n"
    "  __local float tile_b[TILE_DIM][TILE_DIM];\n"
    "  float acc = 0.0f;\n"
    "  const int num_tiles = (K + TILE_DIM - 1) / TILE_DIM;\n"
    "  for (int t = 0; t < num_tiles; ++t) {\n"
    "    const int ka = t * TILE_DIM + tx;\n"
    "    const int kb = t * TILE_DIM + ty;\n"
    "    tile_a[ty][tx] = (row < M && ka < K) ? a[(size_t)row * (size_t)K + (size_t)ka] : 0.0f;\n"
    "    tile_b[ty][tx] = (kb < K && col < N) ? b[(size_t)kb * (size_t)N + (size_t)col] : 0.0f;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    #pragma unroll\n"
    "    for (int k = 0; k < TILE_DIM; ++k) {\n"
    "      acc = fma(tile_a[ty][k], tile_b[k][tx], acc);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  if (row < M && col < N) {\n"
    "    c[(size_t)row * (size_t)N + (size_t)col] = acc;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 15. Work-group RMSNorm\n"
    "__kernel void vira_cl_rmsnorm_f32(\n"
    "    __global const float* restrict x,\n"
    "    __global const float* restrict weight,\n"
    "    __global float* restrict out,\n"
    "    const int cols, const float eps) {\n"
    "  const int lid = (int)get_local_id(0);\n"
    "  const int row = (int)get_group_id(0);\n"
    "  __global const float* x_row = x + (size_t)row * (size_t)cols;\n"
    "  __global float* out_row = out + (size_t)row * (size_t)cols;\n"
    "  float sum_sq = 0.0f;\n"
    "  for (int c = lid; c < cols; c += WG_SIZE) {\n"
    "    const float v = x_row[c];\n"
    "    sum_sq = fma(v, v, sum_sq);\n"
    "  }\n"
    "  __local float sdata[WG_SIZE];\n"
    "  sdata[lid] = sum_sq;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  for (int s = WG_SIZE >> 1; s > 0; s >>= 1) {\n"
    "    if (lid < s) sdata[lid] += sdata[lid + s];\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const float inv_rms = rsqrt(sdata[0] / (float)cols + eps);\n"
    "  for (int c = lid; c < cols; c += WG_SIZE) {\n"
    "    out_row[c] = x_row[c] * inv_rms * weight[c];\n"
    "  }\n"
    "}\n"
    "\n"
    "// 16. Rotary Position Embedding (RoPE)\n"
    "__kernel void vira_cl_rope_f32(\n"
    "    __global const float* restrict q,\n"
    "    __global float* restrict out,\n"
    "    const int rows, const int cols, const int half_dim,\n"
    "    const float pos, const float freq_base) {\n"
    "  const int i = (int)get_global_id(0);\n"
    "  const int r = (int)get_global_id(1);\n"
    "  if (i >= half_dim || r >= rows) return;\n"
    "  const float exponent = -(2.0f * (float)i) / (float)cols;\n"
    "  const float angle = pos * pow(freq_base, exponent);\n"
    "  const float cos_a = cos(angle);\n"
    "  const float sin_a = sin(angle);\n"
    "  __global const float* q_row = q + (size_t)r * (size_t)cols;\n"
    "  __global float* o_row = out + (size_t)r * (size_t)cols;\n"
    "  const float q0 = q_row[i];\n"
    "  const float q1 = q_row[i + half_dim];\n"
    "  o_row[i]            = fma(q0, cos_a, -q1 * sin_a);\n"
    "  o_row[i + half_dim] = fma(q0, sin_a,  q1 * cos_a);\n"
    "}\n"
    "\n"
    "// 17. Row-wise numerically stable Softmax\n"
    "__kernel void vira_cl_softmax_f32(\n"
    "    __global const float* restrict logits,\n"
    "    __global float* restrict out,\n"
    "    const int rows, const int cols) {\n"
    "  const int lid = (int)get_local_id(0);\n"
    "  const int row = (int)get_group_id(0);\n"
    "  if (row >= rows) return;\n"
    "  __global const float* in_row = logits + (size_t)row * (size_t)cols;\n"
    "  __global float* out_row = out + (size_t)row * (size_t)cols;\n"
    "\n"
    "  float max_v = -1e30f;\n"
    "  for (int c = lid; c < cols; c += WG_SIZE) {\n"
    "    if (in_row[c] > max_v) max_v = in_row[c];\n"
    "  }\n"
    "  __local float sdata[WG_SIZE];\n"
    "  sdata[lid] = max_v;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  for (int s = WG_SIZE >> 1; s > 0; s >>= 1) {\n"
    "    if (lid < s) {\n"
    "      if (sdata[lid + s] > sdata[lid]) sdata[lid] = sdata[lid + s];\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const float row_max = sdata[0];\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "\n"
    "  float sum_e = 0.0f;\n"
    "  for (int c = lid; c < cols; c += WG_SIZE) {\n"
    "    sum_e += native_exp(in_row[c] - row_max);\n"
    "  }\n"
    "  sdata[lid] = sum_e;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  for (int s = WG_SIZE >> 1; s > 0; s >>= 1) {\n"
    "    if (lid < s) sdata[lid] += sdata[lid + s];\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const float inv_sum = sdata[0] > 0.0f ? (1.0f / sdata[0]) : 1.0f;\n"
    "  for (int c = lid; c < cols; c += WG_SIZE) {\n"
    "    out_row[c] = native_exp(in_row[c] - row_max) * inv_sum;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 18. SiLU activation\n"
    "__kernel void vira_cl_silu_f32(\n"
    "    __global const float* restrict x,\n"
    "    __global float* restrict out,\n"
    "    const int total) {\n"
    "  const int idx = (int)get_global_id(0);\n"
    "  if (idx >= total) return;\n"
    "  const float v = x[idx];\n"
    "  out[idx] = v / (1.0f + native_exp(-v));\n"
    "}\n"
    "\n"
    "// 19. Elementwise Add (Exact or Last-Dim Broadcast)\n"
    "__kernel void vira_cl_add_f32(\n"
    "    __global const float* restrict a,\n"
    "    __global const float* restrict b,\n"
    "    __global float* restrict out,\n"
    "    const int cols, const int total, const int mode) {\n"
    "  const int idx = (int)get_global_id(0);\n"
    "  if (idx >= total) return;\n"
    "  const float va = (mode == 1) ? a[idx % cols] : a[idx];\n"
    "  const float vb = (mode == 2) ? b[idx % cols] : b[idx];\n"
    "  out[idx] = va + vb;\n"
    "}\n"
    "\n"
    "// 20. Elementwise Multiply (Exact or Last-Dim Broadcast)\n"
    "__kernel void vira_cl_elemwise_mul_f32(\n"
    "    __global const float* restrict a,\n"
    "    __global const float* restrict b,\n"
    "    __global float* restrict out,\n"
    "    const int cols, const int total, const int mode) {\n"
    "  const int idx = (int)get_global_id(0);\n"
    "  if (idx >= total) return;\n"
    "  const float va = (mode == 1) ? a[idx % cols] : a[idx];\n"
    "  const float vb = (mode == 2) ? b[idx % cols] : b[idx];\n"
    "  out[idx] = va * vb;\n"
    "}\n"
    "\n"
    "// 21. Tensor Scalar Scale\n"
    "__kernel void vira_cl_scale_f32(\n"
    "    __global const float* restrict x,\n"
    "    __global float* restrict out,\n"
    "    const int total, const float scale) {\n"
    "  const int idx = (int)get_global_id(0);\n"
    "  if (idx >= total) return;\n"
    "  out[idx] = x[idx] * scale;\n"
    "}\n"
    "\n"
    "// 22. Fused Grouped-Query Attention (FlashDecoding online softmax across KV cache)\n"
    "__kernel void vira_cl_gqa_attention_f32(\n"
    "    __global const float* restrict q_heads,\n"
    "    __global const float* restrict k_cache,\n"
    "    __global const float* restrict v_cache,\n"
    "    __global float* restrict out,\n"
    "    const int n_heads, const int kv_mul, const int head_dim,\n"
    "    const int kv_dim, const int seq_len, const float scale) {\n"
    "  const int head = (int)get_group_id(0);\n"
    "  const int tid  = (int)get_local_id(0);\n"
    "  const int lane = tid & (WARP_SIZE - 1);\n"
    "  const int sg   = tid / WARP_SIZE;\n"
    "  const int kv_head = head / kv_mul;\n"
    "  const size_t kv_off = (size_t)kv_head * (size_t)head_dim;\n"
    "\n"
    "  __local float q_loc[256];\n"
    "  __local float sg_m[ROWS_PER_WG];\n"
    "  __local float sg_l[ROWS_PER_WG];\n"
    "  __local float red[WG_SIZE];\n"
    "\n"
    "  if (head < n_heads) {\n"
    "    __global const float* q_h = q_heads + (size_t)head * (size_t)head_dim;\n"
    "    for (int d = tid; d < head_dim; d += WG_SIZE) {\n"
    "      q_loc[d] = q_h[d];\n"
    "    }\n"
    "  }\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "\n"
    "  float m_i = -1e30f;\n"
    "  float l_i = 0.0f;\n"
    "  float acc[VIRA_GQA_REGS];\n"
    "  for (int r = 0; r < VIRA_GQA_REGS; ++r) acc[r] = 0.0f;\n"
    "\n"
    "  for (int t_base = 0; t_base < seq_len; t_base += ROWS_PER_WG) {\n"
    "    const int t = t_base + sg;\n"
    "    const int active = (head < n_heads && t < seq_len) ? 1 : 0;\n"
    "    float dot = 0.0f;\n"
    "    if (active) {\n"
    "      __global const float* k_row = k_cache + (size_t)t * (size_t)kv_dim + kv_off;\n"
    "      for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "        const int d = lane + r * WARP_SIZE;\n"
    "        if (d < head_dim) {\n"
    "          dot = fma(q_loc[d], k_row[d], dot);\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "    red[tid] = dot;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int off = WARP_SIZE >> 1; off > 0; off >>= 1) {\n"
    "      if (lane < off) {\n"
    "        red[tid] += red[tid + off];\n"
    "      }\n"
    "      barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "    if (active) {\n"
    "      const float score = red[sg * WARP_SIZE] * scale;\n"
    "      const float m_new = (score > m_i) ? score : m_i;\n"
    "      const float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;\n"
    "      const float p = exp(score - m_new);\n"
    "      __global const float* v_row = v_cache + (size_t)t * (size_t)kv_dim + kv_off;\n"
    "      for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "        const int d = lane + r * WARP_SIZE;\n"
    "        if (d < head_dim) {\n"
    "          acc[r] = acc[r] * alpha + p * v_row[d];\n"
    "        }\n"
    "      }\n"
    "      l_i = l_i * alpha + p;\n"
    "      m_i = m_new;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "\n"
    "  if (lane == 0) {\n"
    "    sg_m[sg] = m_i;\n"
    "    sg_l[sg] = l_i;\n"
    "  }\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "\n"
    "  float global_m = -1e30f;\n"
    "  int has_any = 0;\n"
    "  for (int s = 0; s < ROWS_PER_WG; ++s) {\n"
    "    if (sg_l[s] > 0.0f) {\n"
    "      if (!has_any || sg_m[s] > global_m) {\n"
    "        global_m = sg_m[s];\n"
    "        has_any = 1;\n"
    "      }\n"
    "    }\n"
    "  }\n"
    "\n"
    "  const float w_sg = (l_i > 0.0f && has_any) ? exp(m_i - global_m) : 0.0f;\n"
    "  if (lane == 0) {\n"
    "    sg_l[sg] = l_i * w_sg;\n"
    "  }\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "\n"
    "  float total_l = 0.0f;\n"
    "  for (int s = 0; s < ROWS_PER_WG; ++s) {\n"
    "    total_l += sg_l[s];\n"
    "  }\n"
    "  const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;\n"
    "\n"
    "  for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "    const int d = lane + r * WARP_SIZE;\n"
    "    red[sg * WARP_SIZE + lane] = (l_i > 0.0f && d < head_dim) ? (acc[r] * w_sg) : 0.0f;\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    if (sg == 0 && head < n_heads && d < head_dim) {\n"
    "      float sum_o = 0.0f;\n"
    "      for (int s = 0; s < ROWS_PER_WG; ++s) {\n"
    "        sum_o += red[s * WARP_SIZE + lane];\n"
    "      }\n"
    "      out[(size_t)head * (size_t)head_dim + (size_t)d] = sum_o * inv_l;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "}\n"
    "\n"
    "// 23. Parallel Argmax Partial Reduction\n"
    "__kernel void vira_cl_argmax_partial_f32(\n"
    "    __global const float* restrict logits,\n"
    "    __global float* restrict out_vals,\n"
    "    __global int* restrict out_idxs,\n"
    "    const int total) {\n"
    "  const int gid = (int)get_group_id(0);\n"
    "  const int lid = (int)get_local_id(0);\n"
    "  const int gsize = (int)get_num_groups(0);\n"
    "  const int stride = gsize * WG_SIZE;\n"
    "  float best_v = -1e30f;\n"
    "  int best_i = -1;\n"
    "  for (int i = gid * WG_SIZE + lid; i < total; i += stride) {\n"
    "    const float v = logits[i];\n"
    "    if (best_i < 0 || v > best_v || (v == best_v && i < best_i)) {\n"
    "      best_v = v;\n"
    "      best_i = i;\n"
    "    }\n"
    "  }\n"
    "  __local float s_val[WG_SIZE];\n"
    "  __local int s_idx[WG_SIZE];\n"
    "  s_val[lid] = best_v;\n"
    "  s_idx[lid] = best_i;\n"
    "  barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  for (int s = WG_SIZE >> 1; s > 0; s >>= 1) {\n"
    "    if (lid < s) {\n"
    "      const int ri = s_idx[lid + s];\n"
    "      const float rv = s_val[lid + s];\n"
    "      const int li = s_idx[lid];\n"
    "      const float lv = s_val[lid];\n"
    "      if (ri >= 0 && (li < 0 || rv > lv || (rv == lv && ri < li))) {\n"
    "        s_val[lid] = rv;\n"
    "        s_idx[lid] = ri;\n"
    "      }\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  if (lid == 0) {\n"
    "    out_vals[gid] = s_val[0];\n"
    "    out_idxs[gid] = s_idx[0];\n"
    "  }\n"
    "}\n"
    "\n"
    "// 24. Tiled Batched GEMM Q4_0 (16x16x32)\n"
    "__kernel void vira_cl_gemm_q4_0(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_grp = tid & 3;\n"
    "  const int k_off = k_grp * 8;\n"
    "  const int K = num_blocks_k * 32;\n"
    "  const int n = bn + loc;\n"
    "  const int j_off = k_off & 8;\n"
    "  const int nib_shift = (k_grp >> 1) << 2;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 18ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 18ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      __global const uchar* qs = blk + 2 + j_off;\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const int q = (int)((qs[i] >> nib_shift) & 0x0Fu) - 8;\n"
    "        tile_w[loc][k_off + i] = d * (float)q;\n"
    "      }\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 25. Tiled Batched GEMM Q4_1 (16x16x32)\n"
    "__kernel void vira_cl_gemm_q4_1(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_grp = tid & 3;\n"
    "  const int k_off = k_grp * 8;\n"
    "  const int K = num_blocks_k * 32;\n"
    "  const int n = bn + loc;\n"
    "  const int j_off = k_off & 8;\n"
    "  const int nib_shift = (k_grp >> 1) << 2;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 20ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 20ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const float m_val = vload_half(1, (__global const half*)blk);\n"
    "      __global const uchar* qs = blk + 4 + j_off;\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const uint q = (uint)((qs[i] >> nib_shift) & 0x0Fu);\n"
    "        tile_w[loc][k_off + i] = fma(d, (float)q, m_val);\n"
    "      }\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 26. Tiled Batched GEMM Q5_0 (16x16x32)\n"
    "__kernel void vira_cl_gemm_q5_0(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_grp = tid & 3;\n"
    "  const int k_off = k_grp * 8;\n"
    "  const int K = num_blocks_k * 32;\n"
    "  const int n = bn + loc;\n"
    "  const int j_off = k_off & 8;\n"
    "  const int nib_shift = (k_grp >> 1) << 2;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 22ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 22ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);\n"
    "      __global const uchar* qs = blk + 6 + j_off;\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const uint lo = (uint)((qs[i] >> nib_shift) & 0x0Fu);\n"
    "        const uint hi = ((qh >> (k_off + i)) & 1u) << 4;\n"
    "        const int q = (int)(lo | hi) - 16;\n"
    "        tile_w[loc][k_off + i] = d * (float)q;\n"
    "      }\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 27. Tiled Batched GEMM Q5_1 (16x16x32)\n"
    "__kernel void vira_cl_gemm_q5_1(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_grp = tid & 3;\n"
    "  const int k_off = k_grp * 8;\n"
    "  const int K = num_blocks_k * 32;\n"
    "  const int n = bn + loc;\n"
    "  const int j_off = k_off & 8;\n"
    "  const int nib_shift = (k_grp >> 1) << 2;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 24ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 24ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const float m_val = vload_half(1, (__global const half*)blk);\n"
    "      const uint qh = (uint)blk[4] | ((uint)blk[5] << 8) | ((uint)blk[6] << 16) | ((uint)blk[7] << 24);\n"
    "      __global const uchar* qs = blk + 8 + j_off;\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const uint lo = (uint)((qs[i] >> nib_shift) & 0x0Fu);\n"
    "        const uint hi = ((qh >> (k_off + i)) & 1u) << 4;\n"
    "        const uint q = lo | hi;\n"
    "        tile_w[loc][k_off + i] = fma(d, (float)q, m_val);\n"
    "      }\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 28. Tiled Batched GEMM Q8_0 (16x16x32)\n"
    "__kernel void vira_cl_gemm_q8_0(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_blocks_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_off = (tid & 3) * 8;\n"
    "  const int K = num_blocks_k * 32;\n"
    "  const int n = bn + loc;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_blocks_k * 34ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      __global const uchar* blk = w_row + (size_t)b * 34ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      __global const char* qs = (__global const char*)(blk + 2 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = d * (float)qs[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 29. Tiled Batched GEMM Q4_K (16x16x32)\n"
    "__kernel void vira_cl_gemm_q4_k(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_sb_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_off = (tid & 3) * 8;\n"
    "  const int num_blocks_k = num_sb_k * 8;\n"
    "  const int K = num_sb_k * 256;\n"
    "  const int n = bn + loc;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_sb_k * 144ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      const int sb = b >> 3;\n"
    "      const int ib = b & 7;\n"
    "      __global const uchar* blk = w_row + (size_t)sb * 144ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const float dmin = vload_half(1, (__global const half*)blk);\n"
    "      __global const uchar* scales = blk + 4;\n"
    "      uchar sc_raw, m_raw;\n"
    "      if (ib < 4) {\n"
    "        sc_raw = scales[ib] & 63u;\n"
    "        m_raw  = scales[ib + 4] & 63u;\n"
    "      } else {\n"
    "        sc_raw = (scales[ib + 4] & 0x0Fu) | ((scales[ib - 4] >> 6) << 4);\n"
    "        m_raw  = (scales[ib + 4] >> 4)    | ((scales[ib]     >> 6) << 4);\n"
    "      }\n"
    "      const float d_sub = d * (float)sc_raw;\n"
    "      const float min_sub = dmin * (float)m_raw;\n"
    "      __global const uchar* qs_sub = blk + 16 + ((ib >> 1) * 32) + k_off;\n"
    "      const int shift = (ib & 1) * 4;\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        tile_w[loc][k_off + i] = fma(d_sub, (float)((qs_sub[i] >> shift) & 0x0Fu), -min_sub);\n"
    "      }\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 30. Tiled Batched GEMM Q5_K (16x16x32)\n"
    "__kernel void vira_cl_gemm_q5_k(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_sb_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_off = (tid & 3) * 8;\n"
    "  const int num_blocks_k = num_sb_k * 8;\n"
    "  const int K = num_sb_k * 256;\n"
    "  const int n = bn + loc;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_sb_k * 176ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      const int sb = b >> 3;\n"
    "      const int ib = b & 7;\n"
    "      __global const uchar* blk = w_row + (size_t)sb * 176ULL;\n"
    "      const float d = vload_half(0, (__global const half*)blk);\n"
    "      const float dmin = vload_half(1, (__global const half*)blk);\n"
    "      __global const uchar* scales = blk + 4;\n"
    "      uchar sc_raw, m_raw;\n"
    "      if (ib < 4) {\n"
    "        sc_raw = scales[ib] & 63u;\n"
    "        m_raw  = scales[ib + 4] & 63u;\n"
    "      } else {\n"
    "        sc_raw = (scales[ib + 4] & 0x0Fu) | ((scales[ib - 4] >> 6) << 4);\n"
    "        m_raw  = (scales[ib + 4] >> 4)    | ((scales[ib]     >> 6) << 4);\n"
    "      }\n"
    "      const float d_sub = d * (float)sc_raw;\n"
    "      const float min_sub = dmin * (float)m_raw;\n"
    "      __global const uchar* qh_sub = blk + 16 + k_off;\n"
    "      __global const uchar* qs_sub = blk + 48 + ((ib >> 1) * 32) + k_off;\n"
    "      const int shift = (ib & 1) * 4;\n"
    "      const uchar u_mask = (uchar)(1u << ib);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const uint q = (uint)((qs_sub[i] >> shift) & 0x0Fu) | ((qh_sub[i] & u_mask) ? 16u : 0u);\n"
    "        tile_w[loc][k_off + i] = fma(d_sub, (float)q, -min_sub);\n"
    "      }\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 31. Tiled Batched GEMM Q6_K (16x16x32)\n"
    "__kernel void vira_cl_gemm_q6_k(\n"
    "    __global const float* restrict x,\n"
    "    __global const uchar* restrict w,\n"
    "    __global float* restrict y,\n"
    "    const int M, const int num_sb_k, const int N) {\n"
    "  const int tx = (int)get_local_id(0);\n"
    "  const int ty = (int)get_local_id(1);\n"
    "  const int bm = (int)get_group_id(1) * 16;\n"
    "  const int bn = (int)get_group_id(0) * 16;\n"
    "  if (bm >= M || bn >= N) return;\n"
    "  __local float tile_x[16][32];\n"
    "  __local float tile_w[16][33];\n"
    "  const int tid = ty * 16 + tx;\n"
    "  const int loc = tid >> 2;\n"
    "  const int k_grp = tid & 3;\n"
    "  const int k_off = k_grp * 8;\n"
    "  const int is = k_grp >> 1;\n"
    "  const int num_blocks_k = num_sb_k * 8;\n"
    "  const int K = num_sb_k * 256;\n"
    "  const int n = bn + loc;\n"
    "  __global const uchar* w_row = w + (size_t)n * (size_t)num_sb_k * 210ULL;\n"
    "  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
    "  for (int b = 0; b < num_blocks_k; ++b) {\n"
    "    const int xr_idx = bm + loc;\n"
    "    if (xr_idx < M) {\n"
    "      __global const float* xr = x + (size_t)xr_idx * (size_t)K + (size_t)(b * 32 + k_off);\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = xr[i];\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_x[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    if (n < N) {\n"
    "      const int sb = b >> 3;\n"
    "      const int ib = b & 7;\n"
    "      const int h = ib >> 2;\n"
    "      const int ib_h = ib & 3;\n"
    "      __global const uchar* blk = w_row + (size_t)sb * 210ULL;\n"
    "      const float d = vload_half(0, (__global const half*)(blk + 208));\n"
    "      __global const uchar* ql_p = blk + h * 64 + ((ib_h & 1) ? 32 : 0) + k_off;\n"
    "      __global const uchar* qh_p = blk + 128 + h * 32 + k_off;\n"
    "      __global const char* sc_p = (__global const char*)(blk + 192 + h * 8 + ib_h * 2);\n"
    "      const float d_sc = d * (float)sc_p[is];\n"
    "      const int ql_shift = (ib_h >> 1) * 4;\n"
    "      const int qh_shift = ib_h * 2;\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) {\n"
    "        const int q = (int)(((ql_p[i] >> ql_shift) & 0x0Fu) | (((qh_p[i] >> qh_shift) & 3u) << 4)) - 32;\n"
    "        tile_w[loc][k_off + i] = d_sc * (float)q;\n"
    "      }\n"
    "    } else {\n"
    "      #pragma unroll\n"
    "      for (int i = 0; i < 8; ++i) tile_w[loc][k_off + i] = 0.0f;\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int k = 0; k < 32; ++k) {\n"
    "      const float wv = tile_w[tx][k];\n"
    "      acc0 = fma(tile_x[ty][k],      wv, acc0);\n"
    "      acc1 = fma(tile_x[ty + 4][k],  wv, acc1);\n"
    "      acc2 = fma(tile_x[ty + 8][k],  wv, acc2);\n"
    "      acc3 = fma(tile_x[ty + 12][k], wv, acc3);\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "  }\n"
    "  const int col = bn + tx;\n"
    "  if (col < N) {\n"
    "    if (bm + ty < M)      y[(size_t)(bm + ty)      * (size_t)N + (size_t)col] = acc0;\n"
    "    if (bm + ty + 4 < M)  y[(size_t)(bm + ty + 4)  * (size_t)N + (size_t)col] = acc1;\n"
    "    if (bm + ty + 8 < M)  y[(size_t)(bm + ty + 8)  * (size_t)N + (size_t)col] = acc2;\n"
    "    if (bm + ty + 12 < M) y[(size_t)(bm + ty + 12) * (size_t)N + (size_t)col] = acc3;\n"
    "  }\n"
    "}\n"
    "\n"
    "// 32. Batched Sequence NeoX RoPE (start_pos + seq_idx)\n"
    "__kernel void vira_cl_rope_seq_f32(\n"
    "    __global const float* restrict q,\n"
    "    __global float* restrict out,\n"
    "    const int rows, const int cols, const int half_dim,\n"
    "    const int n_heads, const long start_pos, const float freq_base) {\n"
    "  const int i = (int)get_global_id(0);\n"
    "  const int r = (int)get_global_id(1);\n"
    "  if (i >= half_dim || r >= rows) return;\n"
    "  const int seq_idx = r / n_heads;\n"
    "  const float pos_f = (float)(start_pos + (long)seq_idx);\n"
    "  const float exponent = -(2.0f * (float)i) / (float)cols;\n"
    "  const float angle = pos_f * pow(freq_base, exponent);\n"
    "  const float cos_a = cos(angle);\n"
    "  const float sin_a = sin(angle);\n"
    "  __global const float* q_row = q + (size_t)r * (size_t)cols;\n"
    "  __global float* o_row = out + (size_t)r * (size_t)cols;\n"
    "  const float q0 = q_row[i];\n"
    "  const float q1 = q_row[i + half_dim];\n"
    "  o_row[i]            = fma(q0, cos_a, -q1 * sin_a);\n"
    "  o_row[i + half_dim] = fma(q0, sin_a,  q1 * cos_a);\n"
    "}\n"
    "\n"
    "// 33. Batched Causal Grouped-Query Attention Prefill (shared K/V tiling)\n"
    "__kernel void vira_cl_gqa_prefill_f32(\n"
    "    __global const float* restrict q_seq,\n"
    "    __global const float* restrict k_cache,\n"
    "    __global const float* restrict v_cache,\n"
    "    __global float* restrict out,\n"
    "    const int seq_len, const int n_heads, const int kv_mul,\n"
    "    const int head_dim, const int kv_dim, const long start_pos,\n"
    "    const float scale) {\n"
    "  __local float smK[ROWS_PER_WG][256];\n"
    "  __local float smV[ROWS_PER_WG][256];\n"
    "  __local float red[WG_SIZE];\n"
    "  const int tid  = (int)get_local_id(0);\n"
    "  const int sg   = tid / WARP_SIZE;\n"
    "  const int lane = tid & (WARP_SIZE - 1);\n"
    "  const int m_loc = sg / VIRA_PREFILL_H_TILE;\n"
    "  const int h_loc = sg - m_loc * VIRA_PREFILL_H_TILE;\n"
    "  const int b_x = (int)get_group_id(0);\n"
    "  const int b_y = (int)get_group_id(1);\n"
    "  const int h_blk_per_kv = (kv_mul + VIRA_PREFILL_H_TILE - 1) / VIRA_PREFILL_H_TILE;\n"
    "  const int kv_head = b_x / h_blk_per_kv;\n"
    "  const int h_blk = b_x - kv_head * h_blk_per_kv;\n"
    "  const int h_in_kv = h_blk * VIRA_PREFILL_H_TILE + h_loc;\n"
    "  const int head = kv_head * kv_mul + h_in_kv;\n"
    "  const int m = b_y * VIRA_PREFILL_Q_TILE + m_loc;\n"
    "  const int valid_q = (m < seq_len && h_in_kv < kv_mul && head < n_heads) ? 1 : 0;\n"
    "\n"
    "  float q_reg[VIRA_GQA_REGS];\n"
    "  float acc[VIRA_GQA_REGS];\n"
    "  for (int r = 0; r < VIRA_GQA_REGS; ++r) { q_reg[r] = 0.0f; acc[r] = 0.0f; }\n"
    "  float m_i = -1e30f;\n"
    "  float l_i = 0.0f;\n"
    "  if (valid_q) {\n"
    "    __global const float* qp = q_seq + ((size_t)m * (size_t)n_heads + (size_t)head) * (size_t)head_dim;\n"
    "    for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "      const int d = lane + r * WARP_SIZE;\n"
    "      if (d < head_dim) q_reg[r] = qp[d];\n"
    "    }\n"
    "  }\n"
    "  int cta_m_last = b_y * VIRA_PREFILL_Q_TILE + (VIRA_PREFILL_Q_TILE - 1);\n"
    "  if (cta_m_last >= seq_len) cta_m_last = seq_len - 1;\n"
    "  const long cta_t_end = start_pos + (long)cta_m_last + 1L;\n"
    "  const long q_t_max = start_pos + (long)m;\n"
    "  const size_t kv_off = (size_t)kv_head * (size_t)head_dim;\n"
    "\n"
    "  for (long t0 = 0; t0 < cta_t_end; t0 += ROWS_PER_WG) {\n"
    "    const long t_load = t0 + (long)sg;\n"
    "    const int t_ok = (t_load < cta_t_end) ? 1 : 0;\n"
    "    const size_t safe_t = t_ok ? (size_t)t_load : 0ULL;\n"
    "    __global const float* k_src = k_cache + safe_t * (size_t)kv_dim + kv_off;\n"
    "    __global const float* v_src = v_cache + safe_t * (size_t)kv_dim + kv_off;\n"
    "    for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "      const int d = lane + r * WARP_SIZE;\n"
    "      if (d < head_dim) {\n"
    "        smK[sg][d] = t_ok ? k_src[d] : 0.0f;\n"
    "        smV[sg][d] = t_ok ? v_src[d] : 0.0f;\n"
    "      }\n"
    "    }\n"
    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    for (int dt = 0; dt < ROWS_PER_WG; ++dt) {\n"
    "      const long t = t0 + (long)dt;\n"
    "      if (t >= cta_t_end) break;\n"
    "      const int active = (valid_q && t <= q_t_max) ? 1 : 0;\n"
    "      float dot = 0.0f;\n"
    "      if (active) {\n"
    "        for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "          const int d = lane + r * WARP_SIZE;\n"
    "          if (d < head_dim) dot = fma(q_reg[r], smK[dt][d], dot);\n"
    "        }\n"
    "      }\n"
    "      red[tid] = dot;\n"
    "      barrier(CLK_LOCAL_MEM_FENCE);\n"
    "      for (int off = WARP_SIZE >> 1; off > 0; off >>= 1) {\n"
    "        if (lane < off) red[tid] += red[tid + off];\n"
    "        barrier(CLK_LOCAL_MEM_FENCE);\n"
    "      }\n"
    "      if (active) {\n"
    "        const float score = red[sg * WARP_SIZE] * scale;\n"
    "        const float m_new = (score > m_i) ? score : m_i;\n"
    "        const float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;\n"
    "        const float p = exp(score - m_new);\n"
    "        for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "          const int d = lane + r * WARP_SIZE;\n"
    "          if (d < head_dim) acc[r] = fma(acc[r], alpha, p * smV[dt][d]);\n"
    "        }\n"
    "        l_i = l_i * alpha + p;\n"
    "        m_i = m_new;\n"
    "      }\n"
    "      barrier(CLK_LOCAL_MEM_FENCE);\n"
    "    }\n"
    "  }\n"
    "  if (valid_q) {\n"
    "    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;\n"
    "    __global float* op = out + ((size_t)m * (size_t)n_heads + (size_t)head) * (size_t)head_dim;\n"
    "    for (int r = 0; r < VIRA_GQA_REGS; ++r) {\n"
    "      const int d = lane + r * WARP_SIZE;\n"
    "      if (d < head_dim) op[d] = acc[r] * inv_l;\n"
    "    }\n"
    "  }\n"
    "}\n"
    "\n"
    "// 34. Classic/Interleaved RoPE (2*i, 2*i+1)\n"
    "__kernel void vira_cl_rope_norm_f32(\n"
    "    __global const float* restrict q,\n"
    "    __global float* restrict out,\n"
    "    const int rows, const int cols, const int half_dim,\n"
    "    const float pos, const float freq_base) {\n"
    "  const int i = (int)get_global_id(0);\n"
    "  const int r = (int)get_global_id(1);\n"
    "  if (i >= half_dim || r >= rows) return;\n"
    "  const float exponent = -(2.0f * (float)i) / (float)cols;\n"
    "  const float angle = pos * pow(freq_base, exponent);\n"
    "  const float cos_a = cos(angle);\n"
    "  const float sin_a = sin(angle);\n"
    "  __global const float* q_row = q + (size_t)r * (size_t)cols;\n"
    "  __global float* o_row = out + (size_t)r * (size_t)cols;\n"
    "  const float q0 = q_row[2 * i];\n"
    "  const float q1 = q_row[2 * i + 1];\n"
    "  o_row[2 * i]     = fma(q0, cos_a, -q1 * sin_a);\n"
    "  o_row[2 * i + 1] = fma(q0, sin_a,  q1 * cos_a);\n"
    "}\n"
    "\n"
    "// 35. Batched Sequence Classic/Interleaved RoPE (2*i, 2*i+1)\n"
    "__kernel void vira_cl_rope_seq_norm_f32(\n"
    "    __global const float* restrict q,\n"
    "    __global float* restrict out,\n"
    "    const int rows, const int cols, const int half_dim,\n"
    "    const int n_heads, const long start_pos, const float freq_base) {\n"
    "  const int i = (int)get_global_id(0);\n"
    "  const int r = (int)get_global_id(1);\n"
    "  if (i >= half_dim || r >= rows) return;\n"
    "  const int seq_idx = r / n_heads;\n"
    "  const float pos_f = (float)(start_pos + (long)seq_idx);\n"
    "  const float exponent = -(2.0f * (float)i) / (float)cols;\n"
    "  const float angle = pos_f * pow(freq_base, exponent);\n"
    "  const float cos_a = cos(angle);\n"
    "  const float sin_a = sin(angle);\n"
    "  __global const float* q_row = q + (size_t)r * (size_t)cols;\n"
    "  __global float* o_row = out + (size_t)r * (size_t)cols;\n"
    "  const float q0 = q_row[2 * i];\n"
    "  const float q1 = q_row[2 * i + 1];\n"
    "  o_row[2 * i]     = fma(q0, cos_a, -q1 * sin_a);\n"
    "  o_row[2 * i + 1] = fma(q0, sin_a,  q1 * cos_a);\n"
    "}\n";

static const char *_vira_opencl_kernel_names[VIRA_GPU_NUM_KERNELS] = {
    "vira_cl_gemv_q4_0",        "vira_cl_gemv_q4_1",
    "vira_cl_gemv_q5_0",        "vira_cl_gemv_q5_1",
    "vira_cl_gemv_q8_0",        "vira_cl_gemv_q4_k",
    "vira_cl_gemv_q5_k",        "vira_cl_gemv_q6_k",
    "vira_cl_gemv_vec8_h",      "vira_cl_gemv_vec4_h",
    "vira_cl_gemv_scalar_h",    "vira_cl_linear_tiled_h",
    "vira_cl_linear_tiled_f32", "vira_cl_matmul_tiled_f32",
    "vira_cl_rmsnorm_f32",      "vira_cl_rope_f32",
    "vira_cl_softmax_f32",      "vira_cl_silu_f32",
    "vira_cl_add_f32",          "vira_cl_elemwise_mul_f32",
    "vira_cl_scale_f32",        "vira_cl_gqa_attention_f32",
    "vira_cl_argmax_partial_f32",
    "vira_cl_gemm_q4_0",        "vira_cl_gemm_q4_1",
    "vira_cl_gemm_q5_0",        "vira_cl_gemm_q5_1",
    "vira_cl_gemm_q8_0",        "vira_cl_gemm_q4_k",
    "vira_cl_gemm_q5_k",        "vira_cl_gemm_q6_k",
    "vira_cl_rope_seq_f32",     "vira_cl_gqa_prefill_f32",
    "vira_cl_rope_norm_f32",    "vira_cl_rope_seq_norm_f32",
};

static inline bool _vira_gpu_debug(void) {
  const char *env = getenv("VIRA_GPU_DEBUG");
  return env != NULL && env[0] != '\0' && env[0] != '0';
}

// --- GPU STATISTICS: driver wrappers (see _vira_gpu_stats_t in rt/tensor/core.h) ---
#ifdef __linux__
#include <execinfo.h>
#endif

static inline int64_t _vira_gpu_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static inline void _vira_gpu_stats_peak(void) {
  int64_t cur = __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
  int64_t pk = __atomic_load_n(&_vira_gpu_stats.peak_bytes, __ATOMIC_RELAXED);
  while (cur > pk && !__atomic_compare_exchange_n(&_vira_gpu_stats.peak_bytes, &pk, cur, true,
                                                  __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
  }
}

static inline void _vira_gpu_stats_h2d(size_t bytes) {
  if (_vira_tls_gpu_weight_upload > 0) {
    __atomic_add_fetch(&_vira_gpu_stats.h2d_w_bytes, (int64_t)bytes, __ATOMIC_RELAXED);
    __atomic_add_fetch(&_vira_gpu_stats.h2d_w_n, 1, __ATOMIC_RELAXED);
  } else {
    __atomic_add_fetch(&_vira_gpu_stats.h2d_a_bytes, (int64_t)bytes, __ATOMIC_RELAXED);
    __atomic_add_fetch(&_vira_gpu_stats.h2d_a_n, 1, __ATOMIC_RELAXED);
  }
  _vira_gpu_stats_peak();
}

// VIRA_GPU_TRACE=<n>: print the first n device->host copies with the code that asked
// for them (resolve the addresses with `addr2line -f -e <binary>`).
static int64_t _vira_gpu_trace_left = -1;
static inline void _vira_gpu_stats_d2h(size_t bytes, int64_t ns) {
  __atomic_add_fetch(&_vira_gpu_stats.d2h_bytes, (int64_t)bytes, __ATOMIC_RELAXED);
  __atomic_add_fetch(&_vira_gpu_stats.d2h_n, 1, __ATOMIC_RELAXED);
  __atomic_add_fetch(&_vira_gpu_stats.d2h_ns, ns, __ATOMIC_RELAXED);
  if (_vira_gpu_trace_left < 0) {
    const char *t = getenv("VIRA_GPU_TRACE");
    _vira_gpu_trace_left = (t != NULL && atoi(t) > 0) ? atoi(t) : 0;
  }
  if (_vira_gpu_trace_left > 0) {
    _vira_gpu_trace_left--;
    fprintf(stderr, "vira gpu trace: device->host %zu bytes (%lld us)", bytes, (long long)(ns / 1000));
#ifdef __linux__
    void *frames[8];
    int n = backtrace(frames, 8);
    for (int i = 2; i < n; i++) fprintf(stderr, " %p", frames[i]);
#endif
    fprintf(stderr, "\n");
  }
}

// Kernel names, recorded when kernels are looked up, for VIRA_GPU_PROFILE.
#define VIRA_GPU_PROF_MAX 512
static const void *_vira_gpu_kname_h[VIRA_GPU_PROF_MAX];
static const char *_vira_gpu_kname_s[VIRA_GPU_PROF_MAX];
static int32_t _vira_gpu_kname_n = 0;
static inline void _vira_gpu_kname_add(const void *h, const char *name) {
  if (h == NULL || name == NULL || _vira_gpu_kname_n >= VIRA_GPU_PROF_MAX) return;
  _vira_gpu_kname_h[_vira_gpu_kname_n] = h;
  _vira_gpu_kname_s[_vira_gpu_kname_n] = name;
  _vira_gpu_kname_n++;
}
static inline const char *_vira_gpu_kname(const void *h) {
  for (int32_t i = 0; i < _vira_gpu_kname_n; i++) {
    if (_vira_gpu_kname_h[i] == h) return _vira_gpu_kname_s[i];
  }
  return "(unnamed kernel)";
}
// VIRA_GPU_PROFILE=1: every launch waits for its kernel, and the time is added to the
// kernel's name. Serialises the device (slower overall), but shows where time goes.
static int32_t _vira_gpu_profile = -1;
static const char *_vira_gpu_prof_name[VIRA_GPU_PROF_MAX];
static int64_t _vira_gpu_prof_ns[VIRA_GPU_PROF_MAX];
static int64_t _vira_gpu_prof_n[VIRA_GPU_PROF_MAX];
static inline bool _vira_gpu_profiling(void) {
  if (_vira_gpu_profile < 0) {
    const char *e = getenv("VIRA_GPU_PROFILE");
    _vira_gpu_profile = (e != NULL && e[0] != '\0' && e[0] != '0') ? 1 : 0;
  }
  return _vira_gpu_profile == 1;
}
static inline void _vira_gpu_prof_add(const char *name, int64_t ns) {
  for (int i = 0; i < VIRA_GPU_PROF_MAX; i++) {
    if (_vira_gpu_prof_name[i] == NULL) {
      _vira_gpu_prof_name[i] = name;
    }
    if (_vira_gpu_prof_name[i] == name) {
      _vira_gpu_prof_ns[i] += ns;
      _vira_gpu_prof_n[i] += 1;
      return;
    }
  }
}

static pfn_cuMemcpyHtoD_v2 _vira_real_cuMemcpyHtoD = NULL;
static pfn_cuMemcpyHtoDAsync_v2 _vira_real_cuMemcpyHtoDAsync = NULL;
static pfn_cuMemcpyDtoH_v2 _vira_real_cuMemcpyDtoH = NULL;
static pfn_cuMemcpyDtoHAsync_v2 _vira_real_cuMemcpyDtoHAsync = NULL;
static pfn_cuLaunchKernel _vira_real_cuLaunchKernel = NULL;
static pfn_cuStreamSynchronize _vira_real_cuStreamSynchronize = NULL;
static pfn_cuCtxSynchronize _vira_real_cuCtxSynchronize = NULL;
static pfn_clEnqueueWriteBuffer _vira_real_clEnqueueWriteBuffer = NULL;
static pfn_clEnqueueReadBuffer _vira_real_clEnqueueReadBuffer = NULL;
static pfn_clEnqueueNDRangeKernel _vira_real_clEnqueueNDRangeKernel = NULL;
static pfn_clFinish _vira_real_clFinish = NULL;
static pfn_clCreateBuffer _vira_real_clCreateBuffer = NULL;
static pfn_cuModuleGetFunction _vira_real_cuModuleGetFunction = NULL;
static pfn_clCreateKernel _vira_real_clCreateKernel = NULL;

static vira_cu_result VIRA_CL_API _vira_stat_cuModuleGetFunction(vira_cu_function *f, vira_cu_module m, const char *name) {
  vira_cu_result r = _vira_real_cuModuleGetFunction(f, m, name);
  if (r == VIRA_CUDA_SUCCESS && f != NULL) _vira_gpu_kname_add((const void *)*f, name);
  return r;
}
static vira_cl_kernel VIRA_CL_API _vira_stat_clCreateKernel(vira_cl_program p, const char *name, vira_cl_int *err) {
  vira_cl_kernel k = _vira_real_clCreateKernel(p, name, err);
  _vira_gpu_kname_add((const void *)k, name);
  return k;
}

static vira_cl_mem VIRA_CL_API _vira_stat_clCreateBuffer(vira_cl_context c, vira_cl_bitfield flags, size_t n,
                                                       void *h, vira_cl_int *err) {
  if ((flags & VIRA_CL_MEM_COPY_HOST_PTR) != 0 && h != NULL) {
    _vira_gpu_stats_h2d(n); // creating a buffer from host data uploads it
  }
  return _vira_real_clCreateBuffer(c, flags, n, h, err);
}

static vira_cu_result VIRA_CL_API _vira_stat_cuMemcpyHtoD(vira_cu_deviceptr d, const void *h, size_t n) {
  _vira_gpu_stats_h2d(n);
  return _vira_real_cuMemcpyHtoD(d, h, n);
}
static vira_cu_result VIRA_CL_API _vira_stat_cuMemcpyHtoDAsync(vira_cu_deviceptr d, const void *h, size_t n, vira_cu_stream st) {
  _vira_gpu_stats_h2d(n);
  return _vira_real_cuMemcpyHtoDAsync(d, h, n, st);
}
static vira_cu_result VIRA_CL_API _vira_stat_cuMemcpyDtoH(void *h, vira_cu_deviceptr d, size_t n) {
  int64_t t0 = _vira_gpu_now_ns();
  vira_cu_result r = _vira_real_cuMemcpyDtoH(h, d, n);
  _vira_gpu_stats_d2h(n, _vira_gpu_now_ns() - t0);
  return r;
}
static vira_cu_result VIRA_CL_API _vira_stat_cuMemcpyDtoHAsync(void *h, vira_cu_deviceptr d, size_t n, vira_cu_stream st) {
  _vira_gpu_stats_d2h(n, 0);
  return _vira_real_cuMemcpyDtoHAsync(h, d, n, st);
}
static vira_cu_result VIRA_CL_API _vira_stat_cuLaunchKernel(vira_cu_function f, unsigned int gx, unsigned int gy, unsigned int gz,
                                                          unsigned int bx, unsigned int by, unsigned int bz,
                                                          unsigned int sh, vira_cu_stream st, void **args, void **extra) {
  __atomic_add_fetch(&_vira_gpu_stats.launches, 1, __ATOMIC_RELAXED);
  _vira_gpu_stats_peak();
  if (!_vira_gpu_profiling()) {
    return _vira_real_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sh, st, args, extra);
  }
  if (_vira_real_cuStreamSynchronize != NULL) _vira_real_cuStreamSynchronize(st);
  int64_t t0 = _vira_gpu_now_ns();
  vira_cu_result r = _vira_real_cuLaunchKernel(f, gx, gy, gz, bx, by, bz, sh, st, args, extra);
  if (_vira_real_cuStreamSynchronize != NULL) _vira_real_cuStreamSynchronize(st);
  _vira_gpu_prof_add(_vira_gpu_kname((const void *)f), _vira_gpu_now_ns() - t0);
  return r;
}
static vira_cu_result VIRA_CL_API _vira_stat_cuStreamSynchronize(vira_cu_stream st) {
  int64_t t0 = _vira_gpu_now_ns();
  vira_cu_result r = _vira_real_cuStreamSynchronize(st);
  __atomic_add_fetch(&_vira_gpu_stats.waits, 1, __ATOMIC_RELAXED);
  __atomic_add_fetch(&_vira_gpu_stats.wait_ns, _vira_gpu_now_ns() - t0, __ATOMIC_RELAXED);
  return r;
}
static vira_cu_result VIRA_CL_API _vira_stat_cuCtxSynchronize(void) {
  int64_t t0 = _vira_gpu_now_ns();
  vira_cu_result r = _vira_real_cuCtxSynchronize();
  __atomic_add_fetch(&_vira_gpu_stats.waits, 1, __ATOMIC_RELAXED);
  __atomic_add_fetch(&_vira_gpu_stats.wait_ns, _vira_gpu_now_ns() - t0, __ATOMIC_RELAXED);
  return r;
}
static vira_cl_int VIRA_CL_API _vira_stat_clEnqueueWriteBuffer(vira_cl_command_queue q, vira_cl_mem m, vira_cl_uint blocking,
                                                             size_t off, size_t n, const void *h, vira_cl_uint ne,
                                                             const vira_cl_event *wl, vira_cl_event *ev) {
  _vira_gpu_stats_h2d(n);
  return _vira_real_clEnqueueWriteBuffer(q, m, blocking, off, n, h, ne, wl, ev);
}
static vira_cl_int VIRA_CL_API _vira_stat_clEnqueueReadBuffer(vira_cl_command_queue q, vira_cl_mem m, vira_cl_uint blocking,
                                                            size_t off, size_t n, void *h, vira_cl_uint ne,
                                                            const vira_cl_event *wl, vira_cl_event *ev) {
  int64_t t0 = _vira_gpu_now_ns();
  vira_cl_int r = _vira_real_clEnqueueReadBuffer(q, m, blocking, off, n, h, ne, wl, ev);
  _vira_gpu_stats_d2h(n, blocking ? _vira_gpu_now_ns() - t0 : 0);
  return r;
}
static vira_cl_int VIRA_CL_API _vira_stat_clEnqueueNDRangeKernel(vira_cl_command_queue q, vira_cl_kernel k, vira_cl_uint dim,
                                                               const size_t *off, const size_t *gs, const size_t *ls,
                                                               vira_cl_uint ne, const vira_cl_event *wl, vira_cl_event *ev) {
  __atomic_add_fetch(&_vira_gpu_stats.launches, 1, __ATOMIC_RELAXED);
  _vira_gpu_stats_peak();
  if (!_vira_gpu_profiling()) {
    return _vira_real_clEnqueueNDRangeKernel(q, k, dim, off, gs, ls, ne, wl, ev);
  }
  if (_vira_real_clFinish != NULL) _vira_real_clFinish(q);
  int64_t t0 = _vira_gpu_now_ns();
  vira_cl_int r = _vira_real_clEnqueueNDRangeKernel(q, k, dim, off, gs, ls, ne, wl, ev);
  if (_vira_real_clFinish != NULL) _vira_real_clFinish(q);
  _vira_gpu_prof_add(_vira_gpu_kname((const void *)k), _vira_gpu_now_ns() - t0);
  return r;
}
static vira_cl_int VIRA_CL_API _vira_stat_clFinish(vira_cl_command_queue q) {
  int64_t t0 = _vira_gpu_now_ns();
  vira_cl_int r = _vira_real_clFinish(q);
  __atomic_add_fetch(&_vira_gpu_stats.waits, 1, __ATOMIC_RELAXED);
  __atomic_add_fetch(&_vira_gpu_stats.wait_ns, _vira_gpu_now_ns() - t0, __ATOMIC_RELAXED);
  return r;
}

#define _VIRA_STAT_WRAP(field, wrapper)                     \
  if (_vira_gpu.field != NULL && _vira_real_##field == NULL) { \
    _vira_real_##field = _vira_gpu.field;                    \
    _vira_gpu.field = wrapper;                               \
  }

/** Swaps the loaded driver functions for counting wrappers (after a successful init). */
static inline void _vira_gpu_stats_install_locked(void) {
  _VIRA_STAT_WRAP(cuMemcpyHtoD, _vira_stat_cuMemcpyHtoD)
  _VIRA_STAT_WRAP(cuMemcpyHtoDAsync, _vira_stat_cuMemcpyHtoDAsync)
  _VIRA_STAT_WRAP(cuMemcpyDtoH, _vira_stat_cuMemcpyDtoH)
  _VIRA_STAT_WRAP(cuMemcpyDtoHAsync, _vira_stat_cuMemcpyDtoHAsync)
  _VIRA_STAT_WRAP(cuLaunchKernel, _vira_stat_cuLaunchKernel)
  _VIRA_STAT_WRAP(cuStreamSynchronize, _vira_stat_cuStreamSynchronize)
  _VIRA_STAT_WRAP(cuCtxSynchronize, _vira_stat_cuCtxSynchronize)
  _VIRA_STAT_WRAP(clEnqueueWriteBuffer, _vira_stat_clEnqueueWriteBuffer)
  _VIRA_STAT_WRAP(clEnqueueReadBuffer, _vira_stat_clEnqueueReadBuffer)
  _VIRA_STAT_WRAP(clEnqueueNDRangeKernel, _vira_stat_clEnqueueNDRangeKernel)
  _VIRA_STAT_WRAP(clFinish, _vira_stat_clFinish)
  _VIRA_STAT_WRAP(clCreateBuffer, _vira_stat_clCreateBuffer)
}

/** Zeroes the counters (keeps the names of ops seen, so their order stays stable). */
static inline void vira_gpu_stats_reset(void) {
  _vira_gpu_stats.h2d_w_bytes = _vira_gpu_stats.h2d_w_n = 0;
  _vira_gpu_stats.h2d_a_bytes = _vira_gpu_stats.h2d_a_n = 0;
  _vira_gpu_stats.d2h_bytes = _vira_gpu_stats.d2h_n = _vira_gpu_stats.d2h_ns = 0;
  _vira_gpu_stats.launches = 0;
  _vira_gpu_stats.waits = _vira_gpu_stats.wait_ns = 0;
  _vira_gpu_stats.peak_bytes = __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
  for (int i = 0; i < VIRA_GPU_STAT_OPS; i++) {
    __atomic_store_n(&_vira_gpu_stats.fb_n[i], 0, __ATOMIC_RELAXED);
  }
  for (int i = 0; i < VIRA_GPU_PROF_MAX; i++) {
    _vira_gpu_prof_ns[i] = 0;
    _vira_gpu_prof_n[i] = 0;
  }
}

/** Prints the counters; with `per` > 0 also per unit (per token). */
static inline void vira_gpu_stats_print(vira_string label, int64_t per) {
  _vira_gpu_stats_t *st = &_vira_gpu_stats;
  _vira_gpu_stats_peak();
  double p = per > 0 ? (double)per : 1.0;
  const char *u = per > 0 ? "/tok" : "";
  fprintf(stderr, "[gpu stats %.*s] backend=%s device=%s\n", label.len, (const char *)label.data,
          _vira_gpu.backend_name, _vira_gpu.device_name);
  fprintf(stderr, "  upload weights     : %8.1f MB%s  (%lld copies)\n",
          (double)st->h2d_w_bytes / 1048576.0 / p, u, (long long)st->h2d_w_n);
  fprintf(stderr, "  upload activations : %8.2f MB%s  (%.1f copies%s)\n",
          (double)st->h2d_a_bytes / 1048576.0 / p, u, (double)st->h2d_a_n / p, u);
  fprintf(stderr, "  copy back to host  : %8.2f MB%s  (%.1f copies%s, %.2f ms%s waiting)\n",
          (double)st->d2h_bytes / 1048576.0 / p, u, (double)st->d2h_n / p, u,
          (double)st->d2h_ns / 1e6 / p, u);
  fprintf(stderr, "  kernel launches    : %8.1f%s\n", (double)st->launches / p, u);
  fprintf(stderr, "  explicit waits     : %8.1f%s  (%.2f ms%s)\n", (double)st->waits / p, u,
          (double)st->wait_ns / 1e6 / p, u);
  fprintf(stderr, "  peak device memory : %8lld MB\n", (long long)(st->peak_bytes >> 20));
  bool any = false;
  for (int i = 0; i < VIRA_GPU_STAT_OPS; i++) {
    const char *nm = __atomic_load_n(&st->fb_name[i], __ATOMIC_ACQUIRE);
    if (nm == NULL) break;
    int64_t n = __atomic_load_n(&st->fb_n[i], __ATOMIC_RELAXED);
    if (n == 0) continue;
    if (!any) fprintf(stderr, "  CPU fallbacks      :");
    any = true;
    fprintf(stderr, " %s=%.1f%s", nm, (double)n / p, u);
  }
  if (any) fprintf(stderr, "\n");
  if (_vira_gpu_profiling()) {
    int64_t total = 0;
    for (int i = 0; i < VIRA_GPU_PROF_MAX && _vira_gpu_prof_name[i] != NULL; i++) total += _vira_gpu_prof_ns[i];
    fprintf(stderr, "  kernel time (VIRA_GPU_PROFILE, each launch waited for): %.2f ms%s\n", (double)total / 1e6 / p, u);
    bool used[VIRA_GPU_PROF_MAX] = {0};
    for (int shown = 0; shown < 12; shown++) {
      int best = -1;
      for (int i = 0; i < VIRA_GPU_PROF_MAX && _vira_gpu_prof_name[i] != NULL; i++) {
        if (!used[i] && _vira_gpu_prof_n[i] > 0 && (best < 0 || _vira_gpu_prof_ns[i] > _vira_gpu_prof_ns[best])) best = i;
      }
      if (best < 0) break;
      used[best] = true;
      fprintf(stderr, "    %-28s %8.3f ms%s %5.1f%%  %7.1f calls%s  %7.1f us/call\n", _vira_gpu_prof_name[best],
              (double)_vira_gpu_prof_ns[best] / 1e6 / p, u,
              total > 0 ? 100.0 * (double)_vira_gpu_prof_ns[best] / (double)total : 0.0,
              (double)_vira_gpu_prof_n[best] / p, u,
              (double)_vira_gpu_prof_ns[best] / 1e3 / (double)_vira_gpu_prof_n[best]);
    }
  }
}

static inline uint16_t _vira_f32_bits_to_f16(uint32_t x) {
  uint32_t sign = (x >> 31) & 1u;
  uint32_t exp = (x >> 23) & 0xFFu;
  uint32_t mant = x & 0x7FFFFFu;

  if (exp == 255) {
    if (mant != 0) {
      return (uint16_t)((sign << 15) | 0x7E00u);
    } else {
      return (uint16_t)((sign << 15) | 0x7C00u);
    }
  }

  int32_t new_exp = (int32_t)exp - 127 + 15;
  if (new_exp >= 31) {
    return (uint16_t)((sign << 15) | 0x7C00u);
  }
  if (new_exp <= 0) {
    if (new_exp < -10) {
      return (uint16_t)(sign << 15);
    }
    mant = mant | 0x800000u;
    uint32_t shift = (uint32_t)(1 - new_exp + 13);
    uint32_t half_mant = mant >> shift;
    if ((mant >> (shift - 1)) & 1u) {
      half_mant += 1;
    }
    return (uint16_t)((sign << 15) | half_mant);
  }

  uint32_t half_mant = mant >> 13;
  if ((mant >> 12) & 1u) {
    half_mant += 1;
    if (half_mant >= 0x0400u) {
      half_mant = 0;
      new_exp += 1;
      if (new_exp >= 31) {
        return (uint16_t)((sign << 15) | 0x7C00u);
      }
    }
  }

  return (uint16_t)((sign << 15) | ((uint32_t)new_exp << 10) | half_mant);
}

static inline bool _vira_f32_to_f16_block(const vira_f32 *src, uint16_t *dst,
                                         size_t n) {
  for (size_t i = 0; i < n; ++i) {
    union {
      float f;
      uint32_t u;
    } conv;
    conv.f = (float)src[i];
    dst[i] = _vira_f32_bits_to_f16(conv.u);
  }
  return true;
}

static inline vira_cl_int _vira_gpu_set_gemm_args(vira_cl_kernel k,
                                                  vira_cl_mem *a,
                                                  vira_cl_mem *b,
                                                  vira_cl_mem *c, int32_t d0,
                                                  int32_t d1, int32_t d2) {
  vira_cl_int e = 0;
  e |= _vira_gpu.clSetKernelArg(k, 0, sizeof(vira_cl_mem), a);
  e |= _vira_gpu.clSetKernelArg(k, 1, sizeof(vira_cl_mem), b);
  e |= _vira_gpu.clSetKernelArg(k, 2, sizeof(vira_cl_mem), c);
  e |= _vira_gpu.clSetKernelArg(k, 3, sizeof(int32_t), &d0);
  e |= _vira_gpu.clSetKernelArg(k, 4, sizeof(int32_t), &d1);
  e |= _vira_gpu.clSetKernelArg(k, 5, sizeof(int32_t), &d2);
  return e;
}

static inline void _vira_gpu_dump_build_log(vira_cl_program prog,
                                            vira_cl_device_id dev) {
  if (!_vira_gpu_debug() || _vira_gpu.clGetProgramBuildInfo == NULL) {
    return;
  }
  char blog[8192] = {0};
  if (_vira_gpu.clGetProgramBuildInfo(prog, dev, VIRA_CL_PROGRAM_BUILD_LOG,
                                      sizeof(blog) - 1, blog,
                                      NULL) == VIRA_CL_SUCCESS) {
    fprintf(stderr, "vira gpu: OpenCL build failed:\n%s\n", blog);
  }
}

static inline void _vira_gpu_free_weight_buffer_locked(_vira_gpu_cache_entry *e) {
  if (e->dev_buf != NULL && _vira_gpu.clReleaseMemObject) {
    _vira_gpu.clReleaseMemObject(e->dev_buf);
    e->dev_buf = NULL;
  }
  if (e->cu_buf != 0 && _vira_gpu.cuMemFree) {
    _vira_gpu.cuMemFree(e->cu_buf);
    e->cu_buf = 0;
  }
}

static inline void _vira_gpu_free_act_buffer_locked(_vira_gpu_act_entry *a) {
  if (a->dev_buf != NULL && _vira_gpu.clReleaseMemObject) {
    _vira_gpu.clReleaseMemObject(a->dev_buf);
    a->dev_buf = NULL;
  }
  if (a->cu_buf != 0 && _vira_gpu.cuMemFree) {
    _vira_gpu.cuMemFree(a->cu_buf);
    a->cu_buf = 0;
  }
  if (a->cu_q8_buf != 0 && _vira_gpu.cuMemFree) {
    _vira_gpu.cuMemFree(a->cu_q8_buf);
    a->cu_q8_buf = 0;
  }
  a->q8_bytes = 0;
  a->q8_epoch = 0;
}

static inline void _vira_gpu_cache_entry_reset(_vira_gpu_cache_entry *e) {
  e->host_ptr = NULL;
  e->elems = 0;
  e->bytes = 0;
  e->dev_buf = NULL;
  e->cu_buf = 0;
  e->last_used = 0;
  e->fmt = VIRA_WFMT_F32;
  e->uncacheable = false;
  e->resident = false;
}

static inline bool _vira_gpu_cuda_ensure_ctx_locked(void) {
  if (_vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_context == NULL) {
    return true;
  }
  if (_vira_tls_cu_ctx == _vira_gpu.cu_context &&
      _vira_tls_cu_ctx_gen == _vira_gpu.cu_ctx_gen) {
    return true;
  }
  if (_vira_gpu.cuCtxSetCurrent != NULL) {
    if (_vira_gpu.cuCtxSetCurrent(_vira_gpu.cu_context) != VIRA_CUDA_SUCCESS) {
      return false;
    }
    _vira_tls_cu_ctx = _vira_gpu.cu_context;
    _vira_tls_cu_ctx_gen = _vira_gpu.cu_ctx_gen;
  }
  return true;
}

static inline uint32_t _vira_gpu_bloom_idx(const vira_f32 *ptr) {
  uint64_t h = ((uint64_t)(uintptr_t)ptr >> 6) * 11400714819323198485ULL;
  return (uint32_t)((h >> 52) & 4095u);
}

static inline int32_t _vira_gpu_weight_slot_start(const vira_f32 *ptr) {
  uint64_t h = ((uint64_t)(uintptr_t)ptr >> 6) * 11400714819323198485ULL;
  return (int32_t)((h >> 52) & (VIRA_GPU_WEIGHT_CACHE_CAP - 1));
}

static inline uint32_t _vira_gpu_act_hash(const vira_f32 *ptr) {
  uint64_t h = ((uint64_t)(uintptr_t)ptr >> 6) * 11400714819323198485ULL;
  return (uint32_t)((h >> 54) & (VIRA_GPU_ACT_HASH_BUCKETS - 1));
}

static inline void _vira_gpu_act_hash_unlink_locked(_vira_gpu_act_entry *e) {
  if (e == NULL || e->hash_bucket_plus1 == 0) return;
  int32_t self_idx = (int32_t)(e - _vira_gpu.act_ring);
  int16_t self_p1 = (int16_t)(self_idx + 1);
  uint32_t b = (uint32_t)(e->hash_bucket_plus1 - 1);
  int16_t cur_p1 = _vira_gpu.act_buckets[b];
  int16_t prev_p1 = 0;
  while (cur_p1 != 0) {
    if (cur_p1 == self_p1) {
      if (prev_p1 == 0) {
        _vira_gpu.act_buckets[b] = e->hash_next_plus1;
      } else {
        _vira_gpu.act_ring[prev_p1 - 1].hash_next_plus1 = e->hash_next_plus1;
      }
      break;
    }
    prev_p1 = cur_p1;
    cur_p1 = _vira_gpu.act_ring[cur_p1 - 1].hash_next_plus1;
  }
  e->hash_next_plus1 = 0;
  e->hash_bucket_plus1 = 0;
}

static inline void _vira_gpu_act_hash_link_locked(_vira_gpu_act_entry *e,
                                                  const vira_f32 *ptr) {
  if (e == NULL || ptr == NULL) return;
  if (e->hash_bucket_plus1 != 0) {
    _vira_gpu_act_hash_unlink_locked(e);
  }
  uint32_t b = _vira_gpu_act_hash(ptr);
  int32_t self_idx = (int32_t)(e - _vira_gpu.act_ring);
  e->hash_next_plus1 = _vira_gpu.act_buckets[b];
  e->hash_bucket_plus1 = (uint16_t)(b + 1);
  _vira_gpu.act_buckets[b] = (int16_t)(self_idx + 1);
}

static inline _vira_gpu_act_entry *_vira_gpu_act_hash_find_locked(
    const vira_f32 *ptr) {
  if (ptr == NULL) return NULL;
  uint32_t b = _vira_gpu_act_hash(ptr);
  int16_t cur_p1 = _vira_gpu.act_buckets[b];
  while (cur_p1 != 0) {
    _vira_gpu_act_entry *e = &_vira_gpu.act_ring[cur_p1 - 1];
    if (e->host_ptr == ptr) {
      return e;
    }
    cur_p1 = e->hash_next_plus1;
  }
  return NULL;
}

static inline void _vira_gpu_mark_act_dirty_locked(_vira_gpu_act_entry *e,
                                                   const vira_f32 *ptr) {
  e->q8_bytes = 0;
  e->q8_epoch = 0;
  if (!e->dev_dirty && ptr != NULL) {
    e->dev_dirty = true;
    uint32_t bidx = _vira_gpu_bloom_idx(ptr);
    uint8_t cur = __atomic_load_n(&_vira_gpu.ptr_bloom[bidx], __ATOMIC_RELAXED);
    if (cur < 255u) {
      __atomic_store_n(&_vira_gpu.ptr_bloom[bidx], (uint8_t)(cur + 1u),
                       __ATOMIC_RELAXED);
    }
    __atomic_add_fetch(&_vira_gpu.dev_dirty_count, 1, __ATOMIC_RELEASE);
  }
}

static inline void _vira_gpu_clear_act_dirty_locked(_vira_gpu_act_entry *e) {
  if (e->dev_dirty) {
    e->dev_dirty = false;
    if (e->host_ptr != NULL) {
      uint32_t bidx = _vira_gpu_bloom_idx(e->host_ptr);
      uint8_t cur =
          __atomic_load_n(&_vira_gpu.ptr_bloom[bidx], __ATOMIC_RELAXED);
      if (cur > 0u && cur < 255u) {
        __atomic_store_n(&_vira_gpu.ptr_bloom[bidx], (uint8_t)(cur - 1u),
                         __ATOMIC_RELAXED);
      }
    }
    int32_t rem =
        __atomic_sub_fetch(&_vira_gpu.dev_dirty_count, 1, __ATOMIC_ACQ_REL);
    if (rem <= 0) {
      __atomic_store_n(&_vira_gpu.dev_dirty_count, 0, __ATOMIC_RELEASE);
      for (size_t i = 0; i < sizeof(_vira_gpu.ptr_bloom); ++i) {
        __atomic_store_n(&_vira_gpu.ptr_bloom[i], 0, __ATOMIC_RELAXED);
      }
    }
  }
}

static inline void _vira_gpu_act_entry_reset(_vira_gpu_act_entry *e) {
  _vira_gpu_clear_act_dirty_locked(e);
  _vira_gpu_act_hash_unlink_locked(e);
  e->host_ptr = NULL;
  e->bytes = 0;
  e->epoch = 0;
  e->q8_bytes = 0;
  e->q8_epoch = 0;
  e->last_used = 0;
  e->persistent = false;
}

static inline void _vira_gpu_dedup_host_ptr_locked(
    const vira_f32 *ptr, const _vira_gpu_act_entry *keep) {
  if (ptr == NULL) return;
  uint32_t b = _vira_gpu_act_hash(ptr);
  int16_t cur_p1 = _vira_gpu.act_buckets[b];
  while (cur_p1 != 0) {
    _vira_gpu_act_entry *e = &_vira_gpu.act_ring[cur_p1 - 1];
    int16_t next_p1 = e->hash_next_plus1;
    if (e != keep && e->host_ptr == ptr) {
      _vira_gpu_act_entry_reset(e);
    }
    cur_p1 = next_p1;
  }
}

static inline void _vira_gpu_act_bind_locked(_vira_gpu_act_entry *slot,
                                             const vira_f32 *ptr, size_t bytes,
                                             uint64_t ep, uint64_t now,
                                             bool persistent) {
  _vira_gpu_dedup_host_ptr_locked(ptr, slot);
  slot->host_ptr = ptr;
  slot->bytes = bytes;
  slot->epoch = ep;
  slot->q8_bytes = 0;
  slot->q8_epoch = 0;
  slot->last_used = now;
  slot->persistent = persistent;
  _vira_gpu_act_hash_link_locked(slot, ptr);
}

static inline void _vira_gpu_graph_invalidate_locked(void) {
  if (_vira_gpu.cu_graph_exec != NULL && _vira_gpu.cuGraphExecDestroy != NULL) {
    _vira_gpu.cuGraphExecDestroy(_vira_gpu.cu_graph_exec);
    _vira_gpu.cu_graph_exec = NULL;
  }
  _vira_gpu.cu_graph_key = 0;
  _vira_gpu.cu_graph_in_buf = 0;
  _vira_gpu.cu_graph_out_buf = 0;
}
static inline void _vira_gpu_graph_abort_locked(void) {
  if (!_vira_gpu.cu_graph_capturing) return;
  _vira_gpu.cu_graph_capturing = false;
  _vira_gpu.cu_graph_aborted = true;
  if (_vira_gpu.cuStreamEndCapture != NULL && _vira_gpu.cu_stream != NULL) {
    vira_cu_graph g = NULL;
    if (_vira_gpu.cuStreamEndCapture(_vira_gpu.cu_stream, &g) == VIRA_CUDA_SUCCESS && g != NULL &&
        _vira_gpu.cuGraphDestroy != NULL) {
      _vira_gpu.cuGraphDestroy(g);
    }
  }
}

static inline bool _vira_gpu_sync_slot_locked(_vira_gpu_act_entry *e) {
  if (e == NULL || !e->dev_dirty || e->host_ptr == NULL || e->bytes == 0) {
    if (e) _vira_gpu_clear_act_dirty_locked(e);
    return true;
  }
  if (_vira_gpu.cu_graph_capturing) _vira_gpu_graph_abort_locked();
  bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                     ? (e->cu_buf != 0)
                     : (e->dev_buf != NULL);
  if (!has_buf) {
    _vira_gpu_clear_act_dirty_locked(e);
    return false;
  }
  bool ok = false;
  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    if (_vira_gpu.cu_stream != NULL && _vira_gpu.cuStreamSynchronize != NULL) {
      _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
    }
    ok = (_vira_gpu.cuMemcpyDtoH((void *)e->host_ptr, e->cu_buf, e->bytes) ==
          VIRA_CUDA_SUCCESS);
  } else {
    ok = (_vira_gpu.clEnqueueReadBuffer(_vira_gpu.queue, e->dev_buf, 1, 0,
                                        e->bytes, (void *)e->host_ptr, 0, NULL,
                                        NULL) == VIRA_CL_SUCCESS);
  }
  if (ok) {
    _vira_gpu_clear_act_dirty_locked(e);
  }
  return ok;
}

static inline bool _vira_gpu_is_ptr_dirty_locked(const vira_f32 *ptr) {
  if (!_vira_gpu.available || ptr == NULL) return false;
  _vira_gpu_act_entry *e = _vira_gpu_act_hash_find_locked(ptr);
  if (e == NULL || !e->dev_dirty) return false;
  uint64_t ep = __atomic_load_n(&_vira_gpu.act_epoch, __ATOMIC_ACQUIRE);
  return e->epoch == ep;
}

static inline bool _vira_gpu_is_ptr_dirty(const vira_f32 *ptr) {
  if (ptr == NULL ||
      __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available) {
    return false;
  }
  if (__atomic_load_n(&_vira_gpu.dev_dirty_count, __ATOMIC_ACQUIRE) <= 0) {
    return false;
  }
  if (__atomic_load_n(&_vira_gpu.ptr_bloom[_vira_gpu_bloom_idx(ptr)],
                      __ATOMIC_RELAXED) == 0) {
    return false;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  bool dirty = _vira_gpu_is_ptr_dirty_locked(ptr);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return dirty;
}

static inline void _vira_gpu_sync_host(const vira_f32 *ptr) {
  if (_vira_gpu_kv_sync_host(ptr)) return; // FP16 KV cache: converted back on read
  if (ptr == NULL ||
      __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available) {
    return;
  }
  if (__atomic_load_n(&_vira_gpu.dev_dirty_count, __ATOMIC_ACQUIRE) <= 0) {
    return;
  }
  if (__atomic_load_n(&_vira_gpu.ptr_bloom[_vira_gpu_bloom_idx(ptr)],
                      __ATOMIC_RELAXED) == 0) {
    return;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (_vira_gpu_cuda_ensure_ctx_locked()) {
    _vira_gpu_act_entry *e = _vira_gpu_act_hash_find_locked(ptr);
    if (e != NULL && e->dev_dirty) {
      uint64_t ep = __atomic_load_n(&_vira_gpu.act_epoch, __ATOMIC_ACQUIRE);
      if (e->epoch == ep) {
        _vira_gpu_sync_slot_locked(e);
      }
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline void _vira_gpu_invalidate_activations(const void *arena_ptr) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available) {
    return;
  }
  if (arena_ptr == NULL) {
    __atomic_add_fetch(&_vira_gpu.act_epoch, 1, __ATOMIC_RELEASE);
    return;
  }
  const vira_arena *a = (const vira_arena *)arena_ptr;
  pthread_mutex_lock(&_vira_gpu.lock);
  for (int i = 0; i < VIRA_GPU_ACT_RING_CAP; ++i) {
    _vira_gpu_act_entry *e = &_vira_gpu.act_ring[i];
    if (!e->persistent && e->host_ptr != NULL &&
        vira_arena_contains(a, e->host_ptr)) {
      _vira_gpu_act_entry_reset(e);
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline bool _vira_gpu_is_activation_ptr_locked(const vira_f32 *ptr) {
  if (ptr == NULL) return false;
  _vira_gpu_act_entry *e = _vira_gpu_act_hash_find_locked(ptr);
  if (e == NULL) return false;
  uint64_t ep = __atomic_load_n(&_vira_gpu.act_epoch, __ATOMIC_ACQUIRE);
  if (e->epoch != ep) return false;
  return (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
             ? (e->cu_buf != 0)
             : (e->dev_buf != NULL);
}

static inline bool _vira_gpu_act_is_avoid(
    const _vira_gpu_act_entry *e, vira_cl_mem a1_cl, vira_cl_mem a2_cl,
    vira_cl_mem a3_cl, vira_cu_deviceptr a1_cu, vira_cu_deviceptr a2_cu,
    vira_cu_deviceptr a3_cu, const _vira_gpu_act_entry *avoid_slot) {
  if (e == avoid_slot) return true;
  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    return e->cu_buf != 0 &&
           (e->cu_buf == a1_cu || e->cu_buf == a2_cu || e->cu_buf == a3_cu);
  }
  return e->dev_buf != NULL &&
         (e->dev_buf == a1_cl || e->dev_buf == a2_cl || e->dev_buf == a3_cl);
}

static inline void _vira_gpu_evict_lru_bytes_ex_locked(
    size_t needed_bytes, const void *pin_w1, const void *pin_w2,
    vira_cl_mem avoid1_cl, vira_cl_mem avoid2_cl, vira_cl_mem avoid3_cl,
    vira_cu_deviceptr avoid1_cu, vira_cu_deviceptr avoid2_cu,
    vira_cu_deviceptr avoid3_cu, const _vira_gpu_act_entry *avoid_slot) {
  if (!_vira_gpu.available || needed_bytes == 0) return;
  int64_t cur_alloc =
      __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
  if (_vira_gpu.vram_budget_bytes <= 0 ||
      cur_alloc + (int64_t)needed_bytes <= _vira_gpu.vram_budget_bytes) {
    return;
  }

  uint64_t ep = __atomic_load_n(&_vira_gpu.act_epoch, __ATOMIC_ACQUIRE);
  while (cur_alloc + (int64_t)needed_bytes > _vira_gpu.vram_budget_bytes) {
    bool evicted = false;

    // Phase (a): Free pooled dead/expired act_ring buffers first
    for (int i = 0; i < VIRA_GPU_ACT_RING_CAP; ++i) {
      _vira_gpu_act_entry *e = &_vira_gpu.act_ring[i];
      if (_vira_gpu_act_is_avoid(e, avoid1_cl, avoid2_cl, avoid3_cl, avoid1_cu,
                                 avoid2_cu, avoid3_cu, avoid_slot)) {
        continue;
      }
      bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                         ? (e->cu_buf != 0)
                         : (e->dev_buf != NULL);
      if (has_buf && (e->host_ptr == NULL || e->epoch != ep)) {
        _vira_gpu_free_act_buffer_locked(e);
        __atomic_sub_fetch(&_vira_gpu.allocated_bytes,
                           (int64_t)(e->buf_cap + e->q8_buf_cap),
                           __ATOMIC_RELAXED);
        e->buf_cap = 0;
        e->q8_buf_cap = 0;
        _vira_gpu_act_entry_reset(e);
        evicted = true;
        break;
      }
    }
    if (evicted) {
      cur_alloc = __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
      continue;
    }

    // Phase (b): Evict LRU weight_cache entry (excluding pinned operands)
    int32_t oldest_w = -1;
    uint64_t oldest_w_clock = 0xFFFFFFFFFFFFFFFFULL;
    for (int32_t i = 0; i < VIRA_GPU_WEIGHT_CACHE_CAP; ++i) {
      _vira_gpu_cache_entry *e = &_vira_gpu.weight_cache[i];
      bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                         ? (e->cu_buf != 0)
                         : (e->dev_buf != NULL);
      if (has_buf && !e->uncacheable && !e->resident && e->host_ptr != pin_w1 &&
          e->host_ptr != pin_w2) {
        if (e->last_used < oldest_w_clock) {
          oldest_w_clock = e->last_used;
          oldest_w = i;
        }
      }
    }
    if (oldest_w >= 0) {
      _vira_gpu_cache_entry *slot = &_vira_gpu.weight_cache[oldest_w];
      _vira_gpu_free_weight_buffer_locked(slot);
      __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)slot->bytes,
                         __ATOMIC_RELAXED);
      _vira_gpu_cache_entry_reset(slot);
      cur_alloc = __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
      continue;
    }

    // Phase (c): Evict LRU non-persistent act_ring entry (sync host if dirty!)
    int oldest_a = -1;
    uint64_t oldest_a_clock = 0xFFFFFFFFFFFFFFFFULL;
    for (int i = 0; i < VIRA_GPU_ACT_RING_CAP; ++i) {
      _vira_gpu_act_entry *e = &_vira_gpu.act_ring[i];
      if (_vira_gpu_act_is_avoid(e, avoid1_cl, avoid2_cl, avoid3_cl, avoid1_cu,
                                 avoid2_cu, avoid3_cu, avoid_slot)) {
        continue;
      }
      bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                         ? (e->cu_buf != 0)
                         : (e->dev_buf != NULL);
      if (has_buf && !e->persistent && e->last_used < oldest_a_clock) {
        oldest_a_clock = e->last_used;
        oldest_a = i;
      }
    }
    if (oldest_a >= 0) {
      _vira_gpu_act_entry *e = &_vira_gpu.act_ring[oldest_a];
      if (e->dev_dirty && e->epoch == ep) {
        _vira_gpu_sync_slot_locked(e);
      }
      _vira_gpu_free_act_buffer_locked(e);
      __atomic_sub_fetch(&_vira_gpu.allocated_bytes,
                         (int64_t)(e->buf_cap + e->q8_buf_cap),
                         __ATOMIC_RELAXED);
      e->buf_cap = 0;
      e->q8_buf_cap = 0;
      _vira_gpu_act_entry_reset(e);
      cur_alloc = __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
      continue;
    }

    // Phase (d): Evict LRU persistent act_ring entry as last resort (sync host first!)
    int oldest_p = -1;
    uint64_t oldest_p_clock = 0xFFFFFFFFFFFFFFFFULL;
    for (int i = 0; i < VIRA_GPU_ACT_RING_CAP; ++i) {
      _vira_gpu_act_entry *e = &_vira_gpu.act_ring[i];
      if (_vira_gpu_act_is_avoid(e, avoid1_cl, avoid2_cl, avoid3_cl, avoid1_cu,
                                 avoid2_cu, avoid3_cu, avoid_slot)) {
        continue;
      }
      bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                         ? (e->cu_buf != 0)
                         : (e->dev_buf != NULL);
      if (has_buf && e->persistent && e->last_used < oldest_p_clock) {
        oldest_p_clock = e->last_used;
        oldest_p = i;
      }
    }
    if (oldest_p >= 0) {
      _vira_gpu_act_entry *e = &_vira_gpu.act_ring[oldest_p];
      if (e->dev_dirty && e->epoch == ep) {
        _vira_gpu_sync_slot_locked(e);
      }
      _vira_gpu_free_act_buffer_locked(e);
      __atomic_sub_fetch(&_vira_gpu.allocated_bytes,
                         (int64_t)(e->buf_cap + e->q8_buf_cap),
                         __ATOMIC_RELAXED);
      e->buf_cap = 0;
      e->q8_buf_cap = 0;
      _vira_gpu_act_entry_reset(e);
      cur_alloc = __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
      continue;
    }

    break;
  }
}

static inline void _vira_gpu_evict_lru_bytes_locked(size_t needed_bytes) {
  _vira_gpu_evict_lru_bytes_ex_locked(needed_bytes, NULL, NULL, NULL, NULL,
                                      NULL, 0, 0, 0, NULL);
}

static inline _vira_gpu_act_entry *_vira_gpu_find_or_alloc_act_slot_locked(
    size_t needed_bytes, vira_cl_mem avoid1_cl, vira_cl_mem avoid2_cl,
    vira_cl_mem avoid3_cl, vira_cu_deviceptr avoid1_cu,
    vira_cu_deviceptr avoid2_cu, vira_cu_deviceptr avoid3_cu,
    const void *pin_w1, const void *pin_w2, vira_cl_int *out_err) {
  uint64_t ep = __atomic_load_n(&_vira_gpu.act_epoch, __ATOMIC_ACQUIRE);
  uint64_t now = ++_vira_gpu.access_clock;

  int tier0_fit = -1;
  size_t tier0_fit_cap = (size_t)-1;
  int tier0_empty = -1;
  int tier0_small = -1;
  size_t tier0_small_cap = (size_t)-1;
  int tier1_lru = -1;
  uint64_t tier1_clock = 0xFFFFFFFFFFFFFFFFULL;
  int tier2_lru = -1;
  uint64_t tier2_clock = 0xFFFFFFFFFFFFFFFFULL;

  for (int i = 0; i < VIRA_GPU_ACT_RING_CAP; ++i) {
    _vira_gpu_act_entry *e = &_vira_gpu.act_ring[i];
    if (_vira_gpu_act_is_avoid(e, avoid1_cl, avoid2_cl, avoid3_cl, avoid1_cu,
                               avoid2_cu, avoid3_cu, NULL)) {
      continue;
    }
    bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                       ? (e->cu_buf != 0)
                       : (e->dev_buf != NULL);
    if (!has_buf) {
      if (tier0_empty < 0) tier0_empty = i;
      continue;
    }
    if (e->host_ptr == NULL || e->epoch != ep) {
      if (e->buf_cap >= needed_bytes) {
        if (e->buf_cap < tier0_fit_cap) {
          tier0_fit_cap = e->buf_cap;
          tier0_fit = i;
        }
      } else {
        if (e->buf_cap < tier0_small_cap) {
          tier0_small_cap = e->buf_cap;
          tier0_small = i;
        }
      }
      continue;
    }
    if (!e->persistent) {
      if (e->last_used < tier1_clock) {
        tier1_clock = e->last_used;
        tier1_lru = i;
      }
    } else {
      if (e->last_used < tier2_clock) {
        tier2_clock = e->last_used;
        tier2_lru = i;
      }
    }
  }

  int best_slot = -1;
  if (tier0_fit >= 0) best_slot = tier0_fit;
  else if (tier0_empty >= 0) best_slot = tier0_empty;
  else if (tier0_small >= 0) best_slot = tier0_small;
  else if (tier1_lru >= 0) best_slot = tier1_lru;
  else best_slot = tier2_lru;

  if (best_slot < 0) {
    *out_err = VIRA_CL_ERR_NO_ROOM;
    return NULL;
  }

  _vira_gpu_act_entry *slot = &_vira_gpu.act_ring[best_slot];
  if (slot->dev_dirty && slot->epoch == ep && slot->host_ptr != NULL) {
    if (!_vira_gpu_sync_slot_locked(slot)) {
      *out_err = VIRA_CL_ERR_NO_ROOM;
      return NULL;
    }
  }
  _vira_gpu_act_entry_reset(slot);

  bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                     ? (slot->cu_buf != 0)
                     : (slot->dev_buf != NULL);
  if (!has_buf || slot->buf_cap < needed_bytes) {
    if (has_buf) {
      _vira_gpu_free_act_buffer_locked(slot);
      __atomic_sub_fetch(&_vira_gpu.allocated_bytes,
                         (int64_t)(slot->buf_cap + slot->q8_buf_cap),
                         __ATOMIC_RELAXED);
      slot->buf_cap = 0;
      slot->q8_buf_cap = 0;
    }
    size_t new_cap = (needed_bytes < (1024ULL * 1024ULL))
                         ? (1024ULL * 1024ULL)
                         : ((needed_bytes + 65535ULL) & ~65535ULL);
    _vira_gpu_evict_lru_bytes_ex_locked(new_cap, pin_w1, pin_w2, avoid1_cl,
                                        avoid2_cl, avoid3_cl, avoid1_cu,
                                        avoid2_cu, avoid3_cu, slot);
    int64_t cur_alloc =
        __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
    if (_vira_gpu.vram_budget_bytes > 0 &&
        cur_alloc + (int64_t)new_cap > _vira_gpu.vram_budget_bytes) {
      *out_err = VIRA_CL_ERR_NO_ROOM;
      return NULL;
    }
    if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
      vira_cu_deviceptr nb = 0;
      if (_vira_gpu.cu_graph_capturing) _vira_gpu_graph_abort_locked();
      _vira_gpu_graph_invalidate_locked();
      if (_vira_gpu.cuMemAlloc(&nb, new_cap) != VIRA_CUDA_SUCCESS || nb == 0) {
        *out_err = VIRA_CL_ERR_NO_ROOM;
        return NULL;
      }
      slot->cu_buf = nb;
    } else {
      vira_cl_int err = 0;
      vira_cl_mem nb = _vira_gpu.clCreateBuffer(
          _vira_gpu.context, VIRA_CL_MEM_READ_WRITE, new_cap, NULL, &err);
      if (err != VIRA_CL_SUCCESS || nb == NULL) {
        *out_err = (err != VIRA_CL_SUCCESS) ? err : VIRA_CL_ERR_NO_ROOM;
        return NULL;
      }
      slot->dev_buf = nb;
    }
    slot->buf_cap = new_cap;
    __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)new_cap,
                       __ATOMIC_RELAXED);
  }

  slot->host_ptr = NULL;
  slot->bytes = needed_bytes;
  slot->epoch = ep;
  slot->last_used = now;
  *out_err = VIRA_CL_SUCCESS;
  return slot;
}

static inline _vira_gpu_act_entry *_vira_gpu_get_or_upload_activation_locked(
    const vira_f32 *ptr, size_t bytes, bool persistent, bool *out_hit,
    vira_cl_mem avoid1_cl, vira_cl_mem avoid2_cl, vira_cu_deviceptr avoid1_cu,
    vira_cu_deviceptr avoid2_cu, const void *pin_w, vira_cl_int *out_err) {
  uint64_t ep = __atomic_load_n(&_vira_gpu.act_epoch, __ATOMIC_ACQUIRE);
  uint64_t now = ++_vira_gpu.access_clock;

  // 1. Check for residency hit via O(1) host-pointer hash index
  _vira_gpu_act_entry *hit = _vira_gpu_act_hash_find_locked(ptr);
  if (hit != NULL) {
    bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                       ? (hit->cu_buf != 0)
                       : (hit->dev_buf != NULL);
    if (has_buf && hit->epoch == ep && hit->bytes == bytes) {
      hit->last_used = now;
      if (persistent) hit->persistent = true;
      if (out_hit) *out_hit = true;
      *out_err = VIRA_CL_SUCCESS;
      return hit;
    }
    if (hit->dev_dirty && hit->epoch == ep) {
      _vira_gpu_sync_slot_locked(hit);
    }
    _vira_gpu_act_entry_reset(hit);
  }

  // 2. Cache miss: find capacity-smart or LRU slot and upload from host
  if (out_hit) *out_hit = false;
  _vira_gpu_act_entry *slot = _vira_gpu_find_or_alloc_act_slot_locked(
      bytes, avoid1_cl, avoid2_cl, NULL, avoid1_cu, avoid2_cu, 0, pin_w, NULL,
      out_err);
  if (slot == NULL) {
    return NULL;
  }
  _vira_rt_ensure_fp32_host_ptr(ptr);

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    bool h2d_ok = false;
    if (_vira_gpu.cuMemcpyHtoDAsync != NULL && _vira_gpu.cu_stream != NULL) {
      h2d_ok = (_vira_gpu.cuMemcpyHtoDAsync(slot->cu_buf, ptr, bytes,
                                            _vira_gpu.cu_stream) ==
                VIRA_CUDA_SUCCESS);
    } else {
      h2d_ok = (_vira_gpu.cuMemcpyHtoD(slot->cu_buf, ptr, bytes) ==
                VIRA_CUDA_SUCCESS);
    }
    if (!h2d_ok) {
      _vira_gpu_act_entry_reset(slot);
      *out_err = VIRA_CL_ERR_NO_ROOM;
      return NULL;
    }
  } else {
    vira_cl_int err = _vira_gpu.clEnqueueWriteBuffer(
        _vira_gpu.queue, slot->dev_buf, 1, 0, bytes, ptr, 0, NULL, NULL);
    if (err != VIRA_CL_SUCCESS) {
      _vira_gpu_act_entry_reset(slot);
      *out_err = err;
      return NULL;
    }
  }

  _vira_gpu_act_bind_locked(slot, ptr, bytes, ep, now, persistent);
  *out_err = VIRA_CL_SUCCESS;
  return slot;
}

static inline _vira_gpu_act_entry *_vira_gpu_alloc_activation_slot_locked(
    size_t needed_bytes, vira_cl_mem avoid1_cl, vira_cl_mem avoid2_cl,
    vira_cl_mem avoid3_cl, vira_cu_deviceptr avoid1_cu,
    vira_cu_deviceptr avoid2_cu, vira_cu_deviceptr avoid3_cu,
    const void *pin_w1, const void *pin_w2, vira_cl_int *out_err) {
  return _vira_gpu_find_or_alloc_act_slot_locked(
      needed_bytes, avoid1_cl, avoid2_cl, avoid3_cl, avoid1_cu, avoid2_cu,
      avoid3_cu, pin_w1, pin_w2, out_err);
}

static inline void _vira_gpu_evict_weight_ptr_locked(const vira_f32 *host_ptr) {
  if (!_vira_gpu.available || host_ptr == NULL) {
    return;
  }
  int32_t start_slot = _vira_gpu_weight_slot_start(host_ptr);

  for (int32_t probe = 0; probe < VIRA_GPU_WEIGHT_PROBE_LEN; ++probe) {
    int32_t idx = (start_slot + probe) & (VIRA_GPU_WEIGHT_CACHE_CAP - 1);
    _vira_gpu_cache_entry *e = &_vira_gpu.weight_cache[idx];
    if (e->host_ptr == host_ptr) {
      _vira_gpu_free_weight_buffer_locked(e);
      __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)e->bytes,
                         __ATOMIC_RELAXED);
      _vira_gpu_cache_entry_reset(e);
    }
  }
}

static inline void _vira_gpu_evict_ptr_locked(const vira_f32 *host_ptr) {
  if (!_vira_gpu.available || host_ptr == NULL) {
    return;
  }
  _vira_gpu_dedup_host_ptr_locked(host_ptr, NULL);
  _vira_gpu_evict_weight_ptr_locked(host_ptr);
  _vira_gpu_kv_host_newer_locked(host_ptr); // the host wrote an FP16 KV cache tensor
}

static inline void _vira_gpu_evict_ptr(const vira_f32 *host_ptr) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available || host_ptr == NULL) {
    return;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (_vira_gpu_cuda_ensure_ctx_locked()) {
    _vira_gpu_evict_ptr_locked(host_ptr);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline void _vira_gpu_evict_all_locked(void) {
  if (!_vira_gpu.available) {
    return;
  }
  for (int32_t i = 0; i < VIRA_GPU_WEIGHT_CACHE_CAP; ++i) {
    _vira_gpu_free_weight_buffer_locked(&_vira_gpu.weight_cache[i]);
    _vira_gpu_cache_entry_reset(&_vira_gpu.weight_cache[i]);
  }
  for (int32_t i = 0; i < VIRA_GPU_ACT_RING_CAP; ++i) {
    _vira_gpu_free_act_buffer_locked(&_vira_gpu.act_ring[i]);
    _vira_gpu.act_ring[i].buf_cap = 0;
    _vira_gpu.act_ring[i].q8_buf_cap = 0;
    _vira_gpu_act_entry_reset(&_vira_gpu.act_ring[i]);
  }
  memset(_vira_gpu.act_buckets, 0, sizeof(_vira_gpu.act_buckets));
  if (_vira_gpu.cl_argmax_vals != NULL && _vira_gpu.clReleaseMemObject) {
    _vira_gpu.clReleaseMemObject(_vira_gpu.cl_argmax_vals);
    _vira_gpu.cl_argmax_vals = NULL;
  }
  if (_vira_gpu.cl_argmax_idxs != NULL && _vira_gpu.clReleaseMemObject) {
    _vira_gpu.clReleaseMemObject(_vira_gpu.cl_argmax_idxs);
    _vira_gpu.cl_argmax_idxs = NULL;
  }
  if (_vira_gpu.cu_argmax_vals != 0 && _vira_gpu.cuMemFree) {
    _vira_gpu.cuMemFree(_vira_gpu.cu_argmax_vals);
    _vira_gpu.cu_argmax_vals = 0;
  }
  if (_vira_gpu.cu_argmax_idxs != 0 && _vira_gpu.cuMemFree) {
    _vira_gpu.cuMemFree(_vira_gpu.cu_argmax_idxs);
    _vira_gpu.cu_argmax_idxs = 0;
  }
  if (_vira_gpu.argmax_host_vals != NULL) {
    free(_vira_gpu.argmax_host_vals);
    _vira_gpu.argmax_host_vals = NULL;
  }
  if (_vira_gpu.argmax_host_idxs != NULL) {
    free(_vira_gpu.argmax_host_idxs);
    _vira_gpu.argmax_host_idxs = NULL;
  }
  _vira_gpu.argmax_cap = 0;
  __atomic_store_n(&_vira_gpu.dev_dirty_count, 0, __ATOMIC_RELEASE);
  for (size_t i = 0; i < sizeof(_vira_gpu.ptr_bloom); ++i) {
    __atomic_store_n(&_vira_gpu.ptr_bloom[i], 0, __ATOMIC_RELAXED);
  }
  _vira_gpu.vram_saturated = false;
  __atomic_store_n(&_vira_gpu.allocated_bytes, 0, __ATOMIC_RELAXED);
  _vira_gpu_invalidate_activations(NULL);
}

static inline void _vira_gpu_clone_quant_impl(const vira_f32 *dst_ptr,
                                         const vira_f32 *src_ptr) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available || !_vira_gpu.enabled || dst_ptr == NULL ||
      src_ptr == NULL || dst_ptr == src_ptr) {
    return;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }

  int32_t s_start = _vira_gpu_weight_slot_start(src_ptr);
  _vira_gpu_cache_entry *src_e = NULL;
  for (int32_t probe = 0; probe < VIRA_GPU_WEIGHT_PROBE_LEN; ++probe) {
    int32_t idx = (s_start + probe) & (VIRA_GPU_WEIGHT_CACHE_CAP - 1);
    _vira_gpu_cache_entry *e = &_vira_gpu.weight_cache[idx];
    bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                       ? (e->cu_buf != 0)
                       : (e->dev_buf != NULL);
    if (e->host_ptr == src_ptr && !e->uncacheable && has_buf &&
        e->fmt >= VIRA_WFMT_F16) {
      src_e = e;
      break;
    }
  }
  if (src_e == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }

  size_t raw_bytes = src_e->bytes;
  size_t elems = src_e->elems;
  _vira_gpu_wfmt fmt = src_e->fmt;
  vira_cu_deviceptr src_cu = src_e->cu_buf;
  vira_cl_mem src_cl = src_e->dev_buf;

  _vira_gpu_evict_lru_bytes_ex_locked(raw_bytes, src_ptr, NULL, NULL, NULL,
                                      NULL, 0, 0, 0, NULL);
  int64_t cur_alloc =
      __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
  if (_vira_gpu.vram_budget_bytes > 0 &&
      cur_alloc + (int64_t)raw_bytes > _vira_gpu.vram_budget_bytes) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }

  int32_t d_start = _vira_gpu_weight_slot_start(dst_ptr);
  int32_t empty_slot = -1;
  int32_t oldest_probe = -1;
  uint64_t oldest_clock = 0xFFFFFFFFFFFFFFFFULL;
  for (int32_t probe = 0; probe < VIRA_GPU_WEIGHT_PROBE_LEN; ++probe) {
    int32_t idx = (d_start + probe) & (VIRA_GPU_WEIGHT_CACHE_CAP - 1);
    _vira_gpu_cache_entry *e = &_vira_gpu.weight_cache[idx];
    if (e->host_ptr == dst_ptr) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      return;
    }
    if (empty_slot < 0 && e->host_ptr == NULL) {
      empty_slot = idx;
    }
    if (!e->uncacheable && e->host_ptr != src_ptr &&
        e->last_used < oldest_clock) {
      oldest_clock = e->last_used;
      oldest_probe = idx;
    }
  }
  if (empty_slot < 0 && oldest_probe >= 0) {
    _vira_gpu_cache_entry *ev = &_vira_gpu.weight_cache[oldest_probe];
    _vira_gpu_free_weight_buffer_locked(ev);
    __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)ev->bytes,
                       __ATOMIC_RELAXED);
    _vira_gpu_cache_entry_reset(ev);
    empty_slot = oldest_probe;
  }
  if (empty_slot < 0) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    vira_cu_deviceptr dst_cu = 0;
    if (_vira_gpu.cuMemAlloc(&dst_cu, raw_bytes) == VIRA_CUDA_SUCCESS &&
        dst_cu != 0) {
      bool ok = false;
      if (_vira_gpu.cuMemcpyDtoDAsync && _vira_gpu.cu_stream) {
        ok = (_vira_gpu.cuMemcpyDtoDAsync(dst_cu, src_cu, raw_bytes,
                                          _vira_gpu.cu_stream) ==
              VIRA_CUDA_SUCCESS);
      } else if (_vira_gpu.cuMemcpyDtoD) {
        if (_vira_gpu.cuStreamSynchronize && _vira_gpu.cu_stream) {
          _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
        }
        ok = (_vira_gpu.cuMemcpyDtoD(dst_cu, src_cu, raw_bytes) ==
              VIRA_CUDA_SUCCESS);
      }
      if (ok) {
        _vira_gpu_cache_entry *slot = &_vira_gpu.weight_cache[empty_slot];
        slot->host_ptr = dst_ptr;
        slot->elems = elems;
        slot->bytes = raw_bytes;
        slot->cu_buf = dst_cu;
        slot->dev_buf = NULL;
        slot->last_used = ++_vira_gpu.access_clock;
        slot->fmt = fmt;
        slot->uncacheable = false;
        __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)raw_bytes,
                           __ATOMIC_RELAXED);
      } else {
        _vira_gpu.cuMemFree(dst_cu);
      }
    }
  } else {
    vira_cl_int err = 0;
    vira_cl_mem dst_cl = _vira_gpu.clCreateBuffer(
        _vira_gpu.context, VIRA_CL_MEM_READ_ONLY, raw_bytes, NULL, &err);
    if (err == VIRA_CL_SUCCESS && dst_cl != NULL) {
      bool ok = false;
      if (_vira_gpu.clEnqueueCopyBuffer) {
        ok = (_vira_gpu.clEnqueueCopyBuffer(_vira_gpu.queue, src_cl, dst_cl, 0,
                                            0, raw_bytes, 0, NULL, NULL) ==
              VIRA_CL_SUCCESS);
      } else {
        void *tmp = malloc(raw_bytes);
        if (tmp != NULL) {
          if (_vira_gpu.clEnqueueReadBuffer(_vira_gpu.queue, src_cl, 1, 0,
                                            raw_bytes, tmp, 0, NULL, NULL) ==
                  VIRA_CL_SUCCESS &&
              _vira_gpu.clEnqueueWriteBuffer(_vira_gpu.queue, dst_cl, 1, 0,
                                             raw_bytes, tmp, 0, NULL, NULL) ==
                  VIRA_CL_SUCCESS) {
            ok = true;
          }
          free(tmp);
        }
      }
      if (ok) {
        _vira_gpu_cache_entry *slot = &_vira_gpu.weight_cache[empty_slot];
        slot->host_ptr = dst_ptr;
        slot->elems = elems;
        slot->bytes = raw_bytes;
        slot->dev_buf = dst_cl;
        slot->cu_buf = 0;
        slot->last_used = ++_vira_gpu.access_clock;
        slot->fmt = fmt;
        slot->uncacheable = false;
        __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)raw_bytes,
                           __ATOMIC_RELAXED);
      } else {
        _vira_gpu.clReleaseMemObject(dst_cl);
      }
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline void _vira_gpu_register_quant_impl(const vira_f32 *host_ptr,
                                            uint32_t gguf_dtype,
                                            const void *raw_blocks,
                                            size_t raw_bytes, size_t elems) {
  if (!_vira_gpu.enabled || host_ptr == NULL || raw_blocks == NULL ||
      raw_bytes == 0 || elems == 0) {
    return;
  }
  vira_gpu_init();
  if (!_vira_gpu.available || !_vira_gpu.enabled) {
    return;
  }
  _vira_gpu_wfmt fmt;
  switch (gguf_dtype) {
  case 1:  fmt = VIRA_WFMT_F16; break;
  case 2:  if ((elems & 31) != 0) return; fmt = VIRA_WFMT_Q4_0; break;
  case 3:  if ((elems & 31) != 0) return; fmt = VIRA_WFMT_Q4_1; break;
  case 6:  if ((elems & 31) != 0) return; fmt = VIRA_WFMT_Q5_0; break;
  case 7:  if ((elems & 31) != 0) return; fmt = VIRA_WFMT_Q5_1; break;
  case 8:  if ((elems & 31) != 0) return; fmt = VIRA_WFMT_Q8_0; break;
  case 12: if ((elems & 255) != 0) return; fmt = VIRA_WFMT_Q4_K; break;
  case 13: if ((elems & 255) != 0) return; fmt = VIRA_WFMT_Q5_K; break;
  case 14: if ((elems & 255) != 0) return; fmt = VIRA_WFMT_Q6_K; break;
  default: return;
  }

  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }
  _vira_gpu_dedup_host_ptr_locked(host_ptr, NULL);
  _vira_gpu_evict_lru_bytes_locked(raw_bytes);
  int64_t cur_alloc =
      __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
  if (_vira_gpu.vram_budget_bytes > 0 &&
      cur_alloc + (int64_t)raw_bytes > _vira_gpu.vram_budget_bytes) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }

  int32_t start_slot = _vira_gpu_weight_slot_start(host_ptr);
  int32_t empty_slot = -1;
  int32_t oldest_probe = -1;
  uint64_t oldest_clock = 0xFFFFFFFFFFFFFFFFULL;

  for (int32_t probe = 0; probe < VIRA_GPU_WEIGHT_PROBE_LEN; ++probe) {
    int32_t idx = (start_slot + probe) & (VIRA_GPU_WEIGHT_CACHE_CAP - 1);
    if (_vira_gpu.weight_cache[idx].host_ptr == host_ptr) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      return;
    }
    if (empty_slot < 0 && _vira_gpu.weight_cache[idx].host_ptr == NULL) {
      empty_slot = idx;
    }
    if (!_vira_gpu.weight_cache[idx].uncacheable &&
        _vira_gpu.weight_cache[idx].last_used < oldest_clock) {
      oldest_clock = _vira_gpu.weight_cache[idx].last_used;
      oldest_probe = idx;
    }
  }

  if (empty_slot < 0 && oldest_probe >= 0) {
    _vira_gpu_cache_entry *ev = &_vira_gpu.weight_cache[oldest_probe];
    _vira_gpu_free_weight_buffer_locked(ev);
    __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)ev->bytes,
                       __ATOMIC_RELAXED);
    _vira_gpu_cache_entry_reset(ev);
    empty_slot = oldest_probe;
  }

  if (empty_slot < 0) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    vira_cu_deviceptr cu_b = 0;
    if (_vira_gpu.cuMemAlloc(&cu_b, raw_bytes) == VIRA_CUDA_SUCCESS && cu_b != 0) {
      if (_vira_gpu.cuMemcpyHtoD(cu_b, raw_blocks, raw_bytes) == VIRA_CUDA_SUCCESS) {
        _vira_gpu_cache_entry *slot = &_vira_gpu.weight_cache[empty_slot];
        slot->host_ptr = host_ptr;
        slot->elems = elems;
        slot->bytes = raw_bytes;
        slot->cu_buf = cu_b;
        slot->dev_buf = NULL;
        slot->last_used = ++_vira_gpu.access_clock;
        slot->fmt = fmt;
        slot->uncacheable = false;
        __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)raw_bytes,
                           __ATOMIC_RELAXED);
      } else {
        _vira_gpu.cuMemFree(cu_b);
      }
    }
  } else {
    vira_cl_int err = 0;
    vira_cl_mem buf = _vira_gpu.clCreateBuffer(
        _vira_gpu.context, VIRA_CL_MEM_READ_ONLY | VIRA_CL_MEM_COPY_HOST_PTR,
        raw_bytes, (void *)raw_blocks, &err);
    if (err == VIRA_CL_SUCCESS && buf != NULL) {
      _vira_gpu_cache_entry *slot = &_vira_gpu.weight_cache[empty_slot];
      slot->host_ptr = host_ptr;
      slot->elems = elems;
      slot->bytes = raw_bytes;
      slot->dev_buf = buf;
      slot->cu_buf = 0;
      slot->last_used = ++_vira_gpu.access_clock;
      slot->fmt = fmt;
      slot->uncacheable = false;
      __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)raw_bytes,
                         __ATOMIC_RELAXED);
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline _vira_gpu_cache_entry *_vira_gpu_get_or_upload_weight_locked_impl(
    const vira_f32 *host_ptr, size_t elems, bool prefer_half,
    bool allow_quant_or_half, _vira_gpu_wfmt *out_fmt, vira_cl_int *out_err) {
  int32_t start_slot = _vira_gpu_weight_slot_start(host_ptr);
  uint64_t now = ++_vira_gpu.access_clock;

  int32_t empty_slot = -1;
  int32_t oldest_probe = -1;
  uint64_t oldest_clock = 0xFFFFFFFFFFFFFFFFULL;

  for (int32_t probe = 0; probe < VIRA_GPU_WEIGHT_PROBE_LEN; ++probe) {
    int32_t idx = (start_slot + probe) & (VIRA_GPU_WEIGHT_CACHE_CAP - 1);
    _vira_gpu_cache_entry *e = &_vira_gpu.weight_cache[idx];
    if (e->host_ptr == host_ptr && e->elems == elems) {
      if (e->uncacheable) {
        *out_err = VIRA_CL_ERR_NO_ROOM;
        return NULL;
      }
      bool has_buf = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                         ? (e->cu_buf != 0)
                         : (e->dev_buf != NULL);
      if (has_buf) {
        if (!allow_quant_or_half && e->fmt != VIRA_WFMT_F32) {
          *out_err = VIRA_CL_SUCCESS;
          return NULL;
        }
        e->last_used = now;
        if (out_fmt) *out_fmt = e->fmt;
        *out_err = VIRA_CL_SUCCESS;
        return e;
      }
    }
    if (empty_slot < 0 && e->host_ptr == NULL) {
      empty_slot = idx;
    }
    if (!e->uncacheable && !e->resident && e->last_used < oldest_clock) {
      oldest_clock = e->last_used;
      oldest_probe = idx;
    }
  }

  if (empty_slot < 0 && oldest_probe >= 0) {
    _vira_gpu_cache_entry *ev = &_vira_gpu.weight_cache[oldest_probe];
    _vira_gpu_free_weight_buffer_locked(ev);
    __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)ev->bytes,
                       __ATOMIC_RELAXED);
    _vira_gpu_cache_entry_reset(ev);
    empty_slot = oldest_probe;
  }

  if (empty_slot < 0) {
    *out_err = VIRA_CL_ERR_NO_ROOM;
    return NULL;
  }

  bool use_quant = false;
  const void *quant_raw_q = NULL;
  size_t quant_bytes = 0;
  _vira_gpu_wfmt quant_fmt = VIRA_WFMT_F32;
  if (allow_quant_or_half) {
    uint32_t q_dtype = 0;
    size_t q_elems = 0;
    if (_vira_rt_quant_try_get(host_ptr, &q_dtype, &quant_raw_q, &quant_bytes,
                               &q_elems) &&
        quant_raw_q != NULL && quant_bytes > 0 && q_elems == elems) {
      bool q_ok = true;
      switch (q_dtype) {
      case 1:  quant_fmt = VIRA_WFMT_F16; break;
      case 2:  if ((elems & 31) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q4_0; break;
      case 3:  if ((elems & 31) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q4_1; break;
      case 6:  if ((elems & 31) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q5_0; break;
      case 7:  if ((elems & 31) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q5_1; break;
      case 8:  if ((elems & 31) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q8_0; break;
      case 12: if ((elems & 255) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q4_K; break;
      case 13: if ((elems & 255) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q5_K; break;
      case 14: if ((elems & 255) != 0) q_ok = false; quant_fmt = VIRA_WFMT_Q6_K; break;
      default: q_ok = false; break;
      }
      if (q_ok) {
        use_quant = true;
      }
    }
  }

  const size_t bytes = use_quant
      ? quant_bytes
      : (elems * (prefer_half ? sizeof(uint16_t) : sizeof(vira_f32)));
  _vira_gpu_evict_lru_bytes_locked(bytes);

  _vira_gpu_cache_entry *slot = &_vira_gpu.weight_cache[empty_slot];
  slot->host_ptr = host_ptr;
  slot->elems = elems;
  slot->bytes = bytes;
  slot->dev_buf = NULL;
  slot->cu_buf = 0;
  slot->last_used = now;
  slot->fmt = use_quant ? quant_fmt : (prefer_half ? VIRA_WFMT_F16 : VIRA_WFMT_F32);
  slot->uncacheable = true;

  int64_t cur_alloc =
      __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
  if (_vira_gpu.vram_budget_bytes > 0 &&
      cur_alloc + (int64_t)bytes > _vira_gpu.vram_budget_bytes) {
    _vira_gpu_cache_entry_reset(slot);
    *out_err = VIRA_CL_ERR_NO_ROOM;
    return NULL;
  }

  if (!use_quant) {
    _vira_rt_ensure_fp32_host_ptr(host_ptr);
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    vira_cu_deviceptr cu_b = 0;
    if (_vira_gpu.cu_graph_capturing) _vira_gpu_graph_abort_locked();
    _vira_gpu_graph_invalidate_locked();
    if (_vira_gpu.cuMemAlloc(&cu_b, bytes) != VIRA_CUDA_SUCCESS || cu_b == 0) {
      _vira_gpu.vram_saturated = true;
      _vira_gpu_cache_entry_reset(slot);
      *out_err = VIRA_CL_ERR_NO_ROOM;
      return NULL;
    }
    if (use_quant) {
      if (_vira_gpu.cuMemcpyHtoD(cu_b, quant_raw_q, bytes) != VIRA_CUDA_SUCCESS) {
        _vira_gpu.cuMemFree(cu_b);
        _vira_gpu_cache_entry_reset(slot);
        *out_err = VIRA_CL_ERR_NO_ROOM;
        return NULL;
      }
    } else if (prefer_half) {
      uint16_t *tmp = (uint16_t *)malloc(bytes);
      if (tmp == NULL || !_vira_f32_to_f16_block(host_ptr, tmp, elems) ||
          _vira_gpu.cuMemcpyHtoD(cu_b, tmp, bytes) != VIRA_CUDA_SUCCESS) {
        if (tmp) free(tmp);
        _vira_gpu.cuMemFree(cu_b);
        _vira_gpu_cache_entry_reset(slot);
        *out_err = VIRA_CL_ERR_FP16_RANGE;
        return NULL;
      }
      free(tmp);
    } else {
      if (_vira_gpu.cuMemcpyHtoD(cu_b, host_ptr, bytes) != VIRA_CUDA_SUCCESS) {
        _vira_gpu.cuMemFree(cu_b);
        _vira_gpu_cache_entry_reset(slot);
        *out_err = VIRA_CL_ERR_NO_ROOM;
        return NULL;
      }
    }
    slot->cu_buf = cu_b;
  } else {
    vira_cl_int err = 0;
    vira_cl_mem buf = NULL;
    if (use_quant) {
      buf = _vira_gpu.clCreateBuffer(
          _vira_gpu.context, VIRA_CL_MEM_READ_ONLY | VIRA_CL_MEM_COPY_HOST_PTR,
          bytes, (void *)quant_raw_q, &err);
    } else if (prefer_half) {
      const size_t chunk = elems < VIRA_GPU_UPLOAD_CHUNK_ELEMS ? elems : VIRA_GPU_UPLOAD_CHUNK_ELEMS;
      uint16_t *tmp[2];
      tmp[0] = (uint16_t *)malloc(chunk * sizeof(uint16_t));
      tmp[1] = (uint16_t *)malloc(chunk * sizeof(uint16_t));
      buf = _vira_gpu.clCreateBuffer(_vira_gpu.context, VIRA_CL_MEM_READ_ONLY, bytes, NULL, &err);
      if (err == VIRA_CL_SUCCESS && buf && tmp[0] && tmp[1]) {
        vira_cl_command_queue q = _vira_gpu.xfer_queue ? _vira_gpu.xfer_queue : _vira_gpu.queue;
        int cur_buf = 0;
        for (size_t off = 0; off < elems; off += chunk) {
          const size_t n = (elems - off < chunk) ? (elems - off) : chunk;
          if (!_vira_f32_to_f16_block(host_ptr + off, tmp[cur_buf], n)) {
            err = VIRA_CL_ERR_FP16_RANGE;
            break;
          }
          err = _vira_gpu.clEnqueueWriteBuffer(q, buf, 1, off * sizeof(uint16_t),
                                               n * sizeof(uint16_t), tmp[cur_buf], 0, NULL, NULL);
          if (err != VIRA_CL_SUCCESS) break;
          cur_buf ^= 1;
        }
      } else if (buf != NULL && (tmp[0] == NULL || tmp[1] == NULL) && err == VIRA_CL_SUCCESS) {
        err = VIRA_CL_ERR_NO_ROOM;
      }
      if (tmp[0]) free(tmp[0]);
      if (tmp[1]) free(tmp[1]);
      if (err != VIRA_CL_SUCCESS && buf != NULL) {
        _vira_gpu.clReleaseMemObject(buf);
        buf = NULL;
      }
    } else {
      vira_cl_bitfield flags = VIRA_CL_MEM_READ_ONLY;
      if (_vira_gpu.unified_mem && (((uintptr_t)host_ptr & 63) == 0)) {
        flags |= VIRA_CL_MEM_USE_HOST_PTR;
      } else {
        flags |= VIRA_CL_MEM_COPY_HOST_PTR;
      }
      buf = _vira_gpu.clCreateBuffer(_vira_gpu.context, flags, bytes, (void *)host_ptr, &err);
    }
    if (err != VIRA_CL_SUCCESS || buf == NULL) {
      _vira_gpu.vram_saturated = true;
      _vira_gpu_cache_entry_reset(slot);
      *out_err = (err != VIRA_CL_SUCCESS) ? err : VIRA_CL_ERR_NO_ROOM;
      return NULL;
    }
    slot->dev_buf = buf;
  }

  slot->uncacheable = false;
  if (out_fmt) *out_fmt = slot->fmt;
  __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)bytes,
                     __ATOMIC_RELAXED);
  *out_err = VIRA_CL_SUCCESS;
  return slot;
}

// Weight uploads are counted apart from activations (VIRA_GPU_STATS).
static inline _vira_gpu_cache_entry *_vira_gpu_get_or_upload_weight_locked(
    const vira_f32 *host_ptr, size_t elems, bool prefer_half,
    bool allow_quant_or_half, _vira_gpu_wfmt *out_fmt, vira_cl_int *out_err) {
  _vira_tls_gpu_weight_upload++;
  _vira_gpu_cache_entry *e = _vira_gpu_get_or_upload_weight_locked_impl(
      host_ptr, elems, prefer_half, allow_quant_or_half, out_fmt, out_err);
  _vira_tls_gpu_weight_upload--;
  return e;
}

static inline bool _vira_strcasestr_match(const char *haystack,
                                          const char *needle) {
  if (!haystack || !needle) return false;
  size_t nlen = strlen(needle);
  if (nlen == 0) return true;
  size_t hlen = strlen(haystack);
  if (hlen < nlen) return false;
  for (size_t i = 0; i <= hlen - nlen; ++i) {
    bool match = true;
    for (size_t j = 0; j < nlen; ++j) {
      char c1 = haystack[i + j];
      char c2 = needle[j];
      if (c1 >= 'A' && c1 <= 'Z') c1 = (char)(c1 + ('a' - 'A'));
      if (c2 >= 'A' && c2 <= 'Z') c2 = (char)(c2 + ('a' - 'A'));
      if (c1 != c2) {
        match = false;
        break;
      }
    }
    if (match) return true;
  }
  return false;
}

static inline bool _vira_gpu_load_sym(void *lib, const char *name,
                                      void **out_sym) {
#ifdef _WIN32
  *out_sym = (void *)GetProcAddress((HMODULE)lib, name);
#else
  *out_sym = dlsym(lib, name);
#endif
  return *out_sym != NULL;
}

static inline void _vira_gpu_clone_quant(const vira_f32 *dst_ptr,
                                         const vira_f32 *src_ptr) {
  _vira_tls_gpu_weight_upload++;
  _vira_gpu_clone_quant_impl(dst_ptr, src_ptr);
  _vira_tls_gpu_weight_upload--;
}

static inline void _vira_gpu_register_quant(const vira_f32 *host_ptr,
                                            uint32_t gguf_dtype,
                                            const void *raw_blocks,
                                            size_t raw_bytes, size_t elems) {
  _vira_tls_gpu_weight_upload++;
  _vira_gpu_register_quant_impl(host_ptr, gguf_dtype, raw_blocks, raw_bytes, elems);
  _vira_tls_gpu_weight_upload--;
}

// Runs the tensor-core and dp4a prompt kernels (Q8_0, Q6_K and Q4_K: both scale paths and
// the three ways mmqt.cu loads weights) on the same random data and compares: the CPU emulation checks the kernel's index
// arithmetic, this checks that the GPU's mma fragment layout is the one it assumes. Returns
// NULL when they agree, else the reason. Costs a few small launches at start-up.
static const char *_vira_gpu_mmqt_selftest(_vira_gpu_state *g) {
  enum { M = 70, K = 512, N = 66 };
  static const int fmts[3] = {4, 7, 5}; // q8_0, q6_k, q4_k
  const size_t xbytes = (size_t)M * (K / 32) * 40u;
  const size_t wbytes = (size_t)N * (K / 32) * 34u > (size_t)N * (K / 256) * 210u ? (size_t)N * (K / 32) * 34u
                                                                                  : (size_t)N * (K / 256) * 210u;
  const size_t ybytes = (size_t)M * N * sizeof(float);
  unsigned char *hx = (unsigned char *)malloc(xbytes), *hw = (unsigned char *)malloc(wbytes);
  unsigned char *hx4 = (unsigned char *)malloc(xbytes);
  float *y0 = (float *)malloc(ybytes), *y1 = (float *)malloc(ybytes);
  vira_cu_deviceptr dx = 0, dx4 = 0, dw = 0, dy0 = 0, dy1 = 0;
  const char *why = NULL;
  if (!hx || !hx4 || !hw || !y0 || !y1 || g->cuMemAlloc(&dx, xbytes) != VIRA_CUDA_SUCCESS ||
      g->cuMemAlloc(&dx4, xbytes) != VIRA_CUDA_SUCCESS ||
      g->cuMemAlloc(&dw, wbytes) != VIRA_CUDA_SUCCESS || g->cuMemAlloc(&dy0, ybytes) != VIRA_CUDA_SUCCESS ||
      g->cuMemAlloc(&dy1, ybytes) != VIRA_CUDA_SUCCESS) {
    why = "no memory for the self-test";
    goto done;
  }
  {
    uint32_t r = 12345u;
#define VL_RND() (r = r * 1664525u + 1013904223u, (r >> 8))
    for (size_t b = 0; b < xbytes / 40u; b++) { // Q8_1: d, d * sum, q[32]
      unsigned char *p = hx + b * 40u;
      int sum = 0;
      for (int i = 0; i < 32; i++) {
        const signed char q = (signed char)((int)(VL_RND() % 255u) - 127);
        p[8 + i] = (unsigned char)q;
        sum += q;
      }
      const float d = 0.01f + (float)(VL_RND() % 100u) * 1e-4f, s = d * (float)sum;
      memcpy(p, &d, 4);
      memcpy(p + 4, &s, 4);
    }
    for (size_t b = 0; b < xbytes / 40u; b++) { // the same numbers in the x4 layout of mmqt.cu
      unsigned char *rec = hx4 + (b / 4u) * 160u;
      const size_t j = b % 4u;
      memcpy(rec + 4u * j, hx + b * 40u, 4);
      memcpy(rec + 16u + 4u * j, hx + b * 40u + 4u, 4);
      memcpy(rec + 32u + 32u * j, hx + b * 40u + 8u, 32);
    }
    for (int f = 0; f < 3 && why == NULL; f++) {
      const int idx = fmts[f];
      const bool q6 = idx == 7, q4k = idx == 5;
      static const char *fname[3] = {"Q8_0", "Q6_K", "Q4_K"};
      const size_t bs = q6 ? 210u : q4k ? 144u : 34u, nbr = (q6 || q4k) ? (size_t)(K / 256) : (size_t)(K / 32);
      for (size_t i = 0; i < (size_t)N * nbr * bs; i++) hw[i] = (unsigned char)VL_RND();
      for (size_t b = 0; b < (size_t)N * nbr; b++) { // f16 scales: small positive normal halves
        for (int k = 0; k < (q4k ? 2 : 1); k++) {
          const unsigned short h = (unsigned short)(0x1C00u + VL_RND() % 0x0C00u);
          memcpy(hw + b * bs + (q6 ? 208u : 2u * (unsigned)k), &h, 2);
        }
      }
      int32_t m = M, nb = (int32_t)nbr, n = N;
      void *a0[] = {&dx, &dw, &dy0, &m, &nb, &n};
      void *a1[] = {&dx4, &dw, &dy1, &m, &nb, &n};
      if (g->cuMemcpyHtoD(dx, hx, xbytes) != VIRA_CUDA_SUCCESS || g->cuMemcpyHtoD(dx4, hx4, xbytes) != VIRA_CUDA_SUCCESS ||
          g->cuMemcpyHtoD(dw, hw, (size_t)N * nbr * bs) != VIRA_CUDA_SUCCESS ||
          g->cuLaunchKernel(g->cu_k_mmq[idx], (N + 63) / 64, (M + 31) / 32, 1, 128, 1, 1, 0, NULL, a0, NULL) != VIRA_CUDA_SUCCESS ||
          g->cuLaunchKernel(g->cu_k_mmqt[idx], (M + 63) / 64, (N + 63) / 64, 1, 128, 1, 1, 0, NULL, a1, NULL) != VIRA_CUDA_SUCCESS ||
          g->cuCtxSynchronize() != VIRA_CUDA_SUCCESS || g->cuMemcpyDtoH(y0, dy0, ybytes) != VIRA_CUDA_SUCCESS ||
          g->cuMemcpyDtoH(y1, dy1, ybytes) != VIRA_CUDA_SUCCESS) {
        why = "self-test launch failed";
        break;
      }
      double mx = 0.0, err = 0.0;
      for (int i = 0; i < M * N; i++) {
        mx = fmax(mx, fabs((double)y0[i]));
        err = fmax(err, fabs((double)y0[i] - (double)y1[i]));
      }
      static const char *bad[3] = {"self-test mismatch (Q8_0)", "self-test mismatch (Q6_K)", "self-test mismatch (Q4_K)"};
      if (!(mx > 0.0) || !(err <= 1e-4 * mx)) why = bad[f];
      if (_vira_gpu_debug())
        fprintf(stderr, "vira gpu: mmq-tc self-test %s: max rel diff %.2e\n", fname[f], mx > 0.0 ? err / mx : -1.0);
      // the big-tile kernels (128 x 128 and 128 x 64) on the same data; a mismatch drops only them
      for (int jt = 0; jt < 2 && why == NULL && !g->mmqb_bad; jt++) {
        vira_cu_function kb = jt == 0 ? g->cu_k_mmqb128[idx] : g->cu_k_mmqb64[idx];
        const unsigned int tj = jt == 0 ? 128u : 64u;
        if (kb == NULL) continue;
        if (g->cuLaunchKernel(kb, (M + tj - 1) / tj, (N + 127) / 128, 1, 256, 1, 1, 0, NULL, a1, NULL) != VIRA_CUDA_SUCCESS ||
            g->cuCtxSynchronize() != VIRA_CUDA_SUCCESS || g->cuMemcpyDtoH(y1, dy1, ybytes) != VIRA_CUDA_SUCCESS) {
          g->mmqb_bad = true;
          break;
        }
        double eb = 0.0;
        for (int i = 0; i < M * N; i++) eb = fmax(eb, fabs((double)y0[i] - (double)y1[i]));
        if (!(eb <= 1e-4 * mx)) g->mmqb_bad = true;
        if (_vira_gpu_debug())
          fprintf(stderr, "vira gpu: mmq-tc self-test %s big tile %u: max rel diff %.2e\n", fname[f], tj, mx > 0.0 ? eb / mx : -1.0);
      }
      // fused gate/up + SwiGLU with the same matrix as gate and up: silu(y) * y of the dp4a result
      if (why == NULL && !g->mmqb_bad && g->cu_k_mmqg128[idx] != NULL) {
        vira_cu_deviceptr q4none = 0;
        void *ag[] = {&dx4, &dw, &dw, &dy1, &m, &nb, &n, &q4none};
        if (g->cuLaunchKernel(g->cu_k_mmqg128[idx], (M + 127) / 128, (N + 63) / 64, 1, 256, 1, 1, 0, NULL, ag, NULL) !=
                VIRA_CUDA_SUCCESS ||
            g->cuCtxSynchronize() != VIRA_CUDA_SUCCESS || g->cuMemcpyDtoH(y1, dy1, ybytes) != VIRA_CUDA_SUCCESS) {
          g->mmqb_bad = true;
        } else {
          double eg = 0.0, mg = 0.0;
          for (int i = 0; i < M * N; i++) {
            const double v = (double)y0[i], want = v / (1.0 + exp(-v)) * v;
            mg = fmax(mg, fabs(want));
            eg = fmax(eg, fabs(want - (double)y1[i]));
          }
          if (!(eg <= 1e-4 * mg)) g->mmqb_bad = true;
          if (_vira_gpu_debug())
            fprintf(stderr, "vira gpu: mmq-tc self-test %s gate/up+SwiGLU: max rel diff %.2e\n", fname[f], mg > 0.0 ? eg / mg : -1.0);
        }
      }
    }
#undef VL_RND
  }
done:
  if (dx) g->cuMemFree(dx);
  if (dx4) g->cuMemFree(dx4);
  if (dw) g->cuMemFree(dw);
  if (dy0) g->cuMemFree(dy0);
  if (dy1) g->cuMemFree(dy1);
  free(hx);
  free(hx4);
  free(hw);
  free(y0);
  free(y1);
  return why;
}

// Tensor-core prompt attention (attnt.cu) against the tiled f32 kernel (attn.cu) on random
// data: GQA 4 heads on 2, 70 query rows after 30 cached ones, head_dim 128 and 64. Q and P
// pass through f16 in the tensor-core kernel, so the bound is f16-sized. NULL when they agree.
static const char *_vira_gpu_fa_selftest(_vira_gpu_state *g) {
  enum { NH = 4, NKV = 2, M = 70, START = 30, CTX = START + M };
  const char *why = NULL;
  for (int pass = 0; pass < 2 && why == NULL; pass++) {
    const int hd = pass == 0 ? 128 : 64;
    vira_cu_function fa = pass == 0 ? g->cu_k_attn_fa128 : g->cu_k_attn_fa64;
    if (fa == NULL) {
      why = "kernel missing";
      break;
    }
    const int kvd = NKV * hd;
    const size_t qn = (size_t)M * NH * hd, kn = (size_t)CTX * kvd;
    float *hq = (float *)malloc(qn * sizeof(float)), *o0 = (float *)malloc(qn * sizeof(float)),
          *o1 = (float *)malloc(qn * sizeof(float));
    unsigned short *hk = (unsigned short *)malloc(kn * 2), *hv = (unsigned short *)malloc(kn * 2);
    vira_cu_deviceptr dq = 0, dk = 0, dv = 0, do0 = 0, do1 = 0;
    if (!hq || !o0 || !o1 || !hk || !hv || g->cuMemAlloc(&dq, qn * 4) != VIRA_CUDA_SUCCESS ||
        g->cuMemAlloc(&dk, kn * 2) != VIRA_CUDA_SUCCESS || g->cuMemAlloc(&dv, kn * 2) != VIRA_CUDA_SUCCESS ||
        g->cuMemAlloc(&do0, qn * 4) != VIRA_CUDA_SUCCESS || g->cuMemAlloc(&do1, qn * 4) != VIRA_CUDA_SUCCESS) {
      why = "no memory for the self-test";
    } else {
      uint32_t r = 777u;
#define VL_RNDF() ((float)((r = r * 1664525u + 1013904223u) >> 9) / 4194304.0f - 1.0f) /* [-1, 1) */
      for (size_t i = 0; i < qn; i++) hq[i] = 2.0f * VL_RNDF();
      for (size_t i = 0; i < kn; i++) {
        float fk = VL_RNDF(), fv = VL_RNDF();
        uint32_t bk, bv;
        memcpy(&bk, &fk, 4);
        memcpy(&bv, &fv, 4);
        hk[i] = _vira_f32_bits_to_f16(bk);
        hv[i] = _vira_f32_bits_to_f16(bv);
      }
#undef VL_RNDF
      int32_t nh = NH, km = NH / NKV, hdi = hd, kvdi = kvd, m = M;
      long long st = START;
      float sc = 1.0f / sqrtf((float)hd);
      vira_cu_deviceptr q4none = 0;
      void *a0[] = {&dq, &dk, &dv, &do0, &nh, &km, &hdi, &kvdi, &m, &st, &sc};
      void *a1[] = {&dq, &dk, &dv, &do1, &nh, &km, &hdi, &kvdi, &m, &st, &sc, &q4none};
      if (g->cuMemcpyHtoD(dq, hq, qn * 4) != VIRA_CUDA_SUCCESS || g->cuMemcpyHtoD(dk, hk, kn * 2) != VIRA_CUDA_SUCCESS ||
          g->cuMemcpyHtoD(dv, hv, kn * 2) != VIRA_CUDA_SUCCESS ||
          g->cuLaunchKernel(g->cu_k_attn_tile, NH, (M + 15) / 16, 1, 256, 1, 1, 0, NULL, a0, NULL) != VIRA_CUDA_SUCCESS ||
          g->cuLaunchKernel(fa, NH, (M + 63) / 64, 1, 128, 1, 1, 0, NULL, a1, NULL) != VIRA_CUDA_SUCCESS ||
          g->cuCtxSynchronize() != VIRA_CUDA_SUCCESS || g->cuMemcpyDtoH(o0, do0, qn * 4) != VIRA_CUDA_SUCCESS ||
          g->cuMemcpyDtoH(o1, do1, qn * 4) != VIRA_CUDA_SUCCESS) {
        why = "self-test launch failed";
      } else {
        double mx = 0.0, err = 0.0;
        for (size_t i = 0; i < qn; i++) {
          mx = fmax(mx, fabs((double)o0[i]));
          err = fmax(err, fabs((double)o0[i] - (double)o1[i]));
        }
        if (!(mx > 0.0) || !(err <= 5e-3 * mx)) why = "self-test mismatch";
        if (_vira_gpu_debug())
          fprintf(stderr, "vira gpu: fa-tc self-test head_dim %d: max rel diff %.2e\n", hd, mx > 0.0 ? err / mx : -1.0);
      }
    }
    if (dq) g->cuMemFree(dq);
    if (dk) g->cuMemFree(dk);
    if (dv) g->cuMemFree(dv);
    if (do0) g->cuMemFree(do0);
    if (do1) g->cuMemFree(do1);
    free(hq);
    free(o0);
    free(o1);
    free(hk);
    free(hv);
  }
  return why;
}

static inline bool _vira_gpu_init_cuda_locked(void *lib) {
  _vira_gpu_state *g = &_vira_gpu;
  bool ok = true;
#define VIRA_CU_LOAD(sym) ok = ok && _vira_gpu_load_sym(lib, #sym, (void **)&g->sym)
  VIRA_CU_LOAD(cuInit);
  VIRA_CU_LOAD(cuDriverGetVersion);
  VIRA_CU_LOAD(cuDeviceGetCount);
  VIRA_CU_LOAD(cuDeviceGet);
  VIRA_CU_LOAD(cuDeviceGetName);
  VIRA_CU_LOAD(cuDeviceGetAttribute);
#undef VIRA_CU_LOAD
  if (!ok) return false;

  (void)_vira_gpu_load_sym(lib, "cuDeviceTotalMem_v2", (void **)&g->cuDeviceTotalMem);
  if (!g->cuDeviceTotalMem) {
    (void)_vira_gpu_load_sym(lib, "cuDeviceTotalMem", (void **)&g->cuDeviceTotalMem);
  }
  (void)_vira_gpu_load_sym(lib, "cuCtxCreate_v2", (void **)&g->cuCtxCreate);
  if (!g->cuCtxCreate) {
    (void)_vira_gpu_load_sym(lib, "cuCtxCreate", (void **)&g->cuCtxCreate);
  }
  (void)_vira_gpu_load_sym(lib, "cuCtxDestroy_v2", (void **)&g->cuCtxDestroy);
  if (!g->cuCtxDestroy) {
    (void)_vira_gpu_load_sym(lib, "cuCtxDestroy", (void **)&g->cuCtxDestroy);
  }
  (void)_vira_gpu_load_sym(lib, "cuCtxSetCurrent", (void **)&g->cuCtxSetCurrent);
  (void)_vira_gpu_load_sym(lib, "cuCtxSynchronize", (void **)&g->cuCtxSynchronize);
  (void)_vira_gpu_load_sym(lib, "cuModuleLoadData", (void **)&g->cuModuleLoadData);
  (void)_vira_gpu_load_sym(lib, "cuModuleUnload", (void **)&g->cuModuleUnload);
  (void)_vira_gpu_load_sym(lib, "cuModuleGetFunction", (void **)&g->cuModuleGetFunction);
  g->cuFuncSetAttribute = NULL;
  (void)_vira_gpu_load_sym(lib, "cuFuncSetAttribute", (void **)&g->cuFuncSetAttribute);
  if (g->cuModuleGetFunction != NULL && _vira_real_cuModuleGetFunction == NULL) {
    _vira_real_cuModuleGetFunction = g->cuModuleGetFunction;
    g->cuModuleGetFunction = _vira_stat_cuModuleGetFunction;
  }
  (void)_vira_gpu_load_sym(lib, "cuMemAlloc_v2", (void **)&g->cuMemAlloc);
  if (!g->cuMemAlloc) {
    (void)_vira_gpu_load_sym(lib, "cuMemAlloc", (void **)&g->cuMemAlloc);
  }
  (void)_vira_gpu_load_sym(lib, "cuMemFree_v2", (void **)&g->cuMemFree);
  if (!g->cuMemFree) {
    (void)_vira_gpu_load_sym(lib, "cuMemFree", (void **)&g->cuMemFree);
  }
  (void)_vira_gpu_load_sym(lib, "cuMemcpyHtoD_v2", (void **)&g->cuMemcpyHtoD);
  if (!g->cuMemcpyHtoD) {
    (void)_vira_gpu_load_sym(lib, "cuMemcpyHtoD", (void **)&g->cuMemcpyHtoD);
  }
  (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoH_v2", (void **)&g->cuMemcpyDtoH);
  if (!g->cuMemcpyDtoH) {
    (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoH", (void **)&g->cuMemcpyDtoH);
  }
  (void)_vira_gpu_load_sym(lib, "cuMemcpyHtoDAsync_v2", (void **)&g->cuMemcpyHtoDAsync);
  if (!g->cuMemcpyHtoDAsync) {
    (void)_vira_gpu_load_sym(lib, "cuMemcpyHtoDAsync", (void **)&g->cuMemcpyHtoDAsync);
  }
  (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoHAsync_v2", (void **)&g->cuMemcpyDtoHAsync);
  if (!g->cuMemcpyDtoHAsync) {
    (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoHAsync", (void **)&g->cuMemcpyDtoHAsync);
  }
  (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoD_v2", (void **)&g->cuMemcpyDtoD);
  if (!g->cuMemcpyDtoD) {
    (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoD", (void **)&g->cuMemcpyDtoD);
  }
  (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoDAsync_v2", (void **)&g->cuMemcpyDtoDAsync);
  if (!g->cuMemcpyDtoDAsync) {
    (void)_vira_gpu_load_sym(lib, "cuMemcpyDtoDAsync", (void **)&g->cuMemcpyDtoDAsync);
  }
  (void)_vira_gpu_load_sym(lib, "cuStreamCreate", (void **)&g->cuStreamCreate);
  (void)_vira_gpu_load_sym(lib, "cuStreamDestroy_v2", (void **)&g->cuStreamDestroy);
  if (!g->cuStreamDestroy) {
    (void)_vira_gpu_load_sym(lib, "cuStreamDestroy", (void **)&g->cuStreamDestroy);
  }
  (void)_vira_gpu_load_sym(lib, "cuStreamSynchronize", (void **)&g->cuStreamSynchronize);
  (void)_vira_gpu_load_sym(lib, "cuLaunchKernel", (void **)&g->cuLaunchKernel);
  (void)_vira_gpu_load_sym(lib, "cuStreamBeginCapture_v2", (void **)&g->cuStreamBeginCapture);
  if (!g->cuStreamBeginCapture) (void)_vira_gpu_load_sym(lib, "cuStreamBeginCapture", (void **)&g->cuStreamBeginCapture);
  (void)_vira_gpu_load_sym(lib, "cuStreamEndCapture", (void **)&g->cuStreamEndCapture);
  (void)_vira_gpu_load_sym(lib, "cuGraphInstantiateWithFlags", (void **)&g->cuGraphInstantiateWithFlags);
  (void)_vira_gpu_load_sym(lib, "cuGraphInstantiate_v2", (void **)&g->cuGraphInstantiate);
  if (!g->cuGraphInstantiate) (void)_vira_gpu_load_sym(lib, "cuGraphInstantiate", (void **)&g->cuGraphInstantiate);
  (void)_vira_gpu_load_sym(lib, "cuGraphLaunch", (void **)&g->cuGraphLaunch);
  (void)_vira_gpu_load_sym(lib, "cuGraphDestroy", (void **)&g->cuGraphDestroy);
  (void)_vira_gpu_load_sym(lib, "cuGraphExecDestroy", (void **)&g->cuGraphExecDestroy);

  if (!g->cuCtxCreate || !g->cuModuleLoadData || !g->cuLaunchKernel ||
      !g->cuMemAlloc || !g->cuMemFree || !g->cuMemcpyHtoD || !g->cuMemcpyDtoH) {
    return false;
  }

  if (g->cuInit(0) != VIRA_CUDA_SUCCESS) {
    return false;
  }

  int dev_count = 0;
  if (g->cuDeviceGetCount(&dev_count) != VIRA_CUDA_SUCCESS || dev_count <= 0) {
    return false;
  }
  g->cuda_devices = dev_count;

  const char *env_dev = g->requested_device[0] ? g->requested_device : getenv("VIRA_GPU_DEVICE");
  vira_cu_device best_dev = -1;
  int64_t best_score = -1;
  char best_name[256] = {0};
  size_t best_vram = 0;
  int best_sm = 0;
  int best_integrated = 0;

  for (int i = 0; i < dev_count; ++i) {
    vira_cu_device d;
    if (g->cuDeviceGet(&d, i) != VIRA_CUDA_SUCCESS) continue;

    char cur_dname[256] = {0};
    g->cuDeviceGetName(cur_dname, sizeof(cur_dname) - 1, d);

    if (env_dev != NULL && env_dev[0] != '\0') {
      bool is_num = (env_dev[0] >= '0' && env_dev[0] <= '9');
      if (is_num) {
        if (atoi(env_dev) != i) continue;
      } else {
        if (!_vira_strcasestr_match(cur_dname, env_dev)) continue;
      }
    }

    size_t vram = 0;
    if (g->cuDeviceTotalMem) {
      g->cuDeviceTotalMem(&vram, d);
    }
    int sm_count = 0;
    g->cuDeviceGetAttribute(&sm_count, VIRA_CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d);
    int integrated = 0;
    g->cuDeviceGetAttribute(&integrated, VIRA_CU_DEVICE_ATTRIBUTE_INTEGRATED, d);
    int cc_major = 0;
    g->cuDeviceGetAttribute(&cc_major, VIRA_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d);
    int cc_minor = 0;
    g->cuDeviceGetAttribute(&cc_minor, VIRA_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d);

    int64_t score = (int64_t)(vram >> 20) * (integrated == 0 ? 4LL : 1LL) + (int64_t)sm_count * 64LL;
    if (_vira_gpu_debug()) {
      fprintf(stderr, "vira gpu: CUDA device %d: %s | sm_%d%d | %lld MiB | %d SMs | %s | score %lld\n",
              i, cur_dname, cc_major, cc_minor, (long long)(vram >> 20), sm_count,
              integrated ? "integrated" : "dedicated", (long long)score);
    }
    if (score > best_score) {
      best_score = score;
      best_dev = d;
      strncpy(best_name, cur_dname, sizeof(best_name) - 1);
      best_vram = vram;
      best_sm = sm_count;
      best_integrated = integrated;
      g->compute_capability_major = cc_major;
      g->compute_capability_minor = cc_minor;
    }
  }

  if (best_dev == -1) {
    snprintf(g->cuda_fail, sizeof(g->cuda_fail), "no CUDA device matches VIRA_GPU_DEVICE=%.64s",
             env_dev != NULL ? env_dev : "");
    return false;
  }

  vira_cu_context ctx = NULL;
  vira_cu_result cu_rc = g->cuCtxCreate(&ctx, 0, best_dev);
  if (cu_rc != VIRA_CUDA_SUCCESS || ctx == NULL) {
    snprintf(g->cuda_fail, sizeof(g->cuda_fail), "%.200s: cuCtxCreate failed (CUDA error %d)", best_name, (int)cu_rc);
    return false;
  }

  vira_cu_stream stream = NULL;
  if (g->cuStreamCreate) {
    g->cuStreamCreate(&stream, 0);
  }

  vira_cu_module mod = NULL;
  cu_rc = g->cuModuleLoadData(&mod, _vira_cuda_kernel_ptx);
  if (cu_rc != VIRA_CUDA_SUCCESS || mod == NULL) {
    // 218/222 = the driver cannot JIT this PTX (driver too old for the PTX version).
    snprintf(g->cuda_fail, sizeof(g->cuda_fail),
             "%.200s: cuModuleLoadData failed (CUDA error %d%s)", best_name, (int)cu_rc,
             (cu_rc == 218 || cu_rc == 222) ? ", the NVIDIA driver is too old for the embedded PTX" : "");
    if (stream && g->cuStreamDestroy) g->cuStreamDestroy(stream);
    g->cuCtxDestroy(ctx);
    _vira_tls_cu_ctx = NULL;
    _vira_tls_cu_ctx_gen = 0;
    return false;
  }

  vira_cu_function ks[VIRA_GPU_NUM_KERNELS] = {0};
  static const char *cu_kernel_names[VIRA_GPU_NUM_KERNELS] = {
      "vira_cu_gemv_q4_0",         "vira_cu_gemv_q4_1",
      "vira_cu_gemv_q5_0",         "vira_cu_gemv_q5_1",
      "vira_cu_gemv_q8_0",         "vira_cu_gemv_q4_k",
      "vira_cu_gemv_q5_k",         "vira_cu_gemv_q6_k",
      "vira_cu_gemv_vec8_h",       "vira_cu_gemv_vec4_h",
      "vira_cu_gemv_scalar_h",     "vira_cu_linear_tiled_h",
      "vira_cu_linear_tiled_f32",  "vira_cu_matmul_tiled_f32",
      "vira_cu_rmsnorm_f32",       "vira_cu_rope_f32",
      "vira_cu_softmax_f32",       "vira_cu_silu_f32",
      "vira_cu_add_f32",           "vira_cu_elemwise_mul_f32",
      "vira_cu_scale_f32",         "vira_cu_gqa_attention_f32",
      "vira_cu_argmax_partial_f32",
      "vira_cu_gemm_q4_0",         "vira_cu_gemm_q4_1",
      "vira_cu_gemm_q5_0",         "vira_cu_gemm_q5_1",
      "vira_cu_gemm_q8_0",         "vira_cu_gemm_q4_k",
      "vira_cu_gemm_q5_k",         "vira_cu_gemm_q6_k",
      "vira_cu_rope_seq_f32",      "vira_cu_gqa_prefill_f32",
      "vira_cu_rope_norm_f32",     "vira_cu_rope_seq_norm_f32",
  };

  bool required_ok = true;
  for (int i = 0; i < VIRA_GPU_NUM_KERNELS; ++i) {
    if (g->cuModuleGetFunction(&ks[i], mod, cu_kernel_names[i]) != VIRA_CUDA_SUCCESS || ks[i] == NULL) {
      ks[i] = NULL;
      if (i < VIRA_GPU_NUM_REQUIRED_KERNELS) {
        required_ok = false;
      }
    }
  }

  if (!required_ok) {
    snprintf(g->cuda_fail, sizeof(g->cuda_fail), "%.200s: a required CUDA kernel is missing from the module", best_name);
    g->cuModuleUnload(mod);
    if (stream && g->cuStreamDestroy) g->cuStreamDestroy(stream);
    g->cuCtxDestroy(ctx);
    _vira_tls_cu_ctx = NULL;
    _vira_tls_cu_ctx_gen = 0;
    return false;
  }

  g->cuda_lib_handle = lib;
  g->cu_device = best_dev;
  g->cu_context = ctx;
  g->cu_ctx_gen++;
  if (g->cu_ctx_gen == 0) g->cu_ctx_gen = 1;
  _vira_tls_cu_ctx = ctx;
  _vira_tls_cu_ctx_gen = g->cu_ctx_gen;
  g->cu_stream = stream;
  g->cu_module = mod;

  g->cu_k_gemv_q4_0 = ks[0];
  g->cu_k_gemv_q4_1 = ks[1];
  g->cu_k_gemv_q5_0 = ks[2];
  g->cu_k_gemv_q5_1 = ks[3];
  g->cu_k_gemv_q8_0 = ks[4];
  g->cu_k_gemv_q4_k = ks[5];
  g->cu_k_gemv_q5_k = ks[6];
  g->cu_k_gemv_q6_k = ks[7];
  g->cu_k_gemv_vec8 = ks[8];
  g->cu_k_gemv_vec4 = ks[9];
  g->cu_k_gemv_scalar = ks[10];
  g->cu_k_linear_tiled_h = ks[11];
  g->cu_k_linear_tiled_f32 = ks[12];
  g->cu_k_matmul_tiled = ks[13];
  g->cu_k_rmsnorm = ks[14];
  g->cu_k_rope = ks[15];
  g->cu_k_softmax = ks[16];
  g->cu_k_silu = ks[17];
  g->cu_k_add = ks[18];
  g->cu_k_elemwise_mul = ks[19];
  g->cu_k_scale = ks[20];
  g->cu_k_gqa_attention = ks[21];
  g->cu_k_argmax_partial = ks[22];
  g->cu_k_gemm_q4_0 = ks[23];
  g->cu_k_gemm_q4_1 = ks[24];
  g->cu_k_gemm_q5_0 = ks[25];
  g->cu_k_gemm_q5_1 = ks[26];
  g->cu_k_gemm_q8_0 = ks[27];
  g->cu_k_gemm_q4_k = ks[28];
  g->cu_k_gemm_q5_k = ks[29];
  g->cu_k_gemm_q6_k = ks[30];
  g->cu_k_rope_seq = ks[31];
  g->cu_k_gqa_prefill = ks[32];
  g->cu_k_rope_norm = ks[33];
  g->cu_k_rope_seq_norm = ks[34];

  g->cu_argmax_vals = 0;
  g->cu_argmax_idxs = 0;
  g->argmax_host_vals = NULL;
  g->argmax_host_idxs = NULL;
  g->argmax_cap = 0;
  __atomic_store_n(&g->dev_dirty_count, 0, __ATOMIC_RELEASE);
  memset(g->ptr_bloom, 0, sizeof(g->ptr_bloom));
  memset(g->act_buckets, 0, sizeof(g->act_buckets));
  if (g->act_epoch == 0) g->act_epoch = 1;

  g->has_tensor_cores = false;
  g->cu_wmma_module = NULL;
  g->cu_k_wmma_linear_h = NULL;
  g->cu_k_wmma_matmul = NULL;
  g->cu_k_wmma_gemm_q4_0 = NULL;
  g->cu_k_wmma_gemm_q4_1 = NULL;
  g->cu_k_wmma_gemm_q5_0 = NULL;
  g->cu_k_wmma_gemm_q5_1 = NULL;
  g->cu_k_wmma_gemm_q8_0 = NULL;
  g->cu_k_wmma_gemm_q4_k = NULL;
  g->cu_k_wmma_gemm_q5_k = NULL;
  g->cu_k_wmma_gemm_q6_k = NULL;

  if (g->compute_capability_major >= 7 && g->cuModuleLoadData) {
    vira_cu_module wmma_mod = NULL;
    if (g->cuModuleLoadData(&wmma_mod, _vira_cuda_wmma_kernel_ptx) == VIRA_CUDA_SUCCESS && wmma_mod != NULL) {
      vira_cu_function k_lin = NULL;
      vira_cu_function k_mm = NULL;
      if (g->cuModuleGetFunction(&k_lin, wmma_mod, "vira_cu_wmma_linear_h") == VIRA_CUDA_SUCCESS &&
          g->cuModuleGetFunction(&k_mm, wmma_mod, "vira_cu_wmma_matmul_f32") == VIRA_CUDA_SUCCESS &&
          k_lin != NULL && k_mm != NULL) {
        g->cu_wmma_module = wmma_mod;
        g->cu_k_wmma_linear_h = k_lin;
        g->cu_k_wmma_matmul = k_mm;
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q4_0, wmma_mod, "vira_cu_wmma_gemm_q4_0");
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q4_1, wmma_mod, "vira_cu_wmma_gemm_q4_1");
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q5_0, wmma_mod, "vira_cu_wmma_gemm_q5_0");
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q5_1, wmma_mod, "vira_cu_wmma_gemm_q5_1");
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q8_0, wmma_mod, "vira_cu_wmma_gemm_q8_0");
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q4_k, wmma_mod, "vira_cu_wmma_gemm_q4_k");
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q5_k, wmma_mod, "vira_cu_wmma_gemm_q5_k");
        (void)g->cuModuleGetFunction(&g->cu_k_wmma_gemm_q6_k, wmma_mod, "vira_cu_wmma_gemm_q6_k");
        g->has_tensor_cores = true;
      } else if (g->cuModuleUnload) {
        g->cuModuleUnload(wmma_mod);
      }
    }
  }

  g->has_dp4a = false;
  g->cu_dp4a_module = NULL;
  g->cu_k_quantize_q8_1 = NULL;
  g->cu_k_mmvq_q4_0 = NULL;
  g->cu_k_mmvq_q4_1 = NULL;
  g->cu_k_mmvq_q5_0 = NULL;
  g->cu_k_mmvq_q5_1 = NULL;
  g->cu_k_mmvq_q8_0 = NULL;
  g->cu_k_mmvq_q4_k = NULL;
  g->cu_k_mmvq_q5_k = NULL;
  g->cu_k_mmvq_q6_k = NULL;

  if ((g->compute_capability_major >= 7 ||
       (g->compute_capability_major == 6 && g->compute_capability_minor >= 1)) &&
      g->cuModuleLoadData) {
    vira_cu_module dp4a_mod = NULL;
    if (g->cuModuleLoadData(&dp4a_mod, _vira_cuda_dp4a_kernel_ptx) == VIRA_CUDA_SUCCESS && dp4a_mod != NULL) {
      vira_cu_function k_q8 = NULL;
      if (g->cuModuleGetFunction(&k_q8, dp4a_mod, "vira_cu_quantize_q8_1") == VIRA_CUDA_SUCCESS && k_q8 != NULL) {
        g->cu_dp4a_module = dp4a_mod;
        g->cu_k_quantize_q8_1 = k_q8;
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q4_0, dp4a_mod, "vira_cu_mmvq_q4_0");
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q4_1, dp4a_mod, "vira_cu_mmvq_q4_1");
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q5_0, dp4a_mod, "vira_cu_mmvq_q5_0");
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q5_1, dp4a_mod, "vira_cu_mmvq_q5_1");
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q8_0, dp4a_mod, "vira_cu_mmvq_q8_0");
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q4_k, dp4a_mod, "vira_cu_mmvq_q4_k");
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q5_k, dp4a_mod, "vira_cu_mmvq_q5_k");
        (void)g->cuModuleGetFunction(&g->cu_k_mmvq_q6_k, dp4a_mod, "vira_cu_mmvq_q6_k");
        g->has_dp4a = true;
      } else if (g->cuModuleUnload) {
        g->cuModuleUnload(dp4a_mod);
      }
    }
  }
  g->cu_fused_module = NULL;
  g->cu_k_rmsnorm_q8_1 = NULL;
  g->cu_k_moe_act = NULL;
  g->cu_k_silu_mul = g->cu_k_rmsnorm_x4 = NULL;
  g->cu_k_moe_sum = NULL;
  g->cu_k_relu_sqr = g->cu_k_mamba2_conv = g->cu_k_mamba2_ssm = g->cu_k_mamba2_norm = NULL;
  g->cu_m2_scratch = 0;
  g->cu_m2_scratch_cap = 0;
  g->cu_k_mla_kv_store = g->cu_k_mla_q_split = g->cu_k_mla_proj_f32 = NULL;
  g->cu_k_mla_attn = g->cu_k_mla_hmd_to_mhd = NULL;
  g->cu_mla_scratch = 0;
  g->cu_mla_scratch_cap = 0;
  for (int i = 0; i < 8; i++) g->cu_k_mmvq_id[i] = NULL;
  for (int i = 0; i < 8; i++) g->cu_k_mmvqb[i] = NULL;
  g->moe_scratch = 0;
  g->moe_scratch_cap = 0;
  g->moe_budget = -1;
  g->moe_placed = 0;
  g->cu_mmq_module = NULL;
  for (int i = 0; i < 8; i++) g->cu_k_mmq[i] = NULL;
  g->cu_mmqt_module = NULL;
  for (int i = 0; i < 8; i++) g->cu_k_mmqt[i] = NULL;
  g->cu_k_quantize_x4 = NULL;
  for (int i = 0; i < 8; i++) g->cu_k_mmqb128[i] = g->cu_k_mmqb64[i] = g->cu_k_mmqg128[i] = NULL;
  g->mmqb_bad = false;
  g->cu_attn_module = NULL;
  g->cu_k_kv_store = g->cu_k_kv_store_dpos = g->cu_k_kv_load = g->cu_k_kv_zero = g->cu_k_attn_f16kv = g->cu_k_attn_f16kv_dpos = NULL;
  g->cu_k_rope_dpos = g->cu_k_rope_norm_dpos = NULL;
  g->cu_graph_pos = 0;
  g->cu_graph_exec = NULL;
  g->cu_graph_key = g->cu_graph_warmup_key = g->cu_graph_failed_key = 0;
  g->cu_graph_in_buf = g->cu_graph_out_buf = 0;
  g->cu_graph_in_bytes = g->cu_graph_out_bytes = 0;
  g->cu_graph_ready = g->cu_graph_capturing = g->cu_graph_aborted = false;
  g->cu_k_attn_tile = NULL;
  g->cu_attnt_module = NULL;
  g->cu_k_attn_fa64 = g->cu_k_attn_fa128 = NULL;
  {
    const char *kf = getenv("VIRA_GPU_KV_F16");
    vira_cu_module am = NULL;
    if (!(kf != NULL && strcmp(kf, "0") == 0) &&
        g->cuModuleLoadData(&am, _vira_cuda_attn_ptx) == VIRA_CUDA_SUCCESS && am != NULL) {
      g->cu_attn_module = am;
      (void)g->cuModuleGetFunction(&g->cu_k_kv_store, am, "vira_cu_kv_store_f16");
      (void)g->cuModuleGetFunction(&g->cu_k_kv_store_dpos, am, "vira_cu_kv_store_f16_dpos");
      (void)g->cuModuleGetFunction(&g->cu_k_kv_load, am, "vira_cu_kv_load_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_kv_zero, am, "vira_cu_kv_zero");
      (void)g->cuModuleGetFunction(&g->cu_k_attn_f16kv, am, "vira_cu_attn_f16kv");
      (void)g->cuModuleGetFunction(&g->cu_k_attn_f16kv_dpos, am, "vira_cu_attn_f16kv_dpos");
      (void)g->cuModuleGetFunction(&g->cu_k_attn_tile, am, "vira_cu_attn_f16kv_tile");
    }
    const char *fa = getenv("VIRA_GPU_FA");
    vira_cu_module fm = NULL;
    const int cc = g->compute_capability_major * 10 + g->compute_capability_minor;
    if (am != NULL && g->cu_k_attn_tile != NULL && cc >= 75 && !(fa != NULL && strcmp(fa, "0") == 0) &&
        g->cuModuleLoadData(&fm, _vira_cuda_attnt_ptx) == VIRA_CUDA_SUCCESS && fm != NULL) {
      g->cu_attnt_module = fm;
      (void)g->cuModuleGetFunction(&g->cu_k_attn_fa64, fm, "vira_cu_attn_fa64");
      (void)g->cuModuleGetFunction(&g->cu_k_attn_fa128, fm, "vira_cu_attn_fa128");
      const char *why = _vira_gpu_fa_selftest(g);
      if (why != NULL) {
        fprintf(stderr, "vira gpu: tensor-core attention disabled (%s); using the tiled kernel\n", why);
        g->cu_k_attn_fa64 = g->cu_k_attn_fa128 = NULL;
        if (g->cuModuleUnload) g->cuModuleUnload(fm);
        g->cu_attnt_module = NULL;
      }
    }
    const char *pg = getenv("VIRA_GPU_PAGED");
    vira_cu_module pm = NULL;
    if (!(kf != NULL && strcmp(kf, "0") == 0) && !(pg != NULL && strcmp(pg, "0") == 0) &&
        g->cuModuleLoadData(&pm, _vira_cuda_paged_ptx) == VIRA_CUDA_SUCCESS && pm != NULL) {
      g->cu_paged_module = pm;
      (void)g->cuModuleGetFunction(&g->cu_k_paged_rope_write, pm, "vira_cu_paged_rope_and_write_f16");
      (void)g->cuModuleGetFunction(&g->cu_k_paged_copy_block, pm, "vira_cu_paged_copy_block_f16");
      (void)g->cuModuleGetFunction(&g->cu_k_paged_gather_rows, pm, "vira_cu_paged_gather_rows_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_paged_attn, pm, "vira_cu_paged_attn_ragged_f16");
      (void)g->cuModuleGetFunction(&g->cu_k_paged_mla_kv_store, pm, "vira_cu_paged_mla_kv_store_f16");
      (void)g->cuModuleGetFunction(&g->cu_k_paged_mla_q_split, pm, "vira_cu_paged_mla_q_split_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_paged_mla_attn, pm, "vira_cu_paged_mla_attn_f16");
    }
  }
  {
    const char *mq = getenv("VIRA_GPU_MMQ");
    vira_cu_module qm = NULL;
    if (g->has_dp4a && !(mq != NULL && strcmp(mq, "0") == 0) &&
        g->cuModuleLoadData(&qm, _vira_cuda_mmq_ptx) == VIRA_CUDA_SUCCESS && qm != NULL) {
      static const char *names[8] = {"vira_cu_mmq_q4_0", "vira_cu_mmq_q4_1", "vira_cu_mmq_q5_0",
                                     "vira_cu_mmq_q5_1", "vira_cu_mmq_q8_0", "vira_cu_mmq_q4_k",
                                     "vira_cu_mmq_q5_k", "vira_cu_mmq_q6_k"};
      g->cu_mmq_module = qm;
      for (int i = 0; i < 8; i++) (void)g->cuModuleGetFunction(&g->cu_k_mmq[i], qm, names[i]);
    }
    // Tensor-core version (compute_75 PTX): Turing and newer, unless VIRA_GPU_MMQ=1. Kept
    // only if it agrees with the dp4a kernel on this GPU (_vira_gpu_mmqt_selftest).
    vira_cu_module tm = NULL;
    const int cc = g->compute_capability_major * 10 + g->compute_capability_minor;
    if (qm != NULL && cc >= 75 && !(mq != NULL && strcmp(mq, "1") == 0) &&
        g->cuModuleLoadData(&tm, _vira_cuda_mmqt_ptx) == VIRA_CUDA_SUCCESS && tm != NULL) {
      static const char *tnames[8] = {"vira_cu_mmqt_q4_0", "vira_cu_mmqt_q4_1", "vira_cu_mmqt_q5_0",
                                      "vira_cu_mmqt_q5_1", "vira_cu_mmqt_q8_0", "vira_cu_mmqt_q4_k",
                                      "vira_cu_mmqt_q5_k", "vira_cu_mmqt_q6_k"};
      g->cu_mmqt_module = tm;
      for (int i = 0; i < 8; i++) {
        (void)g->cuModuleGetFunction(&g->cu_k_mmqt[i], tm, tnames[i]);
        // 24.5 KB of shared memory per block: ask for the largest shared carve-out so two
        // blocks fit on an SM (CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9)
        if (g->cu_k_mmqt[i] != NULL && g->cuFuncSetAttribute != NULL) (void)g->cuFuncSetAttribute(g->cu_k_mmqt[i], 9, 100);
      }
      (void)g->cuModuleGetFunction(&g->cu_k_quantize_x4, tm, "vira_cu_quantize_q8_1x4");
      if (!(mq != NULL && strcmp(mq, "2") == 0)) { // VIRA_GPU_MMQ=2: mmqt tiles only
        // static strings: VIRA_GPU_PROFILE keeps the name pointer of every kernel looked up
        static const char *n128[8] = {"vira_cu_mmqb128_q4_0", "vira_cu_mmqb128_q4_1", "vira_cu_mmqb128_q5_0",
                                      "vira_cu_mmqb128_q5_1", "vira_cu_mmqb128_q8_0", "vira_cu_mmqb128_q4_k",
                                      "vira_cu_mmqb128_q5_k", "vira_cu_mmqb128_q6_k"};
        static const char *n64[8] = {"vira_cu_mmqb64_q4_0", "vira_cu_mmqb64_q4_1", "vira_cu_mmqb64_q5_0",
                                     "vira_cu_mmqb64_q5_1", "vira_cu_mmqb64_q8_0", "vira_cu_mmqb64_q4_k",
                                     "vira_cu_mmqb64_q5_k", "vira_cu_mmqb64_q6_k"};
        static const char *ng[8] = {"vira_cu_mmqg128_q4_0", "vira_cu_mmqg128_q4_1", "vira_cu_mmqg128_q5_0",
                                    "vira_cu_mmqg128_q5_1", "vira_cu_mmqg128_q8_0", "vira_cu_mmqg128_q4_k",
                                    "vira_cu_mmqg128_q5_k", "vira_cu_mmqg128_q6_k"};
        const char *mg = getenv("VIRA_GPU_MMQG");
        const bool use_mmqg = !(mg != NULL && strcmp(mg, "0") == 0);
        for (int i = 0; i < 8; i++) {
          (void)g->cuModuleGetFunction(&g->cu_k_mmqb128[i], tm, n128[i]);
          (void)g->cuModuleGetFunction(&g->cu_k_mmqb64[i], tm, n64[i]);
          if (use_mmqg) (void)g->cuModuleGetFunction(&g->cu_k_mmqg128[i], tm, ng[i]);
        }
      }
      const char *why = g->cu_k_quantize_x4 == NULL ? "no x4 quantizer" : _vira_gpu_mmqt_selftest(g);
      if (why != NULL) {
        fprintf(stderr, "vira gpu: tensor-core prompt kernel disabled (%s); using dp4a\n", why);
        for (int i = 0; i < 8; i++) g->cu_k_mmqt[i] = NULL;
        g->cu_k_quantize_x4 = NULL;
        for (int i = 0; i < 8; i++) g->cu_k_mmqb128[i] = g->cu_k_mmqb64[i] = g->cu_k_mmqg128[i] = NULL;
        if (g->cuModuleUnload) g->cuModuleUnload(tm);
        g->cu_mmqt_module = NULL;
      } else if (g->mmqb_bad) {
        fprintf(stderr, "vira gpu: big-tile prompt kernel disabled (self-test mismatch); using 64 x 64 tiles\n");
        for (int i = 0; i < 8; i++) g->cu_k_mmqb128[i] = g->cu_k_mmqb64[i] = g->cu_k_mmqg128[i] = NULL;
      }
    }
  }
  {
    const char *fz = getenv("VIRA_GPU_FUSE");
    vira_cu_module fm = NULL;
    if (g->has_dp4a && !(fz != NULL && strcmp(fz, "0") == 0) &&
        g->cuModuleLoadData(&fm, _vira_cuda_fused_ptx) == VIRA_CUDA_SUCCESS && fm != NULL) {
      g->cu_fused_module = fm;
      (void)g->cuModuleGetFunction(&g->cu_k_rmsnorm_q8_1, fm, "vira_cu_rmsnorm_q8_1_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_moe_act, fm, "vira_cu_moe_act_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_silu_mul, fm, "vira_cu_silu_mul_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_rmsnorm_x4, fm, "vira_cu_rmsnorm_x4_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_moe_sum, fm, "vira_cu_moe_sum_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_rope_dpos, fm, "vira_cu_rope_dpos_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_rope_norm_dpos, fm, "vira_cu_rope_norm_dpos_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_relu_sqr, fm, "vira_cu_relu_sqr_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mamba2_conv, fm, "vira_cu_mamba2_conv_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mamba2_ssm, fm, "vira_cu_mamba2_ssm_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mamba2_norm, fm, "vira_cu_mamba2_norm_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mla_kv_store, fm, "vira_cu_mla_kv_store_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mla_q_split, fm, "vira_cu_mla_q_split_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mla_proj_f32, fm, "vira_cu_mla_proj_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mla_attn, fm, "vira_cu_mla_attn_f32");
      (void)g->cuModuleGetFunction(&g->cu_k_mla_hmd_to_mhd, fm, "vira_cu_mla_hmd_to_mhd_f32");
    }
  }
  {
    const char *ge = getenv("VIRA_GPU_GRAPH");
    if (!(ge != NULL && strcmp(ge, "0") == 0) && g->cu_stream != NULL &&
        g->cuStreamBeginCapture != NULL && g->cuStreamEndCapture != NULL &&
        (g->cuGraphInstantiateWithFlags != NULL || g->cuGraphInstantiate != NULL) &&
        g->cuGraphLaunch != NULL && g->cuGraphDestroy != NULL && g->cuGraphExecDestroy != NULL &&
        g->cuMemcpyHtoDAsync != NULL && g->cuMemcpyDtoHAsync != NULL &&
        g->cu_k_kv_store_dpos != NULL && g->cu_k_attn_f16kv_dpos != NULL &&
        g->cu_k_rope_dpos != NULL && g->cu_k_rope_norm_dpos != NULL) {
      if (g->cuMemAlloc(&g->cu_graph_pos, 4u) == VIRA_CUDA_SUCCESS && g->cu_graph_pos != 0) {
        g->cu_graph_ready = true;
      }
    }
  }
  g->cu_mmvq2_module = NULL;
  g->cu_k_mmvq2_q8_0 = NULL;
  g->mmvq2_warp = false;
  g->mmvq2_two = false;
  g->mmvq2_rows = 1;
  g->cu_k_mmvq2w_q4_0 = NULL;
  g->cu_k_mmvq2w_q4_1 = NULL;
  g->cu_k_mmvq2w_q5_0 = NULL;
  g->cu_k_mmvq2w_q5_1 = NULL;
  g->cu_k_mmvq2w_q4_k = NULL;
  g->cu_k_mmvq2w_q5_k = NULL;
  g->cu_k_mmvq2w_q6_k = NULL;
  {
    const char *mv = getenv("VIRA_GPU_MMVQ");
    bool want = g->has_dp4a && !(mv != NULL && strcmp(mv, "old") == 0);
    vira_cu_module m2 = NULL;
    if (want && g->cuModuleLoadData(&m2, _vira_cuda_mmvq2_ptx) == VIRA_CUDA_SUCCESS && m2 != NULL) {
      g->cu_mmvq2_module = m2;
      g->mmvq2_warp = !(mv != NULL && strcmp(mv, "row") == 0); // T4: warp 26 tok/s, row 25, old 13
      // High-SM GPUs (A100 108 SMs, 3090/4090/H100) get +39% decode from 1 row/warp (w1)
      // because 2 rows/warp halves the block count and starves SMs; override via VIRA_GPU_MMVQ.
      const bool auto_w1 = (mv == NULL && best_sm >= 64);
      g->mmvq2_two = !auto_w1 && !(mv != NULL && strcmp(mv, "w1") == 0);
      g->mmvq2_rows = !g->mmvq2_two ? 1 : (mv != NULL && strcmp(mv, "w4") == 0) ? 4 : 2;
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2_q8_0, m2,
                                   g->mmvq2_warp ? "vira_cu_mmvq2w_q8_0" : "vira_cu_mmvq2_q8_0");
      {
        static const char *idn[8] = {"vira_cu_mmvq_id_q4_0", "vira_cu_mmvq_id_q4_1", "vira_cu_mmvq_id_q5_0",
                                     "vira_cu_mmvq_id_q5_1", "vira_cu_mmvq_id_q8_0", "vira_cu_mmvq_id_q4_k",
                                     "vira_cu_mmvq_id_q5_k", "vira_cu_mmvq_id_q6_k"};
        for (int i = 0; i < 8; i++) (void)g->cuModuleGetFunction(&g->cu_k_mmvq_id[i], m2, idn[i]);
        const char *bv = getenv("VIRA_GPU_MMVQB");
        if (!(bv != NULL && strcmp(bv, "0") == 0)) {
          static const char *bn[8] = {"vira_cu_mmvqb_q4_0", "vira_cu_mmvqb_q4_1", "vira_cu_mmvqb_q5_0",
                                      "vira_cu_mmvqb_q5_1", "vira_cu_mmvqb_q8_0", "vira_cu_mmvqb_q4_k",
                                      "vira_cu_mmvqb_q5_k", "vira_cu_mmvqb_q6_k"};
          for (int i = 0; i < 8; i++) (void)g->cuModuleGetFunction(&g->cu_k_mmvqb[i], m2, bn[i]);
        }
      }
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2w_q4_0, m2, g->mmvq2_rows == 4 ? "vira_cu_mmvq2q_q4_0" : g->mmvq2_two ? "vira_cu_mmvq2x_q4_0" : "vira_cu_mmvq2w_q4_0");
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2w_q4_1, m2, g->mmvq2_rows == 4 ? "vira_cu_mmvq2q_q4_1" : g->mmvq2_two ? "vira_cu_mmvq2x_q4_1" : "vira_cu_mmvq2w_q4_1");
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2w_q5_0, m2, g->mmvq2_rows == 4 ? "vira_cu_mmvq2q_q5_0" : g->mmvq2_two ? "vira_cu_mmvq2x_q5_0" : "vira_cu_mmvq2w_q5_0");
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2w_q5_1, m2, g->mmvq2_rows == 4 ? "vira_cu_mmvq2q_q5_1" : g->mmvq2_two ? "vira_cu_mmvq2x_q5_1" : "vira_cu_mmvq2w_q5_1");
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2w_q4_k, m2, g->mmvq2_rows == 4 ? "vira_cu_mmvq2q_q4_k" : g->mmvq2_two ? "vira_cu_mmvq2x_q4_k" : "vira_cu_mmvq2w_q4_k");
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2w_q5_k, m2, g->mmvq2_rows == 4 ? "vira_cu_mmvq2q_q5_k" : g->mmvq2_two ? "vira_cu_mmvq2x_q5_k" : "vira_cu_mmvq2w_q5_k");
      (void)g->cuModuleGetFunction(&g->cu_k_mmvq2w_q6_k, m2, g->mmvq2_rows == 4 ? "vira_cu_mmvq2q_q6_k" : g->mmvq2_two ? "vira_cu_mmvq2x_q6_k" : "vira_cu_mmvq2w_q6_k");
    } else if (want && getenv("VIRA_GPU_DEBUG") != NULL) {
      fprintf(stderr, "[vira gpu] mmvq2 PTX did not load; using the older decode kernels\n");
    }
  }

  g->active_backend = VIRA_GPU_BACKEND_CUDA;
  g->available = true;
  snprintf(g->backend_name, sizeof(g->backend_name), "CUDA");
  snprintf(g->device_name, sizeof(g->device_name), "%s", best_name);

  g->warp_size = 32;
  g->rows_per_wg = 8;
  g->wg_size = 256;
  g->tile_dim = 16;
  g->compute_units = best_sm;
  g->unified_mem = (best_integrated != 0);
  g->vram_bytes = (int64_t)best_vram;

  const char *env_b = getenv("VIRA_GPU_VRAM_BUDGET_MB");
  if (env_b != NULL && atoi(env_b) > 0) {
    g->vram_budget_bytes = (int64_t)atoi(env_b) * 1024LL * 1024LL;
  } else {
    g->vram_budget_bytes = (int64_t)((best_vram * 88ULL) / 100ULL);
  }

  if (_vira_gpu_debug()) {
    fprintf(stderr,
            "vira gpu: [CUDA Driver API] %s (sm_%d%d%s%s) | %lld MiB VRAM (budget %lld MiB) | %d SMs | "
            "warp=%d, wg=%d, tile=%d | GGUF Q4_0..Q6_K / FP16%s%s%s%s%s%s%s\n",
            g->device_name, g->compute_capability_major, g->compute_capability_minor,
            g->has_tensor_cores ? " + Tensor Cores" : "",
            g->has_dp4a ? " + DP4A" : "",
            (long long)(g->vram_bytes >> 20),
            (long long)(g->vram_budget_bytes >> 20), g->compute_units,
            g->warp_size, g->wg_size, g->tile_dim,
            g->has_tensor_cores ? " / WMMA" : "",
            g->has_dp4a ? " / MMVQ-Q8_1" : "",
            g->cu_k_mmvq2_q8_0 == NULL ? "" : g->mmvq2_two ? (g->mmvq2_warp ? (g->mmvq2_rows == 4 ? " / mmvq2w(Q8_0) mmvq2q(rest)" : " / mmvq2w(Q8_0) mmvq2x(rest)") : " / mmvq2(Q8_0) mmvq2x(rest)")
                                                            : (g->mmvq2_warp ? " / mmvq2w(all)" : " / mmvq2(Q8_0) mmvq2w(rest)"),
            g->cu_k_rmsnorm_q8_1 != NULL ? " / fused(norm+q8)" : "",
            g->cu_k_mmqb128[4] != NULL ? " / mmq-tc128(prompt)" : g->cu_k_mmqt[4] != NULL ? " / mmq-tc(prompt)" : g->cu_k_mmq[0] != NULL ? " / mmq(prompt)" : "",
            g->cu_k_attn_fa128 != NULL ? " / kv-f16 / fa-tc(prompt)" : g->cu_k_attn_f16kv != NULL ? " / kv-f16" : "",
            g->cu_graph_ready ? " / graph(decode)" : "");
  }

  return true;
}

static inline bool _vira_gpu_init_opencl_locked(void *lib) {
  _vira_gpu_state *g = &_vira_gpu;
  bool ok = true;
#define VIRA_GPU_LOAD(sym) ok = ok && _vira_gpu_load_sym(lib, #sym, (void **)&g->sym)
  VIRA_GPU_LOAD(clGetPlatformIDs);
  VIRA_GPU_LOAD(clGetPlatformInfo);
  VIRA_GPU_LOAD(clGetDeviceIDs);
  VIRA_GPU_LOAD(clGetDeviceInfo);
  VIRA_GPU_LOAD(clCreateContext);
  VIRA_GPU_LOAD(clReleaseContext);
  VIRA_GPU_LOAD(clCreateCommandQueue);
  VIRA_GPU_LOAD(clReleaseCommandQueue);
  VIRA_GPU_LOAD(clCreateProgramWithSource);
  VIRA_GPU_LOAD(clBuildProgram);
  VIRA_GPU_LOAD(clReleaseProgram);
  VIRA_GPU_LOAD(clCreateKernel);
  VIRA_GPU_LOAD(clReleaseKernel);
  VIRA_GPU_LOAD(clCreateBuffer);
  VIRA_GPU_LOAD(clReleaseMemObject);
  VIRA_GPU_LOAD(clEnqueueWriteBuffer);
  VIRA_GPU_LOAD(clEnqueueReadBuffer);
  VIRA_GPU_LOAD(clSetKernelArg);
  VIRA_GPU_LOAD(clEnqueueNDRangeKernel);
  VIRA_GPU_LOAD(clFinish);
#undef VIRA_GPU_LOAD
  if (g->clCreateKernel != NULL && _vira_real_clCreateKernel == NULL) {
    _vira_real_clCreateKernel = g->clCreateKernel;
    g->clCreateKernel = _vira_stat_clCreateKernel;
  }
  if (!ok) {
    return false;
  }
  (void)_vira_gpu_load_sym(lib, "clGetProgramBuildInfo", (void **)&g->clGetProgramBuildInfo);
  (void)_vira_gpu_load_sym(lib, "clEnqueueCopyBuffer", (void **)&g->clEnqueueCopyBuffer);
  (void)_vira_gpu_load_sym(lib, "clEnqueueMapBuffer", (void **)&g->clEnqueueMapBuffer);
  (void)_vira_gpu_load_sym(lib, "clEnqueueUnmapMemObject", (void **)&g->clEnqueueUnmapMemObject);
  (void)_vira_gpu_load_sym(lib, "clFlush", (void **)&g->clFlush);
  (void)_vira_gpu_load_sym(lib, "clWaitForEvents", (void **)&g->clWaitForEvents);
  (void)_vira_gpu_load_sym(lib, "clReleaseEvent", (void **)&g->clReleaseEvent);

  vira_cl_platform_id platforms[16];
  vira_cl_uint num_platforms = 0;
  if (g->clGetPlatformIDs(16, platforms, &num_platforms) != VIRA_CL_SUCCESS ||
      num_platforms == 0) {
    return false;
  }
  if (num_platforms > 16) {
    num_platforms = 16;
  }

  const char *env_plat = getenv("VIRA_GPU_PLATFORM");
  const char *env_dev = g->requested_device[0] ? g->requested_device : getenv("VIRA_GPU_DEVICE");
  const char *env_allow_cpu = getenv("VIRA_GPU_ALLOW_CPU_CL");
  vira_cl_bitfield dev_type = (env_allow_cpu && env_allow_cpu[0] == '1')
                                  ? VIRA_CL_DEVICE_TYPE_ALL
                                  : VIRA_CL_DEVICE_TYPE_GPU;

  vira_cl_device_id best_dev = NULL;
  int64_t best_score = -1;

  for (vira_cl_uint p = 0; p < num_platforms; ++p) {
    if (env_plat != NULL && env_plat[0] != '\0') {
      char plat_name[256] = {0};
      g->clGetPlatformInfo(platforms[p], VIRA_CL_PLATFORM_NAME,
                           sizeof(plat_name) - 1, plat_name, NULL);
      bool is_num = (env_plat[0] >= '0' && env_plat[0] <= '9');
      if (is_num) {
        if ((vira_cl_uint)atoi(env_plat) != p) continue;
      } else {
        if (!_vira_strcasestr_match(plat_name, env_plat)) continue;
      }
    }

    vira_cl_device_id devs[8];
    vira_cl_uint num_devs = 0;
    if (g->clGetDeviceIDs(platforms[p], dev_type, 8, devs, &num_devs) !=
            VIRA_CL_SUCCESS ||
        num_devs == 0) {
      continue;
    }
    if (num_devs > 8) {
      num_devs = 8;
    }

    for (vira_cl_uint d = 0; d < num_devs; ++d) {
      char cur_dname[256] = {0};
      g->clGetDeviceInfo(devs[d], VIRA_CL_DEVICE_NAME, sizeof(cur_dname) - 1,
                         cur_dname, NULL);
      if (env_dev != NULL && env_dev[0] != '\0') {
        bool is_num = (env_dev[0] >= '0' && env_dev[0] <= '9');
        if (is_num) {
          if ((vira_cl_uint)atoi(env_dev) != d) continue;
        } else {
          if (!_vira_strcasestr_match(cur_dname, env_dev)) continue;
        }
      }

      size_t mwg = 0;
      g->clGetDeviceInfo(devs[d], VIRA_CL_DEVICE_MAX_WORK_GROUP_SIZE,
                         sizeof(mwg), &mwg, NULL);
      if (mwg < 64) {
        continue;
      }

      vira_cl_ulong gmem = 0;
      vira_cl_uint cu = 0;
      vira_cl_uint um = 0;
      g->clGetDeviceInfo(devs[d], VIRA_CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem),
                         &gmem, NULL);
      g->clGetDeviceInfo(devs[d], VIRA_CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu),
                         &cu, NULL);
      // HOST_UNIFIED_MEMORY is deprecated since OpenCL 2.0 and some drivers fail the query.
      // An integrated GPU reports a large share of system RAM as "global memory", so a
      // failed query must not make it look like a big dedicated card: fall back to the name.
      if (g->clGetDeviceInfo(devs[d], VIRA_CL_DEVICE_HOST_UNIFIED_MEMORY,
                             sizeof(um), &um, NULL) != VIRA_CL_SUCCESS) {
        um = (_vira_strcasestr_match(cur_dname, "intel") && !_vira_strcasestr_match(cur_dname, "arc")) ? 1 : 0;
      }

      int64_t score =
          (int64_t)(gmem >> 20) * (um == 0 ? 4LL : 1LL) + (int64_t)cu * 64LL;
      if (_vira_gpu_debug()) {
        char plat_name[256] = {0};
        g->clGetPlatformInfo(platforms[p], VIRA_CL_PLATFORM_NAME, sizeof(plat_name) - 1, plat_name, NULL);
        fprintf(stderr, "vira gpu: OpenCL platform %u device %u: %s (%s) | %lld MiB | %u CU | %s | score %lld\n",
                (unsigned)p, (unsigned)d, cur_dname, plat_name, (long long)(gmem >> 20), (unsigned)cu,
                um ? "shared memory" : "dedicated", (long long)score);
      }
      if (score > best_score) {
        best_score = score;
        best_dev = devs[d];
      }
    }
  }

  if (best_dev == NULL) {
    return false;
  }

  const char *skip_igpu = getenv("VIRA_SKIP_IGPU_OPENCL");
  if (skip_igpu != NULL && skip_igpu[0] == '1') {
    char bdname[256] = {0};
    vira_cl_uint bum = 0;
    g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_NAME, sizeof(bdname) - 1, bdname, NULL);
    if (g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(bum), &bum, NULL) != VIRA_CL_SUCCESS) {
      bum = (_vira_strcasestr_match(bdname, "intel") && !_vira_strcasestr_match(bdname, "arc")) ? 1 : 0;
    }
    if (bum != 0 && !_vira_strcasestr_match(bdname, "nvidia") &&
        !_vira_strcasestr_match(bdname, "geforce") &&
        !_vira_strcasestr_match(bdname, "radeon rx") &&
        !_vira_strcasestr_match(bdname, "arc a") &&
        (_vira_strcasestr_match(bdname, "hd graphics") ||
         _vira_strcasestr_match(bdname, "uhd graphics") ||
         _vira_strcasestr_match(bdname, "iris") ||
         _vira_strcasestr_match(bdname, "intel"))) {
      return false;
    }
  }

  vira_cl_int err = 0;
  vira_cl_context ctx =
      g->clCreateContext(NULL, 1, &best_dev, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || ctx == NULL) {
    return false;
  }
  vira_cl_command_queue q = g->clCreateCommandQueue(ctx, best_dev, 0, &err);
  if (err != VIRA_CL_SUCCESS || q == NULL) {
    g->clReleaseContext(ctx);
    return false;
  }
  vira_cl_command_queue xq = g->clCreateCommandQueue(ctx, best_dev, 0, &err);
  if (err != VIRA_CL_SUCCESS || xq == NULL) {
    xq = q;
  }

  // Device geometry queries
  size_t mwg = 256;
  if (g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_MAX_WORK_GROUP_SIZE,
                         sizeof(mwg), &mwg, NULL) == VIRA_CL_SUCCESS &&
      mwg > 0) {
    g->max_wg_size = mwg;
  }
  char vendor[256] = {0};
  g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_VENDOR, sizeof(vendor) - 1,
                     vendor, NULL);
  bool is_amd =
      (_vira_strcasestr_match(vendor, "AMD") ||
       _vira_strcasestr_match(vendor, "Advanced Micro Devices"));

  const char *env_warp = getenv("VIRA_GPU_WARP_SIZE");
  int32_t req_warp = (env_warp != NULL) ? atoi(env_warp) : 0;
  if (req_warp == 64 || (req_warp == 0 && is_amd && g->max_wg_size >= 128)) {
    g->warp_size = 64;
  } else {
    g->warp_size = 32;
  }

  if (g->max_wg_size >= 256) {
    g->rows_per_wg = (g->warp_size == 64) ? 4 : 8;
    g->tile_dim = 16;
  } else if (g->max_wg_size >= 128) {
    g->rows_per_wg = (g->warp_size == 64) ? 2 : 4;
    g->tile_dim = 8;
  } else {
    g->warp_size = 32;
    g->rows_per_wg = 2;
    g->tile_dim = 8;
  }
  g->wg_size = g->warp_size * g->rows_per_wg;

  size_t src_len = strlen(_vira_opencl_kernel_src);
  vira_cl_program prog = g->clCreateProgramWithSource(
      ctx, 1, &_vira_opencl_kernel_src, &src_len, &err);
  if (err != VIRA_CL_SUCCESS || prog == NULL) {
    if (xq && xq != q) g->clReleaseCommandQueue(xq);
    g->clReleaseCommandQueue(q);
    g->clReleaseContext(ctx);
    return false;
  }

  char build_opts[256];
  snprintf(build_opts, sizeof(build_opts),
           "-DWARP_SIZE=%d -DROWS_PER_WG=%d -DWG_SIZE=%d -DTILE_DIM=%d "
           "-cl-fast-relaxed-math -cl-mad-enable",
           g->warp_size, g->rows_per_wg, g->wg_size, g->tile_dim);
  if (g->clBuildProgram(prog, 1, &best_dev, build_opts, NULL, NULL) !=
      VIRA_CL_SUCCESS) {
    snprintf(build_opts, sizeof(build_opts),
             "-DWARP_SIZE=%d -DROWS_PER_WG=%d -DWG_SIZE=%d -DTILE_DIM=%d "
             "-cl-fast-relaxed-math",
             g->warp_size, g->rows_per_wg, g->wg_size, g->tile_dim);
    if (g->clBuildProgram(prog, 1, &best_dev, build_opts, NULL, NULL) !=
        VIRA_CL_SUCCESS) {
      _vira_gpu_dump_build_log(prog, best_dev);
      g->clReleaseProgram(prog);
      if (xq && xq != q) g->clReleaseCommandQueue(xq);
      g->clReleaseCommandQueue(q);
      g->clReleaseContext(ctx);
      return false;
    }
  }

  vira_cl_kernel ks[VIRA_GPU_NUM_KERNELS] = {0};
  bool required_ok = true;
  for (int i = 0; i < VIRA_GPU_NUM_KERNELS; ++i) {
    vira_cl_int ke = 0;
    ks[i] = g->clCreateKernel(prog, _vira_opencl_kernel_names[i], &ke);
    if (ke != VIRA_CL_SUCCESS) {
      if (ks[i] != NULL) {
        g->clReleaseKernel(ks[i]);
      }
      ks[i] = NULL;
    }
    if (i < VIRA_GPU_NUM_REQUIRED_KERNELS && ks[i] == NULL) {
      required_ok = false;
    }
  }
  if (!required_ok) {
    for (int i = 0; i < VIRA_GPU_NUM_KERNELS; ++i) {
      if (ks[i] != NULL) {
        g->clReleaseKernel(ks[i]);
      }
    }
    g->clReleaseProgram(prog);
    if (xq && xq != q) g->clReleaseCommandQueue(xq);
    g->clReleaseCommandQueue(q);
    g->clReleaseContext(ctx);
    return false;
  }

  g->lib_handle = lib;
  g->device = best_dev;
  g->context = ctx;
  g->queue = q;
  g->xfer_queue = xq;
  g->program = prog;

  g->kernel_gemv_q4_0 = ks[0];
  g->kernel_gemv_q4_1 = ks[1];
  g->kernel_gemv_q5_0 = ks[2];
  g->kernel_gemv_q5_1 = ks[3];
  g->kernel_gemv_q8_0 = ks[4];
  g->kernel_gemv_q4_k = ks[5];
  g->kernel_gemv_q5_k = ks[6];
  g->kernel_gemv_q6_k = ks[7];
  g->kernel_gemv_vec8 = ks[8];
  g->kernel_gemv_vec4 = ks[9];
  g->kernel_gemv_scalar = ks[10];
  g->kernel_linear_tiled_h = ks[11];
  g->kernel_linear_tiled_f32 = ks[12];
  g->kernel_matmul_tiled = ks[13];
  g->kernel_rmsnorm = ks[14];
  g->kernel_rope = ks[15];
  g->kernel_softmax = ks[16];
  g->kernel_silu = ks[17];
  g->kernel_add = ks[18];
  g->kernel_elemwise_mul = ks[19];
  g->kernel_scale = ks[20];
  g->kernel_gqa_attention = ks[21];
  g->kernel_argmax_partial = ks[22];
  g->kernel_gemm_q4_0 = ks[23];
  g->kernel_gemm_q4_1 = ks[24];
  g->kernel_gemm_q5_0 = ks[25];
  g->kernel_gemm_q5_1 = ks[26];
  g->kernel_gemm_q8_0 = ks[27];
  g->kernel_gemm_q4_k = ks[28];
  g->kernel_gemm_q5_k = ks[29];
  g->kernel_gemm_q6_k = ks[30];
  g->kernel_rope_seq = ks[31];
  g->kernel_gqa_prefill = ks[32];
  g->kernel_rope_norm = ks[33];
  g->kernel_rope_seq_norm = ks[34];

  g->cl_argmax_vals = NULL;
  g->cl_argmax_idxs = NULL;
  g->argmax_host_vals = NULL;
  g->argmax_host_idxs = NULL;
  g->argmax_cap = 0;
  __atomic_store_n(&g->dev_dirty_count, 0, __ATOMIC_RELEASE);
  memset(g->ptr_bloom, 0, sizeof(g->ptr_bloom));
  memset(g->act_buckets, 0, sizeof(g->act_buckets));
  if (g->act_epoch == 0) g->act_epoch = 1;

  g->active_backend = VIRA_GPU_BACKEND_OPENCL;
  g->available = true;
  g->has_tensor_cores = false;
  snprintf(g->backend_name, sizeof(g->backend_name), "OpenCL");

  char dname[256] = {0};
  if (g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_NAME, sizeof(dname) - 1,
                         dname, NULL) == VIRA_CL_SUCCESS) {
    snprintf(g->device_name, sizeof(g->device_name), "%s", dname);
  }
  vira_cl_ulong gmem = 0;
  if (g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_GLOBAL_MEM_SIZE,
                         sizeof(gmem), &gmem, NULL) == VIRA_CL_SUCCESS) {
    g->vram_bytes = (int64_t)gmem;
    const char *env_b = getenv("VIRA_GPU_VRAM_BUDGET_MB");
    if (env_b != NULL && atoi(env_b) > 0) {
      g->vram_budget_bytes = (int64_t)atoi(env_b) * 1024LL * 1024LL;
    } else {
      g->vram_budget_bytes = (int64_t)((gmem * 88ULL) / 100ULL);
    }
  }
  vira_cl_uint cu = 0;
  if (g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_MAX_COMPUTE_UNITS,
                         sizeof(cu), &cu, NULL) == VIRA_CL_SUCCESS) {
    g->compute_units = (int32_t)cu;
  }
  vira_cl_uint um = 0;
  if (g->clGetDeviceInfo(best_dev, VIRA_CL_DEVICE_HOST_UNIFIED_MEMORY,
                         sizeof(um), &um, NULL) == VIRA_CL_SUCCESS) {
    g->unified_mem = (um != 0);
  }
  // Testing aid: make a shared-memory device (an integrated GPU, or pocl on the CPU)
  // copy data like a dedicated card, so transfer counts match a discrete GPU.
  const char *env_discrete = getenv("VIRA_GPU_FORCE_DISCRETE");
  if (env_discrete != NULL && env_discrete[0] == '1') {
    g->unified_mem = false;
  }

  if (_vira_gpu_debug()) {
    fprintf(stderr,
            "vira gpu: [OpenCL] %s | %lld MiB VRAM (budget %lld MiB) | %d CU | "
            "warp=%d, wg=%d, tile=%d | GGUF Q4_0..Q6_K / FP16\n",
            g->device_name, (long long)(g->vram_bytes >> 20),
            (long long)(g->vram_budget_bytes >> 20), g->compute_units,
            g->warp_size, g->wg_size, g->tile_dim);
  }
  return true;
}

static inline void vira_gpu_init(void) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) == 2) {
    return;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (_vira_gpu.initialized == 2) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return;
  }

  snprintf(_vira_gpu.device_name, sizeof(_vira_gpu.device_name),
           "Multi-Threaded CPU SIMD (%s)", vira_simd_backend_name());
  snprintf(_vira_gpu.backend_name, sizeof(_vira_gpu.backend_name), "CPU-SIMD");
  _vira_gpu.active_backend = VIRA_GPU_BACKEND_CPU;
  _vira_gpu.available = false;
  _vira_gpu.has_tensor_cores = false;

  const char *req_b = _vira_gpu.requested_backend[0] ? _vira_gpu.requested_backend : getenv("VIRA_GPU_BACKEND");
  bool allow_cuda = true;
  bool allow_opencl = true;

  if (req_b != NULL && req_b[0] != '\0') {
    if (_vira_strcasestr_match(req_b, "cpu")) {
      allow_cuda = false;
      allow_opencl = false;
    } else if (_vira_strcasestr_match(req_b, "cuda")) {
      allow_cuda = true;
      allow_opencl = false;
    } else if (_vira_strcasestr_match(req_b, "opencl") || _vira_strcasestr_match(req_b, "cl")) {
      allow_cuda = false;
      allow_opencl = true;
    }
  }

  // 1. Probe CUDA Driver if allowed
  if (allow_cuda) {
    void *cuda_lib = NULL;
    const char *env_cuda_lib = getenv("VIRA_CUDA_LIB");
    if (env_cuda_lib != NULL && env_cuda_lib[0] != '\0') {
#ifdef _WIN32
      cuda_lib = (void *)LoadLibraryA(env_cuda_lib);
#else
      cuda_lib = dlopen(env_cuda_lib, RTLD_LAZY);
#endif
    }
    if (!cuda_lib) {
#ifdef _WIN32
      cuda_lib = (void *)LoadLibraryA("nvcuda.dll");
#elif !defined(__APPLE__)
      cuda_lib = dlopen("libcuda.so.1", RTLD_LAZY);
      if (!cuda_lib) cuda_lib = dlopen("libcuda.so", RTLD_LAZY);
#endif
    }
    if (cuda_lib != NULL) {
      _vira_gpu.cuda_fail[0] = '\0';
      _vira_gpu.cuda_devices = 0;
      if (_vira_gpu_init_cuda_locked(cuda_lib)) {
        _vira_gpu_stats_install_locked();
        __atomic_store_n(&_vira_gpu.initialized, 2, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&_vira_gpu.lock);
        return;
      }
      // An NVIDIA GPU is present but CUDA could not be used: say so, instead of silently
      // running on another device (OpenCL may then pick an integrated GPU or the CPU).
      if (_vira_gpu.cuda_devices > 0) {
        fprintf(stderr, "vira gpu: warning: CUDA is not used: %s. Trying %s.\n",
                _vira_gpu.cuda_fail[0] ? _vira_gpu.cuda_fail : "setup failed",
                allow_opencl ? "OpenCL, then the CPU" : "the CPU");
      }
#ifdef _WIN32
      FreeLibrary((HMODULE)cuda_lib);
#else
      dlclose(cuda_lib);
#endif
    }
  }

  // 2. Probe OpenCL if allowed
  if (allow_opencl) {
    void *cl_lib = NULL;
    const char *env_cl_lib = getenv("VIRA_OPENCL_LIB");
    if (env_cl_lib != NULL && env_cl_lib[0] != '\0') {
#ifdef _WIN32
      cl_lib = (void *)LoadLibraryA(env_cl_lib);
#else
      cl_lib = dlopen(env_cl_lib, RTLD_LAZY);
#endif
    }
    if (!cl_lib) {
#ifdef _WIN32
      cl_lib = (void *)LoadLibraryA("OpenCL.dll");
#elif defined(__APPLE__)
      cl_lib = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_LAZY);
#else
      cl_lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
      if (!cl_lib) cl_lib = dlopen("libOpenCL.so", RTLD_LAZY);
#endif
    }
    if (cl_lib != NULL) {
      if (_vira_gpu_init_opencl_locked(cl_lib)) {
        _vira_gpu_stats_install_locked();
        __atomic_store_n(&_vira_gpu.initialized, 2, __ATOMIC_RELEASE);
        pthread_mutex_unlock(&_vira_gpu.lock);
        return;
      }
#ifdef _WIN32
      FreeLibrary((HMODULE)cl_lib);
#else
      dlclose(cl_lib);
#endif
    }
  }

  // 3. Fallback to CPU-SIMD
  _vira_gpu.active_backend = VIRA_GPU_BACKEND_CPU;
  _vira_gpu.available = false;
  _vira_gpu.enabled = true;
  _vira_gpu.has_tensor_cores = false;
  _vira_gpu.has_dp4a = false;
  snprintf(_vira_gpu.device_name, sizeof(_vira_gpu.device_name),
           "Multi-Threaded CPU SIMD (%s)", vira_simd_backend_name());
  snprintf(_vira_gpu.backend_name, sizeof(_vira_gpu.backend_name), "CPU-SIMD");

  __atomic_store_n(&_vira_gpu.initialized, 2, __ATOMIC_RELEASE);
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline void vira_gpu_shutdown(void) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) {
    return;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (_vira_gpu.available) {
    _vira_gpu_cuda_ensure_ctx_locked();
    _vira_gpu_evict_all_locked();

    if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
      if (_vira_gpu.cuCtxSynchronize) _vira_gpu.cuCtxSynchronize();
      if (_vira_gpu.cu_wmma_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_wmma_module);
        _vira_gpu.cu_wmma_module = NULL;
      }
      _vira_gpu.cu_k_wmma_linear_h = NULL;
      _vira_gpu.cu_k_wmma_matmul = NULL;
      _vira_gpu.cu_k_wmma_gemm_q4_0 = NULL;
      _vira_gpu.cu_k_wmma_gemm_q4_1 = NULL;
      _vira_gpu.cu_k_wmma_gemm_q5_0 = NULL;
      _vira_gpu.cu_k_wmma_gemm_q5_1 = NULL;
      _vira_gpu.cu_k_wmma_gemm_q8_0 = NULL;
      _vira_gpu.cu_k_wmma_gemm_q4_k = NULL;
      _vira_gpu.cu_k_wmma_gemm_q5_k = NULL;
      _vira_gpu.cu_k_wmma_gemm_q6_k = NULL;
      if (_vira_gpu.cu_dp4a_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_dp4a_module);
        _vira_gpu.cu_dp4a_module = NULL;
      }
      _vira_gpu_kv_reset_locked();
      if (_vira_gpu.cu_attn_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_attn_module);
        _vira_gpu.cu_attn_module = NULL;
      }
      _vira_gpu.cu_k_kv_store = _vira_gpu.cu_k_kv_store_dpos = _vira_gpu.cu_k_kv_load = _vira_gpu.cu_k_kv_zero = _vira_gpu.cu_k_attn_f16kv = _vira_gpu.cu_k_attn_f16kv_dpos = NULL;
      _vira_gpu.cu_k_rope_dpos = _vira_gpu.cu_k_rope_norm_dpos = NULL;
      if (_vira_gpu.cu_graph_exec && _vira_gpu.cuGraphExecDestroy) {
        _vira_gpu.cuGraphExecDestroy(_vira_gpu.cu_graph_exec);
        _vira_gpu.cu_graph_exec = NULL;
      }
      if (_vira_gpu.cu_graph_pos && _vira_gpu.cuMemFree) {
        _vira_gpu.cuMemFree(_vira_gpu.cu_graph_pos);
        _vira_gpu.cu_graph_pos = 0;
      }
      _vira_gpu.cu_graph_ready = _vira_gpu.cu_graph_capturing = _vira_gpu.cu_graph_aborted = false;
      _vira_gpu.cu_graph_key = _vira_gpu.cu_graph_warmup_key = _vira_gpu.cu_graph_failed_key = 0;
      _vira_gpu.cu_k_attn_tile = NULL;
      if (_vira_gpu.cu_attnt_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_attnt_module);
        _vira_gpu.cu_attnt_module = NULL;
      }
      _vira_gpu.cu_k_attn_fa64 = _vira_gpu.cu_k_attn_fa128 = NULL;
      if (_vira_gpu.cu_mmq_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_mmq_module);
        _vira_gpu.cu_mmq_module = NULL;
      }
      for (int i = 0; i < 8; i++) _vira_gpu.cu_k_mmq[i] = NULL;
      if (_vira_gpu.cu_mmqt_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_mmqt_module);
        _vira_gpu.cu_mmqt_module = NULL;
      }
      for (int i = 0; i < 8; i++) _vira_gpu.cu_k_mmqt[i] = NULL;
      _vira_gpu.cu_k_quantize_x4 = NULL;
      for (int i = 0; i < 8; i++) _vira_gpu.cu_k_mmqb128[i] = _vira_gpu.cu_k_mmqb64[i] = _vira_gpu.cu_k_mmqg128[i] = NULL;
      if (_vira_gpu.cu_fused_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_fused_module);
        _vira_gpu.cu_fused_module = NULL;
      }
      _vira_gpu.cu_k_rmsnorm_q8_1 = NULL;
      _vira_gpu.cu_k_moe_act = NULL;
      _vira_gpu.cu_k_silu_mul = _vira_gpu.cu_k_rmsnorm_x4 = NULL;
      _vira_gpu.cu_k_moe_sum = NULL;
      _vira_gpu.cu_k_relu_sqr = _vira_gpu.cu_k_mamba2_conv = _vira_gpu.cu_k_mamba2_ssm = _vira_gpu.cu_k_mamba2_norm = NULL;
      if (_vira_gpu.cu_m2_scratch != 0 && _vira_gpu.cuMemFree) _vira_gpu.cuMemFree(_vira_gpu.cu_m2_scratch);
      _vira_gpu.cu_m2_scratch = 0;
      _vira_gpu.cu_m2_scratch_cap = 0;
      _vira_gpu.cu_k_mla_kv_store = _vira_gpu.cu_k_mla_q_split = _vira_gpu.cu_k_mla_proj_f32 = NULL;
      _vira_gpu.cu_k_mla_attn = _vira_gpu.cu_k_mla_hmd_to_mhd = NULL;
      if (_vira_gpu.cu_mla_scratch != 0 && _vira_gpu.cuMemFree) _vira_gpu.cuMemFree(_vira_gpu.cu_mla_scratch);
      _vira_gpu.cu_mla_scratch = 0;
      _vira_gpu.cu_mla_scratch_cap = 0;
      if (_vira_gpu.cu_paged_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_paged_module);
        _vira_gpu.cu_paged_module = NULL;
      }
      _vira_gpu.cu_k_paged_rope_write = _vira_gpu.cu_k_paged_copy_block = NULL;
      _vira_gpu.cu_k_paged_gather_rows = _vira_gpu.cu_k_paged_attn = NULL;
      _vira_gpu.cu_k_paged_mla_kv_store = _vira_gpu.cu_k_paged_mla_q_split = _vira_gpu.cu_k_paged_mla_attn = NULL;
      if (_vira_gpu.cu_paged_scratch != 0 && _vira_gpu.cuMemFree) _vira_gpu.cuMemFree(_vira_gpu.cu_paged_scratch);
      _vira_gpu.cu_paged_scratch = 0;
      _vira_gpu.cu_paged_scratch_cap = 0;
      for (int i = 0; i < 8; i++) _vira_gpu.cu_k_mmvq_id[i] = NULL;
      for (int i = 0; i < 8; i++) _vira_gpu.cu_k_mmvqb[i] = NULL;
      if (_vira_gpu.moe_scratch != 0 && _vira_gpu.cuMemFree) _vira_gpu.cuMemFree(_vira_gpu.moe_scratch);
      _vira_gpu.moe_scratch = 0;
      _vira_gpu.moe_scratch_cap = 0;
      _vira_gpu.moe_budget = -1;
      _vira_gpu.moe_placed = 0;
      if (_vira_gpu.cu_mmvq2_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_mmvq2_module);
        _vira_gpu.cu_mmvq2_module = NULL;
      }
      _vira_gpu.cu_k_mmvq2_q8_0 = NULL;
      _vira_gpu.mmvq2_warp = false;
      _vira_gpu.cu_k_mmvq2w_q4_0 = NULL;
      _vira_gpu.cu_k_mmvq2w_q4_1 = NULL;
      _vira_gpu.cu_k_mmvq2w_q5_0 = NULL;
      _vira_gpu.cu_k_mmvq2w_q5_1 = NULL;
      _vira_gpu.cu_k_mmvq2w_q4_k = NULL;
      _vira_gpu.cu_k_mmvq2w_q5_k = NULL;
      _vira_gpu.cu_k_mmvq2w_q6_k = NULL;
      _vira_gpu.has_dp4a = false;
      _vira_gpu.cu_k_quantize_q8_1 = NULL;
      _vira_gpu.cu_k_mmvq_q4_0 = NULL;
      _vira_gpu.cu_k_mmvq_q4_1 = NULL;
      _vira_gpu.cu_k_mmvq_q5_0 = NULL;
      _vira_gpu.cu_k_mmvq_q5_1 = NULL;
      _vira_gpu.cu_k_mmvq_q8_0 = NULL;
      _vira_gpu.cu_k_mmvq_q4_k = NULL;
      _vira_gpu.cu_k_mmvq_q5_k = NULL;
      _vira_gpu.cu_k_mmvq_q6_k = NULL;
      _vira_gpu.has_tensor_cores = false;
      _vira_gpu.cu_k_gemv_q4_0 = NULL;
      _vira_gpu.cu_k_gemv_q4_1 = NULL;
      _vira_gpu.cu_k_gemv_q5_0 = NULL;
      _vira_gpu.cu_k_gemv_q5_1 = NULL;
      _vira_gpu.cu_k_gemv_q8_0 = NULL;
      _vira_gpu.cu_k_gemv_q4_k = NULL;
      _vira_gpu.cu_k_gemv_q5_k = NULL;
      _vira_gpu.cu_k_gemv_q6_k = NULL;
      _vira_gpu.cu_k_gemv_vec8 = NULL;
      _vira_gpu.cu_k_gemv_vec4 = NULL;
      _vira_gpu.cu_k_gemv_scalar = NULL;
      _vira_gpu.cu_k_linear_tiled_h = NULL;
      _vira_gpu.cu_k_linear_tiled_f32 = NULL;
      _vira_gpu.cu_k_matmul_tiled = NULL;
      _vira_gpu.cu_k_rmsnorm = NULL;
      _vira_gpu.cu_k_rope = NULL;
      _vira_gpu.cu_k_softmax = NULL;
      _vira_gpu.cu_k_silu = NULL;
      _vira_gpu.cu_k_add = NULL;
      _vira_gpu.cu_k_elemwise_mul = NULL;
      _vira_gpu.cu_k_scale = NULL;
      _vira_gpu.cu_k_gqa_attention = NULL;
      _vira_gpu.cu_k_argmax_partial = NULL;
      _vira_gpu.cu_k_gemm_q4_0 = NULL;
      _vira_gpu.cu_k_gemm_q4_1 = NULL;
      _vira_gpu.cu_k_gemm_q5_0 = NULL;
      _vira_gpu.cu_k_gemm_q5_1 = NULL;
      _vira_gpu.cu_k_gemm_q8_0 = NULL;
      _vira_gpu.cu_k_gemm_q4_k = NULL;
      _vira_gpu.cu_k_gemm_q5_k = NULL;
      _vira_gpu.cu_k_gemm_q6_k = NULL;
      _vira_gpu.cu_k_rope_seq = NULL;
      _vira_gpu.cu_k_gqa_prefill = NULL;
      _vira_gpu.cu_k_rope_norm = NULL;
      _vira_gpu.cu_k_rope_seq_norm = NULL;
      if (_vira_gpu.cu_module && _vira_gpu.cuModuleUnload) {
        _vira_gpu.cuModuleUnload(_vira_gpu.cu_module);
        _vira_gpu.cu_module = NULL;
      }
      if (_vira_gpu.cu_stream && _vira_gpu.cuStreamDestroy) {
        _vira_gpu.cuStreamDestroy(_vira_gpu.cu_stream);
        _vira_gpu.cu_stream = NULL;
      }
      if (_vira_gpu.cu_context && _vira_gpu.cuCtxDestroy) {
        _vira_gpu.cuCtxDestroy(_vira_gpu.cu_context);
        _vira_gpu.cu_context = NULL;
        _vira_gpu.cu_ctx_gen++;
        if (_vira_gpu.cu_ctx_gen == 0) _vira_gpu.cu_ctx_gen = 1;
        _vira_tls_cu_ctx = NULL;
        _vira_tls_cu_ctx_gen = 0;
      }
      if (_vira_gpu.cuda_lib_handle) {
#ifdef _WIN32
        FreeLibrary((HMODULE)_vira_gpu.cuda_lib_handle);
#else
        dlclose(_vira_gpu.cuda_lib_handle);
#endif
        _vira_gpu.cuda_lib_handle = NULL;
      }
    } else if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_OPENCL) {
      if (_vira_gpu.queue) {
        _vira_gpu.clFinish(_vira_gpu.queue);
      }
      if (_vira_gpu.xfer_queue && _vira_gpu.xfer_queue != _vira_gpu.queue) {
        _vira_gpu.clFinish(_vira_gpu.xfer_queue);
      }
      vira_cl_kernel ks[VIRA_GPU_NUM_KERNELS] = {
          _vira_gpu.kernel_gemv_q4_0,        _vira_gpu.kernel_gemv_q4_1,
          _vira_gpu.kernel_gemv_q5_0,        _vira_gpu.kernel_gemv_q5_1,
          _vira_gpu.kernel_gemv_q8_0,        _vira_gpu.kernel_gemv_q4_k,
          _vira_gpu.kernel_gemv_q5_k,        _vira_gpu.kernel_gemv_q6_k,
          _vira_gpu.kernel_gemv_vec8,        _vira_gpu.kernel_gemv_vec4,
          _vira_gpu.kernel_gemv_scalar,      _vira_gpu.kernel_linear_tiled_h,
          _vira_gpu.kernel_linear_tiled_f32, _vira_gpu.kernel_matmul_tiled,
          _vira_gpu.kernel_rmsnorm,          _vira_gpu.kernel_rope,
          _vira_gpu.kernel_softmax,          _vira_gpu.kernel_silu,
          _vira_gpu.kernel_add,              _vira_gpu.kernel_elemwise_mul,
          _vira_gpu.kernel_scale,            _vira_gpu.kernel_gqa_attention,
          _vira_gpu.kernel_argmax_partial,
          _vira_gpu.kernel_gemm_q4_0,        _vira_gpu.kernel_gemm_q4_1,
          _vira_gpu.kernel_gemm_q5_0,        _vira_gpu.kernel_gemm_q5_1,
          _vira_gpu.kernel_gemm_q8_0,        _vira_gpu.kernel_gemm_q4_k,
          _vira_gpu.kernel_gemm_q5_k,        _vira_gpu.kernel_gemm_q6_k,
          _vira_gpu.kernel_rope_seq,         _vira_gpu.kernel_gqa_prefill,
          _vira_gpu.kernel_rope_norm,        _vira_gpu.kernel_rope_seq_norm};
      for (int i = 0; i < VIRA_GPU_NUM_KERNELS; ++i) {
        if (ks[i]) {
          _vira_gpu.clReleaseKernel(ks[i]);
        }
      }
      _vira_gpu.kernel_gemv_q4_0 = NULL;
      _vira_gpu.kernel_gemv_q4_1 = NULL;
      _vira_gpu.kernel_gemv_q5_0 = NULL;
      _vira_gpu.kernel_gemv_q5_1 = NULL;
      _vira_gpu.kernel_gemv_q8_0 = NULL;
      _vira_gpu.kernel_gemv_q4_k = NULL;
      _vira_gpu.kernel_gemv_q5_k = NULL;
      _vira_gpu.kernel_gemv_q6_k = NULL;
      _vira_gpu.kernel_gemv_vec8 = NULL;
      _vira_gpu.kernel_gemv_vec4 = NULL;
      _vira_gpu.kernel_gemv_scalar = NULL;
      _vira_gpu.kernel_linear_tiled_h = NULL;
      _vira_gpu.kernel_linear_tiled_f32 = NULL;
      _vira_gpu.kernel_matmul_tiled = NULL;
      _vira_gpu.kernel_rmsnorm = NULL;
      _vira_gpu.kernel_rope = NULL;
      _vira_gpu.kernel_softmax = NULL;
      _vira_gpu.kernel_silu = NULL;
      _vira_gpu.kernel_add = NULL;
      _vira_gpu.kernel_elemwise_mul = NULL;
      _vira_gpu.kernel_scale = NULL;
      _vira_gpu.kernel_gqa_attention = NULL;
      _vira_gpu.kernel_argmax_partial = NULL;
      _vira_gpu.kernel_gemm_q4_0 = NULL;
      _vira_gpu.kernel_gemm_q4_1 = NULL;
      _vira_gpu.kernel_gemm_q5_0 = NULL;
      _vira_gpu.kernel_gemm_q5_1 = NULL;
      _vira_gpu.kernel_gemm_q8_0 = NULL;
      _vira_gpu.kernel_gemm_q4_k = NULL;
      _vira_gpu.kernel_gemm_q5_k = NULL;
      _vira_gpu.kernel_gemm_q6_k = NULL;
      _vira_gpu.kernel_rope_seq = NULL;
      _vira_gpu.kernel_gqa_prefill = NULL;
      _vira_gpu.kernel_rope_norm = NULL;
      _vira_gpu.kernel_rope_seq_norm = NULL;
      if (_vira_gpu.program) {
        _vira_gpu.clReleaseProgram(_vira_gpu.program);
        _vira_gpu.program = NULL;
      }
      if (_vira_gpu.xfer_queue && _vira_gpu.xfer_queue != _vira_gpu.queue) {
        _vira_gpu.clReleaseCommandQueue(_vira_gpu.xfer_queue);
      }
      _vira_gpu.xfer_queue = NULL;
      if (_vira_gpu.queue) {
        _vira_gpu.clReleaseCommandQueue(_vira_gpu.queue);
        _vira_gpu.queue = NULL;
      }
      if (_vira_gpu.context) {
        _vira_gpu.clReleaseContext(_vira_gpu.context);
        _vira_gpu.context = NULL;
      }
      if (_vira_gpu.lib_handle) {
#ifdef _WIN32
        FreeLibrary((HMODULE)_vira_gpu.lib_handle);
#else
        dlclose(_vira_gpu.lib_handle);
#endif
        _vira_gpu.lib_handle = NULL;
      }
    }
    _vira_gpu.available = false;
  }
  _vira_gpu.active_backend = VIRA_GPU_BACKEND_CPU;
  __atomic_store_n(&_vira_gpu.initialized, 0, __ATOMIC_RELEASE);
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline bool vira_gpu_was_initialized(void) {
  return __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) == 2 &&
         _vira_gpu.available;
}

static inline bool vira_gpu_is_available(void) {
  vira_gpu_init();
  return _vira_gpu.available;
}

static inline bool vira_gpu_is_unified_memory(void) {
  vira_gpu_init();
  return _vira_gpu.unified_mem;
}

static inline bool vira_gpu_has_tensor_cores(void) {
  vira_gpu_init();
  return _vira_gpu.has_tensor_cores;
}

static inline vira_string vira_gpu_device_name(void) {
  vira_gpu_init();
  char buf[256];
  pthread_mutex_lock(&_vira_gpu.lock);
  snprintf(buf, sizeof(buf), "%s", _vira_gpu.device_name);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return vira_str_from_cstr(buf);
}

static inline vira_string vira_gpu_backend_name(void) {
  vira_gpu_init();
  char buf[64];
  pthread_mutex_lock(&_vira_gpu.lock);
  snprintf(buf, sizeof(buf), "%s", _vira_gpu.backend_name);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return vira_str_from_cstr(buf);
}

static inline int64_t vira_gpu_vram_bytes(void) {
  vira_gpu_init();
  return _vira_gpu.vram_bytes;
}

static inline int64_t vira_gpu_allocated_bytes(void) {
  return __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
}

static inline int64_t vira_gpu_oom_fallbacks(void) {
  return __atomic_load_n(&_vira_gpu.oom_fallbacks, __ATOMIC_RELAXED);
}

static inline void vira_gpu_set_enabled(bool enabled) {
  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu.enabled = enabled;
  pthread_mutex_unlock(&_vira_gpu.lock);
}

static inline bool vira_gpu_is_enabled(void) {
  return _vira_gpu.enabled;
}

static inline void vira_gpu_simulate_oom(bool enable) {
  _vira_gpu.simulate_oom = enable;
}

static inline void vira_gpu_set_backend(vira_string backend) {
  vira_gpu_sync();
  vira_gpu_shutdown();
  pthread_mutex_lock(&_vira_gpu.lock);
  if (backend.data != NULL && backend.len > 0) {
    size_t copy_len = backend.len < sizeof(_vira_gpu.requested_backend) - 1 ? backend.len : sizeof(_vira_gpu.requested_backend) - 1;
    memcpy(_vira_gpu.requested_backend, backend.data, copy_len);
    _vira_gpu.requested_backend[copy_len] = '\0';
  } else {
    _vira_gpu.requested_backend[0] = '\0';
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  vira_gpu_init();
}

static inline void vira_gpu_set_device(vira_string device) {
  vira_gpu_sync();
  vira_gpu_shutdown();
  pthread_mutex_lock(&_vira_gpu.lock);
  if (device.data != NULL && device.len > 0) {
    size_t copy_len = device.len < sizeof(_vira_gpu.requested_device) - 1 ? device.len : sizeof(_vira_gpu.requested_device) - 1;
    memcpy(_vira_gpu.requested_device, device.data, copy_len);
    _vira_gpu.requested_device[copy_len] = '\0';
  } else {
    _vira_gpu.requested_device[0] = '\0';
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  vira_gpu_init();
}

static inline void _vira_gpu_sync_all_dirty_locked(void) {
  if (!_vira_gpu.available) {
    return;
  }
  if (__atomic_load_n(&_vira_gpu.dev_dirty_count, __ATOMIC_ACQUIRE) <= 0) {
    return;
  }
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    return;
  }
  uint64_t ep = __atomic_load_n(&_vira_gpu.act_epoch, __ATOMIC_ACQUIRE);
  for (int i = 0; i < VIRA_GPU_ACT_RING_CAP; ++i) {
    _vira_gpu_act_entry *e = &_vira_gpu.act_ring[i];
    if (e->dev_dirty && e->epoch == ep && e->host_ptr != NULL) {
      _vira_gpu_sync_slot_locked(e);
    }
  }
}

// Waits for queued GPU work without copying device data back (gpu_wait). Host reads of a
// tensor still copy it back on demand (_vira_tensor_sync_host_f32).
static inline void vira_gpu_wait(void) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) == 2 &&
      _vira_gpu.available) {
    pthread_mutex_lock(&_vira_gpu.lock);
    if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
      if (_vira_gpu_cuda_ensure_ctx_locked() && _vira_gpu.cu_stream && _vira_gpu.cuStreamSynchronize) {
        _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
      } else if (_vira_gpu.cuCtxSynchronize) {
        _vira_gpu.cuCtxSynchronize();
      }
    } else {
      if (_vira_gpu.queue) _vira_gpu.clFinish(_vira_gpu.queue);
    }
    pthread_mutex_unlock(&_vira_gpu.lock);
  }
}

static inline void vira_gpu_sync(void) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) == 2 &&
      _vira_gpu.available) {
    pthread_mutex_lock(&_vira_gpu.lock);
    _vira_gpu_sync_all_dirty_locked();
    _vira_gpu_kv_sync_all_locked();
    if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
      if (_vira_gpu_cuda_ensure_ctx_locked() && _vira_gpu.cuCtxSynchronize) {
        _vira_gpu.cuCtxSynchronize();
      }
    } else {
      if (_vira_gpu.queue) _vira_gpu.clFinish(_vira_gpu.queue);
    }
    pthread_mutex_unlock(&_vira_gpu.lock);
  }
}

// Makes slot->cu_q8_buf hold at least q8_bytes (Q8_1 copy of the slot's activation),
// evicting other buffers if needed but never the slot itself, avoid_cu or avoid_w_cu.
static inline bool _vira_gpu_act_q8_reserve_locked(_vira_gpu_act_entry *x_slot, size_t q8_bytes,
                                                   vira_cu_deviceptr avoid_cu,
                                                   vira_cu_deviceptr avoid_w_cu,
                                                   const void *pin_w) {
  if (x_slot->cu_q8_buf == 0 || x_slot->q8_buf_cap < q8_bytes) {
    if (x_slot->cu_q8_buf != 0 && _vira_gpu.cuMemFree) {
      _vira_gpu.cuMemFree(x_slot->cu_q8_buf);
      __atomic_sub_fetch(&_vira_gpu.allocated_bytes,
                         (int64_t)x_slot->q8_buf_cap, __ATOMIC_RELAXED);
      x_slot->cu_q8_buf = 0;
      x_slot->q8_buf_cap = 0;
      x_slot->q8_bytes = 0;
      x_slot->q8_epoch = 0;
    }
    size_t new_cap = (q8_bytes + 4095ULL) & ~4095ULL;
    _vira_gpu_evict_lru_bytes_ex_locked(new_cap, pin_w, NULL, NULL, NULL, NULL,
                                        x_slot->cu_buf, avoid_cu, avoid_w_cu,
                                        x_slot);
    int64_t cur_alloc =
        __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED);
    if (_vira_gpu.vram_budget_bytes > 0 &&
        cur_alloc + (int64_t)new_cap > _vira_gpu.vram_budget_bytes) {
      return false;
    }
    vira_cu_deviceptr nb = 0;
    if (_vira_gpu.cu_graph_capturing) _vira_gpu_graph_abort_locked();
    _vira_gpu_graph_invalidate_locked();
    if (_vira_gpu.cuMemAlloc(&nb, new_cap) != VIRA_CUDA_SUCCESS || nb == 0) {
      return false;
    }
    x_slot->cu_q8_buf = nb;
    x_slot->q8_buf_cap = new_cap;
    __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)new_cap,
                       __ATOMIC_RELAXED);
  }
  return true;
}

// x4: the layout of runtime/cuda/mmqt.cu (vira_cu_quantize_q8_1x4: per row and 128 values
// {d[4], s[4], q[128]}, the same bytes as four Q8_1 blocks), K % 128 == 0. The cached copy
// remembers its layout in q8_bytes: + 1 (sizes are multiples of 40) for x4.
static inline bool _vira_gpu_ensure_act_q8x_locked(
    _vira_gpu_act_entry *x_slot, int32_t M, int32_t K,
    _vira_gpu_act_entry *y_slot, vira_cu_deviceptr avoid_w_cu,
    const void *pin_w, vira_cu_deviceptr *out_q8_buf, bool x4) {
  if (_vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA || !_vira_gpu.has_dp4a ||
      (x4 ? _vira_gpu.cu_k_quantize_x4 == NULL : _vira_gpu.cu_k_quantize_q8_1 == NULL) || x_slot == NULL ||
      x_slot->cu_buf == 0 || (K & (x4 ? 127 : 31)) != 0 || M <= 0 || K <= 0) {
    return false;
  }
  int32_t num_blocks_k = K >> 5;
  size_t q8_bytes = (size_t)M * (size_t)num_blocks_k * 40ULL;
  const size_t tagged = q8_bytes + (x4 ? 1u : 0u);
  if (x_slot->cu_q8_buf != 0 && x_slot->q8_buf_cap >= q8_bytes &&
      x_slot->q8_epoch == x_slot->epoch && x_slot->q8_epoch != 0 &&
      x_slot->q8_bytes == tagged) {
    *out_q8_buf = x_slot->cu_q8_buf;
    return true;
  }
  if (!_vira_gpu_act_q8_reserve_locked(x_slot, q8_bytes, y_slot ? y_slot->cu_buf : 0,
                                       avoid_w_cu, pin_w)) {
    return false;
  }

  if (x4) {
    void *qargs[] = {&x_slot->cu_buf, &x_slot->cu_q8_buf, &K};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_quantize_x4, (unsigned int)(K / 128), (unsigned int)M, 1, 128, 1, 1,
                                 0, _vira_gpu.cu_stream, qargs, NULL) != VIRA_CUDA_SUCCESS) {
      return false;
    }
  } else {
    unsigned int qgx = (unsigned int)((num_blocks_k + 3) / 4);
    unsigned int qgy = (unsigned int)M;
    void *qargs[] = {&x_slot->cu_buf, &x_slot->cu_q8_buf, &M, &num_blocks_k};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_quantize_q8_1, qgx, qgy, 1,
                                 32, 4, 1, 0, _vira_gpu.cu_stream, qargs,
                                 NULL) != VIRA_CUDA_SUCCESS) {
      return false;
    }
  }
  x_slot->q8_epoch = x_slot->epoch;
  x_slot->q8_bytes = tagged;
  *out_q8_buf = x_slot->cu_q8_buf;
  return true;
}
static inline bool _vira_gpu_ensure_act_q8_locked(_vira_gpu_act_entry *x_slot, int32_t M, int32_t K,
                                                  _vira_gpu_act_entry *y_slot, vira_cu_deviceptr avoid_w_cu,
                                                  const void *pin_w, vira_cu_deviceptr *out_q8_buf) {
  return _vira_gpu_ensure_act_q8x_locked(x_slot, M, K, y_slot, avoid_w_cu, pin_w, out_q8_buf, false);
}

// 2..4 activation rows (batched decode) with runtime/cuda/mmvq2.cu: each weight row is
// decoded once for all rows. False: not available (format, M, VIRA_GPU_MMVQB=0).
static inline bool _vira_gpu_mmvqb_launch_locked(_vira_gpu_wfmt wfmt, vira_cu_deviceptr q8, vira_cu_deviceptr w,
                                                 vira_cu_deviceptr y, int32_t M, int32_t K, int32_t N,
                                                 vira_cl_int *err) {
  int idx;
  switch (wfmt) {
  case VIRA_WFMT_Q4_0: idx = 0; break;
  case VIRA_WFMT_Q4_1: idx = 1; break;
  case VIRA_WFMT_Q5_0: idx = 2; break;
  case VIRA_WFMT_Q5_1: idx = 3; break;
  case VIRA_WFMT_Q8_0: idx = 4; break;
  case VIRA_WFMT_Q4_K: idx = 5; break;
  case VIRA_WFMT_Q5_K: idx = 6; break;
  case VIRA_WFMT_Q6_K: idx = 7; break;
  default: return false;
  }
  vira_cu_function k = _vira_gpu.cu_k_mmvqb[idx];
  if (k == NULL || M < 2 || M > 4 || (K & (idx >= 5 ? 255 : 31)) != 0) return false;
  int32_t nb = idx >= 5 ? (K >> 8) : (K >> 5);
  void *args[] = {&q8, &w, &y, &M, &nb, &N};
  *err = (_vira_gpu.cuLaunchKernel(k, (unsigned int)(((size_t)N + 7) / 8), 1, 1, 32, 4, 1, 0, _vira_gpu.cu_stream,
                                   args, NULL) == VIRA_CUDA_SUCCESS)
             ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  return true;
}

// Prompt-size product (M > 4) with runtime/cuda/mmq.cu: x quantised to Q8_1, then one
// launch of 64 weight rows x 32 activation rows per block. False: not available (format,
// K % 256, VIRA_GPU_MMQ=0, no memory for the Q8_1 copy); *err is set when it launched.
static inline bool _vira_gpu_mmq_locked(_vira_gpu_wfmt wfmt, _vira_gpu_act_entry *x_slot,
                                        _vira_gpu_act_entry *y_slot, vira_cu_deviceptr w_buf,
                                        int32_t M, int32_t K, int32_t N, vira_cu_deviceptr avoid_w_cu,
                                        const void *pin_w, vira_cl_int *err) {
  int idx;
  switch (wfmt) {
  case VIRA_WFMT_Q4_0: idx = 0; break;
  case VIRA_WFMT_Q4_1: idx = 1; break;
  case VIRA_WFMT_Q5_0: idx = 2; break;
  case VIRA_WFMT_Q5_1: idx = 3; break;
  case VIRA_WFMT_Q8_0: idx = 4; break;
  case VIRA_WFMT_Q4_K: idx = 5; break;
  case VIRA_WFMT_Q5_K: idx = 6; break;
  case VIRA_WFMT_Q6_K: idx = 7; break;
  default: return false;
  }
  vira_cu_function k = _vira_gpu.cu_k_mmq[idx];
  vira_cu_function kt = _vira_gpu.cu_k_mmqt[idx];
  if (k == NULL || (K & 255) != 0 || M <= 4) return false;
  // tensor cores (mmqt.cu): tile 64 x 64, activations in the x4 layout (16-byte loads), Q4_K /
  // Q5_K weights 16-byte aligned; else dp4a (mmq.cu, Q8_1 blocks): 64 x 32
  vira_cu_deviceptr q8 = 0;
  if (kt != NULL && (idx == 5 || idx == 6) && ((size_t)w_buf & 15u) != 0) kt = NULL;
  if (kt != NULL && (!_vira_gpu_ensure_act_q8x_locked(x_slot, M, K, y_slot, avoid_w_cu, pin_w, &q8, true) ||
                     ((size_t)q8 & 15u) != 0)) {
    kt = NULL;
  }
  if (kt == NULL && !_vira_gpu_ensure_act_q8_locked(x_slot, M, K, y_slot, avoid_w_cu, pin_w, &q8)) return false;
  int32_t nb = idx >= 5 ? (K >> 8) : (K >> 5); // units: super-blocks or 32-value blocks
  vira_cu_deviceptr y_buf = y_slot->cu_buf;
  void *args[] = {&q8, &w_buf, &y_buf, &M, &nb, &N};
  if (kt != NULL) {
    // big tiles (one 256-thread block per SM) when they still give at least two blocks per SM;
    // narrow matrices (k / v projections) keep the 64 x 64 tiles, which fill more SMs
    const size_t sms = _vira_gpu.compute_units > 0 ? (size_t)_vira_gpu.compute_units : 40u;
    const size_t nbx = ((size_t)N + 127) / 128;
    vira_cu_function kb = NULL;
    unsigned int tj = 0;
    if (_vira_gpu.cu_k_mmqb128[idx] != NULL && nbx * (((size_t)M + 127) / 128) >= 2 * sms) {
      kb = _vira_gpu.cu_k_mmqb128[idx];
      tj = 128;
    } else if (_vira_gpu.cu_k_mmqb64[idx] != NULL && nbx * (((size_t)M + 63) / 64) >= 2 * sms) {
      kb = _vira_gpu.cu_k_mmqb64[idx];
      tj = 64;
    }
    if (kb != NULL) {
      *err = (_vira_gpu.cuLaunchKernel(kb, (unsigned int)(((size_t)M + tj - 1) / tj), (unsigned int)nbx, 1, 256, 1,
                                       1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                 ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
      return true;
    }
  }
  const unsigned int gx = kt != NULL ? (unsigned int)(((size_t)M + 63) / 64) : (unsigned int)(((size_t)N + 63) / 64);
  const unsigned int gy = kt != NULL ? (unsigned int)(((size_t)N + 63) / 64) : (unsigned int)(((size_t)M + 31) / 32);
  *err = (_vira_gpu.cuLaunchKernel(kt != NULL ? kt : k, gx, gy, 1, 128, 1, 1, 0, _vira_gpu.cu_stream,
                                   args, NULL) == VIRA_CUDA_SUCCESS)
             ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  return true;
}

// ---- shared launcher for the decode kernels (runtime/cuda/mmvq2.cu) ----
// y[M, N] = xq[M, K] (Q8_1) x W[N, K] (GGUF layout at w), any M (weights re-read per row).
static inline size_t _vira_gpu_wfmt_row_bytes(_vira_gpu_wfmt f, int32_t K) {
  switch (f) {
  case VIRA_WFMT_Q4_0: return (size_t)(K / 32) * 18u;
  case VIRA_WFMT_Q4_1: return (size_t)(K / 32) * 20u;
  case VIRA_WFMT_Q5_0: return (size_t)(K / 32) * 22u;
  case VIRA_WFMT_Q5_1: return (size_t)(K / 32) * 24u;
  case VIRA_WFMT_Q8_0: return (size_t)(K / 32) * 34u;
  case VIRA_WFMT_Q4_K: return (size_t)(K / 256) * 144u;
  case VIRA_WFMT_Q5_K: return (size_t)(K / 256) * 176u;
  case VIRA_WFMT_Q6_K: return (size_t)(K / 256) * 210u;
  default: return 0;
  }
}
static inline bool _vira_gpu_mmvq_launch_locked(_vira_gpu_wfmt f, vira_cu_deviceptr xq, vira_cu_deviceptr w,
                                                vira_cu_deviceptr y, int32_t M, int32_t K, int32_t N) {
  vira_cu_function k = NULL;
  bool kq = false;
  switch (f) {
  case VIRA_WFMT_Q4_0: k = _vira_gpu.cu_k_mmvq2w_q4_0; break;
  case VIRA_WFMT_Q4_1: k = _vira_gpu.cu_k_mmvq2w_q4_1; break;
  case VIRA_WFMT_Q5_0: k = _vira_gpu.cu_k_mmvq2w_q5_0; break;
  case VIRA_WFMT_Q5_1: k = _vira_gpu.cu_k_mmvq2w_q5_1; break;
  case VIRA_WFMT_Q8_0: k = _vira_gpu.cu_k_mmvq2_q8_0; break;
  case VIRA_WFMT_Q4_K: k = _vira_gpu.cu_k_mmvq2w_q4_k; kq = true; break;
  case VIRA_WFMT_Q5_K: k = _vira_gpu.cu_k_mmvq2w_q5_k; kq = true; break;
  case VIRA_WFMT_Q6_K: k = _vira_gpu.cu_k_mmvq2w_q6_k; kq = true; break;
  default: return false;
  }
  if (k == NULL || (K & (kq ? 255 : 31)) != 0) return false;
  int32_t nb = kq ? (K >> 8) : (K >> 5);
  void *args[] = {&xq, &w, &y, &M, &nb, &N};
  unsigned int gx, bx = 32, by = 4;
  if (f == VIRA_WFMT_Q8_0) {
    if (_vira_gpu.mmvq2_warp) {
      gx = (unsigned int)(((size_t)N + 3) / 4);
    } else {
      gx = (unsigned int)N;
      bx = 128;
      by = 1;
    }
  } else {
    const size_t rpb = 4 * (size_t)_vira_gpu.mmvq2_rows;
    gx = (unsigned int)(((size_t)N + rpb - 1) / rpb);
  }
  return _vira_gpu.cuLaunchKernel(k, gx, (unsigned int)M, 1, bx, by, 1, 0, _vira_gpu.cu_stream, args, NULL) ==
         VIRA_CUDA_SUCCESS;
}
static inline bool _vira_gpu_quantize_q8_1_launch_locked(vira_cu_deviceptr x, vira_cu_deviceptr q8,
                                                         int32_t M, int32_t K) {
  if (_vira_gpu.cu_k_quantize_q8_1 == NULL || (K & 31) != 0) return false;
  int32_t nb = K >> 5;
  void *args[] = {&x, &q8, &M, &nb};
  return _vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_quantize_q8_1, (unsigned int)((nb + 3) / 4), (unsigned int)M, 1,
                                  32, 4, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS;
}

// ---- MoE experts on the GPU (ViraLama vl_moe_full) ----
// Expert tensors [n_expert, rows, K] are uploaded whole, in the order the layers first ask,
// while their bytes fit the expert budget, and then stay resident (never evicted). A layer
// whose experts do not fit keeps the CPU path for good, so no expert data moves per token.
// Budget = VRAM budget - every other quantised tensor - reserve (KV cache, activations,
// scratch; 1.25 GB, or VIRA_GPU_MOE_RESERVE_MB). VIRA_GPU_MOE_GB sets the budget itself
// (0 = experts on the CPU).
static inline void _vira_gpu_moe_plan_locked(size_t expert_elems) {
  const char *gb = getenv("VIRA_GPU_MOE_GB");
  if (gb != NULL && gb[0] != 0) {
    _vira_gpu.moe_budget = (int64_t)(atof(gb) * 1073741824.0);
  } else {
    size_t total = 0, experts = 0;
    pthread_mutex_lock(&_vira_rt_quant_lock);
    for (size_t i = 0; i < _vira_rt_quant_table.cap; i++) {
      const _vira_rt_quant_entry *q = &_vira_rt_quant_table.entries[i];
      if (q->occupied != 1 || q->raw_q == NULL) continue;
      total += q->raw_bytes;
      if (q->elems == expert_elems) experts += q->raw_bytes;
    }
    pthread_mutex_unlock(&_vira_rt_quant_lock);
    const char *rv = getenv("VIRA_GPU_MOE_RESERVE_MB");
    int64_t reserve = (rv != NULL && rv[0] != 0) ? (int64_t)atoll(rv) << 20 : (int64_t)1280 << 20;
    _vira_gpu.moe_budget = _vira_gpu.vram_budget_bytes - (int64_t)(total - experts) - reserve;
    if (_vira_gpu_debug()) {
      fprintf(stderr, "vira gpu: MoE experts %lld MiB of %lld MiB quantised weights; expert budget %lld MiB\n",
              (long long)(experts >> 20), (long long)(total >> 20),
              (long long)((_vira_gpu.moe_budget > 0 ? _vira_gpu.moe_budget : 0) >> 20));
    }
  }
  if (_vira_gpu.moe_budget < 0) _vira_gpu.moe_budget = 0;
}
// Resident device copy of a [n_expert, rows, K] expert tensor, uploading it if the budget
// allows (all or nothing per call: the caller asks for a layer's tensors together).
static inline bool _vira_gpu_moe_resident_locked(const vira_f32 *const *w3, int n, size_t elems,
                                                 vira_cu_deviceptr *dev, _vira_gpu_wfmt *fmt) {
  // placed tensors (host pointer -> device copy) and tensors that did not fit
  static const vira_f32 *placed_ptr[512];
  static vira_cu_deviceptr placed_dev[512];
  static _vira_gpu_wfmt placed_fmt[512];
  static int n_placed = 0;
  static const vira_f32 *rejected[512];
  static int n_rejected = 0;
  if (_vira_gpu.moe_placed == 0) n_placed = 0; // GPU state was reset
  int found = 0;
  for (int j = 0; j < n; j++) {
    dev[j] = 0;
    for (int i = n_placed - 1; i >= 0; i--)
      if (placed_ptr[i] == w3[j]) { dev[j] = placed_dev[i]; fmt[j] = placed_fmt[i]; found++; break; }
  }
  if (found == n) return true;
  for (int i = 0; i < n_rejected; i++)
    for (int j = 0; j < n; j++)
      if (rejected[i] == w3[j]) return false;
  size_t need = 0;
  for (int j = 0; j < n; j++) {
    uint32_t dt = 0;
    const void *raw = NULL;
    size_t rb = 0, el = 0;
    if (!_vira_rt_quant_try_get(w3[j], &dt, &raw, &rb, &el) || el != elems) return false;
    if (dev[j] == 0) need += rb;
  }
  if (n_placed + n > 512 || _vira_gpu.moe_placed + (int64_t)need > _vira_gpu.moe_budget) {
    if (n_rejected + n <= 512)
      for (int j = 0; j < n; j++) rejected[n_rejected++] = w3[j];
    if (_vira_gpu_debug() && n_rejected == n)
      fprintf(stderr, "vira gpu: MoE expert budget full after %lld MiB; later layers' experts stay on the CPU\n",
              (long long)(_vira_gpu.moe_placed >> 20));
    return false;
  }
  for (int j = 0; j < n; j++) {
    if (dev[j] != 0) continue;
    vira_cl_int err = VIRA_CL_SUCCESS;
    _vira_gpu_cache_entry *c = _vira_gpu_get_or_upload_weight_locked(w3[j], elems, false, true, &fmt[j], &err);
    if (err != VIRA_CL_SUCCESS || c == NULL || c->cu_buf == 0) return false;
    if (!c->resident) {
      c->resident = true;
      _vira_gpu.moe_placed += (int64_t)c->bytes;
    }
    dev[j] = c->cu_buf;
    placed_ptr[n_placed] = w3[j];
    placed_dev[n_placed] = c->cu_buf;
    placed_fmt[n_placed] = fmt[j];
    n_placed++;
  }
  return true;
}
// Scratch of at least `bytes` (grown in 1 MiB steps, kept for later calls).
static inline bool _vira_gpu_moe_scratch_locked(size_t bytes) {
  if (bytes <= _vira_gpu.moe_scratch_cap) return true;
  if (_vira_gpu.moe_scratch != 0) {
    _vira_gpu.cuMemFree(_vira_gpu.moe_scratch);
    __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)_vira_gpu.moe_scratch_cap, __ATOMIC_RELAXED);
    _vira_gpu.moe_scratch = 0;
    _vira_gpu.moe_scratch_cap = 0;
  }
  size_t cap = (bytes + (1u << 20) - 1) & ~(size_t)((1u << 20) - 1);
  vira_cu_deviceptr nb = 0;
  if (_vira_gpu.cuMemAlloc(&nb, cap) != VIRA_CUDA_SUCCESS || nb == 0) return false;
  _vira_gpu.moe_scratch = nb;
  _vira_gpu.moe_scratch_cap = cap;
  __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)cap, __ATOMIC_RELAXED);
  return true;
}
static inline int _vira_gpu_wfmt_index(_vira_gpu_wfmt f) {
  switch (f) {
  case VIRA_WFMT_Q4_0: return 0;
  case VIRA_WFMT_Q4_1: return 1;
  case VIRA_WFMT_Q5_0: return 2;
  case VIRA_WFMT_Q5_1: return 3;
  case VIRA_WFMT_Q8_0: return 4;
  case VIRA_WFMT_Q4_K: return 5;
  case VIRA_WFMT_Q5_K: return 6;
  case VIRA_WFMT_Q6_K: return 7;
  default: return -1;
  }
}
static inline bool _vira_gpu_mmvq_id_launch_locked(_vira_gpu_wfmt f, vira_cu_deviceptr xq, vira_cu_deviceptr w,
                                                   vira_cu_deviceptr y, int32_t P, int32_t K, int32_t N,
                                                   vira_cu_deviceptr ids, vira_cu_deviceptr xrow,
                                                   long long estride) {
  const int fi = _vira_gpu_wfmt_index(f);
  if (fi < 0 || _vira_gpu.cu_k_mmvq_id[fi] == NULL) return false;
  const bool kq = fi >= 5;
  if ((K & (kq ? 255 : 31)) != 0) return false;
  int32_t nb = kq ? (K >> 8) : (K >> 5);
  void *args[] = {&xq, &w, &y, &P, &nb, &N, &ids, &xrow, &estride};
  return _vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mmvq_id[fi], (unsigned int)(((size_t)N + 7) / 8), (unsigned int)P, 1,
                                  32, 4, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS;
}
// A whole MoE layer's routed experts: out[t] = sum_k wt[t, k] * down_e(act(gate_e(x[t]), up_e(x[t])))
// with e = sel[t, k], for M tokens and n_used experts each. x, out: host [M, D]; sel, wt: host
// [M, n_used] (routing stays on the CPU). One upload, eight launches (every pair at once,
// pairs sorted by expert so a slice is reused from L2), one download. False: the caller runs
// the CPU path (backend, formats, shapes, or this layer's experts outside the expert budget).
static inline bool vira_gpu_moe_layer(const float *wg, const float *wu, const float *wd, int n_expert, int D, int F,
                                      const float *x, int M, const int *sel, const float *wt, int n_used, int act,
                                      float limit, float *out) {
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 || !_vira_gpu.available ||
      !_vira_gpu.enabled || _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_k_moe_act == NULL || _vira_gpu.cu_k_moe_sum == NULL || M <= 0 || n_used <= 0 ||
      (D & 31) != 0 || (F & 31) != 0) {
    return false;
  }
  const size_t elems = (size_t)n_expert * (size_t)F * (size_t)D;
  const int P = M * n_used;
  bool ok = false;
  // host staging: ids | xrow | pos | wt (tiny metadata only; x & out stay resident on GPU!)
  const size_t a = 256, sx = (size_t)M * D * 4, si = (size_t)P * 4;
  const size_t hid = 0, hxr = (hid + si + a - 1) / a * a,
               hpos = (hxr + si + a - 1) / a * a, hwt = (hpos + si + a - 1) / a * a, hend = hwt + si;
  unsigned char *stage = (unsigned char *)malloc(hend);
  if (stage == NULL) return false;
  {
    int *ids = (int *)(stage + hid), *xrow = (int *)(stage + hxr), *pos = (int *)(stage + hpos);
    int *count = (int *)calloc((size_t)n_expert + 1, sizeof(int));
    if (count == NULL) { free(stage); return false; }
    for (int i = 0; i < P; i++) {
      if (sel[i] < 0 || sel[i] >= n_expert) { free(count); free(stage); return false; }
      count[sel[i] + 1]++;
    }
    for (int e2 = 0; e2 < n_expert; e2++) count[e2 + 1] += count[e2];
    for (int i = 0; i < P; i++) { // counting sort by expert
      const int m = count[sel[i]]++;
      ids[m] = sel[i];
      xrow[m] = i / n_used;
      pos[i] = m;
    }
    free(count);
    memcpy(stage + hwt, wt, si);
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) goto done;
  if (_vira_gpu.moe_budget < 0) _vira_gpu_moe_plan_locked(elems);
  {
    const bool ungated = (act == 4 || wg == NULL);
    const vira_f32 *w3[3] = {ungated ? wu : wg, ungated ? wd : wu, wd};
    const int n_w = ungated ? 2 : 3;
    vira_cu_deviceptr dev[3] = {0, 0, 0};
    _vira_gpu_wfmt fmt[3] = {VIRA_WFMT_F32, VIRA_WFMT_F32, VIRA_WFMT_F32};
    if (!_vira_gpu_moe_resident_locked(w3, n_w, elems, dev, fmt)) goto done;
    vira_cl_int aerr = 0;
    bool hit = false;
    _vira_gpu_act_entry *s_x = _vira_gpu_get_or_upload_activation_locked(x, sx, false, &hit, NULL, NULL, 0, 0, NULL, &aerr);
    if (aerr != VIRA_CL_SUCCESS || s_x == NULL || s_x->cu_buf == 0) goto done;
    _vira_gpu_act_entry *s_out = _vira_gpu_act_hash_find_locked(out);
    if (s_out == NULL || s_out->bytes != sx || s_out->cu_buf == 0) {
      s_out = _vira_gpu_alloc_activation_slot_locked(sx, s_x->dev_buf, NULL, NULL, s_x->cu_buf, 0, 0, NULL, NULL, &aerr);
      if (aerr != VIRA_CL_SUCCESS || s_out == NULL || s_out->cu_buf == 0) goto done;
      _vira_gpu_act_bind_locked(s_out, out, sx, s_out->epoch, s_out->last_used, false);
    }
    if (ungated) {
      if (_vira_gpu.cu_k_relu_sqr == NULL) goto done;
      const size_t ru = _vira_gpu_wfmt_row_bytes(fmt[0], D), rd = _vira_gpu_wfmt_row_bytes(fmt[1], F);
      if (ru == 0 || rd == 0) goto done;
      // device: staging copy | xq [M, D/32] | g [P, F] | hq [P, F/32] | y [P, D]
      const size_t sxq = (size_t)M * (D / 32) * 40, sg = (size_t)P * F * 4, shq = (size_t)P * (F / 32) * 40,
                   sy = (size_t)P * D * 4;
      const size_t oxq = (hend + a - 1) / a * a, og = (oxq + sxq + a - 1) / a * a,
                   ohq = (og + sg + a - 1) / a * a, oy = (ohq + shq + a - 1) / a * a,
                   total = oy + sy;
      if (!_vira_gpu_moe_scratch_locked(total)) goto done;
      const vira_cu_deviceptr b = _vira_gpu.moe_scratch;
      if (_vira_gpu.cuMemcpyHtoD(b, stage, hend) != VIRA_CUDA_SUCCESS) goto done;
      if (!_vira_gpu_quantize_q8_1_launch_locked(s_x->cu_buf, b + oxq, M, D)) goto done;
      if (!_vira_gpu_mmvq_id_launch_locked(fmt[0], b + oxq, dev[0], b + og, P, D, F, b + hid, b + hxr,
                                           (long long)((size_t)F * ru)))
        goto done;
      {
        vira_cu_deviceptr gp = b + og;
        int32_t n = P * F;
        void *args[] = {&gp, &n};
        if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_relu_sqr, (unsigned int)((n + 255) / 256), 1, 1, 256, 1, 1, 0,
                                     _vira_gpu.cu_stream, args, NULL) != VIRA_CUDA_SUCCESS)
          goto done;
      }
      if (!_vira_gpu_quantize_q8_1_launch_locked(b + og, b + ohq, P, F)) goto done;
      if (!_vira_gpu_mmvq_id_launch_locked(fmt[1], b + ohq, dev[1], b + oy, P, F, D, b + hid, 0,
                                           (long long)((size_t)D * rd)))
        goto done;
      {
        vira_cu_deviceptr yp = b + oy, wp = b + hwt, pp = b + hpos, op = s_out->cu_buf;
        int32_t m_ = M, nu = n_used, d_ = D;
        void *args[] = {&yp, &wp, &pp, &op, &m_, &nu, &d_};
        if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_moe_sum, (unsigned int)((D + 255) / 256), (unsigned int)M, 1, 256,
                                     1, 1, 0, _vira_gpu.cu_stream, args, NULL) != VIRA_CUDA_SUCCESS)
          goto done;
      }
      _vira_gpu_mark_act_dirty_locked(s_out, out);
      ok = true;
      goto done;
    }
    const size_t rg = _vira_gpu_wfmt_row_bytes(fmt[0], D), ru = _vira_gpu_wfmt_row_bytes(fmt[1], D),
                 rd = _vira_gpu_wfmt_row_bytes(fmt[2], F);
    if (rg == 0 || ru == 0 || rd == 0) goto done;
    // device: staging copy | xq [M, D/32] | g [P, F] | u [P, F] | hq [P, F/32] | y [P, D]
    const size_t sxq = (size_t)M * (D / 32) * 40, sg = (size_t)P * F * 4, shq = (size_t)P * (F / 32) * 40,
                 sy = (size_t)P * D * 4;
    const size_t oxq = (hend + a - 1) / a * a, og = (oxq + sxq + a - 1) / a * a, ou = (og + sg + a - 1) / a * a,
                 ohq = (ou + sg + a - 1) / a * a, oy = (ohq + shq + a - 1) / a * a, total = oy + sy;
    if (!_vira_gpu_moe_scratch_locked(total)) goto done;
    const vira_cu_deviceptr b = _vira_gpu.moe_scratch;
    if (_vira_gpu.cuMemcpyHtoD(b, stage, hend) != VIRA_CUDA_SUCCESS) goto done;
    if (!_vira_gpu_quantize_q8_1_launch_locked(s_x->cu_buf, b + oxq, M, D)) goto done;
    if (!_vira_gpu_mmvq_id_launch_locked(fmt[0], b + oxq, dev[0], b + og, P, D, F, b + hid, b + hxr,
                                         (long long)((size_t)F * rg)))
      goto done;
    if (!_vira_gpu_mmvq_id_launch_locked(fmt[1], b + oxq, dev[1], b + ou, P, D, F, b + hid, b + hxr,
                                         (long long)((size_t)F * ru)))
      goto done;
    {
      vira_cu_deviceptr gp = b + og, up = b + ou;
      int32_t n = P * F, ac = act;
      float lim = limit;
      void *args[] = {&gp, &up, &n, &ac, &lim};
      if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_moe_act, (unsigned int)((n + 255) / 256), 1, 1, 256, 1, 1, 0,
                                   _vira_gpu.cu_stream, args, NULL) != VIRA_CUDA_SUCCESS)
        goto done;
    }
    if (!_vira_gpu_quantize_q8_1_launch_locked(b + og, b + ohq, P, F)) goto done;
    if (!_vira_gpu_mmvq_id_launch_locked(fmt[2], b + ohq, dev[2], b + oy, P, F, D, b + hid, 0,
                                         (long long)((size_t)D * rd)))
      goto done;
    {
      vira_cu_deviceptr yp = b + oy, wp = b + hwt, pp = b + hpos, op = s_out->cu_buf;
      int32_t m_ = M, nu = n_used, d_ = D;
      void *args[] = {&yp, &wp, &pp, &op, &m_, &nu, &d_};
      if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_moe_sum, (unsigned int)((D + 255) / 256), (unsigned int)M, 1, 256,
                                   1, 1, 0, _vira_gpu.cu_stream, args, NULL) != VIRA_CUDA_SUCCESS)
        goto done;
    }
    _vira_gpu_mark_act_dirty_locked(s_out, out);
    ok = true;
  }
done:
  pthread_mutex_unlock(&_vira_gpu.lock);
  free(stage);
  return ok;
}

static inline vira_tensor_f32 vira_gpu_linear(vira_arena *opt_arena,
                                              vira_tensor_f32 x,
                                              vira_tensor_f32 w) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&x);
  _vira_tensor_norm_shape(&w);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      x.data == NULL || w.data == NULL || x.n_dims < 1 || w.n_dims < 2) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_linear(opt_arena, x, w);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t K = w.cols;
  int32_t N = w.rows;
  int32_t M = x.rows;
  if (x.cols != K || K <= 0 || N <= 0 || M <= 0) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_linear(opt_arena, x, w);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_linear(opt_arena, x, w);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  // Keep F32 weights in F32 (actual F16 GGUF tensors already take VIRA_WFMT_F16 via
  // use_quant = true). Downcasting F32 weights (e.g. MoE routers, DeepSeek-V4 projections)
  // to FP16 silently flips top-k routing / sparse-attention decisions.
  bool prefer_half = false;
  _vira_gpu_wfmt wfmt = VIRA_WFMT_F32;
  vira_cl_int err = 0;

  bool is_act_w = w.is_arena || _vira_gpu_is_activation_ptr_locked(w.data);
  _vira_gpu_cache_entry *w_slot = NULL;
  _vira_gpu_act_entry *w_act_slot = NULL;

  if (is_act_w) {
    wfmt = VIRA_WFMT_F32;
    bool w_hit = false;
    w_act_slot = _vira_gpu_get_or_upload_activation_locked(
        w.data, (size_t)K * (size_t)N * sizeof(vira_f32), !w.is_arena, &w_hit,
        NULL, NULL, 0, 0, NULL, &err);
  } else {
    w_slot = _vira_gpu_get_or_upload_weight_locked(
        w.data, (size_t)K * (size_t)N, prefer_half, true, &wfmt, &err);
  }

  if (err != VIRA_CL_SUCCESS || (w_slot == NULL && w_act_slot == NULL)) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_linear(opt_arena, x, w);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  const size_t x_bytes = (size_t)M * (size_t)K * sizeof(vira_f32);
  const size_t y_bytes = (size_t)M * (size_t)N * sizeof(vira_f32);

  vira_cl_mem avoid_w_cl = is_act_w ? w_act_slot->dev_buf : NULL;
  vira_cu_deviceptr avoid_w_cu = is_act_w ? w_act_slot->cu_buf : 0;
  const void *pin_w = is_act_w ? NULL : (const void *)w.data;

  bool x_hit = false;
  _vira_gpu_act_entry *x_slot = _vira_gpu_get_or_upload_activation_locked(
      x.data, x_bytes, !x.is_arena, &x_hit, avoid_w_cl, NULL, avoid_w_cu, 0,
      pin_w, &err);
  if (err != VIRA_CL_SUCCESS || x_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_linear(opt_arena, x, w);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      y_bytes, x_slot->dev_buf, avoid_w_cl, NULL, x_slot->cu_buf, avoid_w_cu, 0,
      pin_w, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_linear(opt_arena, x, w);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    vira_cu_deviceptr x_buf = x_slot->cu_buf;
    vira_cu_deviceptr w_buf = is_act_w ? w_act_slot->cu_buf : w_slot->cu_buf;
    vira_cu_deviceptr y_buf = y_slot->cu_buf;

    if ((wfmt == VIRA_WFMT_Q4_0 || wfmt == VIRA_WFMT_Q4_1 ||
         wfmt == VIRA_WFMT_Q5_0 || wfmt == VIRA_WFMT_Q5_1 ||
         wfmt == VIRA_WFMT_Q8_0) && ((K & 31) == 0)) {
      int32_t num_blocks_k = K >> 5;
      if (M > 4 && ((K & 255) == 0)) {
        vira_cu_function k_wmma = NULL;
        if (_vira_gpu.has_tensor_cores) {
          switch (wfmt) {
          case VIRA_WFMT_Q4_0: k_wmma = _vira_gpu.cu_k_wmma_gemm_q4_0; break;
          case VIRA_WFMT_Q4_1: k_wmma = _vira_gpu.cu_k_wmma_gemm_q4_1; break;
          case VIRA_WFMT_Q5_0: k_wmma = _vira_gpu.cu_k_wmma_gemm_q5_0; break;
          case VIRA_WFMT_Q5_1: k_wmma = _vira_gpu.cu_k_wmma_gemm_q5_1; break;
          default:             k_wmma = _vira_gpu.cu_k_wmma_gemm_q8_0; break;
          }
        }
        vira_cu_function k_gemm = NULL;
        switch (wfmt) {
        case VIRA_WFMT_Q4_0: k_gemm = _vira_gpu.cu_k_gemm_q4_0; break;
        case VIRA_WFMT_Q4_1: k_gemm = _vira_gpu.cu_k_gemm_q4_1; break;
        case VIRA_WFMT_Q5_0: k_gemm = _vira_gpu.cu_k_gemm_q5_0; break;
        case VIRA_WFMT_Q5_1: k_gemm = _vira_gpu.cu_k_gemm_q5_1; break;
        default:             k_gemm = _vira_gpu.cu_k_gemm_q8_0; break;
        }
        void *args[] = {&x_buf, &w_buf, &y_buf, &M, &num_blocks_k, &N};
        if (_vira_gpu_mmq_locked(wfmt, x_slot, y_slot, w_buf, M, K, N, avoid_w_cu, pin_w, &err)) {
          // runtime/cuda/mmq.cu
        } else if (k_wmma != NULL) {
          unsigned int gx = (unsigned int)(((size_t)N + 31) / 32);
          unsigned int gy = (unsigned int)(((size_t)M + 31) / 32);
          err = (_vira_gpu.cuLaunchKernel(k_wmma, gx, gy, 1, 128, 1, 1,
                                          0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        } else if (k_gemm != NULL) {
          unsigned int gx = (unsigned int)(((size_t)N + 15) / 16);
          unsigned int gy = (unsigned int)(((size_t)M + 15) / 16);
          err = (_vira_gpu.cuLaunchKernel(k_gemm, gx, gy, 1, 16, 4, 1,
                                          0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        } else {
          vira_cu_function k;
          switch (wfmt) {
          case VIRA_WFMT_Q4_0: k = _vira_gpu.cu_k_gemv_q4_0; break;
          case VIRA_WFMT_Q4_1: k = _vira_gpu.cu_k_gemv_q4_1; break;
          case VIRA_WFMT_Q5_0: k = _vira_gpu.cu_k_gemv_q5_0; break;
          case VIRA_WFMT_Q5_1: k = _vira_gpu.cu_k_gemv_q5_1; break;
          default:             k = _vira_gpu.cu_k_gemv_q8_0; break;
          }
          unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg);
          unsigned int gy = (unsigned int)M;
          err = (k != NULL && _vira_gpu.cuLaunchKernel(k, gx, gy, 1, _vira_gpu.warp_size, _vira_gpu.rows_per_wg, 1,
                                                       0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        }
      } else {
        vira_cu_function k_mmvq = NULL;
        if (_vira_gpu.has_dp4a) {
          switch (wfmt) {
          case VIRA_WFMT_Q4_0: k_mmvq = _vira_gpu.cu_k_mmvq_q4_0; break;
          case VIRA_WFMT_Q4_1: k_mmvq = _vira_gpu.cu_k_mmvq_q4_1; break;
          case VIRA_WFMT_Q5_0: k_mmvq = _vira_gpu.cu_k_mmvq_q5_0; break;
          case VIRA_WFMT_Q5_1: k_mmvq = _vira_gpu.cu_k_mmvq_q5_1; break;
          default:             k_mmvq = _vira_gpu.cu_k_mmvq_q8_0; break;
          }
        }
        vira_cu_deviceptr q8_buf = 0;
        if (k_mmvq != NULL &&
            _vira_gpu_ensure_act_q8_locked(x_slot, M, K, y_slot, avoid_w_cu,
                                           pin_w, &q8_buf)) {
          void *args[] = {&q8_buf, &w_buf, &y_buf, &M, &num_blocks_k, &N};
          unsigned int gy = (unsigned int)M;
          if (_vira_gpu_mmvqb_launch_locked(wfmt, q8_buf, w_buf, y_buf, M, K, N, &err)) {
            // 2..4 rows: weights read once
          } else if (wfmt == VIRA_WFMT_Q8_0 && _vira_gpu.cu_k_mmvq2_q8_0 != NULL) {
            // runtime/cuda/mmvq2.cu: a 128-thread block per row, or (warp) a warp per row
            const bool wr = _vira_gpu.mmvq2_warp;
            err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mmvq2_q8_0,
                                            wr ? (unsigned int)(((size_t)N + 3) / 4) : (unsigned int)N, gy, 1,
                                            wr ? 32 : 128, wr ? 4 : 1, 1, 0,
                                            _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                      ? VIRA_CL_SUCCESS
                      : VIRA_CL_ERR_NO_ROOM;
          } else if (wfmt != VIRA_WFMT_Q8_0 && _vira_gpu.cu_mmvq2_module != NULL &&
                     (wfmt == VIRA_WFMT_Q4_0 ? _vira_gpu.cu_k_mmvq2w_q4_0 :
                      wfmt == VIRA_WFMT_Q4_1 ? _vira_gpu.cu_k_mmvq2w_q4_1 :
                      wfmt == VIRA_WFMT_Q5_0 ? _vira_gpu.cu_k_mmvq2w_q5_0 :
                      wfmt == VIRA_WFMT_Q5_1 ? _vira_gpu.cu_k_mmvq2w_q5_1 : NULL) != NULL) {
            vira_cu_function k2 = wfmt == VIRA_WFMT_Q4_0 ? _vira_gpu.cu_k_mmvq2w_q4_0 :
                                  wfmt == VIRA_WFMT_Q4_1 ? _vira_gpu.cu_k_mmvq2w_q4_1 :
                                  wfmt == VIRA_WFMT_Q5_0 ? _vira_gpu.cu_k_mmvq2w_q5_0 : _vira_gpu.cu_k_mmvq2w_q5_1;
            const size_t rows_per_block = 4 * (size_t)_vira_gpu.mmvq2_rows; // 4 warps
            err = (_vira_gpu.cuLaunchKernel(k2, (unsigned int)(((size_t)N + rows_per_block - 1) / rows_per_block), gy, 1, 32, 4, 1, 0,
                                            _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                      ? VIRA_CL_SUCCESS
                      : VIRA_CL_ERR_NO_ROOM;
          } else {
            unsigned int gx = (unsigned int)(((size_t)N + 15) / 16);
            err = (_vira_gpu.cuLaunchKernel(k_mmvq, gx, gy, 1, 32, 2, 1, 0,
                                            _vira_gpu.cu_stream, args, NULL) ==
                   VIRA_CUDA_SUCCESS)
                      ? VIRA_CL_SUCCESS
                      : VIRA_CL_ERR_NO_ROOM;
          }
        } else {
          vira_cu_function k;
          switch (wfmt) {
          case VIRA_WFMT_Q4_0: k = _vira_gpu.cu_k_gemv_q4_0; break;
          case VIRA_WFMT_Q4_1: k = _vira_gpu.cu_k_gemv_q4_1; break;
          case VIRA_WFMT_Q5_0: k = _vira_gpu.cu_k_gemv_q5_0; break;
          case VIRA_WFMT_Q5_1: k = _vira_gpu.cu_k_gemv_q5_1; break;
          default:             k = _vira_gpu.cu_k_gemv_q8_0; break;
          }
          void *args[] = {&x_buf, &w_buf, &y_buf, &M, &num_blocks_k, &N};
          unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg);
          unsigned int gy = (unsigned int)M;
          err = (k != NULL && _vira_gpu.cuLaunchKernel(k, gx, gy, 1, _vira_gpu.warp_size, _vira_gpu.rows_per_wg, 1,
                                                       0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        }
      }
    } else if ((wfmt == VIRA_WFMT_Q4_K || wfmt == VIRA_WFMT_Q5_K || wfmt == VIRA_WFMT_Q6_K) && ((K & 255) == 0)) {
      int32_t num_sb_k = K >> 8;
      if (M > 4) {
        vira_cu_function k_wmma = NULL;
        if (_vira_gpu.has_tensor_cores) {
          switch (wfmt) {
          case VIRA_WFMT_Q4_K: k_wmma = _vira_gpu.cu_k_wmma_gemm_q4_k; break;
          case VIRA_WFMT_Q5_K: k_wmma = _vira_gpu.cu_k_wmma_gemm_q5_k; break;
          default:             k_wmma = _vira_gpu.cu_k_wmma_gemm_q6_k; break;
          }
        }
        vira_cu_function k_gemm = NULL;
        switch (wfmt) {
        case VIRA_WFMT_Q4_K: k_gemm = _vira_gpu.cu_k_gemm_q4_k; break;
        case VIRA_WFMT_Q5_K: k_gemm = _vira_gpu.cu_k_gemm_q5_k; break;
        default:             k_gemm = _vira_gpu.cu_k_gemm_q6_k; break;
        }
        void *args[] = {&x_buf, &w_buf, &y_buf, &M, &num_sb_k, &N};
        if (_vira_gpu_mmq_locked(wfmt, x_slot, y_slot, w_buf, M, K, N, avoid_w_cu, pin_w, &err)) {
          // runtime/cuda/mmq.cu
        } else if (k_wmma != NULL) {
          unsigned int gx = (unsigned int)(((size_t)N + 31) / 32);
          unsigned int gy = (unsigned int)(((size_t)M + 31) / 32);
          err = (_vira_gpu.cuLaunchKernel(k_wmma, gx, gy, 1, 128, 1, 1,
                                          0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        } else if (k_gemm != NULL) {
          unsigned int gx = (unsigned int)(((size_t)N + 15) / 16);
          unsigned int gy = (unsigned int)(((size_t)M + 15) / 16);
          err = (_vira_gpu.cuLaunchKernel(k_gemm, gx, gy, 1, 16, 4, 1,
                                          0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        } else {
          vira_cu_function k;
          switch (wfmt) {
          case VIRA_WFMT_Q4_K: k = _vira_gpu.cu_k_gemv_q4_k; break;
          case VIRA_WFMT_Q5_K: k = _vira_gpu.cu_k_gemv_q5_k; break;
          default:             k = _vira_gpu.cu_k_gemv_q6_k; break;
          }
          unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg);
          unsigned int gy = (unsigned int)M;
          err = (k != NULL && _vira_gpu.cuLaunchKernel(k, gx, gy, 1, _vira_gpu.warp_size, _vira_gpu.rows_per_wg, 1,
                                                       0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        }
      } else {
        vira_cu_function k_mmvq = NULL;
        if (_vira_gpu.has_dp4a) {
          switch (wfmt) {
          case VIRA_WFMT_Q4_K: k_mmvq = _vira_gpu.cu_k_mmvq_q4_k; break;
          case VIRA_WFMT_Q5_K: k_mmvq = _vira_gpu.cu_k_mmvq_q5_k; break;
          default:             k_mmvq = _vira_gpu.cu_k_mmvq_q6_k; break;
          }
        }
        vira_cu_deviceptr q8_buf = 0;
        if (k_mmvq != NULL &&
            _vira_gpu_ensure_act_q8_locked(x_slot, M, K, y_slot, avoid_w_cu,
                                           pin_w, &q8_buf)) {
          void *args[] = {&q8_buf, &w_buf, &y_buf, &M, &num_sb_k, &N};
          unsigned int gx = (unsigned int)(((size_t)N + 7) / 8);
          unsigned int gy = (unsigned int)M;
          unsigned int bx = 32, by = 2;
          if (!_vira_gpu_mmvqb_launch_locked(wfmt, q8_buf, w_buf, y_buf, M, K, N, &err)) { // 2..4 rows: once
            vira_cu_function k2 = wfmt == VIRA_WFMT_Q4_K ? _vira_gpu.cu_k_mmvq2w_q4_k :
                                  wfmt == VIRA_WFMT_Q5_K ? _vira_gpu.cu_k_mmvq2w_q5_k : _vira_gpu.cu_k_mmvq2w_q6_k;
            if (k2 != NULL) { // runtime/cuda/mmvq2.cu: a warp per row, 4 rows per block
              k_mmvq = k2;
              const size_t rows_per_block = 4 * (size_t)_vira_gpu.mmvq2_rows; // 4 warps
              gx = (unsigned int)(((size_t)N + rows_per_block - 1) / rows_per_block);
              by = 4;
            }
            err = (_vira_gpu.cuLaunchKernel(k_mmvq, gx, gy, 1, bx, by, 1, 0,
                                            _vira_gpu.cu_stream, args, NULL) ==
                   VIRA_CUDA_SUCCESS)
                      ? VIRA_CL_SUCCESS
                      : VIRA_CL_ERR_NO_ROOM;
          }
        } else {
          vira_cu_function k;
          switch (wfmt) {
          case VIRA_WFMT_Q4_K: k = _vira_gpu.cu_k_gemv_q4_k; break;
          case VIRA_WFMT_Q5_K: k = _vira_gpu.cu_k_gemv_q5_k; break;
          default:             k = _vira_gpu.cu_k_gemv_q6_k; break;
          }
          void *args[] = {&x_buf, &w_buf, &y_buf, &M, &num_sb_k, &N};
          unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg);
          unsigned int gy = (unsigned int)M;
          err = (k != NULL && _vira_gpu.cuLaunchKernel(k, gx, gy, 1, _vira_gpu.warp_size, _vira_gpu.rows_per_wg, 1,
                                                       0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                    ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
        }
      }
    } else if (wfmt == VIRA_WFMT_F32) {
      void *args[] = {&x_buf, &w_buf, &y_buf, &M, &K, &N};
      unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.tile_dim - 1) / _vira_gpu.tile_dim);
      unsigned int gy = (unsigned int)(((size_t)M + _vira_gpu.tile_dim - 1) / _vira_gpu.tile_dim);
      err = (_vira_gpu.cu_k_linear_tiled_f32 != NULL &&
             _vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_linear_tiled_f32, gx, gy, 1,
                                      _vira_gpu.tile_dim, _vira_gpu.tile_dim, 1,
                                      0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    } else if (M <= 4) {
      vira_cu_function k;
      int32_t kdim;
      if ((K & 7) == 0) {
        k = _vira_gpu.cu_k_gemv_vec8;
        kdim = K >> 3;
      } else if ((K & 3) == 0) {
        k = _vira_gpu.cu_k_gemv_vec4;
        kdim = K >> 2;
      } else {
        k = _vira_gpu.cu_k_gemv_scalar;
        kdim = K;
      }
      void *args[] = {&x_buf, &w_buf, &y_buf, &M, &kdim, &N};
      unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg);
      unsigned int gy = (unsigned int)M;
      err = (k != NULL && _vira_gpu.cuLaunchKernel(k, gx, gy, 1, _vira_gpu.warp_size, _vira_gpu.rows_per_wg, 1,
                                                   0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    } else if (_vira_gpu.has_tensor_cores && _vira_gpu.cu_k_wmma_linear_h != NULL && M >= 16 && N >= 16 && ((K & 15) == 0)) {
      void *args[] = {&x_buf, &w_buf, &y_buf, &M, &K, &N};
      unsigned int gx = (unsigned int)(((size_t)N + 15) / 16);
      unsigned int gy = (unsigned int)(((size_t)M + 15) / 16);
      err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_wmma_linear_h, gx, gy, 1,
                                      32, 1, 1,
                                      0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    } else {
      void *args[] = {&x_buf, &w_buf, &y_buf, &M, &K, &N};
      unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.tile_dim - 1) / _vira_gpu.tile_dim);
      unsigned int gy = (unsigned int)(((size_t)M + _vira_gpu.tile_dim - 1) / _vira_gpu.tile_dim);
      err = (_vira_gpu.cu_k_linear_tiled_h != NULL &&
             _vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_linear_tiled_h, gx, gy, 1,
                                      _vira_gpu.tile_dim, _vira_gpu.tile_dim, 1,
                                      0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    }
  } else {
    vira_cl_mem x_buf = x_slot->dev_buf;
    vira_cl_mem w_buf = is_act_w ? w_act_slot->dev_buf : w_slot->dev_buf;
    vira_cl_mem y_buf = y_slot->dev_buf;

    if ((wfmt == VIRA_WFMT_Q4_0 || wfmt == VIRA_WFMT_Q4_1 ||
         wfmt == VIRA_WFMT_Q5_0 || wfmt == VIRA_WFMT_Q5_1 ||
         wfmt == VIRA_WFMT_Q8_0) && ((K & 31) == 0)) {
      int32_t num_blocks_k = K >> 5;
      vira_cl_kernel k_gemm = NULL;
      if (M > 4) {
        switch (wfmt) {
        case VIRA_WFMT_Q4_0: k_gemm = _vira_gpu.kernel_gemm_q4_0; break;
        case VIRA_WFMT_Q4_1: k_gemm = _vira_gpu.kernel_gemm_q4_1; break;
        case VIRA_WFMT_Q5_0: k_gemm = _vira_gpu.kernel_gemm_q5_0; break;
        case VIRA_WFMT_Q5_1: k_gemm = _vira_gpu.kernel_gemm_q5_1; break;
        default:             k_gemm = _vira_gpu.kernel_gemm_q8_0; break;
        }
      }
      if (k_gemm != NULL) {
        err = _vira_gpu_set_gemm_args(k_gemm, &x_buf, &w_buf, &y_buf, M, num_blocks_k, N);
        size_t l_work[2] = {16, 4};
        size_t g_work[2] = {((size_t)(N + 15) / 16) * 16, ((size_t)(M + 15) / 16) * 4};
        if (err == VIRA_CL_SUCCESS) {
          err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, k_gemm, 2, NULL, g_work, l_work, 0, NULL, NULL);
        }
      } else {
        vira_cl_kernel k;
        switch (wfmt) {
        case VIRA_WFMT_Q4_0: k = _vira_gpu.kernel_gemv_q4_0; break;
        case VIRA_WFMT_Q4_1: k = _vira_gpu.kernel_gemv_q4_1; break;
        case VIRA_WFMT_Q5_0: k = _vira_gpu.kernel_gemv_q5_0; break;
        case VIRA_WFMT_Q5_1: k = _vira_gpu.kernel_gemv_q5_1; break;
        default:             k = _vira_gpu.kernel_gemv_q8_0; break;
        }
        if (k == NULL) {
          err = VIRA_CL_ERR_NO_ROOM;
        } else {
          err = _vira_gpu_set_gemm_args(k, &x_buf, &w_buf, &y_buf, M, num_blocks_k, N);
          size_t l_work[2] = {(size_t)_vira_gpu.warp_size, (size_t)_vira_gpu.rows_per_wg};
          size_t num_groups_n = ((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg;
          size_t g_work[2] = {num_groups_n * _vira_gpu.warp_size, (size_t)M * _vira_gpu.rows_per_wg};
          if (err == VIRA_CL_SUCCESS) {
            err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, k, 2, NULL, g_work, l_work, 0, NULL, NULL);
          }
        }
      }
    } else if ((wfmt == VIRA_WFMT_Q4_K || wfmt == VIRA_WFMT_Q5_K || wfmt == VIRA_WFMT_Q6_K) && ((K & 255) == 0)) {
      int32_t num_sb_k = K >> 8;
      vira_cl_kernel k_gemm = NULL;
      if (M > 4) {
        switch (wfmt) {
        case VIRA_WFMT_Q4_K: k_gemm = _vira_gpu.kernel_gemm_q4_k; break;
        case VIRA_WFMT_Q5_K: k_gemm = _vira_gpu.kernel_gemm_q5_k; break;
        default:             k_gemm = _vira_gpu.kernel_gemm_q6_k; break;
        }
      }
      if (k_gemm != NULL) {
        err = _vira_gpu_set_gemm_args(k_gemm, &x_buf, &w_buf, &y_buf, M, num_sb_k, N);
        size_t l_work[2] = {16, 4};
        size_t g_work[2] = {((size_t)(N + 15) / 16) * 16, ((size_t)(M + 15) / 16) * 4};
        if (err == VIRA_CL_SUCCESS) {
          err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, k_gemm, 2, NULL, g_work, l_work, 0, NULL, NULL);
        }
      } else {
        vira_cl_kernel k;
        switch (wfmt) {
        case VIRA_WFMT_Q4_K: k = _vira_gpu.kernel_gemv_q4_k; break;
        case VIRA_WFMT_Q5_K: k = _vira_gpu.kernel_gemv_q5_k; break;
        default:             k = _vira_gpu.kernel_gemv_q6_k; break;
        }
        if (k == NULL) {
          err = VIRA_CL_ERR_NO_ROOM;
        } else {
          err = _vira_gpu_set_gemm_args(k, &x_buf, &w_buf, &y_buf, M, num_sb_k, N);
          size_t l_work[2] = {(size_t)_vira_gpu.warp_size, (size_t)_vira_gpu.rows_per_wg};
          size_t num_groups_n = ((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg;
          size_t g_work[2] = {num_groups_n * _vira_gpu.warp_size, (size_t)M * _vira_gpu.rows_per_wg};
          if (err == VIRA_CL_SUCCESS) {
            err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, k, 2, NULL, g_work, l_work, 0, NULL, NULL);
          }
        }
      }
    } else if (wfmt == VIRA_WFMT_F32) {
      if (_vira_gpu.kernel_linear_tiled_f32 == NULL) {
        err = VIRA_CL_ERR_NO_ROOM;
      } else {
        err = _vira_gpu_set_gemm_args(_vira_gpu.kernel_linear_tiled_f32, &x_buf, &w_buf, &y_buf, M, K, N);
        size_t td = (size_t)_vira_gpu.tile_dim;
        size_t l_work[2] = {td, td};
        size_t g_work[2] = {((size_t)N + td - 1) & ~(td - 1), ((size_t)M + td - 1) & ~(td - 1)};
        if (err == VIRA_CL_SUCCESS) {
          err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_linear_tiled_f32, 2, NULL, g_work, l_work, 0, NULL, NULL);
        }
      }
    } else if (M <= 4) {
      vira_cl_kernel k;
      int32_t kdim;
      if ((K & 7) == 0) {
        k = _vira_gpu.kernel_gemv_vec8;
        kdim = K >> 3;
      } else if ((K & 3) == 0) {
        k = _vira_gpu.kernel_gemv_vec4;
        kdim = K >> 2;
      } else {
        k = _vira_gpu.kernel_gemv_scalar;
        kdim = K;
      }
      if (k == NULL) {
        err = VIRA_CL_ERR_NO_ROOM;
      } else {
        err = _vira_gpu_set_gemm_args(k, &x_buf, &w_buf, &y_buf, M, kdim, N);
        size_t l_work[2] = {(size_t)_vira_gpu.warp_size, (size_t)_vira_gpu.rows_per_wg};
        size_t num_groups_n = ((size_t)N + _vira_gpu.rows_per_wg - 1) / _vira_gpu.rows_per_wg;
        size_t g_work[2] = {num_groups_n * _vira_gpu.warp_size, (size_t)M * _vira_gpu.rows_per_wg};
        if (err == VIRA_CL_SUCCESS) {
          err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, k, 2, NULL, g_work, l_work, 0, NULL, NULL);
        }
      }
    } else {
      if (_vira_gpu.kernel_linear_tiled_h == NULL) {
        err = VIRA_CL_ERR_NO_ROOM;
      } else {
        err = _vira_gpu_set_gemm_args(_vira_gpu.kernel_linear_tiled_h, &x_buf, &w_buf, &y_buf, M, K, N);
        size_t td = (size_t)_vira_gpu.tile_dim;
        size_t l_work[2] = {td, td};
        size_t g_work[2] = {((size_t)N + td - 1) & ~(td - 1), ((size_t)M + td - 1) & ~(td - 1)};
        if (err == VIRA_CL_SUCCESS) {
          err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_linear_tiled_h, 2, NULL, g_work, l_work, 0, NULL, NULL);
        }
      }
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_linear(opt_arena, x, w);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t out_dims[2] = {M, N};
  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, out_dims)
                : _vira_tensor_f32_alloc_uninit_nd(2, out_dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, y_bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 vira_gpu_matmul(vira_arena *opt_arena,
                                              vira_tensor_f32 a,
                                              vira_tensor_f32 b) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&a);
  _vira_tensor_norm_shape(&b);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      a.data == NULL || b.data == NULL || a.n_dims != 2 || b.n_dims != 2) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_matmul_f32(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t M = a.dims[0];
  int32_t K = a.dims[1];
  int32_t Kb = b.dims[0];
  int32_t N = b.dims[1];
  if (K != Kb || M <= 0 || K <= 0 || N <= 0) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_matmul_f32(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_matmul_f32(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  const size_t a_bytes = (size_t)M * (size_t)K * sizeof(vira_f32);
  const size_t b_bytes = (size_t)K * (size_t)N * sizeof(vira_f32);
  const size_t c_bytes = (size_t)M * (size_t)N * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool a_hit = false;
  _vira_gpu_act_entry *a_slot = _vira_gpu_get_or_upload_activation_locked(
      a.data, a_bytes, !a.is_arena, &a_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || a_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_matmul_f32(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  bool b_hit = false;
  _vira_gpu_act_entry *b_slot = _vira_gpu_get_or_upload_activation_locked(
      b.data, b_bytes, !b.is_arena, &b_hit, a_slot->dev_buf, NULL,
      a_slot->cu_buf, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || b_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_matmul_f32(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  _vira_gpu_act_entry *c_slot = _vira_gpu_alloc_activation_slot_locked(
      c_bytes, a_slot->dev_buf, b_slot->dev_buf, NULL, a_slot->cu_buf,
      b_slot->cu_buf, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || c_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_matmul_f32(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    if (_vira_gpu.has_tensor_cores && _vira_gpu.cu_k_wmma_matmul != NULL &&
        M >= 16 && N >= 16 && ((K & 15) == 0)) {
      void *args[] = {&a_slot->cu_buf, &b_slot->cu_buf, &c_slot->cu_buf, &M, &K, &N};
      unsigned int gx = (unsigned int)(((size_t)N + 15) / 16);
      unsigned int gy = (unsigned int)(((size_t)M + 15) / 16);
      err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_wmma_matmul, gx, gy, 1,
                                      32, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    } else {
      void *args[] = {&a_slot->cu_buf, &b_slot->cu_buf, &c_slot->cu_buf, &M, &K, &N};
      unsigned int gx = (unsigned int)(((size_t)N + _vira_gpu.tile_dim - 1) / _vira_gpu.tile_dim);
      unsigned int gy = (unsigned int)(((size_t)M + _vira_gpu.tile_dim - 1) / _vira_gpu.tile_dim);
      err = (_vira_gpu.cu_k_matmul_tiled != NULL &&
             _vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_matmul_tiled, gx, gy, 1,
                                      _vira_gpu.tile_dim, _vira_gpu.tile_dim, 1,
                                      0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    }
  } else {
    if (_vira_gpu.kernel_matmul_tiled == NULL) {
      err = VIRA_CL_ERR_NO_ROOM;
    } else {
      err = _vira_gpu_set_gemm_args(_vira_gpu.kernel_matmul_tiled, &a_slot->dev_buf,
                                    &b_slot->dev_buf, &c_slot->dev_buf, M, K, N);
      size_t td = (size_t)_vira_gpu.tile_dim;
      size_t l_work[2] = {td, td};
      size_t g_work[2] = {((size_t)N + td - 1) & ~(td - 1), ((size_t)M + td - 1) & ~(td - 1)};
      if (err == VIRA_CL_SUCCESS) {
        err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_matmul_tiled,
                                               2, NULL, g_work, l_work, 0, NULL, NULL);
      }
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(c_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_matmul_f32(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t out_dims[2] = {M, N};
  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, out_dims)
                : _vira_tensor_f32_alloc_uninit_nd(2, out_dims);
  _vira_gpu_act_bind_locked(c_slot, out.data, c_bytes, c_slot->epoch,
                            c_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(c_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 vira_gpu_rmsnorm(vira_arena *opt_arena,
                                               vira_tensor_f32 x,
                                               vira_tensor_f32 weight,
                                               float eps) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&x);
  _vira_tensor_norm_shape(&weight);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      x.data == NULL || weight.data == NULL || x.n_dims < 1) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t cols = x.dims[x.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < x.n_dims - 1; ++i) {
    rows *= x.dims[i];
  }
  if (cols <= 0 || rows <= 0 || weight.dims[weight.n_dims - 1] != cols) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_rmsnorm != NULL)
                   : (_vira_gpu.kernel_rmsnorm != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  const size_t x_bytes = (size_t)rows * (size_t)cols * sizeof(vira_f32);
  const size_t w_bytes = (size_t)cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool is_act_w = weight.is_arena ||
                  _vira_gpu_is_activation_ptr_locked(weight.data) ||
                  _vira_gpu_is_ptr_dirty_locked(weight.data);
  _vira_gpu_cache_entry *w_cache_slot = NULL;
  _vira_gpu_act_entry *w_act_slot = NULL;

  if (!is_act_w) {
    _vira_gpu_wfmt wfmt = VIRA_WFMT_F32;
    w_cache_slot = _vira_gpu_get_or_upload_weight_locked(
        weight.data, (size_t)cols, false, false, &wfmt, &err);
    if (err == VIRA_CL_SUCCESS && w_cache_slot == NULL) {
      is_act_w = true;
    } else if (err != VIRA_CL_SUCCESS || w_cache_slot == NULL) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
      _VIRA_GPU_FALLBACK();
      vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
      _vira_tls_gpu_fallback = false;
      return res;
    }
  }

  const void *pin_w = w_cache_slot ? (const void *)weight.data : NULL;
  bool x_hit = false;
  _vira_gpu_act_entry *x_slot = _vira_gpu_get_or_upload_activation_locked(
      x.data, x_bytes, !x.is_arena, &x_hit, NULL, NULL, 0, 0, pin_w, &err);
  if (err != VIRA_CL_SUCCESS || x_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (is_act_w) {
    bool w_hit = false;
    w_act_slot = _vira_gpu_get_or_upload_activation_locked(
        weight.data, w_bytes, !weight.is_arena, &w_hit, x_slot->dev_buf, NULL,
        x_slot->cu_buf, 0, NULL, &err);
    if (err != VIRA_CL_SUCCESS || w_act_slot == NULL) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
      _VIRA_GPU_FALLBACK();
      vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
      _vira_tls_gpu_fallback = false;
      return res;
    }
  }

  vira_cl_mem avoid_w_cl = w_act_slot ? w_act_slot->dev_buf : NULL;
  vira_cu_deviceptr avoid_w_cu = w_act_slot ? w_act_slot->cu_buf : 0;

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      x_bytes, x_slot->dev_buf, avoid_w_cl, NULL, x_slot->cu_buf, avoid_w_cu, 0,
      pin_w, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  size_t fused_q8_bytes = 0; // > 0: the Q8_1 copy of y was written with it
  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    vira_cu_deviceptr w_buf = w_act_slot ? w_act_slot->cu_buf : w_cache_slot->cu_buf;
    // Decode (1-4 rows): write the Q8_1 copy the next matrix-vector product reads in the
    // same kernel (runtime/cuda/fused.cu), saving a quantize launch per norm.
    if (_vira_gpu.cu_k_rmsnorm_q8_1 != NULL && rows <= 4 && (cols & 31) == 0) {
      size_t qb = (size_t)rows * (size_t)(cols >> 5) * 40ULL;
      if (_vira_gpu_act_q8_reserve_locked(y_slot, qb, x_slot->cu_buf, w_buf, pin_w)) {
        void *fargs[] = {&x_slot->cu_buf, &w_buf, &y_slot->cu_buf, &y_slot->cu_q8_buf, &cols, &eps};
        if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rmsnorm_q8_1, (unsigned int)(((cols >> 5) + 7) / 8),
                                     (unsigned int)rows, 1, 256, 1, 1, 0,
                                     _vira_gpu.cu_stream, fargs, NULL) == VIRA_CUDA_SUCCESS) {
          fused_q8_bytes = qb;
        }
      }
    }
    // Prompt rows feeding a prompt-size product: write the x4 copy the tensor-core kernels
    // read (runtime/cuda/fused.cu), saving a quantize launch per norm. q / k head norms
    // (short rows) are left alone.
    if (fused_q8_bytes == 0 && _vira_gpu.cu_k_rmsnorm_x4 != NULL && _vira_gpu.cu_k_quantize_x4 != NULL &&
        rows > 4 && cols >= 512 && (cols & 255) == 0) {
      size_t qb = (size_t)rows * (size_t)(cols >> 5) * 40ULL;
      if (_vira_gpu_act_q8_reserve_locked(y_slot, qb, x_slot->cu_buf, w_buf, pin_w) &&
          ((size_t)y_slot->cu_q8_buf & 15u) == 0) {
        void *fargs[] = {&x_slot->cu_buf, &w_buf, &y_slot->cu_buf, &y_slot->cu_q8_buf, &cols, &eps};
        if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rmsnorm_x4, (unsigned int)rows, 1, 1, 256, 1, 1, 0,
                                     _vira_gpu.cu_stream, fargs, NULL) == VIRA_CUDA_SUCCESS) {
          fused_q8_bytes = qb + 1u; // + 1: x4 layout (see _vira_gpu_ensure_act_q8x_locked)
        }
      }
    }
    if (fused_q8_bytes == 0) {
      void *args[] = {&x_slot->cu_buf, &w_buf, &y_slot->cu_buf, &cols, &eps};
      err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rmsnorm, (unsigned int)rows, 1, 1,
                                      256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    }
  } else {
    vira_cl_mem w_buf = w_act_slot ? w_act_slot->dev_buf : w_cache_slot->dev_buf;
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rmsnorm, 0, sizeof(vira_cl_mem), &x_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rmsnorm, 1, sizeof(vira_cl_mem), &w_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rmsnorm, 2, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rmsnorm, 3, sizeof(int32_t), &cols);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rmsnorm, 4, sizeof(float), &eps);
    size_t l_work = (size_t)_vira_gpu.wg_size;
    size_t g_work = (size_t)rows * l_work;
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_rmsnorm, 1,
                                             NULL, &g_work, &l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rmsnorm(opt_arena, x, weight, eps);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, x.n_dims, x.dims)
                : _vira_tensor_f32_alloc_uninit_nd(x.n_dims, x.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, x_bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  if (fused_q8_bytes > 0) { // after bind, which clears the Q8_1 state
    y_slot->q8_bytes = fused_q8_bytes;
    y_slot->q8_epoch = y_slot->epoch;
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 vira_gpu_rope(vira_arena *opt_arena,
                                            vira_tensor_f32 q, int64_t pos,
                                            float freq_base) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&q);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      q.data == NULL || q.n_dims < 2) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t cols = q.dims[q.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < q.n_dims - 1; ++i) {
    rows *= q.dims[i];
  }
  if ((cols & 1) != 0 || cols <= 0 || rows <= 0) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t half_dim = cols / 2;
  float pos_f = (float)pos;

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_rope != NULL)
                   : (_vira_gpu.kernel_rope != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  const size_t q_bytes = (size_t)rows * (size_t)cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool q_hit = false;
  _vira_gpu_act_entry *q_slot = _vira_gpu_get_or_upload_activation_locked(
      q.data, q_bytes, !q.is_arena, &q_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || q_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      q_bytes, q_slot->dev_buf, NULL, NULL, q_slot->cu_buf, 0, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    unsigned int gx = (unsigned int)((half_dim + 15) / 16);
    unsigned int gy = (unsigned int)((rows + 15) / 16);
    if (_vira_gpu.cu_graph_capturing && _vira_gpu.cu_k_rope_dpos != NULL) {
      vira_cu_deviceptr dp = _vira_gpu.cu_graph_pos;
      void *args_d[] = {&q_slot->cu_buf, &y_slot->cu_buf, &rows, &cols, &half_dim, &dp, &freq_base};
      err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rope_dpos, gx, gy, 1, 16, 16, 1,
                                      0, _vira_gpu.cu_stream, args_d, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    } else {
      void *args[] = {&q_slot->cu_buf, &y_slot->cu_buf, &rows, &cols, &half_dim, &pos_f, &freq_base};
      err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rope, gx, gy, 1, 16, 16, 1,
                                      0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    }
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope, 0, sizeof(vira_cl_mem), &q_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope, 1, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope, 2, sizeof(int32_t), &rows);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope, 3, sizeof(int32_t), &cols);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope, 4, sizeof(int32_t), &half_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope, 5, sizeof(float), &pos_f);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope, 6, sizeof(float), &freq_base);
    size_t lw1 = (_vira_gpu.max_wg_size >= 256) ? 16 : ((_vira_gpu.max_wg_size >= 128) ? 8 : 4);
    size_t l_work[2] = {16, lw1};
    size_t g_work[2] = {((size_t)half_dim + 15) & ~15ULL, (((size_t)rows + lw1 - 1) / lw1) * lw1};
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_rope, 2,
                                             NULL, g_work, l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, q.n_dims, q.dims)
                : _vira_tensor_f32_alloc_uninit_nd(q.n_dims, q.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, q_bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 _vira_cpu_rope_seq(
    vira_arena *opt_arena, vira_tensor_f32 q, int64_t start_pos,
    int32_t n_heads, float freq_base) {
  _vira_tensor_norm_shape(&q);
  _vira_gpu_sync_host(q.data);
  if (q.data == NULL || q.n_dims < 2) {
    fprintf(stderr, "vira tensor error: rope_seq requires >=2D tensor\n");
    exit(1);
  }
  int32_t cols = q.dims[q.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < q.n_dims - 1; ++i) {
    rows *= q.dims[i];
  }
  if (cols <= 0 || rows <= 0 || (cols & 1) != 0 || n_heads <= 0) {
    fprintf(stderr,
            "vira tensor error: rope_seq invalid shape (%dx%d) n_heads=%d\n",
            rows, cols, n_heads);
    exit(1);
  }

  vira_tensor_f32 out =
      opt_arena ? vira_tensor_f32_arena_alloc_nd(opt_arena, q.n_dims, q.dims)
                : vira_tensor_f32_alloc_nd(q.n_dims, q.dims);
  int32_t half_dim = cols / 2;
  float inv_stack[256], cos_stack[256], sin_stack[256];
  float *inv_tab =
      (half_dim <= 256) ? inv_stack : (float *)malloc((size_t)half_dim * sizeof(float));
  float *cos_tab =
      (half_dim <= 256) ? cos_stack : (float *)malloc((size_t)half_dim * sizeof(float));
  float *sin_tab =
      (half_dim <= 256) ? sin_stack : (float *)malloc((size_t)half_dim * sizeof(float));
  if (!inv_tab || !cos_tab || !sin_tab) {
    fprintf(stderr, "vira panic: rope_seq scratch allocation failed\n");
    exit(1);
  }

  for (int32_t i = 0; i < half_dim; ++i) {
    float exponent = -(2.0f * (float)i) / (float)cols;
    inv_tab[i] = powf(freq_base, exponent);
  }

  int32_t cur_seq = -1;
  for (int32_t r = 0; r < rows; ++r) {
    int32_t seq_idx = r / n_heads;
    if (seq_idx != cur_seq) {
      cur_seq = seq_idx;
      float pos_f = (float)(start_pos + (int64_t)seq_idx);
      for (int32_t i = 0; i < half_dim; ++i) {
        float angle = pos_f * inv_tab[i];
        cos_tab[i] = cosf(angle);
        sin_tab[i] = sinf(angle);
      }
    }
    const float *q_row = &q.data[(size_t)r * (size_t)cols];
    float *out_row = &out.data[(size_t)r * (size_t)cols];
    for (int32_t i = 0; i < half_dim; ++i) {
      float cos_a = cos_tab[i];
      float sin_a = sin_tab[i];
      float q0 = q_row[i];
      float q1 = q_row[i + half_dim];
      out_row[i] = q0 * cos_a - q1 * sin_a;
      out_row[i + half_dim] = q0 * sin_a + q1 * cos_a;
    }
  }

  if (half_dim > 256) {
    free(inv_tab);
    free(cos_tab);
    free(sin_tab);
  }
  return out;
}

static inline vira_tensor_f32 vira_gpu_rope_seq(
    vira_arena *opt_arena, vira_tensor_f32 q, int64_t start_pos,
    int32_t n_heads, float freq_base) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&q);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      q.data == NULL || q.n_dims < 2) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    return _vira_cpu_rope_seq(opt_arena, q, start_pos, n_heads, freq_base);
  }

  int32_t cols = q.dims[q.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < q.n_dims - 1; ++i) {
    rows *= q.dims[i];
  }
  if ((cols & 1) != 0 || cols <= 0 || rows <= 0 || n_heads <= 0) {
    return _vira_cpu_rope_seq(opt_arena, q, start_pos, n_heads, freq_base);
  }

  int32_t half_dim = cols / 2;
  int64_t start_pos_arg = start_pos;

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_rope_seq != NULL)
                   : (_vira_gpu.kernel_rope_seq != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq(opt_arena, q, start_pos, n_heads, freq_base);
  }
  const size_t q_bytes = (size_t)rows * (size_t)cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool q_hit = false;
  _vira_gpu_act_entry *q_slot = _vira_gpu_get_or_upload_activation_locked(
      q.data, q_bytes, !q.is_arena, &q_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || q_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq(opt_arena, q, start_pos, n_heads, freq_base);
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      q_bytes, q_slot->dev_buf, NULL, NULL, q_slot->cu_buf, 0, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq(opt_arena, q, start_pos, n_heads, freq_base);
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    void *args[] = {&q_slot->cu_buf, &y_slot->cu_buf, &rows, &cols,
                    &half_dim, &n_heads, &start_pos_arg, &freq_base};
    unsigned int gx = (unsigned int)((half_dim + 15) / 16);
    unsigned int gy = (unsigned int)((rows + 15) / 16);
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rope_seq, gx, gy, 1, 16, 16, 1,
                                    0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 0, sizeof(vira_cl_mem), &q_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 1, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 2, sizeof(int32_t), &rows);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 3, sizeof(int32_t), &cols);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 4, sizeof(int32_t), &half_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 5, sizeof(int32_t), &n_heads);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 6, sizeof(int64_t), &start_pos_arg);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq, 7, sizeof(float), &freq_base);
    size_t lw1 = (_vira_gpu.max_wg_size >= 256) ? 16 : ((_vira_gpu.max_wg_size >= 128) ? 8 : 4);
    size_t l_work[2] = {16, lw1};
    size_t g_work[2] = {((size_t)half_dim + 15) & ~15ULL, (((size_t)rows + lw1 - 1) / lw1) * lw1};
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_rope_seq, 2,
                                             NULL, g_work, l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq(opt_arena, q, start_pos, n_heads, freq_base);
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, q.n_dims, q.dims)
                : _vira_tensor_f32_alloc_uninit_nd(q.n_dims, q.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, q_bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 vira_gpu_rope_norm(vira_arena *opt_arena,
                                                 vira_tensor_f32 q, int64_t pos,
                                                 float freq_base) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&q);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      q.data == NULL || q.n_dims < 2) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope_norm(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t cols = q.dims[q.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < q.n_dims - 1; ++i) {
    rows *= q.dims[i];
  }
  if ((cols & 1) != 0 || cols <= 0 || rows <= 0) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope_norm(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t half_dim = cols / 2;
  float pos_f = (float)pos;

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_rope_norm != NULL)
                   : (_vira_gpu.kernel_rope_norm != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope_norm(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  const size_t q_bytes = (size_t)rows * (size_t)cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool q_hit = false;
  _vira_gpu_act_entry *q_slot = _vira_gpu_get_or_upload_activation_locked(
      q.data, q_bytes, !q.is_arena, &q_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || q_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope_norm(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      q_bytes, q_slot->dev_buf, NULL, NULL, q_slot->cu_buf, 0, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope_norm(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    unsigned int gx = (unsigned int)((half_dim + 15) / 16);
    unsigned int gy = (unsigned int)((rows + 15) / 16);
    if (_vira_gpu.cu_graph_capturing && _vira_gpu.cu_k_rope_norm_dpos != NULL) {
      vira_cu_deviceptr dp = _vira_gpu.cu_graph_pos;
      void *args_d[] = {&q_slot->cu_buf, &y_slot->cu_buf, &rows, &cols, &half_dim, &dp, &freq_base};
      err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rope_norm_dpos, gx, gy, 1, 16, 16, 1,
                                      0, _vira_gpu.cu_stream, args_d, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    } else {
      void *args[] = {&q_slot->cu_buf, &y_slot->cu_buf, &rows, &cols, &half_dim, &pos_f, &freq_base};
      err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rope_norm, gx, gy, 1, 16, 16, 1,
                                      0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
                ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
    }
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_norm, 0, sizeof(vira_cl_mem), &q_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_norm, 1, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_norm, 2, sizeof(int32_t), &rows);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_norm, 3, sizeof(int32_t), &cols);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_norm, 4, sizeof(int32_t), &half_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_norm, 5, sizeof(float), &pos_f);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_norm, 6, sizeof(float), &freq_base);
    size_t lw1 = (_vira_gpu.max_wg_size >= 256) ? 16 : ((_vira_gpu.max_wg_size >= 128) ? 8 : 4);
    size_t l_work[2] = {16, lw1};
    size_t g_work[2] = {((size_t)half_dim + 15) & ~15ULL, (((size_t)rows + lw1 - 1) / lw1) * lw1};
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_rope_norm, 2,
                                             NULL, g_work, l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_rope_norm(opt_arena, q, pos, freq_base);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, q.n_dims, q.dims)
                : _vira_tensor_f32_alloc_uninit_nd(q.n_dims, q.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, q_bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 _vira_cpu_rope_seq_norm(
    vira_arena *opt_arena, vira_tensor_f32 q, int64_t start_pos,
    int32_t n_heads, float freq_base) {
  _vira_tensor_norm_shape(&q);
  _vira_gpu_sync_host(q.data);
  if (q.data == NULL || q.n_dims < 2) {
    fprintf(stderr, "vira tensor error: rope_seq_norm requires >=2D tensor\n");
    exit(1);
  }
  int32_t cols = q.dims[q.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < q.n_dims - 1; ++i) {
    rows *= q.dims[i];
  }
  if (cols <= 0 || rows <= 0 || (cols & 1) != 0 || n_heads <= 0) {
    fprintf(stderr,
            "vira tensor error: rope_seq_norm invalid shape (%dx%d) n_heads=%d\n",
            rows, cols, n_heads);
    exit(1);
  }

  vira_tensor_f32 out =
      opt_arena ? vira_tensor_f32_arena_alloc_nd(opt_arena, q.n_dims, q.dims)
                : vira_tensor_f32_alloc_nd(q.n_dims, q.dims);
  int32_t half_dim = cols / 2;
  float inv_stack[256], cos_stack[256], sin_stack[256];
  float *inv_tab =
      (half_dim <= 256) ? inv_stack : (float *)malloc((size_t)half_dim * sizeof(float));
  float *cos_tab =
      (half_dim <= 256) ? cos_stack : (float *)malloc((size_t)half_dim * sizeof(float));
  float *sin_tab =
      (half_dim <= 256) ? sin_stack : (float *)malloc((size_t)half_dim * sizeof(float));
  if (!inv_tab || !cos_tab || !sin_tab) {
    fprintf(stderr, "vira panic: rope_seq_norm scratch allocation failed\n");
    exit(1);
  }

  for (int32_t i = 0; i < half_dim; ++i) {
    float exponent = -(2.0f * (float)i) / (float)cols;
    inv_tab[i] = powf(freq_base, exponent);
  }

  int32_t cur_seq = -1;
  for (int32_t r = 0; r < rows; ++r) {
    int32_t seq_idx = r / n_heads;
    if (seq_idx != cur_seq) {
      cur_seq = seq_idx;
      float pos_f = (float)(start_pos + (int64_t)seq_idx);
      for (int32_t i = 0; i < half_dim; ++i) {
        float angle = pos_f * inv_tab[i];
        cos_tab[i] = cosf(angle);
        sin_tab[i] = sinf(angle);
      }
    }
    const float *q_row = &q.data[(size_t)r * (size_t)cols];
    float *out_row = &out.data[(size_t)r * (size_t)cols];
    for (int32_t i = 0; i < half_dim; ++i) {
      float cos_a = cos_tab[i];
      float sin_a = sin_tab[i];
      float q0 = q_row[2 * i];
      float q1 = q_row[2 * i + 1];
      out_row[2 * i] = q0 * cos_a - q1 * sin_a;
      out_row[2 * i + 1] = q0 * sin_a + q1 * cos_a;
    }
  }

  if (half_dim > 256) {
    free(inv_tab);
    free(cos_tab);
    free(sin_tab);
  }
  return out;
}

static inline vira_tensor_f32 vira_gpu_rope_seq_norm(
    vira_arena *opt_arena, vira_tensor_f32 q, int64_t start_pos,
    int32_t n_heads, float freq_base) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&q);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      q.data == NULL || q.n_dims < 2) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    return _vira_cpu_rope_seq_norm(opt_arena, q, start_pos, n_heads, freq_base);
  }

  int32_t cols = q.dims[q.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < q.n_dims - 1; ++i) {
    rows *= q.dims[i];
  }
  if ((cols & 1) != 0 || cols <= 0 || rows <= 0 || n_heads <= 0) {
    return _vira_cpu_rope_seq_norm(opt_arena, q, start_pos, n_heads, freq_base);
  }

  int32_t half_dim = cols / 2;
  int64_t start_pos_arg = start_pos;

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_rope_seq_norm != NULL)
                   : (_vira_gpu.kernel_rope_seq_norm != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq_norm(opt_arena, q, start_pos, n_heads, freq_base);
  }
  const size_t q_bytes = (size_t)rows * (size_t)cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool q_hit = false;
  _vira_gpu_act_entry *q_slot = _vira_gpu_get_or_upload_activation_locked(
      q.data, q_bytes, !q.is_arena, &q_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || q_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq_norm(opt_arena, q, start_pos, n_heads, freq_base);
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      q_bytes, q_slot->dev_buf, NULL, NULL, q_slot->cu_buf, 0, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq_norm(opt_arena, q, start_pos, n_heads, freq_base);
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    void *args[] = {&q_slot->cu_buf, &y_slot->cu_buf, &rows, &cols,
                    &half_dim, &n_heads, &start_pos_arg, &freq_base};
    unsigned int gx = (unsigned int)((half_dim + 15) / 16);
    unsigned int gy = (unsigned int)((rows + 15) / 16);
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_rope_seq_norm, gx, gy, 1, 16, 16, 1,
                                    0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 0, sizeof(vira_cl_mem), &q_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 1, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 2, sizeof(int32_t), &rows);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 3, sizeof(int32_t), &cols);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 4, sizeof(int32_t), &half_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 5, sizeof(int32_t), &n_heads);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 6, sizeof(int64_t), &start_pos_arg);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_rope_seq_norm, 7, sizeof(float), &freq_base);
    size_t lw1 = (_vira_gpu.max_wg_size >= 256) ? 16 : ((_vira_gpu.max_wg_size >= 128) ? 8 : 4);
    size_t l_work[2] = {16, lw1};
    size_t g_work[2] = {((size_t)half_dim + 15) & ~15ULL, (((size_t)rows + lw1 - 1) / lw1) * lw1};
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_rope_seq_norm, 2,
                                             NULL, g_work, l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_rope_seq_norm(opt_arena, q, start_pos, n_heads, freq_base);
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, q.n_dims, q.dims)
                : _vira_tensor_f32_alloc_uninit_nd(q.n_dims, q.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, q_bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 vira_gpu_softmax(vira_arena *opt_arena,
                                               vira_tensor_f32 logits) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&logits);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      logits.data == NULL || logits.n_dims < 1) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_softmax(opt_arena, logits);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t cols = logits.dims[logits.n_dims - 1];
  int32_t rows = 1;
  for (int32_t i = 0; i < logits.n_dims - 1; ++i) {
    rows *= logits.dims[i];
  }
  if (cols <= 0 || rows <= 0) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_softmax(opt_arena, logits);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_softmax != NULL)
                   : (_vira_gpu.kernel_softmax != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_softmax(opt_arena, logits);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  const size_t bytes = (size_t)rows * (size_t)cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool l_hit = false;
  _vira_gpu_act_entry *l_slot = _vira_gpu_get_or_upload_activation_locked(
      logits.data, bytes, !logits.is_arena, &l_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || l_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_softmax(opt_arena, logits);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      bytes, l_slot->dev_buf, NULL, NULL, l_slot->cu_buf, 0, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_softmax(opt_arena, logits);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    void *args[] = {&l_slot->cu_buf, &y_slot->cu_buf, &rows, &cols};
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_softmax, (unsigned int)rows, 1, 1,
                                    256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_softmax, 0, sizeof(vira_cl_mem), &l_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_softmax, 1, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_softmax, 2, sizeof(int32_t), &rows);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_softmax, 3, sizeof(int32_t), &cols);
    size_t l_work = (size_t)_vira_gpu.wg_size;
    size_t g_work = (size_t)rows * l_work;
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_softmax, 1,
                                             NULL, &g_work, &l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_softmax(opt_arena, logits);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, logits.n_dims, logits.dims)
                : _vira_tensor_f32_alloc_uninit_nd(logits.n_dims, logits.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 vira_gpu_silu(vira_arena *opt_arena,
                                            vira_tensor_f32 x) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&x);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      x.data == NULL || x.n_dims < 1) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_silu(opt_arena, x);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int64_t total64 = (int64_t)x.rows * x.cols;
  int32_t total = (int32_t)total64; /* GPU kernels take a 32-bit count */
  if (total64 <= 0 || total64 > INT32_MAX) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_silu(opt_arena, x);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_silu != NULL)
                   : (_vira_gpu.kernel_silu != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_silu(opt_arena, x);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  const size_t bytes = (size_t)total * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool x_hit = false;
  _vira_gpu_act_entry *x_slot = _vira_gpu_get_or_upload_activation_locked(
      x.data, bytes, !x.is_arena, &x_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || x_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_silu(opt_arena, x);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      bytes, x_slot->dev_buf, NULL, NULL, x_slot->cu_buf, 0, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_silu(opt_arena, x);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    void *args[] = {&x_slot->cu_buf, &y_slot->cu_buf, &total};
    unsigned int gx = (unsigned int)(((size_t)total + 255) / 256);
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_silu, gx, 1, 1,
                                    256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_silu, 0, sizeof(vira_cl_mem), &x_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_silu, 1, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_silu, 2, sizeof(int32_t), &total);
    size_t l_work = (size_t)_vira_gpu.wg_size;
    size_t g_work = (((size_t)total + l_work - 1) / l_work) * l_work;
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_silu, 1,
                                             NULL, &g_work, &l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_silu(opt_arena, x);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, x.n_dims, x.dims)
                : _vira_tensor_f32_alloc_uninit_nd(x.n_dims, x.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 _vira_gpu_binary_elemwise(
    vira_arena *opt_arena, vira_tensor_f32 a, vira_tensor_f32 b, bool is_mul) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&a);
  _vira_tensor_norm_shape(&b);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      a.data == NULL || b.data == NULL || a.n_dims < 1 || b.n_dims < 1) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                 : vira_tensor_add(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int32_t mode = -1;
  int32_t cols = 0;
  int64_t total64 = 0;
  const vira_tensor_f32 *out_sh = NULL;
  if (a.rows == b.rows && a.cols == b.cols) {
    mode = 0;
    cols = a.cols;
    total64 = (int64_t)a.rows * a.cols;
    out_sh = (a.n_dims >= b.n_dims) ? &a : &b;
  } else if (a.rows == 1 && a.cols == b.cols) {
    mode = 1;
    cols = b.cols;
    total64 = (int64_t)b.rows * b.cols;
    out_sh = &b;
  } else if (b.rows == 1 && b.cols == a.cols) {
    mode = 2;
    cols = a.cols;
    total64 = (int64_t)a.rows * a.cols;
    out_sh = &a;
  }
  /* GPU kernels take a 32-bit count; larger tensors use the CPU path */
  if (mode < 0 || cols <= 0 || total64 <= 0 || total64 > INT32_MAX) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                 : vira_tensor_add(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  int32_t total = (int32_t)total64;

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (is_mul ? (_vira_gpu.cu_k_elemwise_mul != NULL)
                             : (_vira_gpu.cu_k_add != NULL))
                   : (is_mul ? (_vira_gpu.kernel_elemwise_mul != NULL)
                             : (_vira_gpu.kernel_add != NULL));
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                 : vira_tensor_add(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  const size_t a_elems = (size_t)a.rows * (size_t)a.cols;
  const size_t b_elems = (size_t)b.rows * (size_t)b.cols;
  const size_t a_bytes = a_elems * sizeof(vira_f32);
  const size_t b_bytes = b_elems * sizeof(vira_f32);
  const size_t y_bytes = (size_t)total * sizeof(vira_f32);

  vira_cl_int err = 0;
  _vira_gpu_cache_entry *a_cache = NULL;
  _vira_gpu_cache_entry *b_cache = NULL;
  _vira_gpu_act_entry *a_slot = NULL;
  _vira_gpu_act_entry *b_slot = NULL;

  bool a_in_act = _vira_gpu_is_activation_ptr_locked(a.data);
  bool b_in_act = _vira_gpu_is_activation_ptr_locked(b.data);
  bool a_bias = (a.data != b.data) && !a.is_arena && a.rows == 1 &&
                !a_in_act && !_vira_gpu_is_ptr_dirty_locked(a.data) &&
                !(mode == 0 && b_in_act);
  bool b_bias = (a.data != b.data) && !b.is_arena && b.rows == 1 &&
                !b_in_act && !_vira_gpu_is_ptr_dirty_locked(b.data);

  if (a_bias) {
    _vira_gpu_wfmt wfmt = VIRA_WFMT_F32;
    a_cache = _vira_gpu_get_or_upload_weight_locked(
        a.data, a_elems, false, false, &wfmt, &err);
    if (err == VIRA_CL_SUCCESS && a_cache == NULL) {
      err = 0;
    } else if (err != VIRA_CL_SUCCESS) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
      _VIRA_GPU_FALLBACK();
      vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                   : vira_tensor_add(opt_arena, a, b);
      _vira_tls_gpu_fallback = false;
      return res;
    }
  }
  if (b_bias) {
    _vira_gpu_wfmt wfmt = VIRA_WFMT_F32;
    b_cache = _vira_gpu_get_or_upload_weight_locked(
        b.data, b_elems, false, false, &wfmt, &err);
    if (err == VIRA_CL_SUCCESS && b_cache == NULL) {
      err = 0;
    } else if (err != VIRA_CL_SUCCESS) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
      _VIRA_GPU_FALLBACK();
      vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                   : vira_tensor_add(opt_arena, a, b);
      _vira_tls_gpu_fallback = false;
      return res;
    }
  }

  const void *pin1 = a_cache ? (const void *)a.data
                             : (b_cache ? (const void *)b.data : NULL);
  const void *pin2 = (a_cache && b_cache) ? (const void *)b.data : NULL;

  if (a_cache == NULL) {
    bool a_hit = false;
    a_slot = _vira_gpu_get_or_upload_activation_locked(
        a.data, a_bytes, !a.is_arena, &a_hit, NULL, NULL, 0, 0, pin1, &err);
    if (err != VIRA_CL_SUCCESS || a_slot == NULL) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
      _VIRA_GPU_FALLBACK();
      vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                   : vira_tensor_add(opt_arena, a, b);
      _vira_tls_gpu_fallback = false;
      return res;
    }
  }
  if (b_cache == NULL) {
    bool b_hit = false;
    vira_cl_mem av_cl = a_slot ? a_slot->dev_buf : NULL;
    vira_cu_deviceptr av_cu = a_slot ? a_slot->cu_buf : 0;
    b_slot = _vira_gpu_get_or_upload_activation_locked(
        b.data, b_bytes, !b.is_arena, &b_hit, av_cl, NULL, av_cu, 0, pin1, &err);
    if (err != VIRA_CL_SUCCESS || b_slot == NULL) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
      _VIRA_GPU_FALLBACK();
      vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                   : vira_tensor_add(opt_arena, a, b);
      _vira_tls_gpu_fallback = false;
      return res;
    }
  }

  vira_cl_mem a_cl = a_slot ? a_slot->dev_buf : a_cache->dev_buf;
  vira_cl_mem b_cl = b_slot ? b_slot->dev_buf : b_cache->dev_buf;
  vira_cu_deviceptr a_cu = a_slot ? a_slot->cu_buf : a_cache->cu_buf;
  vira_cu_deviceptr b_cu = b_slot ? b_slot->cu_buf : b_cache->cu_buf;

  vira_cl_mem av1_cl = a_slot ? a_slot->dev_buf : NULL;
  vira_cl_mem av2_cl = b_slot ? b_slot->dev_buf : NULL;
  vira_cu_deviceptr av1_cu = a_slot ? a_slot->cu_buf : 0;
  vira_cu_deviceptr av2_cu = b_slot ? b_slot->cu_buf : 0;

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      y_bytes, av1_cl, av2_cl, NULL, av1_cu, av2_cu, 0, pin1, pin2, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                 : vira_tensor_add(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    vira_cu_function k = is_mul ? _vira_gpu.cu_k_elemwise_mul : _vira_gpu.cu_k_add;
    void *args[] = {&a_cu, &b_cu, &y_slot->cu_buf, &cols, &total, &mode};
    unsigned int gx = (unsigned int)(((size_t)total + 255) / 256);
    err = (_vira_gpu.cuLaunchKernel(k, gx, 1, 1, 256, 1, 1, 0,
                                    _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  } else {
    vira_cl_kernel k = is_mul ? _vira_gpu.kernel_elemwise_mul : _vira_gpu.kernel_add;
    err = _vira_gpu.clSetKernelArg(k, 0, sizeof(vira_cl_mem), &a_cl);
    err |= _vira_gpu.clSetKernelArg(k, 1, sizeof(vira_cl_mem), &b_cl);
    err |= _vira_gpu.clSetKernelArg(k, 2, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(k, 3, sizeof(int32_t), &cols);
    err |= _vira_gpu.clSetKernelArg(k, 4, sizeof(int32_t), &total);
    err |= _vira_gpu.clSetKernelArg(k, 5, sizeof(int32_t), &mode);
    size_t l_work = (size_t)_vira_gpu.wg_size;
    size_t g_work = (((size_t)total + l_work - 1) / l_work) * l_work;
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, k, 1, NULL,
                                             &g_work, &l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = is_mul ? vira_tensor_elemwise_mul(opt_arena, a, b)
                                 : vira_tensor_add(opt_arena, a, b);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, out_sh->n_dims, out_sh->dims)
                : _vira_tensor_f32_alloc_uninit_nd(out_sh->n_dims, out_sh->dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, y_bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 vira_gpu_add(vira_arena *opt_arena,
                                           vira_tensor_f32 a,
                                           vira_tensor_f32 b) {
  return _vira_gpu_binary_elemwise(opt_arena, a, b, false);
}

static inline vira_tensor_f32 vira_gpu_elemwise_mul(vira_arena *opt_arena,
                                                    vira_tensor_f32 a,
                                                    vira_tensor_f32 b) {
  return _vira_gpu_binary_elemwise(opt_arena, a, b, true);
}

/** silu(gate) * up (same shapes): one CUDA launch (runtime/cuda/fused.cu) with the
 *  arithmetic of vira_gpu_silu followed by vira_gpu_elemwise_mul; otherwise exactly those two. */
static inline vira_tensor_f32 vira_gpu_silu_mul(vira_arena *opt_arena, vira_tensor_f32 gate, vira_tensor_f32 up) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&gate);
  _vira_tensor_norm_shape(&up);
  const int64_t total64 = (int64_t)gate.rows * gate.cols;
  bool fast = _vira_gpu.available && _vira_gpu.enabled && !_vira_gpu.simulate_oom &&
              _vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA && _vira_gpu.cu_k_silu_mul != NULL &&
              gate.data != NULL && up.data != NULL && gate.data != up.data && gate.rows == up.rows &&
              gate.cols == up.cols && total64 > 0 && total64 <= INT32_MAX;
  if (fast) {
    pthread_mutex_lock(&_vira_gpu.lock);
    const size_t bytes = (size_t)total64 * sizeof(vira_f32);
    vira_cl_int err = 0;
    bool hit = false;
    _vira_gpu_act_entry *g_slot = NULL, *u_slot = NULL, *y_slot = NULL;
    if (_vira_gpu_cuda_ensure_ctx_locked()) {
      g_slot = _vira_gpu_get_or_upload_activation_locked(gate.data, bytes, !gate.is_arena, &hit, NULL, NULL, 0, 0,
                                                         NULL, &err);
    }
    if (err == VIRA_CL_SUCCESS && g_slot != NULL) {
      u_slot = _vira_gpu_get_or_upload_activation_locked(up.data, bytes, !up.is_arena, &hit, g_slot->dev_buf, NULL,
                                                         g_slot->cu_buf, 0, NULL, &err);
    }
    if (err == VIRA_CL_SUCCESS && u_slot != NULL) {
      y_slot = _vira_gpu_alloc_activation_slot_locked(bytes, g_slot->dev_buf, u_slot->dev_buf, NULL, g_slot->cu_buf,
                                                      u_slot->cu_buf, 0, NULL, NULL, &err);
    }
    if (err == VIRA_CL_SUCCESS && y_slot != NULL) {
      int32_t n = (int32_t)total64;
      void *args[] = {&g_slot->cu_buf, &u_slot->cu_buf, &y_slot->cu_buf, &n};
      if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_silu_mul, (unsigned int)(((size_t)n + 255) / 256), 1, 1, 256, 1, 1,
                                   0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS) {
        const vira_tensor_f32 *sh = gate.n_dims >= up.n_dims ? &gate : &up;
        vira_tensor_f32 out = opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, sh->n_dims, sh->dims)
                                        : _vira_tensor_f32_alloc_uninit_nd(sh->n_dims, sh->dims);
        _vira_gpu_act_bind_locked(y_slot, out.data, bytes, y_slot->epoch, y_slot->last_used, !out.is_arena);
        _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
        pthread_mutex_unlock(&_vira_gpu.lock);
        return out;
      }
      _vira_gpu_act_entry_reset(y_slot);
    }
    pthread_mutex_unlock(&_vira_gpu.lock);
  }
  if ((!_vira_gpu.available || !_vira_gpu.enabled) &&
      gate.data != NULL && up.data != NULL &&
      gate.rows == up.rows && gate.cols == up.cols && total64 > 0) {
    _vira_tensor_sync_host_f32(gate.data);
    _vira_tensor_sync_host_f32(up.data);
    const vira_tensor_f32 *sh = gate.n_dims >= up.n_dims ? &gate : &up;
    vira_tensor_f32 out = opt_arena
                              ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, sh->n_dims, sh->dims)
                              : _vira_tensor_f32_alloc_uninit_nd(sh->n_dims, sh->dims);
    int64_t i = 0;
#if defined(__AVX2__)
    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0f);
    for (; i + 8 <= total64; i += 8) {
      __m256 vg = _mm256_loadu_ps(&gate.data[i]);
      __m256 vu = _mm256_loadu_ps(&up.data[i]);
      __m256 denom = _mm256_add_ps(v_one, _vira_avx2_expf(_mm256_sub_ps(v_zero, vg)));
      _mm256_storeu_ps(&out.data[i], _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
    }
#endif
    for (; i < total64; ++i) {
      float vg = gate.data[i];
      out.data[i] = (vg / (1.0f + expf(-vg))) * up.data[i];
    }
    return out;
  }
  // the two separate operations (GPU or CPU, with their own fallbacks)
  vira_tensor_f32 s = vira_gpu_silu(opt_arena, gate);
  vira_tensor_f32 r = vira_gpu_elemwise_mul(opt_arena, s, up);
  if (!s.is_arena) vira_tensor_f32_free(&s);
  return r;
}

/** silu(x . wg^T) * (x . wu^T): prompt rows on CUDA with the same quantized format for both
 *  matrices run as one launch (runtime/cuda/mmqt.cu vira_cu_mmqg128_<fmt>: x read once, no
 *  gate / up tensors written); otherwise gpu_linear twice and gpu_silu_mul. Same numbers. */
static inline vira_tensor_f32 vira_gpu_linear_swiglu(vira_arena *opt_arena, vira_tensor_f32 x, vira_tensor_f32 wg,
                                                     vira_tensor_f32 wu) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&x);
  _vira_tensor_norm_shape(&wg);
  _vira_tensor_norm_shape(&wu);
  const int32_t K = wg.cols, N = wg.rows, M = x.rows;
  bool fast = _vira_gpu.available && _vira_gpu.enabled && !_vira_gpu.simulate_oom &&
              _vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA && _vira_gpu.cu_k_quantize_x4 != NULL &&
              x.data != NULL && wg.data != NULL && wu.data != NULL && wg.data != wu.data && wg.n_dims >= 2 &&
              wu.n_dims >= 2 && wu.cols == K && wu.rows == N && x.cols == K && M >= 64 && (K & 255) == 0 && N > 0 &&
              !wg.is_arena && !wu.is_arena;
  if (fast) {
    pthread_mutex_lock(&_vira_gpu.lock);
    vira_tensor_f32 out = {0};
    bool done = false;
    _vira_gpu_cache_entry *cg = NULL, *cu = NULL;
    bool rg = false, ru = false;
    if (_vira_gpu_cuda_ensure_ctx_locked() && !_vira_gpu_is_activation_ptr_locked(wg.data) &&
        !_vira_gpu_is_activation_ptr_locked(wu.data)) {
      vira_cl_int err = 0;
      _vira_gpu_wfmt fg = VIRA_WFMT_F32, fu = VIRA_WFMT_F32;
      cg = _vira_gpu_get_or_upload_weight_locked(wg.data, (size_t)K * (size_t)N, true, true, &fg, &err);
      if (err == VIRA_CL_SUCCESS && cg != NULL) {
        rg = cg->resident;
        cg->resident = true; // kept while the other buffers are found (no eviction)
        cu = _vira_gpu_get_or_upload_weight_locked(wu.data, (size_t)K * (size_t)N, true, true, &fu, &err);
      }
      int idx = -1;
      switch (fg) {
      case VIRA_WFMT_Q4_0: idx = 0; break;
      case VIRA_WFMT_Q4_1: idx = 1; break;
      case VIRA_WFMT_Q5_0: idx = 2; break;
      case VIRA_WFMT_Q5_1: idx = 3; break;
      case VIRA_WFMT_Q8_0: idx = 4; break;
      case VIRA_WFMT_Q4_K: idx = 5; break;
      case VIRA_WFMT_Q5_K: idx = 6; break;
      case VIRA_WFMT_Q6_K: idx = 7; break;
      default: break;
      }
      if (err == VIRA_CL_SUCCESS && cu != NULL && fu == fg && idx >= 0 && _vira_gpu.cu_k_mmqg128[idx] != NULL &&
          !((idx == 5 || idx == 6) && (((size_t)cg->cu_buf | (size_t)cu->cu_buf) & 15u) != 0)) {
        ru = cu->resident;
        cu->resident = true;
        const size_t x_bytes = (size_t)M * (size_t)K * sizeof(vira_f32), y_bytes = (size_t)M * (size_t)N * sizeof(vira_f32);
        bool hit = false;
        _vira_gpu_act_entry *xs = _vira_gpu_get_or_upload_activation_locked(x.data, x_bytes, !x.is_arena, &hit, NULL, NULL,
                                                                           0, 0, wg.data, &err);
        _vira_gpu_act_entry *ys = (err == VIRA_CL_SUCCESS && xs != NULL)
                                      ? _vira_gpu_alloc_activation_slot_locked(y_bytes, xs->dev_buf, NULL, NULL, xs->cu_buf,
                                                                               0, 0, wg.data, wu.data, &err)
                                      : NULL;
        vira_cu_deviceptr q8 = 0;
        if (err == VIRA_CL_SUCCESS && ys != NULL &&
            _vira_gpu_ensure_act_q8x_locked(xs, M, K, ys, cg->cu_buf, wg.data, &q8, true) && ((size_t)q8 & 15u) == 0) {
          int32_t m = M, nbu = idx >= 5 ? (K >> 8) : (K >> 5), n = N;
          vira_cu_deviceptr wgb = cg->cu_buf, wub = cu->cu_buf, yb = ys->cu_buf;
          // the output's x4 copy for the down projection, written by the same kernel
          const size_t qb = (size_t)M * (size_t)(N >> 5) * 40u;
          vira_cu_deviceptr q4 = 0;
          if ((N & 255) == 0 && _vira_gpu_act_q8_reserve_locked(ys, qb, xs->cu_buf, cg->cu_buf, wg.data) &&
              ((size_t)ys->cu_q8_buf & 15u) == 0) {
            q4 = ys->cu_q8_buf;
          }
          void *args[] = {&q8, &wgb, &wub, &yb, &m, &nbu, &n, &q4};
          if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mmqg128[idx], (unsigned int)(((size_t)M + 127) / 128),
                                       (unsigned int)(((size_t)N + 63) / 64), 1, 256, 1, 1, 0, _vira_gpu.cu_stream,
                                       args, NULL) == VIRA_CUDA_SUCCESS) {
            int32_t dims[2] = {M, N};
            out = opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, dims)
                            : _vira_tensor_f32_alloc_uninit_nd(2, dims);
            _vira_gpu_act_bind_locked(ys, out.data, y_bytes, ys->epoch, ys->last_used, !out.is_arena);
            _vira_gpu_mark_act_dirty_locked(ys, out.data);
            if (q4 != 0) { // after bind, which clears the quantized-copy state
              ys->q8_bytes = qb + 1u; // + 1: x4 layout (_vira_gpu_ensure_act_q8x_locked)
              ys->q8_epoch = ys->epoch;
            }
            done = true;
          } else {
            _vira_gpu_act_entry_reset(ys);
          }
        } else if (ys != NULL) {
          _vira_gpu_act_entry_reset(ys);
        }
        cu->resident = ru;
      }
      if (cg != NULL) cg->resident = rg;
    }
    pthread_mutex_unlock(&_vira_gpu.lock);
    if (done) return out;
  }
  if ((!_vira_gpu.available || !_vira_gpu.enabled) &&
      x.data != NULL && wg.data != NULL && wu.data != NULL &&
      wg.n_dims >= 2 && wu.n_dims >= 2 &&
      wg.cols == K && wu.cols == K && wu.rows == N && x.cols == K &&
      M > 0 && K > 0 && N > 0) {
    _vira_tensor_sync_host_f32(x.data);
    int32_t out_dims[2] = {M, N};
    vira_tensor_f32 out =
        opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, out_dims)
                  : _vira_tensor_f32_alloc_uninit_nd(2, out_dims);
    int64_t total_mn = (int64_t)M * (int64_t)N;
    float stack_up[16384];
    float *up_buf = (total_mn <= 16384)
                        ? stack_up
                        : (float *)malloc((size_t)total_mn * sizeof(float));
    if (up_buf != NULL) {
      _vira_multi_qmat_desc descs[2] = {
          {.w = wg, .bias = NULL, .y_base = out.data, .accum = false},
          {.w = wu, .bias = NULL, .y_base = up_buf, .accum = false},
      };
      if (_vira_rt_quant_cpu_multi_linear_write(x.data, M, K, 2, descs, NULL, 0)) {
        int64_t i = 0;
#if defined(__AVX2__)
        const __m256 v_zero = _mm256_setzero_ps();
        const __m256 v_one = _mm256_set1_ps(1.0f);
        for (; i + 8 <= total_mn; i += 8) {
          __m256 vg = _mm256_loadu_ps(&out.data[i]);
          __m256 vu = _mm256_loadu_ps(&up_buf[i]);
          __m256 denom = _mm256_add_ps(v_one, _vira_avx2_expf(_mm256_sub_ps(v_zero, vg)));
          _mm256_storeu_ps(&out.data[i], _mm256_mul_ps(_mm256_div_ps(vg, denom), vu));
        }
#endif
        for (; i < total_mn; ++i) {
          float vg = out.data[i];
          out.data[i] = (vg / (1.0f + expf(-vg))) * up_buf[i];
        }
        if (up_buf != stack_up) free(up_buf);
        return out;
      }
      if (up_buf != stack_up) free(up_buf);
    }
    if (!out.is_arena) vira_tensor_f32_free(&out);
  }
  vira_tensor_f32 g = vira_gpu_linear(opt_arena, x, wg);
  vira_tensor_f32 u = vira_gpu_linear(opt_arena, x, wu);
  vira_tensor_f32 r = vira_gpu_silu_mul(opt_arena, g, u);
  if (!g.is_arena) vira_tensor_f32_free(&g);
  if (!u.is_arena) vira_tensor_f32_free(&u);
  return r;
}

static inline vira_tensor_f32 vira_gpu_scale(vira_arena *opt_arena,
                                             vira_tensor_f32 t,
                                             vira_f32 scale) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&t);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      t.data == NULL || t.n_dims < 1) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_scale(opt_arena, t, scale);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  int64_t total64 = (int64_t)t.rows * t.cols;
  int32_t total = (int32_t)total64; /* GPU kernels take a 32-bit count */
  if (total64 <= 0 || total64 > INT32_MAX) {
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_scale(opt_arena, t, scale);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  float scale_f = (float)scale;
  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_scale != NULL)
                   : (_vira_gpu.kernel_scale != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_scale(opt_arena, t, scale);
    _vira_tls_gpu_fallback = false;
    return res;
  }
  const size_t bytes = (size_t)total * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool t_hit = false;
  _vira_gpu_act_entry *t_slot = _vira_gpu_get_or_upload_activation_locked(
      t.data, bytes, !t.is_arena, &t_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || t_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_scale(opt_arena, t, scale);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  _vira_gpu_act_entry *y_slot = _vira_gpu_alloc_activation_slot_locked(
      bytes, t_slot->dev_buf, NULL, NULL, t_slot->cu_buf, 0, 0, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || y_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_scale(opt_arena, t, scale);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    void *args[] = {&t_slot->cu_buf, &y_slot->cu_buf, &total, &scale_f};
    unsigned int gx = (unsigned int)(((size_t)total + 255) / 256);
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_scale, gx, 1, 1,
                                    256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS : VIRA_CL_ERR_NO_ROOM;
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_scale, 0, sizeof(vira_cl_mem), &t_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_scale, 1, sizeof(vira_cl_mem), &y_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_scale, 2, sizeof(int32_t), &total);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_scale, 3, sizeof(float), &scale_f);
    size_t l_work = (size_t)_vira_gpu.wg_size;
    size_t g_work = (((size_t)total + l_work - 1) / l_work) * l_work;
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_scale, 1,
                                             NULL, &g_work, &l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(y_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    _VIRA_GPU_FALLBACK();
    vira_tensor_f32 res = vira_tensor_scale(opt_arena, t, scale);
    _vira_tls_gpu_fallback = false;
    return res;
  }

  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, t.n_dims, t.dims)
                : _vira_tensor_f32_alloc_uninit_nd(t.n_dims, t.dims);
  _vira_gpu_act_bind_locked(y_slot, out.data, bytes, y_slot->epoch,
                            y_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(y_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline void _vira_cpu_gqa_head_row(
    const float *q_row, const float *k_base, const float *v_base,
    float *out_row, int32_t head_dim, int32_t kv_dim, size_t kv_off,
    int32_t t_end, float scale, float *scores) {
  float max_s = -1e30f;
  for (int32_t t = 0; t < t_end; ++t) {
    const float *k_row = k_base + (size_t)t * (size_t)kv_dim + kv_off;
    float dot = 0.0f;
    int32_t d = 0;
#if defined(__AVX2__)
    __m256 vd0 = _mm256_setzero_ps(), vd1 = _mm256_setzero_ps();
    for (; d + 16 <= head_dim; d += 16) {
#if defined(__FMA__)
      vd0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_row + d), _mm256_loadu_ps(k_row + d), vd0);
      vd1 = _mm256_fmadd_ps(_mm256_loadu_ps(q_row + d + 8), _mm256_loadu_ps(k_row + d + 8), vd1);
#else
      vd0 = _mm256_add_ps(vd0, _mm256_mul_ps(_mm256_loadu_ps(q_row + d), _mm256_loadu_ps(k_row + d)));
      vd1 = _mm256_add_ps(vd1, _mm256_mul_ps(_mm256_loadu_ps(q_row + d + 8), _mm256_loadu_ps(k_row + d + 8)));
#endif
    }
    for (; d + 8 <= head_dim; d += 8) {
#if defined(__FMA__)
      vd0 = _mm256_fmadd_ps(_mm256_loadu_ps(q_row + d), _mm256_loadu_ps(k_row + d), vd0);
#else
      vd0 = _mm256_add_ps(vd0, _mm256_mul_ps(_mm256_loadu_ps(q_row + d), _mm256_loadu_ps(k_row + d)));
#endif
    }
    dot = _vira_avx2_hsum_f32(_mm256_add_ps(vd0, vd1));
#endif
    for (; d < head_dim; ++d) {
      dot += q_row[d] * k_row[d];
    }
    float s = dot * scale;
    scores[t] = s;
    if (t == 0 || s > max_s) max_s = s;
  }

  float sum_e = 0.0f;
  int32_t t = 0;
#if defined(__AVX2__)
  __m256 vmax = _mm256_set1_ps(max_s);
  __m256 vsum = _mm256_setzero_ps();
  for (; t + 8 <= t_end; t += 8) {
    __m256 vp = _vira_avx2_expf(_mm256_sub_ps(_mm256_loadu_ps(scores + t), vmax));
    _mm256_storeu_ps(scores + t, vp);
    vsum = _mm256_add_ps(vsum, vp);
  }
  sum_e = _vira_avx2_hsum_f32(vsum);
#endif
  for (; t < t_end; ++t) {
    float p = expf(scores[t] - max_s);
    scores[t] = p;
    sum_e += p;
  }

  memset(out_row, 0, (size_t)head_dim * sizeof(float));
  for (int32_t tk = 0; tk < t_end; ++tk) {
    float p = scores[tk];
    const float *v_row = v_base + (size_t)tk * (size_t)kv_dim + kv_off;
    int32_t d = 0;
#if defined(__AVX2__)
    __m256 vp = _mm256_set1_ps(p);
    for (; d + 8 <= head_dim; d += 8) {
      __m256 vo = _mm256_loadu_ps(out_row + d);
#if defined(__FMA__)
      vo = _mm256_fmadd_ps(vp, _mm256_loadu_ps(v_row + d), vo);
#else
      vo = _mm256_add_ps(vo, _mm256_mul_ps(vp, _mm256_loadu_ps(v_row + d)));
#endif
      _mm256_storeu_ps(out_row + d, vo);
    }
#endif
    for (; d < head_dim; ++d) {
      out_row[d] += p * v_row[d];
    }
  }

  if (sum_e > 0.0f) {
    float inv_e = 1.0f / sum_e;
    int32_t d = 0;
#if defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv_e);
    for (; d + 8 <= head_dim; d += 8) {
      _mm256_storeu_ps(out_row + d, _mm256_mul_ps(_mm256_loadu_ps(out_row + d), vinv));
    }
#endif
    for (; d < head_dim; ++d) {
      out_row[d] *= inv_e;
    }
  }
}

typedef struct {
  const float *q_data;
  const float *k_data;
  const float *v_data;
  float *out_data;
  int64_t start_pos;
  int32_t seq_len;
  int32_t n_heads;
  int32_t kv_mul;
  int32_t head_dim;
  int32_t kv_dim;
  float scale;
} _vira_cpu_gqa_ctx;

static void _vira_cpu_gqa_team_fn(void *raw_ctx, int32_t tid, int32_t nt) {
  const _vira_cpu_gqa_ctx *c = (const _vira_cpu_gqa_ctx *)raw_ctx;
  int32_t total_jobs = c->seq_len * c->n_heads;
  int32_t j0 = (int32_t)(((int64_t)total_jobs * tid) / nt);
  int32_t j1 = (int32_t)(((int64_t)total_jobs * (tid + 1)) / nt);
  if (j0 >= j1) return;

  int32_t max_t = (int32_t)(c->start_pos + (int64_t)c->seq_len);
  float stack_scores[4096];
  float *scores = (max_t <= 4096) ? stack_scores : (float *)malloc((size_t)max_t * sizeof(float));
  if (!scores) return;

  for (int32_t j = j0; j < j1; ++j) {
    int32_t m = j / c->n_heads;
    int32_t h = j % c->n_heads;
    int32_t kv_h = h / c->kv_mul;
    size_t kv_off = (size_t)kv_h * (size_t)c->head_dim;
    size_t qh_off = (size_t)j * (size_t)c->head_dim;
    int32_t t_end = (int32_t)(c->start_pos + (int64_t)m + 1);
    _vira_cpu_gqa_head_row(c->q_data + qh_off, c->k_data, c->v_data,
                           c->out_data + qh_off, c->head_dim, c->kv_dim,
                           kv_off, t_end, c->scale, scores);
  }

  if (scores != stack_scores) free(scores);
}

static inline vira_tensor_f32 _vira_cpu_gqa_attention(
    vira_arena *opt_arena, vira_tensor_f32 q_heads, vira_tensor_f32 k_cache,
    vira_tensor_f32 v_cache, int64_t kv_pos, float scale) {
  _vira_tensor_norm_shape(&q_heads);
  _vira_tensor_norm_shape(&k_cache);
  _vira_tensor_norm_shape(&v_cache);
  _vira_gpu_sync_host(q_heads.data);
  _vira_gpu_sync_host(k_cache.data);
  _vira_gpu_sync_host(v_cache.data);

  int32_t n_heads = q_heads.rows;
  int32_t head_dim = q_heads.cols;
  int32_t kv_dim = k_cache.cols;
  if (q_heads.data == NULL || k_cache.data == NULL || v_cache.data == NULL ||
      n_heads <= 0 || head_dim <= 0 || kv_dim <= 0 ||
      (kv_dim % head_dim) != 0 || k_cache.cols != v_cache.cols ||
      kv_pos < 0 || kv_pos >= k_cache.rows || kv_pos >= v_cache.rows) {
    fprintf(stderr,
            "vira tensor error: gqa_attention invalid shape or kv_pos (%lld)\n",
            (long long)kv_pos);
    exit(1);
  }
  int32_t n_kv_heads = kv_dim / head_dim;
  if (n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
    fprintf(stderr,
            "vira tensor error: gqa_attention head mismatch n_heads=%d n_kv_heads=%d\n",
            n_heads, n_kv_heads);
    exit(1);
  }
  int32_t kv_mul = n_heads / n_kv_heads;
  int32_t seq_len = (int32_t)(kv_pos + 1);

  int32_t out_dims[2] = {n_heads, head_dim};
  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, out_dims)
                : _vira_tensor_f32_alloc_uninit_nd(2, out_dims);

  _vira_cpu_gqa_ctx ctx = {
      .q_data = q_heads.data,
      .k_data = k_cache.data,
      .v_data = v_cache.data,
      .out_data = out.data,
      .start_pos = kv_pos,
      .seq_len = 1,
      .n_heads = n_heads,
      .kv_mul = kv_mul,
      .head_dim = head_dim,
      .kv_dim = kv_dim,
      .scale = scale,
  };
  if ((int64_t)seq_len * n_heads >= 128 && n_heads >= 4) {
    _vira_team_run(_vira_cpu_gqa_team_fn, &ctx, n_heads);
  } else {
    _vira_cpu_gqa_team_fn(&ctx, 0, 1);
  }
  return out;
}

// ---- FP16 KV cache (vira_gpu_kv_f16; runtime/cuda/attn.cu) ----
// A registered cache tensor (host f32 [ctx, kv_dim]) lives on the GPU as half floats and the
// device copy is the authoritative one: copy_row(s) convert rows into it, attention reads it,
// and the host copy is refreshed only when host code reads it (_vira_gpu_sync_host) or on
// gpu_sync. A host write (evict) marks the device copy stale; it is re-uploaded on next use.
typedef struct {
  const vira_f32 *host;
  int64_t rows;
  int32_t cols;
  vira_cu_deviceptr dev;
  size_t bytes;
  int state; // 0 in step, 1 device newer, 2 host newer
} _vira_gpu_kv_entry;
#define VIRA_GPU_KV_CAP 1024
static _vira_gpu_kv_entry _vira_gpu_kv[VIRA_GPU_KV_CAP];
static int _vira_gpu_kv_n = 0;
static vira_cu_deviceptr _vira_gpu_kv_tmp = 0;
static size_t _vira_gpu_kv_tmp_cap = 0;

static inline _vira_gpu_kv_entry *_vira_gpu_kv_find_locked(const vira_f32 *p) {
  for (int i = 0; i < _vira_gpu_kv_n; i++)
    if (_vira_gpu_kv[i].host == p) return &_vira_gpu_kv[i];
  return NULL;
}
static inline bool _vira_gpu_kv_tmp_locked(size_t bytes) {
  if (bytes <= _vira_gpu_kv_tmp_cap) return true;
  if (_vira_gpu_kv_tmp != 0) {
    _vira_gpu.cuMemFree(_vira_gpu_kv_tmp);
    __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)_vira_gpu_kv_tmp_cap, __ATOMIC_RELAXED);
    _vira_gpu_kv_tmp = 0;
    _vira_gpu_kv_tmp_cap = 0;
  }
  vira_cu_deviceptr b = 0;
  if (_vira_gpu.cuMemAlloc(&b, bytes) != VIRA_CUDA_SUCCESS || b == 0) return false;
  _vira_gpu_kv_tmp = b;
  _vira_gpu_kv_tmp_cap = bytes;
  __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)bytes, __ATOMIC_RELAXED);
  return true;
}
static inline bool _vira_gpu_kv_store_locked(vira_cu_deviceptr src, vira_cu_deviceptr dst, long long row0,
                                             int32_t cols, long long n) {
  if (_vira_gpu.cu_graph_capturing && _vira_gpu.cu_k_kv_store_dpos != NULL && n == (long long)cols) {
    vira_cu_deviceptr dp = _vira_gpu.cu_graph_pos;
    void *args_d[] = {&src, &dst, &dp, &cols, &n};
    return _vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_kv_store_dpos, (unsigned int)((n + 255) / 256), 1, 1, 256, 1, 1, 0,
                                    _vira_gpu.cu_stream, args_d, NULL) == VIRA_CUDA_SUCCESS;
  }
  void *args[] = {&src, &dst, &row0, &cols, &n};
  return _vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_kv_store, (unsigned int)((n + 255) / 256), 1, 1, 256, 1, 1, 0,
                                  _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS;
}
// device -> host (f16 -> f32) when the device copy is newer
static inline bool _vira_gpu_kv_download_locked(_vira_gpu_kv_entry *e) {
  if (e->state != 1) return true;
  const long long n = (long long)e->rows * e->cols;
  if (!_vira_gpu_kv_tmp_locked((size_t)n * 4)) return false;
  vira_cu_deviceptr src = e->dev, dst = _vira_gpu_kv_tmp;
  void *args[] = {&src, &dst, (void *)&n};
  if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_kv_load, (unsigned int)((n + 255) / 256), 1, 1, 256, 1, 1, 0,
                               _vira_gpu.cu_stream, args, NULL) != VIRA_CUDA_SUCCESS)
    return false;
  if (_vira_gpu.cuStreamSynchronize && _vira_gpu.cu_stream) _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
  if (_vira_gpu.cuMemcpyDtoH((void *)e->host, _vira_gpu_kv_tmp, (size_t)n * 4) != VIRA_CUDA_SUCCESS) return false;
  e->state = 0;
  return true;
}
// host -> device (f32 -> f16) when the host copy is newer
static inline bool _vira_gpu_kv_ready_locked(_vira_gpu_kv_entry *e) {
  if (e->state != 2) return true;
  const long long n = (long long)e->rows * e->cols;
  if (!_vira_gpu_kv_tmp_locked((size_t)n * 4)) return false;
  if (_vira_gpu.cuMemcpyHtoD(_vira_gpu_kv_tmp, e->host, (size_t)n * 4) != VIRA_CUDA_SUCCESS) return false;
  if (!_vira_gpu_kv_store_locked(_vira_gpu_kv_tmp, e->dev, 0, e->cols, n)) return false;
  e->state = 0;
  return true;
}
static inline bool _vira_gpu_kv_sync_host(const vira_f32 *ptr) {
  if (ptr == NULL || _vira_gpu_kv_n == 0 || __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2)
    return false;
  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu_kv_entry *e = _vira_gpu_kv_find_locked(ptr);
  if (e != NULL && _vira_gpu_cuda_ensure_ctx_locked()) (void)_vira_gpu_kv_download_locked(e);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return e != NULL;
}
static inline void _vira_gpu_kv_host_newer_locked(const vira_f32 *ptr) {
  if (_vira_gpu_kv_n == 0) return;
  _vira_gpu_kv_entry *e = _vira_gpu_kv_find_locked(ptr);
  if (e != NULL) e->state = 2;
}
static inline void _vira_gpu_kv_sync_all_locked(void) {
  for (int i = 0; i < _vira_gpu_kv_n; i++) (void)_vira_gpu_kv_download_locked(&_vira_gpu_kv[i]);
}
static inline void _vira_gpu_kv_reset_locked(void) {
  _vira_gpu_graph_invalidate_locked();
  for (int i = 0; i < _vira_gpu_kv_n; i++) {
    (void)_vira_gpu_kv_download_locked(&_vira_gpu_kv[i]);
    if (_vira_gpu_kv[i].dev != 0 && _vira_gpu.cuMemFree) _vira_gpu.cuMemFree(_vira_gpu_kv[i].dev);
  }
  _vira_gpu_kv_n = 0;
  if (_vira_gpu_kv_tmp != 0 && _vira_gpu.cuMemFree) _vira_gpu.cuMemFree(_vira_gpu_kv_tmp);
  _vira_gpu_kv_tmp = 0;
  _vira_gpu_kv_tmp_cap = 0;
}
// Marks a [ctx, kv_dim] KV cache tensor to live on the GPU in FP16 (half the memory; no
// upload when it is still all zeros). False: not CUDA, VIRA_GPU_KV_F16=0, no memory; the
// tensor then works as before.
static inline bool vira_gpu_kv_f16(vira_tensor_f32 t) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&t);
  if (t.data == NULL || t.n_dims != 2 || t.rows <= 0 || t.cols <= 0 || !_vira_gpu.available || !_vira_gpu.enabled ||
      _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA || _vira_gpu.cu_k_attn_f16kv == NULL ||
      _vira_gpu.cu_k_kv_zero == NULL)
    return false;
  pthread_mutex_lock(&_vira_gpu.lock);
  bool ok = false;
  if (!_vira_gpu_cuda_ensure_ctx_locked()) goto done;
  if (_vira_gpu_kv_find_locked(t.data) != NULL) { ok = true; goto done; }
  if (_vira_gpu_kv_n >= VIRA_GPU_KV_CAP) goto done;
  {
    const long long n = (long long)t.rows * t.cols;
    const size_t bytes = ((size_t)n * 2 + 3) & ~(size_t)3;
    if (_vira_gpu.vram_budget_bytes > 0 &&
        __atomic_load_n(&_vira_gpu.allocated_bytes, __ATOMIC_RELAXED) + (int64_t)bytes > _vira_gpu.vram_budget_bytes)
      goto done;
    vira_cu_deviceptr dev = 0;
    if (_vira_gpu.cuMemAlloc(&dev, bytes) != VIRA_CUDA_SUCCESS || dev == 0) goto done;
    long long words = (long long)(bytes / 4);
    void *args[] = {&dev, &words};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_kv_zero, (unsigned int)((words + 255) / 256), 1, 1, 256, 1, 1, 0,
                                 _vira_gpu.cu_stream, args, NULL) != VIRA_CUDA_SUCCESS) {
      _vira_gpu.cuMemFree(dev);
      goto done;
    }
    // an f32 device copy made earlier is dropped; the host copy decides the start state
    _vira_gpu_dedup_host_ptr_locked(t.data, NULL);
    bool zero = true;
    for (long long i = 0; i < n && zero; i++) zero = t.data[i] == 0.0f;
    _vira_gpu_kv_entry *e = &_vira_gpu_kv[_vira_gpu_kv_n++];
    e->host = t.data;
    e->rows = t.rows;
    e->cols = t.cols;
    e->dev = dev;
    e->bytes = bytes;
    e->state = zero ? 0 : 2;
    __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)bytes, __ATOMIC_RELAXED);
    ok = true;
  }
done:
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok;
}
// copy_row(s) into a registered cache: -1 not registered, 1 done, 0 failed (after the host
// copy was brought up to date, so the CPU path may run).
static inline int _vira_gpu_kv_copy_rows(vira_tensor_f32 dst, int32_t row0, vira_tensor_f32 src, int32_t nrows) {
  if (_vira_gpu_kv_n == 0 || __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) return -1;
  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu_kv_entry *e = _vira_gpu_kv_find_locked(dst.data);
  if (e == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return -1;
  }
  int r = 0;
  if (_vira_gpu_cuda_ensure_ctx_locked() && _vira_gpu_kv_ready_locked(e) && row0 >= 0 &&
      (int64_t)row0 + nrows <= e->rows && src.cols == e->cols) {
    vira_cl_int err = VIRA_CL_SUCCESS;
    bool hit = false;
    const size_t sb = (size_t)src.rows * (size_t)src.cols * sizeof(vira_f32);
    _vira_gpu_act_entry *ss = _vira_gpu_get_or_upload_activation_locked(src.data, sb, !src.is_arena, &hit, NULL,
                                                                        NULL, 0, 0, NULL, &err);
    if (err == VIRA_CL_SUCCESS && ss != NULL &&
        _vira_gpu_kv_store_locked(ss->cu_buf, e->dev, row0, e->cols, (long long)nrows * e->cols)) {
      e->state = 1;
      r = 1;
    }
  }
  if (r == 0) (void)_vira_gpu_kv_download_locked(e);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return r;
}
// Attention over registered FP16 caches (decode M = 1 at start = kv_pos; prompt M = seq_len).
// -1: k / v not registered (or only one: brought to the host for the CPU path), 1: done (*out).
static inline int _vira_gpu_kv_attention(vira_arena *opt_arena, vira_tensor_f32 q, vira_tensor_f32 kc,
                                         vira_tensor_f32 vc, int64_t start, int32_t M, int32_t n_heads, float scale,
                                         vira_tensor_f32 *out) {
  if (_vira_gpu_kv_n == 0 || __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) return -1;
  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu_kv_entry *ek = _vira_gpu_kv_find_locked(kc.data), *ev = _vira_gpu_kv_find_locked(vc.data);
  if (ek == NULL || ev == NULL) {
    if (ek) (void)_vira_gpu_kv_download_locked(ek);
    if (ev) (void)_vira_gpu_kv_download_locked(ev);
    pthread_mutex_unlock(&_vira_gpu.lock);
    return -1;
  }
  const int32_t head_dim = q.cols, kv_dim = kc.cols;
  int r = 0;
  if (_vira_gpu_cuda_ensure_ctx_locked() && head_dim <= 256 && kv_dim % head_dim == 0 &&
      _vira_gpu_kv_ready_locked(ek) && _vira_gpu_kv_ready_locked(ev)) {
    const int32_t kv_mul = n_heads / (kv_dim / head_dim);
    const size_t qb = (size_t)M * n_heads * head_dim * sizeof(vira_f32);
    vira_cl_int err = VIRA_CL_SUCCESS;
    bool hit = false;
    _vira_gpu_act_entry *qs = _vira_gpu_get_or_upload_activation_locked(q.data, qb, !q.is_arena, &hit, NULL, NULL, 0, 0,
                                                                        NULL, &err);
    _vira_gpu_act_entry *os = (err == VIRA_CL_SUCCESS && qs != NULL)
                                  ? _vira_gpu_alloc_activation_slot_locked(qb, qs->dev_buf, NULL, NULL, qs->cu_buf, 0,
                                                                           0, NULL, NULL, &err)
                                  : NULL;
    if (err == VIRA_CL_SUCCESS && os != NULL) {
      vira_cu_deviceptr qd = qs->cu_buf, kd = ek->dev, vd = ev->dev, od = os->cu_buf;
      int32_t nh = n_heads, km = kv_mul, hd = head_dim, kvd = kv_dim, m_ = M;
      long long st = (long long)start;
      float sc = scale;
      void *args[] = {&qd, &kd, &vd, &od, &nh, &km, &hd, &kvd, &m_, &st, &sc};
      // prompt rows: tensor cores (runtime/cuda/attnt.cu, head_dim 64 / 128), else the tiled
      // kernel (runtime/cuda/attn.cu, head_dim % 32 == 0 and <= 128)
      vira_cu_function fa = M > 4 && kv_dim % 2 == 0
                                ? (head_dim == 128 ? _vira_gpu.cu_k_attn_fa128 : head_dim == 64 ? _vira_gpu.cu_k_attn_fa64 : NULL)
                                : NULL;
      const bool tile = fa == NULL && _vira_gpu.cu_k_attn_tile != NULL && M > 4 && head_dim % 32 == 0 &&
                        head_dim <= 128 && kv_dim % 2 == 0;
      const bool use_dpos = _vira_gpu.cu_graph_capturing && M == 1 && fa == NULL && !tile &&
                            _vira_gpu.cu_k_attn_f16kv_dpos != NULL;
      vira_cu_deviceptr dp = _vira_gpu.cu_graph_pos;
      void *args_dpos[] = {&qd, &kd, &vd, &od, &nh, &km, &hd, &kvd, &m_, &dp, &sc};
      vira_cu_function kfn = use_dpos ? _vira_gpu.cu_k_attn_f16kv_dpos
                                      : (fa != NULL ? fa : tile ? _vira_gpu.cu_k_attn_tile : _vira_gpu.cu_k_attn_f16kv);
      const unsigned int gy = fa != NULL ? (unsigned int)((M + 63) / 64) : tile ? (unsigned int)((M + 15) / 16) : (unsigned int)M;
      // tensor-core attention also writes the output's x4 copy for the output projection
      vira_cu_deviceptr q4 = 0;
      const size_t q4b = (size_t)M * (size_t)n_heads * (size_t)head_dim / 32u * 40u;
      if (fa != NULL && _vira_gpu.cu_k_quantize_x4 != NULL && ((size_t)n_heads * (size_t)head_dim) % 256u == 0 &&
          _vira_gpu_act_q8_reserve_locked(os, q4b, qs->cu_buf, kd, NULL) && ((size_t)os->cu_q8_buf & 15u) == 0) {
        q4 = os->cu_q8_buf;
      }
      void *args_fa[] = {&qd, &kd, &vd, &od, &nh, &km, &hd, &kvd, &m_, &st, &sc, &q4};
      if (_vira_gpu.cuLaunchKernel(kfn, (unsigned int)n_heads, gy, 1, fa != NULL ? 128 : 256, 1, 1, 0,
                                   _vira_gpu.cu_stream, fa != NULL ? args_fa : (use_dpos ? args_dpos : args), NULL) == VIRA_CUDA_SUCCESS) {
        int32_t dims[2] = {M * n_heads, head_dim};
        *out = opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, dims)
                         : _vira_tensor_f32_alloc_uninit_nd(2, dims);
        _vira_gpu_act_bind_locked(os, out->data, qb, os->epoch, os->last_used, !out->is_arena);
        _vira_gpu_mark_act_dirty_locked(os, out->data);
        if (q4 != 0) { // after bind, which clears the quantized-copy state; + 1: x4 layout
          os->q8_bytes = q4b + 1u;
          os->q8_epoch = os->epoch;
        }
        r = 1;
      } else {
        _vira_gpu_act_entry_reset(os);
      }
    }
  }
  if (r == 0) {
    (void)_vira_gpu_kv_download_locked(ek);
    (void)_vira_gpu_kv_download_locked(ev);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return r == 1 ? 1 : -1;
}

static inline vira_tensor_f32 vira_gpu_gqa_attention(
    vira_arena *opt_arena, vira_tensor_f32 q_heads, vira_tensor_f32 k_cache,
    vira_tensor_f32 v_cache, int64_t kv_pos, float scale) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&q_heads);
  _vira_tensor_norm_shape(&k_cache);
  _vira_tensor_norm_shape(&v_cache);

  int32_t n_heads = q_heads.rows;
  int32_t head_dim = q_heads.cols;
  int32_t kv_dim = k_cache.cols;
  if (q_heads.data == NULL || k_cache.data == NULL || v_cache.data == NULL ||
      n_heads <= 0 || head_dim <= 0 || kv_dim <= 0 ||
      (kv_dim % head_dim) != 0 || k_cache.cols != v_cache.cols ||
      kv_pos < 0 || kv_pos >= k_cache.rows || kv_pos >= v_cache.rows) {
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }
  int32_t n_kv_heads = kv_dim / head_dim;
  if (n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }
  {
    vira_tensor_f32 kv_out;
    if (_vira_gpu_kv_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, 1, n_heads, scale, &kv_out) == 1)
      return kv_out;
  }
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      head_dim > 256) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }

  int32_t kv_mul = n_heads / n_kv_heads;
  int32_t seq_len = (int32_t)(kv_pos + 1);
  const size_t q_bytes = (size_t)n_heads * (size_t)head_dim * sizeof(vira_f32);
  const size_t k_bytes = (size_t)k_cache.rows * (size_t)k_cache.cols * sizeof(vira_f32);
  const size_t v_bytes = (size_t)v_cache.rows * (size_t)v_cache.cols * sizeof(vira_f32);

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_gqa_attention != NULL)
                   : (_vira_gpu.kernel_gqa_attention != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }

  vira_cl_int err = 0;
  bool q_hit = false;
  _vira_gpu_act_entry *q_slot = _vira_gpu_get_or_upload_activation_locked(
      q_heads.data, q_bytes, !q_heads.is_arena, &q_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || q_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }

  bool k_hit = false;
  _vira_gpu_act_entry *k_slot = _vira_gpu_get_or_upload_activation_locked(
      k_cache.data, k_bytes, !k_cache.is_arena, &k_hit, q_slot->dev_buf, NULL,
      q_slot->cu_buf, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || k_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }

  bool v_hit = false;
  _vira_gpu_act_entry *v_slot = _vira_gpu_get_or_upload_activation_locked(
      v_cache.data, v_bytes, !v_cache.is_arena, &v_hit, q_slot->dev_buf,
      k_slot->dev_buf, q_slot->cu_buf, k_slot->cu_buf, NULL, &err);
  if (err != VIRA_CL_SUCCESS || v_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }

  _vira_gpu_act_entry *o_slot = _vira_gpu_alloc_activation_slot_locked(
      q_bytes, q_slot->dev_buf, k_slot->dev_buf, v_slot->dev_buf,
      q_slot->cu_buf, k_slot->cu_buf, v_slot->cu_buf, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || o_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    void *args[] = {&q_slot->cu_buf, &k_slot->cu_buf, &v_slot->cu_buf,
                    &o_slot->cu_buf, &n_heads, &kv_mul, &head_dim, &kv_dim,
                    &seq_len, &scale};
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_gqa_attention,
                                    (unsigned int)n_heads, 1, 1, 256, 1, 1,
                                    0, _vira_gpu.cu_stream, args, NULL) ==
           VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS
              : VIRA_CL_ERR_NO_ROOM;
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 0, sizeof(vira_cl_mem), &q_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 1, sizeof(vira_cl_mem), &k_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 2, sizeof(vira_cl_mem), &v_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 3, sizeof(vira_cl_mem), &o_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 4, sizeof(int32_t), &n_heads);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 5, sizeof(int32_t), &kv_mul);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 6, sizeof(int32_t), &head_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 7, sizeof(int32_t), &kv_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 8, sizeof(int32_t), &seq_len);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_attention, 9, sizeof(float), &scale);
    size_t l_work = (size_t)_vira_gpu.wg_size;
    size_t g_work = (size_t)n_heads * l_work;
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue,
                                             _vira_gpu.kernel_gqa_attention, 1,
                                             NULL, &g_work, &l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(o_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_attention(opt_arena, q_heads, k_cache, v_cache, kv_pos, scale);
  }

  int32_t out_dims[2] = {n_heads, head_dim};
  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, out_dims)
                : _vira_tensor_f32_alloc_uninit_nd(2, out_dims);
  _vira_gpu_act_bind_locked(o_slot, out.data, q_bytes, o_slot->epoch,
                            o_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(o_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline vira_tensor_f32 _vira_cpu_gqa_prefill(
    vira_arena *opt_arena, vira_tensor_f32 q_seq, vira_tensor_f32 k_cache,
    vira_tensor_f32 v_cache, int64_t start_pos, int32_t seq_len,
    int32_t n_heads, float scale) {
  _vira_tensor_norm_shape(&q_seq);
  _vira_tensor_norm_shape(&k_cache);
  _vira_tensor_norm_shape(&v_cache);
  _vira_gpu_sync_host(q_seq.data);
  _vira_gpu_sync_host(k_cache.data);
  _vira_gpu_sync_host(v_cache.data);

  int32_t head_dim = q_seq.cols;
  int32_t kv_dim = k_cache.cols;
  if (q_seq.data == NULL || k_cache.data == NULL || v_cache.data == NULL ||
      seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || kv_dim <= 0 ||
      q_seq.rows != seq_len * n_heads || (kv_dim % head_dim) != 0 ||
      k_cache.cols != v_cache.cols || start_pos < 0 ||
      start_pos + (int64_t)seq_len > k_cache.rows ||
      start_pos + (int64_t)seq_len > v_cache.rows) {
    fprintf(stderr,
            "vira tensor error: gqa_prefill invalid shape or bounds (start_pos=%lld, seq_len=%d, n_heads=%d, q_rows=%d)\n",
            (long long)start_pos, seq_len, n_heads, q_seq.rows);
    exit(1);
  }
  int32_t n_kv_heads = kv_dim / head_dim;
  if (n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
    fprintf(stderr,
            "vira tensor error: gqa_prefill head mismatch n_heads=%d n_kv_heads=%d\n",
            n_heads, n_kv_heads);
    exit(1);
  }
  int32_t kv_mul = n_heads / n_kv_heads;
  int32_t max_t = (int32_t)(start_pos + (int64_t)seq_len);

  int32_t out_dims[2] = {seq_len * n_heads, head_dim};
  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, out_dims)
                : _vira_tensor_f32_alloc_uninit_nd(2, out_dims);

  _vira_cpu_gqa_ctx ctx = {
      .q_data = q_seq.data,
      .k_data = k_cache.data,
      .v_data = v_cache.data,
      .out_data = out.data,
      .start_pos = start_pos,
      .seq_len = seq_len,
      .n_heads = n_heads,
      .kv_mul = kv_mul,
      .head_dim = head_dim,
      .kv_dim = kv_dim,
      .scale = scale,
  };
  int32_t total_jobs = seq_len * n_heads;
  if ((int64_t)max_t * total_jobs >= 64 && total_jobs >= 4) {
    _vira_team_run(_vira_cpu_gqa_team_fn, &ctx, total_jobs);
  } else {
    _vira_cpu_gqa_team_fn(&ctx, 0, 1);
  }
  return out;
}

static inline vira_tensor_f32 vira_gpu_gqa_prefill(
    vira_arena *opt_arena, vira_tensor_f32 q_seq, vira_tensor_f32 k_cache,
    vira_tensor_f32 v_cache, int64_t start_pos, int32_t seq_len,
    int32_t n_heads, float scale) {
  vira_gpu_init();
  _vira_tensor_norm_shape(&q_seq);
  _vira_tensor_norm_shape(&k_cache);
  _vira_tensor_norm_shape(&v_cache);

  int32_t head_dim = q_seq.cols;
  int32_t kv_dim = k_cache.cols;
  if (q_seq.data == NULL || k_cache.data == NULL || v_cache.data == NULL ||
      seq_len <= 0 || n_heads <= 0 || head_dim <= 0 || kv_dim <= 0 ||
      q_seq.rows != seq_len * n_heads || (kv_dim % head_dim) != 0 ||
      k_cache.cols != v_cache.cols || start_pos < 0 ||
      start_pos + (int64_t)seq_len > k_cache.rows ||
      start_pos + (int64_t)seq_len > v_cache.rows) {
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }
  int32_t n_kv_heads = kv_dim / head_dim;
  if (n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0) {
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }
  {
    vira_tensor_f32 kv_out;
    if (_vira_gpu_kv_attention(opt_arena, q_seq, k_cache, v_cache, start_pos, seq_len, n_heads, scale, &kv_out) == 1)
      return kv_out;
  }
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      head_dim > 256) {
    if (_vira_gpu.simulate_oom) {
      __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    }
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }

  int32_t kv_mul = n_heads / n_kv_heads;
  int64_t start_pos_arg = start_pos;
  const size_t q_bytes =
      (size_t)seq_len * (size_t)n_heads * (size_t)head_dim * sizeof(vira_f32);
  const size_t k_bytes =
      (size_t)k_cache.rows * (size_t)k_cache.cols * sizeof(vira_f32);
  const size_t v_bytes =
      (size_t)v_cache.rows * (size_t)v_cache.cols * sizeof(vira_f32);

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_gqa_prefill != NULL)
                   : (_vira_gpu.kernel_gqa_prefill != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }

  vira_cl_int err = 0;
  bool q_hit = false;
  _vira_gpu_act_entry *q_slot = _vira_gpu_get_or_upload_activation_locked(
      q_seq.data, q_bytes, !q_seq.is_arena, &q_hit, NULL, NULL, 0, 0, NULL,
      &err);
  if (err != VIRA_CL_SUCCESS || q_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }

  bool k_hit = false;
  _vira_gpu_act_entry *k_slot = _vira_gpu_get_or_upload_activation_locked(
      k_cache.data, k_bytes, !k_cache.is_arena, &k_hit, q_slot->dev_buf, NULL,
      q_slot->cu_buf, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || k_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }

  bool v_hit = false;
  _vira_gpu_act_entry *v_slot = _vira_gpu_get_or_upload_activation_locked(
      v_cache.data, v_bytes, !v_cache.is_arena, &v_hit, q_slot->dev_buf,
      k_slot->dev_buf, q_slot->cu_buf, k_slot->cu_buf, NULL, &err);
  if (err != VIRA_CL_SUCCESS || v_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }

  _vira_gpu_act_entry *o_slot = _vira_gpu_alloc_activation_slot_locked(
      q_bytes, q_slot->dev_buf, k_slot->dev_buf, v_slot->dev_buf,
      q_slot->cu_buf, k_slot->cu_buf, v_slot->cu_buf, NULL, NULL, &err);
  if (err != VIRA_CL_SUCCESS || o_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    int32_t h_blk_per_kv = (kv_mul + 1) >> 1;
    unsigned int gx = (unsigned int)(n_kv_heads * h_blk_per_kv);
    unsigned int gy = (unsigned int)((seq_len + 3) / 4);
    void *args[] = {&q_slot->cu_buf, &k_slot->cu_buf, &v_slot->cu_buf,
                    &o_slot->cu_buf, &seq_len,        &n_heads,
                    &kv_mul,         &head_dim,       &kv_dim,
                    &start_pos_arg,  &scale};
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_gqa_prefill, gx, gy, 1,
                                    256, 1, 1, 0, _vira_gpu.cu_stream, args,
                                    NULL) == VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS
              : VIRA_CL_ERR_NO_ROOM;
  } else {
    int32_t prefill_h_tile = (_vira_gpu.rows_per_wg >= 2) ? 2 : 1;
    int32_t prefill_q_tile = _vira_gpu.rows_per_wg / prefill_h_tile;
    int32_t h_blk_per_kv = (kv_mul + prefill_h_tile - 1) / prefill_h_tile;
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 0, sizeof(vira_cl_mem), &q_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 1, sizeof(vira_cl_mem), &k_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 2, sizeof(vira_cl_mem), &v_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 3, sizeof(vira_cl_mem), &o_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 4, sizeof(int32_t), &seq_len);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 5, sizeof(int32_t), &n_heads);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 6, sizeof(int32_t), &kv_mul);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 7, sizeof(int32_t), &head_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 8, sizeof(int32_t), &kv_dim);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 9, sizeof(int64_t), &start_pos_arg);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_gqa_prefill, 10, sizeof(float), &scale);
    size_t l_work[2] = {(size_t)_vira_gpu.wg_size, 1};
    size_t g_work[2] = {
        (size_t)(n_kv_heads * h_blk_per_kv) * l_work[0],
        (size_t)((seq_len + prefill_q_tile - 1) / prefill_q_tile)};
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue,
                                             _vira_gpu.kernel_gqa_prefill, 2,
                                             NULL, g_work, l_work, 0, NULL, NULL);
    }
  }

  if (err != VIRA_CL_SUCCESS) {
    _vira_gpu_act_entry_reset(o_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return _vira_cpu_gqa_prefill(opt_arena, q_seq, k_cache, v_cache, start_pos,
                                 seq_len, n_heads, scale);
  }

  int32_t out_dims[2] = {seq_len * n_heads, head_dim};
  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, out_dims)
                : _vira_tensor_f32_alloc_uninit_nd(2, out_dims);
  _vira_gpu_act_bind_locked(o_slot, out.data, q_bytes, o_slot->epoch,
                            o_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(o_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return out;
}

static inline bool _vira_gpu_copy_row(vira_tensor_f32 dst, int32_t dst_row,
                                      vira_tensor_f32 src) {
  {
    const int kr = _vira_gpu_kv_copy_rows(dst, dst_row, src, 1);
    if (kr >= 0) return kr == 1;
  }
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      dst.data == NULL || src.data == NULL || dst.data == src.data) {
    return false;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }
  bool dst_in = _vira_gpu_is_activation_ptr_locked(dst.data);
  bool src_in = _vira_gpu_is_activation_ptr_locked(src.data);
  if (!dst_in && !src_in) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  const size_t src_bytes = (size_t)src.rows * (size_t)src.cols * sizeof(vira_f32);
  const size_t dst_bytes = (size_t)dst.rows * (size_t)dst.cols * sizeof(vira_f32);
  const size_t copy_bytes = (size_t)dst.cols * sizeof(vira_f32);
  const size_t dst_off = (size_t)dst_row * (size_t)dst.cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool src_hit = false;
  _vira_gpu_act_entry *src_slot = _vira_gpu_get_or_upload_activation_locked(
      src.data, src_bytes, !src.is_arena, &src_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || src_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  bool dst_hit = false;
  _vira_gpu_act_entry *dst_slot = _vira_gpu_get_or_upload_activation_locked(
      dst.data, dst_bytes, !dst.is_arena, &dst_hit, src_slot->dev_buf, NULL,
      src_slot->cu_buf, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || dst_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  bool ok = false;
  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    if (_vira_gpu.cuMemcpyDtoDAsync && _vira_gpu.cu_stream) {
      ok = (_vira_gpu.cuMemcpyDtoDAsync(dst_slot->cu_buf + dst_off,
                                        src_slot->cu_buf, copy_bytes,
                                        _vira_gpu.cu_stream) ==
            VIRA_CUDA_SUCCESS);
    } else if (_vira_gpu.cuMemcpyDtoD) {
      if (_vira_gpu.cuStreamSynchronize && _vira_gpu.cu_stream) {
        _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
      }
      ok = (_vira_gpu.cuMemcpyDtoD(dst_slot->cu_buf + dst_off,
                                   src_slot->cu_buf, copy_bytes) ==
            VIRA_CUDA_SUCCESS);
    }
  } else {
    if (_vira_gpu.clEnqueueCopyBuffer) {
      ok = (_vira_gpu.clEnqueueCopyBuffer(_vira_gpu.queue, src_slot->dev_buf,
                                          dst_slot->dev_buf, 0, dst_off,
                                          copy_bytes, 0, NULL, NULL) ==
            VIRA_CL_SUCCESS);
    }
  }

  if (ok) {
    _vira_gpu_evict_weight_ptr_locked(dst.data);
    dst_slot->last_used = ++_vira_gpu.access_clock;
    if (!dst.is_arena) dst_slot->persistent = true;
    _vira_gpu_mark_act_dirty_locked(dst_slot, dst.data);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok;
}

static inline bool _vira_gpu_copy_rows(vira_tensor_f32 dst,
                                       int32_t dst_row_start,
                                       vira_tensor_f32 src) {
  {
    const int kr = _vira_gpu_kv_copy_rows(dst, dst_row_start, src, src.rows);
    if (kr >= 0) return kr == 1;
  }
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      dst.data == NULL || src.data == NULL || dst.data == src.data ||
      dst_row_start < 0 || src.rows <= 0 ||
      dst_row_start + src.rows > dst.rows || src.cols != dst.cols) {
    return false;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }
  bool dst_in = _vira_gpu_is_activation_ptr_locked(dst.data);
  bool src_in = _vira_gpu_is_activation_ptr_locked(src.data);
  if (!dst_in && !src_in) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  const size_t src_bytes = (size_t)src.rows * (size_t)src.cols * sizeof(vira_f32);
  const size_t dst_bytes = (size_t)dst.rows * (size_t)dst.cols * sizeof(vira_f32);
  const size_t copy_bytes = src_bytes;
  const size_t dst_off =
      (size_t)dst_row_start * (size_t)dst.cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool src_hit = false;
  _vira_gpu_act_entry *src_slot = _vira_gpu_get_or_upload_activation_locked(
      src.data, src_bytes, !src.is_arena, &src_hit, NULL, NULL, 0, 0, NULL,
      &err);
  if (err != VIRA_CL_SUCCESS || src_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  bool dst_hit = false;
  _vira_gpu_act_entry *dst_slot = _vira_gpu_get_or_upload_activation_locked(
      dst.data, dst_bytes, !dst.is_arena, &dst_hit, src_slot->dev_buf, NULL,
      src_slot->cu_buf, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || dst_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  bool ok = false;
  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    if (_vira_gpu.cuMemcpyDtoDAsync && _vira_gpu.cu_stream) {
      ok = (_vira_gpu.cuMemcpyDtoDAsync(dst_slot->cu_buf + dst_off,
                                        src_slot->cu_buf, copy_bytes,
                                        _vira_gpu.cu_stream) ==
            VIRA_CUDA_SUCCESS);
    } else if (_vira_gpu.cuMemcpyDtoD) {
      if (_vira_gpu.cuStreamSynchronize && _vira_gpu.cu_stream) {
        _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
      }
      ok = (_vira_gpu.cuMemcpyDtoD(dst_slot->cu_buf + dst_off,
                                   src_slot->cu_buf, copy_bytes) ==
            VIRA_CUDA_SUCCESS);
    }
  } else {
    if (_vira_gpu.clEnqueueCopyBuffer) {
      ok = (_vira_gpu.clEnqueueCopyBuffer(_vira_gpu.queue, src_slot->dev_buf,
                                          dst_slot->dev_buf, 0, dst_off,
                                          copy_bytes, 0, NULL, NULL) ==
            VIRA_CL_SUCCESS);
    }
  }

  if (ok) {
    _vira_gpu_evict_weight_ptr_locked(dst.data);
    dst_slot->last_used = ++_vira_gpu.access_clock;
    if (!dst.is_arena) dst_slot->persistent = true;
    _vira_gpu_mark_act_dirty_locked(dst_slot, dst.data);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok;
}

static inline bool _vira_gpu_slice_rows(vira_arena *opt_arena,
                                        vira_tensor_f32 src,
                                        int32_t start_row, int32_t end_row,
                                        vira_tensor_f32 *out_tensor) {
  if (out_tensor == NULL ||
      __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      src.data == NULL || start_row < 0 || end_row <= start_row ||
      end_row > src.rows) {
    return false;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked() ||
      !_vira_gpu_is_activation_ptr_locked(src.data)) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  int32_t n_rows = end_row - start_row;
  size_t src_bytes = (size_t)src.rows * (size_t)src.cols * sizeof(vira_f32);
  size_t src_off = (size_t)start_row * (size_t)src.cols * sizeof(vira_f32);
  size_t copy_bytes = (size_t)n_rows * (size_t)src.cols * sizeof(vira_f32);

  vira_cl_int err = 0;
  bool src_hit = false;
  _vira_gpu_act_entry *src_slot = _vira_gpu_get_or_upload_activation_locked(
      src.data, src_bytes, !src.is_arena, &src_hit, NULL, NULL, 0, 0, NULL,
      &err);
  if (err != VIRA_CL_SUCCESS || src_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  _vira_gpu_act_entry *dst_slot = _vira_gpu_alloc_activation_slot_locked(
      copy_bytes, src_slot->dev_buf, NULL, NULL, src_slot->cu_buf, 0, 0, NULL,
      NULL, &err);
  if (err != VIRA_CL_SUCCESS || dst_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  bool ok = false;
  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    if (_vira_gpu.cuMemcpyDtoDAsync && _vira_gpu.cu_stream) {
      ok = (_vira_gpu.cuMemcpyDtoDAsync(dst_slot->cu_buf,
                                        src_slot->cu_buf + src_off, copy_bytes,
                                        _vira_gpu.cu_stream) ==
            VIRA_CUDA_SUCCESS);
    } else if (_vira_gpu.cuMemcpyDtoD) {
      if (_vira_gpu.cuStreamSynchronize && _vira_gpu.cu_stream) {
        _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
      }
      ok = (_vira_gpu.cuMemcpyDtoD(dst_slot->cu_buf, src_slot->cu_buf + src_off,
                                   copy_bytes) == VIRA_CUDA_SUCCESS);
    }
  } else {
    if (_vira_gpu.clEnqueueCopyBuffer) {
      ok = (_vira_gpu.clEnqueueCopyBuffer(_vira_gpu.queue, src_slot->dev_buf,
                                          dst_slot->dev_buf, src_off, 0,
                                          copy_bytes, 0, NULL, NULL) ==
            VIRA_CL_SUCCESS);
    }
  }

  if (!ok) {
    _vira_gpu_act_entry_reset(dst_slot);
    pthread_mutex_unlock(&_vira_gpu.lock);
    return false;
  }

  int32_t dims[2] = {n_rows, src.cols};
  vira_tensor_f32 out =
      opt_arena ? _vira_tensor_f32_arena_alloc_uninit_nd(opt_arena, 2, dims)
                : _vira_tensor_f32_alloc_uninit_nd(2, dims);
  _vira_gpu_act_bind_locked(dst_slot, out.data, copy_bytes, dst_slot->epoch,
                            dst_slot->last_used, !out.is_arena);
  _vira_gpu_mark_act_dirty_locked(dst_slot, out.data);
  pthread_mutex_unlock(&_vira_gpu.lock);
  *out_tensor = out;
  return true;
}

static inline int64_t _vira_gpu_argmax_f32(vira_tensor_f32 logits) {
  _vira_tensor_norm_shape(&logits);
  int64_t total64 = (int64_t)logits.rows * logits.cols;
  int32_t total = (int32_t)total64; /* GPU kernels take a 32-bit count */
  if (__atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2 ||
      !_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      logits.data == NULL || total64 <= 0 || total64 > INT32_MAX) {
    return -1;
  }
  if (total < 4096 && !_vira_gpu_is_ptr_dirty(logits.data)) {
    return -1;
  }

  pthread_mutex_lock(&_vira_gpu.lock);
  bool has_k = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA)
                   ? (_vira_gpu.cu_k_argmax_partial != NULL)
                   : (_vira_gpu.kernel_argmax_partial != NULL);
  if (!has_k || !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return -1;
  }

  const size_t l_bytes = (size_t)total * sizeof(vira_f32);
  vira_cl_int err = 0;
  bool l_hit = false;
  _vira_gpu_act_entry *l_slot = _vira_gpu_get_or_upload_activation_locked(
      logits.data, l_bytes, !logits.is_arena, &l_hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || l_slot == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    __atomic_add_fetch(&_vira_gpu.oom_fallbacks, 1, __ATOMIC_RELAXED);
    return -1;
  }

  int32_t wg = (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) ? 256 : _vira_gpu.wg_size;
  int32_t num_groups = (total + wg - 1) / wg;
  if (num_groups > 256) num_groups = 256;
  if (num_groups < 1) num_groups = 1;

  if (_vira_gpu.argmax_cap < num_groups) {
    if (_vira_gpu.cl_argmax_vals != NULL && _vira_gpu.clReleaseMemObject) {
      _vira_gpu.clReleaseMemObject(_vira_gpu.cl_argmax_vals);
      _vira_gpu.cl_argmax_vals = NULL;
    }
    if (_vira_gpu.cl_argmax_idxs != NULL && _vira_gpu.clReleaseMemObject) {
      _vira_gpu.clReleaseMemObject(_vira_gpu.cl_argmax_idxs);
      _vira_gpu.cl_argmax_idxs = NULL;
    }
    if (_vira_gpu.cu_argmax_vals != 0 && _vira_gpu.cuMemFree) {
      _vira_gpu.cuMemFree(_vira_gpu.cu_argmax_vals);
      _vira_gpu.cu_argmax_vals = 0;
    }
    if (_vira_gpu.cu_argmax_idxs != 0 && _vira_gpu.cuMemFree) {
      _vira_gpu.cuMemFree(_vira_gpu.cu_argmax_idxs);
      _vira_gpu.cu_argmax_idxs = 0;
    }
    if (_vira_gpu.argmax_host_vals != NULL) {
      free(_vira_gpu.argmax_host_vals);
      _vira_gpu.argmax_host_vals = NULL;
    }
    if (_vira_gpu.argmax_host_idxs != NULL) {
      free(_vira_gpu.argmax_host_idxs);
      _vira_gpu.argmax_host_idxs = NULL;
    }
    _vira_gpu.argmax_cap = 0;

    int32_t alloc_cap = 256;
    if (num_groups > alloc_cap) alloc_cap = num_groups;
    _vira_gpu.argmax_host_vals = (float *)malloc((size_t)alloc_cap * sizeof(float));
    _vira_gpu.argmax_host_idxs = (int32_t *)malloc((size_t)alloc_cap * sizeof(int32_t));
    bool scratch_ok = (_vira_gpu.argmax_host_vals != NULL && _vira_gpu.argmax_host_idxs != NULL);
    if (scratch_ok) {
      if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
        if (_vira_gpu.cuMemAlloc(&_vira_gpu.cu_argmax_vals, (size_t)alloc_cap * sizeof(float)) != VIRA_CUDA_SUCCESS ||
            _vira_gpu.cuMemAlloc(&_vira_gpu.cu_argmax_idxs, (size_t)alloc_cap * sizeof(int32_t)) != VIRA_CUDA_SUCCESS) {
          scratch_ok = false;
        }
      } else {
        vira_cl_int ce1 = 0, ce2 = 0;
        _vira_gpu.cl_argmax_vals = _vira_gpu.clCreateBuffer(
            _vira_gpu.context, VIRA_CL_MEM_READ_WRITE, (size_t)alloc_cap * sizeof(float), NULL, &ce1);
        _vira_gpu.cl_argmax_idxs = _vira_gpu.clCreateBuffer(
            _vira_gpu.context, VIRA_CL_MEM_READ_WRITE, (size_t)alloc_cap * sizeof(int32_t), NULL, &ce2);
        if (ce1 != VIRA_CL_SUCCESS || ce2 != VIRA_CL_SUCCESS ||
            _vira_gpu.cl_argmax_vals == NULL || _vira_gpu.cl_argmax_idxs == NULL) {
          scratch_ok = false;
        }
      }
    }
    if (!scratch_ok) {
      if (_vira_gpu.cl_argmax_vals != NULL && _vira_gpu.clReleaseMemObject) {
        _vira_gpu.clReleaseMemObject(_vira_gpu.cl_argmax_vals);
        _vira_gpu.cl_argmax_vals = NULL;
      }
      if (_vira_gpu.cl_argmax_idxs != NULL && _vira_gpu.clReleaseMemObject) {
        _vira_gpu.clReleaseMemObject(_vira_gpu.cl_argmax_idxs);
        _vira_gpu.cl_argmax_idxs = NULL;
      }
      if (_vira_gpu.cu_argmax_vals != 0 && _vira_gpu.cuMemFree) {
        _vira_gpu.cuMemFree(_vira_gpu.cu_argmax_vals);
        _vira_gpu.cu_argmax_vals = 0;
      }
      if (_vira_gpu.cu_argmax_idxs != 0 && _vira_gpu.cuMemFree) {
        _vira_gpu.cuMemFree(_vira_gpu.cu_argmax_idxs);
        _vira_gpu.cu_argmax_idxs = 0;
      }
      if (_vira_gpu.argmax_host_vals != NULL) {
        free(_vira_gpu.argmax_host_vals);
        _vira_gpu.argmax_host_vals = NULL;
      }
      if (_vira_gpu.argmax_host_idxs != NULL) {
        free(_vira_gpu.argmax_host_idxs);
        _vira_gpu.argmax_host_idxs = NULL;
      }
      pthread_mutex_unlock(&_vira_gpu.lock);
      return -1;
    }
    _vira_gpu.argmax_cap = alloc_cap;
  }

  if (_vira_gpu.active_backend == VIRA_GPU_BACKEND_CUDA) {
    void *args[] = {&l_slot->cu_buf, &_vira_gpu.cu_argmax_vals,
                    &_vira_gpu.cu_argmax_idxs, &total};
    err = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_argmax_partial,
                                    (unsigned int)num_groups, 1, 1, 256, 1, 1,
                                    0, _vira_gpu.cu_stream, args, NULL) ==
           VIRA_CUDA_SUCCESS)
              ? VIRA_CL_SUCCESS
              : VIRA_CL_ERR_NO_ROOM;
    if (err == VIRA_CL_SUCCESS) {
      if (_vira_gpu.cu_stream != NULL && _vira_gpu.cuStreamSynchronize != NULL) {
        _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
      }
      if (_vira_gpu.cuMemcpyDtoH(_vira_gpu.argmax_host_vals, _vira_gpu.cu_argmax_vals,
                                 (size_t)num_groups * sizeof(float)) != VIRA_CUDA_SUCCESS ||
          _vira_gpu.cuMemcpyDtoH(_vira_gpu.argmax_host_idxs, _vira_gpu.cu_argmax_idxs,
                                 (size_t)num_groups * sizeof(int32_t)) != VIRA_CUDA_SUCCESS) {
        err = VIRA_CL_ERR_NO_ROOM;
      }
    }
  } else {
    err = _vira_gpu.clSetKernelArg(_vira_gpu.kernel_argmax_partial, 0, sizeof(vira_cl_mem), &l_slot->dev_buf);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_argmax_partial, 1, sizeof(vira_cl_mem), &_vira_gpu.cl_argmax_vals);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_argmax_partial, 2, sizeof(vira_cl_mem), &_vira_gpu.cl_argmax_idxs);
    err |= _vira_gpu.clSetKernelArg(_vira_gpu.kernel_argmax_partial, 3, sizeof(int32_t), &total);
    size_t l_work = (size_t)_vira_gpu.wg_size;
    size_t g_work = (size_t)num_groups * l_work;
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueNDRangeKernel(_vira_gpu.queue, _vira_gpu.kernel_argmax_partial,
                                             1, NULL, &g_work, &l_work, 0, NULL, NULL);
    }
    if (err == VIRA_CL_SUCCESS) {
      err = _vira_gpu.clEnqueueReadBuffer(_vira_gpu.queue, _vira_gpu.cl_argmax_vals, 1, 0,
                                          (size_t)num_groups * sizeof(float),
                                          _vira_gpu.argmax_host_vals, 0, NULL, NULL);
      if (err == VIRA_CL_SUCCESS) {
        err = _vira_gpu.clEnqueueReadBuffer(_vira_gpu.queue, _vira_gpu.cl_argmax_idxs, 1, 0,
                                            (size_t)num_groups * sizeof(int32_t),
                                            _vira_gpu.argmax_host_idxs, 0, NULL, NULL);
      }
    }
  }

  int64_t best_idx = -1;
  if (err == VIRA_CL_SUCCESS) {
    float best_v = -1e30f;
    for (int32_t i = 0; i < num_groups; ++i) {
      int32_t idx = _vira_gpu.argmax_host_idxs[i];
      float v = _vira_gpu.argmax_host_vals[i];
      if (idx >= 0 && (best_idx < 0 || v > best_v || (v == best_v && idx < best_idx))) {
        best_v = v;
        best_idx = (int64_t)idx;
      }
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return best_idx;
}

// ---- CUDA Graph capture & replay for single-token (m == 1) dense decode ----
// Eliminates ~960 host kernel-launch round-trips per token across 64 layers (big win on
// high-SM GPUs like A100/H100/4090). Uses only CUDA Driver API symbols loaded via dlsym
// (no CUDA toolkit required). Set VIRA_GPU_GRAPH=0 to disable.
static inline int vira_gpu_decode_graph_try_replay(int64_t key, const float *x_in, int32_t x_elems,
                                                   int32_t pos, float *logits_out, int32_t logits_elems) {
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      !_vira_gpu.cu_graph_ready || x_in == NULL || logits_out == NULL || x_elems <= 0 || logits_elems <= 0) {
    return 0;
  }
  const size_t x_bytes = (size_t)x_elems * sizeof(float);
  const size_t y_bytes = (size_t)logits_elems * sizeof(float);
  pthread_mutex_lock(&_vira_gpu.lock);
  if (_vira_gpu.cu_graph_exec == NULL || _vira_gpu.cu_graph_key != (uint64_t)key ||
      _vira_gpu.cu_graph_in_buf == 0 || _vira_gpu.cu_graph_out_buf == 0 ||
      _vira_gpu.cu_graph_in_bytes != x_bytes || _vira_gpu.cu_graph_out_bytes != y_bytes ||
      !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  bool ok =
      (_vira_gpu.cuMemcpyHtoDAsync(_vira_gpu.cu_graph_in_buf, x_in, x_bytes, _vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS) &&
      (_vira_gpu.cuMemcpyHtoDAsync(_vira_gpu.cu_graph_pos, &pos, sizeof(int32_t), _vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS) &&
      (_vira_gpu.cuGraphLaunch(_vira_gpu.cu_graph_exec, _vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS) &&
      (_vira_gpu.cuMemcpyDtoHAsync(logits_out, _vira_gpu.cu_graph_out_buf, y_bytes, _vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS) &&
      (_vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS);
  if (!ok) {
    _vira_gpu_graph_invalidate_locked();
    _vira_gpu.cu_graph_failed_key = (uint64_t)key;
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok ? 1 : 0;
}

static inline int vira_gpu_decode_graph_begin(int64_t key, const float *x_in, int32_t x_elems, int32_t pos) {
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      !_vira_gpu.cu_graph_ready || x_in == NULL || x_elems <= 0) {
    return 0;
  }
  const size_t x_bytes = (size_t)x_elems * sizeof(float);
  pthread_mutex_lock(&_vira_gpu.lock);
  if (_vira_gpu.cu_graph_failed_key == (uint64_t)key || _vira_gpu.cu_graph_capturing ||
      !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  // Token 0 warms up all weights, KV cache entries, and activation slots eagerly so
  // token 1 can capture with zero cuMemAlloc calls.
  if (_vira_gpu.cu_graph_warmup_key != (uint64_t)key) {
    _vira_gpu.cu_graph_warmup_key = (uint64_t)key;
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  // Upload input embedding and pos BEFORE starting capture so the graph itself has fixed
  // device pointers and no host-dependent uploads.
  vira_cl_int err = 0;
  bool hit = false;
  _vira_gpu_act_entry *xs = _vira_gpu_get_or_upload_activation_locked(
      x_in, x_bytes, false, &hit, NULL, NULL, 0, 0, NULL, &err);
  if (err != VIRA_CL_SUCCESS || xs == NULL || xs->cu_buf == 0 ||
      _vira_gpu.cuMemcpyHtoDAsync(_vira_gpu.cu_graph_pos, &pos, sizeof(int32_t), _vira_gpu.cu_stream) != VIRA_CUDA_SUCCESS) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 2
  if (_vira_gpu.cuStreamBeginCapture(_vira_gpu.cu_stream, 2) != VIRA_CUDA_SUCCESS) {
    _vira_gpu.cu_graph_failed_key = (uint64_t)key;
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  _vira_gpu.cu_graph_in_buf = xs->cu_buf;
  _vira_gpu.cu_graph_in_bytes = x_bytes;
  _vira_gpu.cu_graph_capturing = true;
  _vira_gpu.cu_graph_aborted = false;
  pthread_mutex_unlock(&_vira_gpu.lock);
  return 1;
}

static inline int vira_gpu_decode_graph_end(int64_t key, float *logits_out, int32_t logits_elems) {
  if (!_vira_gpu.available || _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA) return 0;
  const size_t y_bytes = (size_t)logits_elems * sizeof(float);
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu.cu_graph_capturing) {
    if (_vira_gpu.cu_graph_aborted) {
      _vira_gpu.cu_graph_aborted = false;
      _vira_gpu.cu_graph_failed_key = (uint64_t)key;
    }
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  _vira_gpu.cu_graph_capturing = false;
  vira_cu_graph graph = NULL;
  bool ok = (_vira_gpu.cuStreamEndCapture(_vira_gpu.cu_stream, &graph) == VIRA_CUDA_SUCCESS && graph != NULL &&
             !_vira_gpu.cu_graph_aborted);
  _vira_gpu_act_entry *ys = (ok && logits_out != NULL) ? _vira_gpu_act_hash_find_locked(logits_out) : NULL;
  if (ok && ys != NULL && ys->cu_buf != 0 && ys->bytes == y_bytes) {
    vira_cu_graph_exec exec = NULL;
    vira_cu_result ir = _vira_gpu.cuGraphInstantiateWithFlags != NULL
                            ? _vira_gpu.cuGraphInstantiateWithFlags(&exec, graph, 0ULL)
                            : _vira_gpu.cuGraphInstantiate(&exec, graph, NULL, NULL, 0);
    _vira_gpu.cuGraphDestroy(graph);
    graph = NULL;
    if (ir == VIRA_CUDA_SUCCESS && exec != NULL) {
      // Execute the newly captured graph once for the current token and copy logits back.
      if (_vira_gpu.cuGraphLaunch(exec, _vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS &&
          _vira_gpu.cuMemcpyDtoHAsync(logits_out, ys->cu_buf, y_bytes, _vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS &&
          _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream) == VIRA_CUDA_SUCCESS) {
        _vira_gpu_clear_act_dirty_locked(ys);
        if (_vira_gpu.cu_graph_exec != NULL) _vira_gpu.cuGraphExecDestroy(_vira_gpu.cu_graph_exec);
        _vira_gpu.cu_graph_exec = exec;
        _vira_gpu.cu_graph_key = (uint64_t)key;
        _vira_gpu.cu_graph_out_buf = ys->cu_buf;
        _vira_gpu.cu_graph_out_bytes = y_bytes;
        if (_vira_gpu_debug()) {
          fprintf(stderr, "vira gpu: captured CUDA decode graph (in=%zu B, out=%zu B)\n",
                  _vira_gpu.cu_graph_in_bytes, _vira_gpu.cu_graph_out_bytes);
        }
        pthread_mutex_unlock(&_vira_gpu.lock);
        return 1;
      }
      _vira_gpu.cuGraphExecDestroy(exec);
    }
  }
  if (graph != NULL && _vira_gpu.cuGraphDestroy != NULL) _vira_gpu.cuGraphDestroy(graph);
  _vira_gpu.cu_graph_failed_key = (uint64_t)key;
  if (_vira_gpu_debug()) {
    fprintf(stderr, "vira gpu: CUDA decode graph capture aborted/unsupported; falling back to eager\n");
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return 0;
}

static inline int vira_gpu_relu_sqr(float *x, int n) {
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA || _vira_gpu.cu_k_relu_sqr == NULL ||
      x == NULL || n <= 0) {
    return 0;
  }
  const size_t bytes = (size_t)n * sizeof(float);
  pthread_mutex_lock(&_vira_gpu.lock);
  vira_cl_int err = 0;
  bool hit = false;
  _vira_gpu_act_entry *xs = NULL;
  if (_vira_gpu_cuda_ensure_ctx_locked()) {
    xs = _vira_gpu_get_or_upload_activation_locked(x, bytes, false, &hit, NULL, NULL, 0, 0, NULL, &err);
  }
  if (err == VIRA_CL_SUCCESS && xs != NULL && xs->cu_buf != 0) {
    int32_t nn = (int32_t)n;
    void *args[] = {&xs->cu_buf, &nn};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_relu_sqr, (unsigned int)(((size_t)n + 255u) / 256u), 1, 1,
                                 256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS) {
      _vira_gpu_mark_act_dirty_locked(xs, x);
      pthread_mutex_unlock(&_vira_gpu.lock);
      return 1;
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return 0;
}

static inline int vira_gpu_mamba2_step(float *out, const float *zxBCdt, const float *conv_w,
                                       const float *conv_b, int has_conv_b, const float *dt_b,
                                       const float *ssm_a, const float *ssm_d, const float *ssm_norm,
                                       int has_norm, float *conv_state, float *ssm_state,
                                       int M, int start_pos, int d_inner, int d_state, int d_conv,
                                       int n_head, int n_group, float eps) {
  const char *env_m2 = getenv("VIRA_GPU_MAMBA2");
  if (env_m2 != NULL && strcmp(env_m2, "0") == 0) return 0;
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_k_mamba2_conv == NULL || _vira_gpu.cu_k_mamba2_ssm == NULL ||
      _vira_gpu.cu_k_mamba2_norm == NULL ||
      out == NULL || zxBCdt == NULL || conv_w == NULL || dt_b == NULL || ssm_a == NULL ||
      ssm_d == NULL || conv_state == NULL || ssm_state == NULL || M <= 0 ||
      d_conv < 1 || d_conv > 8 || d_state < 1 || d_state > 256 ||
      d_inner <= 0 || n_head <= 0 || n_group <= 0 ||
      (d_inner % n_head) != 0 || (d_inner % n_group) != 0 || (n_head % n_group) != 0) {
    return 0;
  }
  const int d_conv_ch = d_inner + 2 * n_group * d_state;
  const int d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
  const int hist_len = d_conv > 1 ? (d_conv - 1) : 1;
  const size_t zx_bytes = (size_t)M * (size_t)d_in_proj * sizeof(float);
  const size_t out_bytes = (size_t)M * (size_t)d_inner * sizeof(float);
  const size_t cs_bytes = (size_t)hist_len * (size_t)d_conv_ch * sizeof(float);
  const size_t ss_bytes = (size_t)d_inner * (size_t)d_state * sizeof(float);
  const size_t xbc_bytes = (size_t)M * (size_t)d_conv_ch * sizeof(float);

  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  if (_vira_gpu.cu_m2_scratch_cap < xbc_bytes) {
    if (_vira_gpu.cu_m2_scratch != 0 && _vira_gpu.cuMemFree) {
      _vira_gpu.cuMemFree(_vira_gpu.cu_m2_scratch);
      _vira_gpu.cu_m2_scratch = 0;
      _vira_gpu.cu_m2_scratch_cap = 0;
    }
    if (_vira_gpu.cuMemAlloc(&_vira_gpu.cu_m2_scratch, xbc_bytes) != VIRA_CUDA_SUCCESS ||
        _vira_gpu.cu_m2_scratch == 0) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      return 0;
    }
    _vira_gpu.cu_m2_scratch_cap = xbc_bytes;
  }

  vira_cl_int err = 0;
  _vira_gpu_wfmt fmt = VIRA_WFMT_F32;
  _vira_gpu_cache_entry *w_cw = _vira_gpu_get_or_upload_weight_locked(conv_w, (size_t)d_conv_ch * (size_t)d_conv, false, false, &fmt, &err);
  _vira_gpu_cache_entry *w_cb = (err == VIRA_CL_SUCCESS && has_conv_b && conv_b != NULL)
      ? _vira_gpu_get_or_upload_weight_locked(conv_b, (size_t)d_conv_ch, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_dt = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(dt_b, (size_t)n_head, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_a = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(ssm_a, (size_t)n_head, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_d = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(ssm_d, (size_t)n_head, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_sn = (err == VIRA_CL_SUCCESS && has_norm && ssm_norm != NULL)
      ? _vira_gpu_get_or_upload_weight_locked(ssm_norm, (size_t)d_inner, false, false, &fmt, &err) : NULL;
  if (err != VIRA_CL_SUCCESS || !w_cw || !w_dt || !w_a || !w_d ||
      (has_conv_b && !w_cb) || (has_norm && !w_sn)) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  bool hit = false;
  _vira_gpu_act_entry *s_zx = _vira_gpu_get_or_upload_activation_locked(zxBCdt, zx_bytes, false, &hit, NULL, NULL, 0, 0, NULL, &err);
  _vira_gpu_act_entry *s_cs = (err == VIRA_CL_SUCCESS && s_zx)
      ? _vira_gpu_get_or_upload_activation_locked(conv_state, cs_bytes, true, &hit, s_zx->dev_buf, NULL, s_zx->cu_buf, 0, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_ss = (err == VIRA_CL_SUCCESS && s_cs)
      ? _vira_gpu_get_or_upload_activation_locked(ssm_state, ss_bytes, true, &hit, s_zx->dev_buf, s_cs->dev_buf, s_zx->cu_buf, s_cs->cu_buf, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_out = NULL;
  if (err == VIRA_CL_SUCCESS && s_ss) {
    s_out = _vira_gpu_act_hash_find_locked(out);
    if (s_out == NULL || s_out->bytes != out_bytes || s_out->cu_buf == 0) {
      s_out = _vira_gpu_alloc_activation_slot_locked(out_bytes, s_zx->dev_buf, s_cs->dev_buf, s_ss->dev_buf,
                                                     s_zx->cu_buf, s_cs->cu_buf, s_ss->cu_buf, NULL, NULL, &err);
      if (err == VIRA_CL_SUCCESS && s_out != NULL) {
        _vira_gpu_act_bind_locked(s_out, out, out_bytes, s_out->epoch, s_out->last_used, false);
      }
    }
  }
  if (err != VIRA_CL_SUCCESS || !s_zx || !s_cs || !s_ss || !s_out) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  vira_cu_deviceptr cb_ptr = w_cb ? w_cb->cu_buf : w_cw->cu_buf;
  int32_t m32 = M, sp32 = start_pos, di32 = d_inner, ds32 = d_state, dc32 = d_conv;
  int32_t nh32 = n_head, ng32 = n_group, dch32 = d_conv_ch, dip32 = d_in_proj, hcb32 = has_conv_b ? 1 : 0;
  float eps32 = eps;

  void *c_args[] = {&s_zx->cu_buf, &w_cw->cu_buf, &cb_ptr, &hcb32, &s_cs->cu_buf, &_vira_gpu.cu_m2_scratch,
                    &m32, &sp32, &di32, &dch32, &dip32, &dc32};
  bool ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mamba2_conv,
                                      (unsigned int)(((size_t)d_conv_ch + 255u) / 256u), 1, 1,
                                      256, 1, 1, 0, _vira_gpu.cu_stream, c_args, NULL) == VIRA_CUDA_SUCCESS);
  if (ok) {
    void *s_args[] = {&s_zx->cu_buf, &_vira_gpu.cu_m2_scratch, &w_dt->cu_buf, &w_a->cu_buf, &w_d->cu_buf,
                      &s_ss->cu_buf, &s_out->cu_buf, &m32, &sp32, &di32, &ds32, &nh32, &ng32, &dch32, &dip32};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mamba2_ssm,
                                   (unsigned int)(((size_t)d_inner + 3u) / 4u), 1, 1,
                                   128, 1, 1, 0, _vira_gpu.cu_stream, s_args, NULL) == VIRA_CUDA_SUCCESS);
  }
  if (ok && has_norm) {
    void *n_args[] = {&s_out->cu_buf, &w_sn->cu_buf, &di32, &ng32, &eps32};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mamba2_norm,
                                   (unsigned int)n_group, (unsigned int)M, 1,
                                   256, 1, 1, 0, _vira_gpu.cu_stream, n_args, NULL) == VIRA_CUDA_SUCCESS);
  }
  if (ok) {
    _vira_gpu_mark_act_dirty_locked(s_cs, conv_state);
    _vira_gpu_mark_act_dirty_locked(s_ss, ssm_state);
    _vira_gpu_mark_act_dirty_locked(s_out, out);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok ? 1 : 0;
}

static inline int vira_gpu_mla_attention(float *out, const float *q, const float *kvpe,
                                         const float *kv_norm_w, float *cache,
                                         const float *wkb, const float *wvb,
                                         int M, int pos0, int ctx_rows, int nh,
                                         int nope, int rope, int kv_lora, int hdv, float eps,
                                         float base, float fscale, float ext, float attn_factor,
                                         float bf, float bsl, int ctx_orig, float scale,
                                         const float *mask, int has_mask) {
  const char *env_mla = getenv("VIRA_GPU_MLA");
  if (env_mla != NULL && strcmp(env_mla, "0") == 0) return 0;
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_k_mla_kv_store == NULL || _vira_gpu.cu_k_mla_q_split == NULL ||
      _vira_gpu.cu_k_mla_proj_f32 == NULL || _vira_gpu.cu_k_mla_attn == NULL ||
      _vira_gpu.cu_k_mla_hmd_to_mhd == NULL ||
      out == NULL || q == NULL || kvpe == NULL || kv_norm_w == NULL || cache == NULL ||
      wkb == NULL || wvb == NULL || M <= 0 || nh <= 0 || ctx_rows <= 0 ||
      kv_lora <= 0 || kv_lora > 1024 || rope <= 0 || rope > 256 || (rope & 1) != 0) {
    return 0;
  }
  const int stride = kv_lora + rope;
  const int qd = nope + rope;
  const int P = nh * M;
  const size_t q_bytes = (size_t)M * (size_t)nh * (size_t)qd * sizeof(float);
  const size_t kvpe_bytes = (size_t)M * (size_t)stride * sizeof(float);
  const size_t cache_bytes = (size_t)ctx_rows * (size_t)stride * sizeof(float);
  const size_t out_bytes = (size_t)M * (size_t)nh * (size_t)hdv * sizeof(float);
  const size_t mask_bytes = has_mask ? (size_t)M * (size_t)(pos0 + M) * sizeof(float) : 0;

  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  vira_cl_int err = 0;
  _vira_gpu_wfmt fmt_nw = VIRA_WFMT_F32, fmt_kb = VIRA_WFMT_F32, fmt_vb = VIRA_WFMT_F32;
  _vira_gpu_cache_entry *w_nw = _vira_gpu_get_or_upload_weight_locked(kv_norm_w, (size_t)kv_lora, false, false, &fmt_nw, &err);
  _vira_gpu_cache_entry *w_kb = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(wkb, (size_t)nh * (size_t)kv_lora * (size_t)nope, false, true, &fmt_kb, &err) : NULL;
  _vira_gpu_cache_entry *w_vb = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(wvb, (size_t)nh * (size_t)hdv * (size_t)kv_lora, false, true, &fmt_vb, &err) : NULL;
  if (err != VIRA_CL_SUCCESS || !w_nw || !w_kb || !w_vb) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  const size_t rkb = (fmt_kb == VIRA_WFMT_F32) ? 0 : _vira_gpu_wfmt_row_bytes(fmt_kb, nope);
  const size_t rvb = (fmt_vb == VIRA_WFMT_F32) ? 0 : _vira_gpu_wfmt_row_bytes(fmt_vb, kv_lora);
  if ((fmt_kb != VIRA_WFMT_F32 && (rkb == 0 || (nope & 31) != 0)) ||
      (fmt_vb != VIRA_WFMT_F32 && (rvb == 0 || (kv_lora & 31) != 0))) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  // Scratch layout: ids [P] | qn [P, nope] | qpe [P, rope] | qa [P, kv_lora] | ctx [P, kv_lora] | otmp [P, hdv] | q8
  const size_t a = 256;
  const size_t s_ids = (size_t)P * sizeof(int32_t);
  const size_t s_qn  = (size_t)P * (size_t)nope * sizeof(float);
  const size_t s_qpe = (size_t)P * (size_t)rope * sizeof(float);
  const size_t s_qa  = (size_t)P * (size_t)kv_lora * sizeof(float);
  const size_t s_ctx = (size_t)P * (size_t)kv_lora * sizeof(float);
  const size_t s_ot  = (size_t)P * (size_t)hdv * sizeof(float);
  const int max_qk = nope > kv_lora ? nope : kv_lora;
  const size_t s_q8  = (size_t)P * (size_t)((max_qk + 31) / 32) * 40u;
  const size_t o_ids = 0;
  const size_t o_qn  = (o_ids + s_ids + a - 1) / a * a;
  const size_t o_qpe = (o_qn  + s_qn  + a - 1) / a * a;
  const size_t o_qa  = (o_qpe + s_qpe + a - 1) / a * a;
  const size_t o_ctx = (o_qa  + s_qa  + a - 1) / a * a;
  const size_t o_ot  = (o_ctx + s_ctx + a - 1) / a * a;
  const size_t o_q8  = (o_ot  + s_ot  + a - 1) / a * a;
  const size_t total = o_q8 + s_q8;
  if (_vira_gpu.cu_mla_scratch_cap < total) {
    if (_vira_gpu.cu_mla_scratch != 0 && _vira_gpu.cuMemFree) {
      _vira_gpu.cuMemFree(_vira_gpu.cu_mla_scratch);
      _vira_gpu.cu_mla_scratch = 0;
      _vira_gpu.cu_mla_scratch_cap = 0;
    }
    if (_vira_gpu.cuMemAlloc(&_vira_gpu.cu_mla_scratch, total) != VIRA_CUDA_SUCCESS ||
        _vira_gpu.cu_mla_scratch == 0) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      return 0;
    }
    _vira_gpu.cu_mla_scratch_cap = total;
  }

  bool hit = false;
  _vira_gpu_act_entry *s_q = _vira_gpu_get_or_upload_activation_locked(q, q_bytes, false, &hit, NULL, NULL, 0, 0, NULL, &err);
  _vira_gpu_act_entry *s_kv = (err == VIRA_CL_SUCCESS && s_q)
      ? _vira_gpu_get_or_upload_activation_locked(kvpe, kvpe_bytes, false, &hit, s_q->dev_buf, NULL, s_q->cu_buf, 0, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_cache = (err == VIRA_CL_SUCCESS && s_kv)
      ? _vira_gpu_get_or_upload_activation_locked(cache, cache_bytes, true, &hit, s_q->dev_buf, s_kv->dev_buf, s_q->cu_buf, s_kv->cu_buf, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_mask = (err == VIRA_CL_SUCCESS && s_cache && has_mask && mask != NULL)
      ? _vira_gpu_get_or_upload_activation_locked(mask, mask_bytes, false, &hit, s_cache->dev_buf, s_q->dev_buf, s_cache->cu_buf, s_q->cu_buf, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_out = NULL;
  if (err == VIRA_CL_SUCCESS && s_cache && (!has_mask || s_mask != NULL)) {
    s_out = _vira_gpu_act_hash_find_locked(out);
    if (s_out == NULL || s_out->bytes != out_bytes || s_out->cu_buf == 0) {
      s_out = _vira_gpu_alloc_activation_slot_locked(out_bytes, s_q->dev_buf, s_kv->dev_buf, s_cache->dev_buf,
                                                     s_q->cu_buf, s_kv->cu_buf, s_cache->cu_buf, NULL, NULL, &err);
      if (err == VIRA_CL_SUCCESS && s_out != NULL) {
        _vira_gpu_act_bind_locked(s_out, out, out_bytes, s_out->epoch, s_out->last_used, false);
      }
    }
  }
  if (err != VIRA_CL_SUCCESS || !s_q || !s_kv || !s_cache || !s_out || (has_mask && !s_mask)) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  const vira_cu_deviceptr b = _vira_gpu.cu_mla_scratch;
  bool ok = true;
  if (fmt_kb != VIRA_WFMT_F32 || fmt_vb != VIRA_WFMT_F32) {
    int32_t *h_ids = (int32_t *)malloc(s_ids);
    if (!h_ids) { pthread_mutex_unlock(&_vira_gpu.lock); return 0; }
    for (int h = 0; h < nh; h++)
      for (int t = 0; t < M; t++) h_ids[h * M + t] = h;
    ok = (_vira_gpu.cuMemcpyHtoD(b + o_ids, h_ids, s_ids) == VIRA_CUDA_SUCCESS);
    free(h_ids);
  }

  // YaRN correction dimensions
  float corr0 = 0.0f, corr1 = (float)(rope - 1);
  if (ext != 0.0f && ctx_orig > 0 && base > 1.0f) {
    const float pi2 = 6.28318530717958647692f;
    float st = floorf((float)rope * logf((float)ctx_orig / (bf * pi2)) / (2.0f * logf(base)));
    float en = ceilf((float)rope * logf((float)ctx_orig / (bsl * pi2)) / (2.0f * logf(base)));
    corr0 = st > 0.0f ? st : 0.0f;
    corr1 = en < (float)(rope - 1) ? en : (float)(rope - 1);
  }

  int32_t m32 = M, pos32 = pos0, nh32 = nh, nope32 = nope, rope32 = rope, kvl32 = kv_lora, hdv32 = hdv;
  int32_t hm32 = has_mask ? 1 : 0, tm0 = 0, tm1 = 1;
  float eps32 = eps, base32 = base, fsc32 = fscale, ext32 = ext, af32 = attn_factor, sc32 = scale;
  vira_cu_deviceptr p_qn = b + o_qn, p_qpe = b + o_qpe, p_qa = b + o_qa, p_ctx = b + o_ctx;
  vira_cu_deviceptr p_ot = b + o_ot, p_mask = s_mask ? s_mask->cu_buf : s_cache->cu_buf;

  // 1. Cache RMSNorm + YaRN RoPE
  if (ok) {
    void *a1[] = {&s_kv->cu_buf, &w_nw->cu_buf, &s_cache->cu_buf, &pos32, &kvl32, &rope32, &eps32,
                  &base32, &fsc32, &ext32, &af32, &corr0, &corr1};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_kv_store, (unsigned int)M, 1, 1,
                                   256, 1, 1, 0, _vira_gpu.cu_stream, a1, NULL) == VIRA_CUDA_SUCCESS);
  }
  // 2. Q split + YaRN RoPE
  if (ok) {
    void *a2[] = {&s_q->cu_buf, &p_qn, &p_qpe, &m32, &nh32, &nope32, &rope32, &pos32,
                  &base32, &fsc32, &ext32, &af32, &corr0, &corr1};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_q_split, (unsigned int)nh, (unsigned int)M, 1,
                                   128, 1, 1, 0, _vira_gpu.cu_stream, a2, NULL) == VIRA_CUDA_SUCCESS);
  }
  // 3. Q absorb: qn [nh, M, nope] * wkb [nh, kv_lora, nope]^T -> qa [nh, M, kv_lora]
  if (ok) {
    if (fmt_kb == VIRA_WFMT_F32) {
      void *a3[] = {&p_qn, &w_kb->cu_buf, &p_qa, &m32, &nh32, &nope32, &kvl32, &tm0};
      ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_proj_f32,
                                     (unsigned int)(((size_t)kv_lora + 3u) / 4u), (unsigned int)P, 1,
                                     128, 1, 1, 0, _vira_gpu.cu_stream, a3, NULL) == VIRA_CUDA_SUCCESS);
    } else {
      ok = _vira_gpu_quantize_q8_1_launch_locked(p_qn, b + o_q8, P, nope) &&
           _vira_gpu_mmvq_id_launch_locked(fmt_kb, b + o_q8, w_kb->cu_buf, p_qa, P, nope, kv_lora,
                                           b + o_ids, 0, (long long)((size_t)kv_lora * rkb));
    }
  }
  // 4. Online-softmax latent attention -> ctx [nh, M, kv_lora]
  if (ok) {
    void *a4[] = {&p_qa, &p_qpe, &s_cache->cu_buf, &p_mask, &hm32, &p_ctx,
                  &m32, &pos32, &nh32, &kvl32, &rope32, &sc32};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_attn, (unsigned int)nh, (unsigned int)M, 1,
                                   256, 1, 1, 0, _vira_gpu.cu_stream, a4, NULL) == VIRA_CUDA_SUCCESS);
  }
  // 5. Value up-projection: ctx [nh, M, kv_lora] * wvb [nh, hdv, kv_lora]^T -> out [M, nh, hdv]
  if (ok) {
    if (fmt_vb == VIRA_WFMT_F32) {
      void *a5[] = {&p_ctx, &w_vb->cu_buf, &s_out->cu_buf, &m32, &nh32, &kvl32, &hdv32, &tm1};
      ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_proj_f32,
                                     (unsigned int)(((size_t)hdv + 3u) / 4u), (unsigned int)P, 1,
                                     128, 1, 1, 0, _vira_gpu.cu_stream, a5, NULL) == VIRA_CUDA_SUCCESS);
    } else {
      vira_cu_deviceptr dst_vb = (M == 1) ? s_out->cu_buf : p_ot;
      ok = _vira_gpu_quantize_q8_1_launch_locked(p_ctx, b + o_q8, P, kv_lora) &&
           _vira_gpu_mmvq_id_launch_locked(fmt_vb, b + o_q8, w_vb->cu_buf, dst_vb, P, kv_lora, hdv,
                                           b + o_ids, 0, (long long)((size_t)hdv * rvb));
      if (ok && M > 1) {
        void *a6[] = {&p_ot, &s_out->cu_buf, &m32, &nh32, &hdv32};
        ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_hmd_to_mhd,
                                       (unsigned int)(((size_t)P * (size_t)hdv + 255u) / 256u), 1, 1,
                                       256, 1, 1, 0, _vira_gpu.cu_stream, a6, NULL) == VIRA_CUDA_SUCCESS);
      }
    }
  }
  if (ok) {
    _vira_gpu_mark_act_dirty_locked(s_cache, cache);
    _vira_gpu_mark_act_dirty_locked(s_out, out);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok ? 1 : 0;
}

// ============================================================================
// PagedAttention & Ragged Continuous Batching GPU Entry Points (T-140 / T-143)
// ============================================================================

static inline bool _vira_gpu_paged_scratch_locked(size_t need) {
  if (need <= _vira_gpu.cu_paged_scratch_cap) return true;
  size_t cap = need < 65536u ? 65536u : (need + need / 2u);
  cap = (cap + 255u) & ~(size_t)255u;
  if (_vira_gpu.cu_paged_scratch != 0) {
    _vira_gpu.cuMemFree(_vira_gpu.cu_paged_scratch);
    __atomic_sub_fetch(&_vira_gpu.allocated_bytes, (int64_t)_vira_gpu.cu_paged_scratch_cap, __ATOMIC_RELAXED);
    _vira_gpu.cu_paged_scratch = 0;
    _vira_gpu.cu_paged_scratch_cap = 0;
  }
  vira_cu_deviceptr buf = 0;
  if (_vira_gpu.cuMemAlloc(&buf, cap) != VIRA_CUDA_SUCCESS || buf == 0) return false;
  _vira_gpu.cu_paged_scratch = buf;
  _vira_gpu.cu_paged_scratch_cap = cap;
  __atomic_add_fetch(&_vira_gpu.allocated_bytes, (int64_t)cap, __ATOMIC_RELAXED);
  return true;
}

// Uploads ragged step metadata once per forward pass (shared across all transformer layers).
static inline int vira_gpu_paged_step_begin(const int32_t *positions, const int32_t *slot_map,
                                            const int32_t *q_seq_id, const int32_t *q_max_kv,
                                            const int32_t *block_tables, const int32_t *logit_rows,
                                            int32_t T, int32_t B, int32_t max_blocks, int32_t n_out) {
  if (!_vira_gpu.enabled || T <= 0 || B <= 0 || max_blocks <= 0) return 0;
  vira_gpu_init();
  if (!_vira_gpu.available || _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_k_paged_attn == NULL || _vira_gpu.cu_k_paged_rope_write == NULL) {
    return 0;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  const size_t s_pos = ((size_t)T * sizeof(int32_t) + 15u) & ~(size_t)15u;
  const size_t s_slot = s_pos;
  const size_t s_seq = s_pos;
  const size_t s_mkv = s_pos;
  const size_t s_bt = ((size_t)B * (size_t)max_blocks * sizeof(int32_t) + 15u) & ~(size_t)15u;
  const size_t s_rows = ((size_t)(n_out > 0 ? n_out : 1) * sizeof(int32_t) + 15u) & ~(size_t)15u;
  const size_t total = s_pos + s_slot + s_seq + s_mkv + s_bt + s_rows;
  if (!_vira_gpu_paged_scratch_locked(total)) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  _vira_gpu.cu_paged_off_pos = 0;
  _vira_gpu.cu_paged_off_slot = s_pos;
  _vira_gpu.cu_paged_off_seq = s_pos + s_slot;
  _vira_gpu.cu_paged_off_maxkv = s_pos + s_slot + s_seq;
  _vira_gpu.cu_paged_off_bt = s_pos + s_slot + s_seq + s_mkv;
  _vira_gpu.cu_paged_off_rows = s_pos + s_slot + s_seq + s_mkv + s_bt;
  _vira_gpu.cu_paged_T = T;
  _vira_gpu.cu_paged_B = B;
  _vira_gpu.cu_paged_max_blocks = max_blocks;

  uint8_t stack_stage[16384];
  uint8_t *stage = total <= sizeof(stack_stage) ? stack_stage : (uint8_t *)malloc(total);
  if (stage == NULL) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  memset(stage, 0, total);
  memcpy(stage + _vira_gpu.cu_paged_off_pos, positions, (size_t)T * sizeof(int32_t));
  memcpy(stage + _vira_gpu.cu_paged_off_slot, slot_map, (size_t)T * sizeof(int32_t));
  memcpy(stage + _vira_gpu.cu_paged_off_seq, q_seq_id, (size_t)T * sizeof(int32_t));
  memcpy(stage + _vira_gpu.cu_paged_off_maxkv, q_max_kv, (size_t)T * sizeof(int32_t));
  memcpy(stage + _vira_gpu.cu_paged_off_bt, block_tables, (size_t)B * (size_t)max_blocks * sizeof(int32_t));
  if (n_out > 0 && logit_rows != NULL) {
    memcpy(stage + _vira_gpu.cu_paged_off_rows, logit_rows, (size_t)n_out * sizeof(int32_t));
  }
  vira_cu_result rc = _vira_gpu.cuMemcpyHtoDAsync
                          ? _vira_gpu.cuMemcpyHtoDAsync(_vira_gpu.cu_paged_scratch, stage, total, _vira_gpu.cu_stream)
                          : _vira_gpu.cuMemcpyHtoD(_vira_gpu.cu_paged_scratch, stage, total);
  if (stage != stack_stage && _vira_gpu.cuMemcpyHtoDAsync && _vira_gpu.cuStreamSynchronize) {
    _vira_gpu.cuStreamSynchronize(_vira_gpu.cu_stream);
  }
  if (stage != stack_stage) free(stage);
  pthread_mutex_unlock(&_vira_gpu.lock);
  return rc == VIRA_CUDA_SUCCESS ? 1 : 0;
}

static inline int vira_gpu_paged_copy_block(const float *k_pool_host, const float *v_pool_host,
                                            int32_t dst_block, int32_t src_block,
                                            int32_t page_size, int32_t n_rows) {
  if (_vira_gpu_kv_n == 0 || n_rows <= 0 || dst_block == src_block ||
      __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) {
    return 0;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu_kv_entry *ek = _vira_gpu_kv_find_locked(k_pool_host);
  _vira_gpu_kv_entry *ev = (v_pool_host != NULL) ? _vira_gpu_kv_find_locked(v_pool_host) : NULL;
  int ok = 0;
  if (ek != NULL && _vira_gpu.cu_k_paged_copy_block != NULL && _vira_gpu_cuda_ensure_ctx_locked() &&
      _vira_gpu_kv_ready_locked(ek) &&
      (ev == NULL || (ek->cols == ev->cols && _vira_gpu_kv_ready_locked(ev)))) {
    int32_t kvd = ek->cols, ps = page_size, db = dst_block, sb = src_block, nr = n_rows;
    vira_cu_deviceptr v_dev = ev ? ev->dev : 0;
    long long n = (long long)nr * kvd;
    void *args[] = {&ek->dev, &v_dev, &db, &sb, &ps, &kvd, &nr};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_paged_copy_block, (unsigned int)((n + 255) / 256), 1, 1,
                                 256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS) {
      ek->state = 1;
      if (ev) ev->state = 1;
      ok = 1;
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok;
}

static inline int vira_gpu_paged_rope_and_write(float *q_heads, float *k_heads, float *v,
                                                float *k_pool, float *v_pool,
                                                int32_t T, int32_t n_heads, int32_t n_kv_heads,
                                                int32_t head_dim, int32_t n_rot, int32_t neox,
                                                float freq_base, float freq_scale) {
  if (_vira_gpu_kv_n == 0 || T <= 0 || __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) return 0;
  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu_kv_entry *ek = _vira_gpu_kv_find_locked(k_pool);
  _vira_gpu_kv_entry *ev = _vira_gpu_kv_find_locked(v_pool);
  if (ek == NULL || ev == NULL || ek->cols != n_kv_heads * head_dim || ev->cols != ek->cols ||
      _vira_gpu.cu_k_paged_rope_write == NULL || _vira_gpu.cu_paged_scratch == 0 ||
      _vira_gpu.cu_paged_T != T || !_vira_gpu_cuda_ensure_ctx_locked() ||
      !_vira_gpu_kv_ready_locked(ek) || ! _vira_gpu_kv_ready_locked(ev)) {
    if (ek) (void)_vira_gpu_kv_download_locked(ek);
    if (ev) (void)_vira_gpu_kv_download_locked(ev);
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  const size_t qb = (size_t)T * (size_t)n_heads * (size_t)head_dim * sizeof(float);
  const size_t kb = (size_t)T * (size_t)n_kv_heads * (size_t)head_dim * sizeof(float);
  vira_cl_int err = VIRA_CL_SUCCESS;
  bool hq = false, hk = false, hv = false;
  _vira_gpu_act_entry *sq = _vira_gpu_get_or_upload_activation_locked(q_heads, qb, false, &hq, NULL, NULL, 0, 0, NULL, &err);
  _vira_gpu_act_entry *sk = (err == VIRA_CL_SUCCESS && sq)
                                ? _vira_gpu_get_or_upload_activation_locked(k_heads, kb, false, &hk, NULL, NULL, sq->cu_buf, 0, NULL, &err)
                                : NULL;
  _vira_gpu_act_entry *sv = (err == VIRA_CL_SUCCESS && sk)
                                ? _vira_gpu_get_or_upload_activation_locked(v, kb, false, &hv, NULL, NULL, sq->cu_buf, sk->cu_buf, NULL, &err)
                                : NULL;
  int ok = 0;
  if (err == VIRA_CL_SUCCESS && sq && sk && sv) {
    vira_cu_deviceptr d_pos = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_pos;
    vira_cu_deviceptr d_slot = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_slot;
    void *args[] = {&sq->cu_buf, &sk->cu_buf, &sv->cu_buf, &ek->dev, &ev->dev, &d_pos, &d_slot,
                    &T, &n_heads, &n_kv_heads, &head_dim, &n_rot, &neox, &freq_base, &freq_scale};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_paged_rope_write, (unsigned int)T, 1, 1,
                                 256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS) {
      _vira_gpu_mark_act_dirty_locked(sq, q_heads);
      _vira_gpu_mark_act_dirty_locked(sk, k_heads);
      ek->state = 1;
      ev->state = 1;
      ok = 1;
    }
  }
  if (!ok) {
    (void)_vira_gpu_kv_download_locked(ek);
    (void)_vira_gpu_kv_download_locked(ev);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok;
}

static inline int vira_gpu_paged_attention(float *out, float *q_heads, float *k_pool, float *v_pool,
                                           float *sinks, int32_t has_sinks, int32_t T,
                                           int32_t n_heads, int32_t n_kv_heads, int32_t head_dim,
                                           int32_t page_size, float scale, int32_t window, float softcap) {
  if (_vira_gpu_kv_n == 0 || T <= 0 || head_dim <= 0 || head_dim > 256 ||
      __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) {
    return 0;
  }
  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu_kv_entry *ek = _vira_gpu_kv_find_locked(k_pool);
  _vira_gpu_kv_entry *ev = _vira_gpu_kv_find_locked(v_pool);
  if (ek == NULL || ev == NULL || ek->cols != n_kv_heads * head_dim || ev->cols != ek->cols ||
      _vira_gpu.cu_k_paged_attn == NULL || _vira_gpu.cu_paged_scratch == 0 ||
      _vira_gpu.cu_paged_T != T || !_vira_gpu_cuda_ensure_ctx_locked() ||
      !_vira_gpu_kv_ready_locked(ek) || !_vira_gpu_kv_ready_locked(ev)) {
    if (ek) (void)_vira_gpu_kv_download_locked(ek);
    if (ev) (void)_vira_gpu_kv_download_locked(ev);
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  const size_t qb = (size_t)T * (size_t)n_heads * (size_t)head_dim * sizeof(float);
  vira_cl_int err = VIRA_CL_SUCCESS;
  bool hq = false, hs = false;
  _vira_gpu_act_entry *sq = _vira_gpu_get_or_upload_activation_locked(q_heads, qb, false, &hq, NULL, NULL, 0, 0, NULL, &err);
  _vira_gpu_act_entry *ss = (has_sinks && sinks != NULL && err == VIRA_CL_SUCCESS && sq)
                                ? _vira_gpu_get_or_upload_activation_locked(sinks, (size_t)n_heads * sizeof(float), true, &hs,
                                                                            NULL, NULL, sq->cu_buf, 0, NULL, &err)
                                : NULL;
  _vira_gpu_act_entry *so = (err == VIRA_CL_SUCCESS && sq)
                                ? _vira_gpu_alloc_activation_slot_locked(qb, NULL, NULL, NULL, sq->cu_buf,
                                                                         ss ? ss->cu_buf : 0, 0, NULL, NULL, &err)
                                : NULL;
  int ok = 0;
  if (err == VIRA_CL_SUCCESS && sq && so && (!has_sinks || ss != NULL)) {
    vira_cu_deviceptr d_seq = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_seq;
    vira_cu_deviceptr d_mkv = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_maxkv;
    vira_cu_deviceptr d_bt = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_bt;
    vira_cu_deviceptr d_sinks = ss ? ss->cu_buf : 0;
    int32_t kv_mul = n_heads / n_kv_heads;
    int32_t kv_dim = n_kv_heads * head_dim;
    int32_t max_blk = _vira_gpu.cu_paged_max_blocks;
    void *args[] = {&sq->cu_buf, &ek->dev, &ev->dev, &so->cu_buf, &d_seq, &d_mkv, &d_bt, &d_sinks,
                    &n_heads, &kv_mul, &head_dim, &kv_dim, &T, &max_blk, &page_size,
                    &scale, &window, &softcap, &has_sinks};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_paged_attn, (unsigned int)n_heads, (unsigned int)T, 1,
                                 256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS) {
      _vira_gpu_act_bind_locked(so, out, qb, so->epoch, so->last_used, false);
      _vira_gpu_mark_act_dirty_locked(so, out);
      ok = 1;
    } else {
      _vira_gpu_act_entry_reset(so);
    }
  }
  if (!ok) {
    (void)_vira_gpu_kv_download_locked(ek);
    (void)_vira_gpu_kv_download_locked(ev);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok;
}

static inline int vira_gpu_paged_gather_rows(float *dst, float *src, int32_t src_rows,
                                             int32_t n_out, int32_t cols) {
  if (n_out <= 0 || cols <= 0 || src_rows <= 0 || __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) return 0;
  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_k_paged_gather_rows == NULL || _vira_gpu.cu_paged_scratch == 0 ||
      !_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  const size_t sb = (size_t)src_rows * (size_t)cols * sizeof(float);
  const size_t db = (size_t)n_out * (size_t)cols * sizeof(float);
  vira_cl_int err = VIRA_CL_SUCCESS;
  bool hs = false;
  _vira_gpu_act_entry *ss = _vira_gpu_get_or_upload_activation_locked(src, sb, false, &hs, NULL, NULL, 0, 0, NULL, &err);
  _vira_gpu_act_entry *sd = (err == VIRA_CL_SUCCESS && ss)
                                ? _vira_gpu_alloc_activation_slot_locked(db, NULL, NULL, NULL, ss->cu_buf, 0, 0, NULL, NULL, &err)
                                : NULL;
  int ok = 0;
  if (err == VIRA_CL_SUCCESS && ss && sd) {
    vira_cu_deviceptr d_rows = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_rows;
    long long total = (long long)n_out * cols;
    void *args[] = {&ss->cu_buf, &sd->cu_buf, &d_rows, &n_out, &cols};
    if (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_paged_gather_rows, (unsigned int)((total + 255) / 256), 1, 1,
                                 256, 1, 1, 0, _vira_gpu.cu_stream, args, NULL) == VIRA_CUDA_SUCCESS) {
      _vira_gpu_act_bind_locked(sd, dst, db, sd->epoch, sd->last_used, false);
      _vira_gpu_mark_act_dirty_locked(sd, dst);
      ok = 1;
    } else {
      _vira_gpu_act_entry_reset(sd);
    }
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok;
}

// Ragged Paged Multi-Head Latent Attention (Phase 7.2b: T-144) over FP16 `cache_pool`
// [num_blocks * page_size, kv_lora + rope]. Reuses ragged device step indices uploaded by
// `vira_gpu_paged_step_begin` and batched per-head quantized/F32 projections `wkb` & `wvb`.
static inline int vira_gpu_paged_mla_attention(float *out, const float *q, const float *kvpe,
                                               const float *kv_norm_w, float *cache_pool,
                                               const float *wkb, const float *wvb,
                                               int32_t T, int32_t page_size, int32_t nh,
                                               int32_t nope, int32_t rope, int32_t kv_lora,
                                               int32_t hdv, float eps, float base, float fscale,
                                               float ext, float attn_factor, float bf, float bsl,
                                               int32_t ctx_orig, float scale,
                                               const float *mask, int32_t has_mask, int32_t mask_stride) {
  const char *env_mla = getenv("VIRA_GPU_MLA");
  if (env_mla != NULL && strcmp(env_mla, "0") == 0) return 0;
  if (_vira_gpu_kv_n == 0 || T <= 0 || nh <= 0 || kv_lora <= 0 || kv_lora > 1024 ||
      rope <= 0 || rope > 256 || (rope & 1) != 0 ||
      __atomic_load_n(&_vira_gpu.initialized, __ATOMIC_ACQUIRE) != 2) {
    return 0;
  }
  const int stride = kv_lora + rope;
  const int qd = nope + rope;
  const int P = nh * T;
  const size_t q_bytes = (size_t)T * (size_t)nh * (size_t)qd * sizeof(float);
  const size_t kvpe_bytes = (size_t)T * (size_t)stride * sizeof(float);
  const size_t out_bytes = (size_t)T * (size_t)nh * (size_t)hdv * sizeof(float);
  const size_t mask_bytes = (has_mask && mask_stride > 0) ? (size_t)T * (size_t)mask_stride * sizeof(float) : 0;

  pthread_mutex_lock(&_vira_gpu.lock);
  _vira_gpu_kv_entry *ec = _vira_gpu_kv_find_locked(cache_pool);
  if (ec == NULL || ec->cols != stride || !_vira_gpu.available || !_vira_gpu.enabled ||
      _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_k_paged_mla_kv_store == NULL || _vira_gpu.cu_k_paged_mla_q_split == NULL ||
      _vira_gpu.cu_k_paged_mla_attn == NULL || _vira_gpu.cu_k_mla_proj_f32 == NULL ||
      _vira_gpu.cu_k_mla_hmd_to_mhd == NULL || _vira_gpu.cu_paged_scratch == 0 ||
      _vira_gpu.cu_paged_T != T || !_vira_gpu_cuda_ensure_ctx_locked() ||
      !_vira_gpu_kv_ready_locked(ec)) {
    if (ec) (void)_vira_gpu_kv_download_locked(ec);
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  vira_cl_int err = 0;
  _vira_gpu_wfmt fmt_nw = VIRA_WFMT_F32, fmt_kb = VIRA_WFMT_F32, fmt_vb = VIRA_WFMT_F32;
  _vira_gpu_cache_entry *w_nw = _vira_gpu_get_or_upload_weight_locked(kv_norm_w, (size_t)kv_lora, false, false, &fmt_nw, &err);
  _vira_gpu_cache_entry *w_kb = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(wkb, (size_t)nh * (size_t)kv_lora * (size_t)nope, false, true, &fmt_kb, &err) : NULL;
  _vira_gpu_cache_entry *w_vb = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(wvb, (size_t)nh * (size_t)hdv * (size_t)kv_lora, false, true, &fmt_vb, &err) : NULL;
  const size_t rkb = (fmt_kb == VIRA_WFMT_F32) ? 0 : _vira_gpu_wfmt_row_bytes(fmt_kb, nope);
  const size_t rvb = (fmt_vb == VIRA_WFMT_F32) ? 0 : _vira_gpu_wfmt_row_bytes(fmt_vb, kv_lora);
  if (err != VIRA_CL_SUCCESS || !w_nw || !w_kb || !w_vb ||
      (fmt_kb != VIRA_WFMT_F32 && (rkb == 0 || (nope & 31) != 0)) ||
      (fmt_vb != VIRA_WFMT_F32 && (rvb == 0 || (kv_lora & 31) != 0))) {
    (void)_vira_gpu_kv_download_locked(ec);
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  const size_t a = 256;
  const size_t s_ids = (size_t)P * sizeof(int32_t);
  const size_t s_qn  = (size_t)P * (size_t)nope * sizeof(float);
  const size_t s_qpe = (size_t)P * (size_t)rope * sizeof(float);
  const size_t s_qa  = (size_t)P * (size_t)kv_lora * sizeof(float);
  const size_t s_ctx = (size_t)P * (size_t)kv_lora * sizeof(float);
  const size_t s_ot  = (size_t)P * (size_t)hdv * sizeof(float);
  const int max_qk = nope > kv_lora ? nope : kv_lora;
  const size_t s_q8  = (size_t)P * (size_t)((max_qk + 31) / 32) * 40u;
  const size_t o_ids = 0;
  const size_t o_qn  = (o_ids + s_ids + a - 1) / a * a;
  const size_t o_qpe = (o_qn  + s_qn  + a - 1) / a * a;
  const size_t o_qa  = (o_qpe + s_qpe + a - 1) / a * a;
  const size_t o_ctx = (o_qa  + s_qa  + a - 1) / a * a;
  const size_t o_ot  = (o_ctx + s_ctx + a - 1) / a * a;
  const size_t o_q8  = (o_ot  + s_ot  + a - 1) / a * a;
  const size_t total = o_q8 + s_q8;
  if (_vira_gpu.cu_mla_scratch_cap < total) {
    if (_vira_gpu.cu_mla_scratch != 0 && _vira_gpu.cuMemFree) {
      _vira_gpu.cuMemFree(_vira_gpu.cu_mla_scratch);
      _vira_gpu.cu_mla_scratch = 0;
      _vira_gpu.cu_mla_scratch_cap = 0;
    }
    if (_vira_gpu.cuMemAlloc(&_vira_gpu.cu_mla_scratch, total) != VIRA_CUDA_SUCCESS ||
        _vira_gpu.cu_mla_scratch == 0) {
      (void)_vira_gpu_kv_download_locked(ec);
      pthread_mutex_unlock(&_vira_gpu.lock);
      return 0;
    }
    _vira_gpu.cu_mla_scratch_cap = total;
  }

  bool hit = false;
  _vira_gpu_act_entry *s_q = _vira_gpu_get_or_upload_activation_locked(q, q_bytes, false, &hit, NULL, NULL, 0, 0, NULL, &err);
  _vira_gpu_act_entry *s_kv = (err == VIRA_CL_SUCCESS && s_q)
      ? _vira_gpu_get_or_upload_activation_locked(kvpe, kvpe_bytes, false, &hit, s_q->dev_buf, NULL, s_q->cu_buf, 0, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_mask = (err == VIRA_CL_SUCCESS && s_kv && has_mask && mask != NULL && mask_bytes > 0)
      ? _vira_gpu_get_or_upload_activation_locked(mask, mask_bytes, false, &hit, s_q->dev_buf, s_kv->dev_buf, s_q->cu_buf, s_kv->cu_buf, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_out = NULL;
  if (err == VIRA_CL_SUCCESS && s_kv && (!has_mask || s_mask != NULL || mask_bytes == 0)) {
    s_out = _vira_gpu_act_hash_find_locked(out);
    if (s_out == NULL || s_out->bytes != out_bytes || s_out->cu_buf == 0) {
      s_out = _vira_gpu_alloc_activation_slot_locked(out_bytes, s_q->dev_buf, s_kv->dev_buf, NULL,
                                                     s_q->cu_buf, s_kv->cu_buf, s_mask ? s_mask->cu_buf : 0, NULL, NULL, &err);
      if (err == VIRA_CL_SUCCESS && s_out != NULL) {
        _vira_gpu_act_bind_locked(s_out, out, out_bytes, s_out->epoch, s_out->last_used, false);
      }
    }
  }
  if (err != VIRA_CL_SUCCESS || !s_q || !s_kv || !s_out || (has_mask && mask_bytes > 0 && !s_mask)) {
    (void)_vira_gpu_kv_download_locked(ec);
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  const vira_cu_deviceptr b = _vira_gpu.cu_mla_scratch;
  bool ok = true;
  if (fmt_kb != VIRA_WFMT_F32 || fmt_vb != VIRA_WFMT_F32) {
    int32_t *h_ids = (int32_t *)malloc(s_ids);
    if (!h_ids) {
      (void)_vira_gpu_kv_download_locked(ec);
      pthread_mutex_unlock(&_vira_gpu.lock);
      return 0;
    }
    for (int h = 0; h < nh; h++)
      for (int t = 0; t < T; t++) h_ids[h * T + t] = h;
    ok = (_vira_gpu.cuMemcpyHtoD(b + o_ids, h_ids, s_ids) == VIRA_CUDA_SUCCESS);
    free(h_ids);
  }

  float corr0 = 0.0f, corr1 = (float)(rope - 1);
  if (ext != 0.0f && ctx_orig > 0 && base > 1.0f) {
    const float pi2 = 6.28318530717958647692f;
    float st = floorf((float)rope * logf((float)ctx_orig / (bf * pi2)) / (2.0f * logf(base)));
    float en = ceilf((float)rope * logf((float)ctx_orig / (bsl * pi2)) / (2.0f * logf(base)));
    corr0 = st > 0.0f ? st : 0.0f;
    corr1 = en < (float)(rope - 1) ? en : (float)(rope - 1);
  }

  vira_cu_deviceptr d_pos = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_pos;
  vira_cu_deviceptr d_slot = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_slot;
  vira_cu_deviceptr d_seq = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_seq;
  vira_cu_deviceptr d_mkv = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_maxkv;
  vira_cu_deviceptr d_bt = _vira_gpu.cu_paged_scratch + _vira_gpu.cu_paged_off_bt;
  vira_cu_deviceptr p_qn = b + o_qn, p_qpe = b + o_qpe, p_qa = b + o_qa, p_ctx = b + o_ctx;
  vira_cu_deviceptr p_ot = b + o_ot, p_mask = s_mask ? s_mask->cu_buf : 0;
  int32_t max_blk = _vira_gpu.cu_paged_max_blocks, tm0 = 0, tm1 = 1;
  int32_t hm32 = (has_mask && s_mask != NULL) ? 1 : 0;

  if (ok) {
    void *a1[] = {&s_kv->cu_buf, &w_nw->cu_buf, &ec->dev, &d_pos, &d_slot, &T, &kv_lora, &rope,
                  &eps, &base, &fscale, &ext, &attn_factor, &corr0, &corr1};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_paged_mla_kv_store, (unsigned int)T, 1, 1,
                                   256, 1, 1, 0, _vira_gpu.cu_stream, a1, NULL) == VIRA_CUDA_SUCCESS);
  }
  if (ok) {
    void *a2[] = {&s_q->cu_buf, &p_qn, &p_qpe, &d_pos, &T, &nh, &nope, &rope,
                  &base, &fscale, &ext, &attn_factor, &corr0, &corr1};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_paged_mla_q_split, (unsigned int)nh, (unsigned int)T, 1,
                                   128, 1, 1, 0, _vira_gpu.cu_stream, a2, NULL) == VIRA_CUDA_SUCCESS);
  }
  if (ok) {
    if (fmt_kb == VIRA_WFMT_F32) {
      void *a3[] = {&p_qn, &w_kb->cu_buf, &p_qa, &T, &nh, &nope, &kv_lora, &tm0};
      ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_proj_f32,
                                     (unsigned int)(((size_t)kv_lora + 3u) / 4u), (unsigned int)P, 1,
                                     128, 1, 1, 0, _vira_gpu.cu_stream, a3, NULL) == VIRA_CUDA_SUCCESS);
    } else {
      ok = _vira_gpu_quantize_q8_1_launch_locked(p_qn, b + o_q8, P, nope) &&
           _vira_gpu_mmvq_id_launch_locked(fmt_kb, b + o_q8, w_kb->cu_buf, p_qa, P, nope, kv_lora,
                                           b + o_ids, 0, (long long)((size_t)kv_lora * rkb));
    }
  }
  if (ok) {
    void *a4[] = {&p_qa, &p_qpe, &ec->dev, &d_seq, &d_mkv, &d_bt, &p_mask, &hm32, &mask_stride,
                  &p_ctx, &T, &nh, &kv_lora, &rope, &max_blk, &page_size, &scale};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_paged_mla_attn, (unsigned int)nh, (unsigned int)T, 1,
                                   256, 1, 1, 0, _vira_gpu.cu_stream, a4, NULL) == VIRA_CUDA_SUCCESS);
  }
  if (ok) {
    if (fmt_vb == VIRA_WFMT_F32) {
      void *a5[] = {&p_ctx, &w_vb->cu_buf, &s_out->cu_buf, &T, &nh, &kv_lora, &hdv, &tm1};
      ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_proj_f32,
                                     (unsigned int)(((size_t)hdv + 3u) / 4u), (unsigned int)P, 1,
                                     128, 1, 1, 0, _vira_gpu.cu_stream, a5, NULL) == VIRA_CUDA_SUCCESS);
    } else {
      vira_cu_deviceptr dst_vb = (T == 1) ? s_out->cu_buf : p_ot;
      ok = _vira_gpu_quantize_q8_1_launch_locked(p_ctx, b + o_q8, P, kv_lora) &&
           _vira_gpu_mmvq_id_launch_locked(fmt_vb, b + o_q8, w_vb->cu_buf, dst_vb, P, kv_lora, hdv,
                                           b + o_ids, 0, (long long)((size_t)hdv * rvb));
      if (ok && T > 1) {
        void *a6[] = {&p_ot, &s_out->cu_buf, &T, &nh, &hdv};
        ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mla_hmd_to_mhd,
                                       (unsigned int)(((size_t)P * (size_t)hdv + 255u) / 256u), 1, 1,
                                       256, 1, 1, 0, _vira_gpu.cu_stream, a6, NULL) == VIRA_CUDA_SUCCESS);
      }
    }
  }
  if (ok) {
    ec->state = 1;
    _vira_gpu_mark_act_dirty_locked(s_out, out);
  } else {
    (void)_vira_gpu_kv_download_locked(ec);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok ? 1 : 0;
}

// Ragged Multi-Slot Mamba-2 SSM Step (Phase 7.2b: T-144):
// Evaluates contiguous rows [row_off .. row_off + M_seq) of ragged `zxBCdt` [total_T, d_in_proj]
// into `out` [total_T, d_inner] while updating slot `slot_id` (out of `n_slots`) inside
// resident `[n_slots * hist_len, d_conv_ch]` and `[n_slots * d_inner, d_state]` state pools.
static inline int vira_gpu_mamba2_step_sub(float *out, const float *zxBCdt, int total_T,
                                           int row_off, int M_seq,
                                           const float *conv_w, const float *conv_b, int has_conv_b,
                                           const float *dt_b, const float *ssm_a, const float *ssm_d,
                                           const float *ssm_norm, int has_norm,
                                           float *conv_state_pool, float *ssm_state_pool,
                                           int n_slots, int slot_id, int start_pos,
                                           int d_inner, int d_state, int d_conv,
                                           int n_head, int n_group, float eps) {
  const char *env_m2 = getenv("VIRA_GPU_MAMBA2");
  if (env_m2 != NULL && strcmp(env_m2, "0") == 0) return 0;
  if (!_vira_gpu.available || !_vira_gpu.enabled || _vira_gpu.simulate_oom ||
      _vira_gpu.active_backend != VIRA_GPU_BACKEND_CUDA ||
      _vira_gpu.cu_k_mamba2_conv == NULL || _vira_gpu.cu_k_mamba2_ssm == NULL ||
      _vira_gpu.cu_k_mamba2_norm == NULL ||
      out == NULL || zxBCdt == NULL || conv_w == NULL || dt_b == NULL || ssm_a == NULL ||
      ssm_d == NULL || conv_state_pool == NULL || ssm_state_pool == NULL ||
      M_seq <= 0 || row_off < 0 || row_off + M_seq > total_T ||
      slot_id < 0 || slot_id >= n_slots || n_slots < 1 ||
      d_conv < 1 || d_conv > 8 || d_state < 1 || d_state > 256 ||
      d_inner <= 0 || n_head <= 0 || n_group <= 0 ||
      (d_inner % n_head) != 0 || (d_inner % n_group) != 0 || (n_head % n_group) != 0) {
    return 0;
  }
  const int d_conv_ch = d_inner + 2 * n_group * d_state;
  const int d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
  const int hist_len = d_conv > 1 ? (d_conv - 1) : 1;
  const size_t zx_total_bytes = (size_t)total_T * (size_t)d_in_proj * sizeof(float);
  const size_t out_total_bytes = (size_t)total_T * (size_t)d_inner * sizeof(float);
  const size_t cs_slot_bytes = (size_t)hist_len * (size_t)d_conv_ch * sizeof(float);
  const size_t ss_slot_bytes = (size_t)d_inner * (size_t)d_state * sizeof(float);
  const size_t cs_pool_bytes = (size_t)n_slots * cs_slot_bytes;
  const size_t ss_pool_bytes = (size_t)n_slots * ss_slot_bytes;
  const size_t xbc_bytes = (size_t)M_seq * (size_t)d_conv_ch * sizeof(float);

  pthread_mutex_lock(&_vira_gpu.lock);
  if (!_vira_gpu_cuda_ensure_ctx_locked()) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }
  if (_vira_gpu.cu_m2_scratch_cap < xbc_bytes) {
    if (_vira_gpu.cu_m2_scratch != 0 && _vira_gpu.cuMemFree) {
      _vira_gpu.cuMemFree(_vira_gpu.cu_m2_scratch);
      _vira_gpu.cu_m2_scratch = 0;
      _vira_gpu.cu_m2_scratch_cap = 0;
    }
    if (_vira_gpu.cuMemAlloc(&_vira_gpu.cu_m2_scratch, xbc_bytes) != VIRA_CUDA_SUCCESS ||
        _vira_gpu.cu_m2_scratch == 0) {
      pthread_mutex_unlock(&_vira_gpu.lock);
      return 0;
    }
    _vira_gpu.cu_m2_scratch_cap = xbc_bytes;
  }

  vira_cl_int err = 0;
  _vira_gpu_wfmt fmt = VIRA_WFMT_F32;
  _vira_gpu_cache_entry *w_cw = _vira_gpu_get_or_upload_weight_locked(conv_w, (size_t)d_conv_ch * (size_t)d_conv, false, false, &fmt, &err);
  _vira_gpu_cache_entry *w_cb = (err == VIRA_CL_SUCCESS && has_conv_b && conv_b != NULL)
      ? _vira_gpu_get_or_upload_weight_locked(conv_b, (size_t)d_conv_ch, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_dt = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(dt_b, (size_t)n_head, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_a = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(ssm_a, (size_t)n_head, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_d = (err == VIRA_CL_SUCCESS)
      ? _vira_gpu_get_or_upload_weight_locked(ssm_d, (size_t)n_head, false, false, &fmt, &err) : NULL;
  _vira_gpu_cache_entry *w_sn = (err == VIRA_CL_SUCCESS && has_norm && ssm_norm != NULL)
      ? _vira_gpu_get_or_upload_weight_locked(ssm_norm, (size_t)d_inner, false, false, &fmt, &err) : NULL;
  if (err != VIRA_CL_SUCCESS || !w_cw || !w_dt || !w_a || !w_d ||
      (has_conv_b && !w_cb) || (has_norm && !w_sn)) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  bool hit = false;
  _vira_gpu_act_entry *s_zx = _vira_gpu_get_or_upload_activation_locked(zxBCdt, zx_total_bytes, false, &hit, NULL, NULL, 0, 0, NULL, &err);
  _vira_gpu_act_entry *s_cs = (err == VIRA_CL_SUCCESS && s_zx)
      ? _vira_gpu_get_or_upload_activation_locked(conv_state_pool, cs_pool_bytes, true, &hit, s_zx->dev_buf, NULL, s_zx->cu_buf, 0, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_ss = (err == VIRA_CL_SUCCESS && s_cs)
      ? _vira_gpu_get_or_upload_activation_locked(ssm_state_pool, ss_pool_bytes, true, &hit, s_zx->dev_buf, s_cs->dev_buf, s_zx->cu_buf, s_cs->cu_buf, NULL, &err) : NULL;
  _vira_gpu_act_entry *s_out = NULL;
  if (err == VIRA_CL_SUCCESS && s_ss) {
    s_out = _vira_gpu_act_hash_find_locked(out);
    if (s_out == NULL || s_out->bytes != out_total_bytes || s_out->cu_buf == 0) {
      s_out = _vira_gpu_alloc_activation_slot_locked(out_total_bytes, s_zx->dev_buf, s_cs->dev_buf, s_ss->dev_buf,
                                                     s_zx->cu_buf, s_cs->cu_buf, s_ss->cu_buf, NULL, NULL, &err);
      if (err == VIRA_CL_SUCCESS && s_out != NULL) {
        _vira_gpu_act_bind_locked(s_out, out, out_total_bytes, s_out->epoch, s_out->last_used, false);
      }
    }
  }
  if (err != VIRA_CL_SUCCESS || !s_zx || !s_cs || !s_ss || !s_out) {
    pthread_mutex_unlock(&_vira_gpu.lock);
    return 0;
  }

  vira_cu_deviceptr p_zx = s_zx->cu_buf + (size_t)row_off * (size_t)d_in_proj * sizeof(float);
  vira_cu_deviceptr p_out = s_out->cu_buf + (size_t)row_off * (size_t)d_inner * sizeof(float);
  vira_cu_deviceptr p_cs = s_cs->cu_buf + (size_t)slot_id * cs_slot_bytes;
  vira_cu_deviceptr p_ss = s_ss->cu_buf + (size_t)slot_id * ss_slot_bytes;
  vira_cu_deviceptr cb_ptr = w_cb ? w_cb->cu_buf : w_cw->cu_buf;
  int32_t m32 = M_seq, sp32 = start_pos, di32 = d_inner, ds32 = d_state, dc32 = d_conv;
  int32_t nh32 = n_head, ng32 = n_group, dch32 = d_conv_ch, dip32 = d_in_proj, hcb32 = has_conv_b ? 1 : 0;
  float eps32 = eps;

  void *c_args[] = {&p_zx, &w_cw->cu_buf, &cb_ptr, &hcb32, &p_cs, &_vira_gpu.cu_m2_scratch,
                    &m32, &sp32, &di32, &dch32, &dip32, &dc32};
  bool ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mamba2_conv,
                                      (unsigned int)(((size_t)d_conv_ch + 255u) / 256u), 1, 1,
                                      256, 1, 1, 0, _vira_gpu.cu_stream, c_args, NULL) == VIRA_CUDA_SUCCESS);
  if (ok) {
    void *s_args[] = {&p_zx, &_vira_gpu.cu_m2_scratch, &w_dt->cu_buf, &w_a->cu_buf, &w_d->cu_buf,
                      &p_ss, &p_out, &m32, &sp32, &di32, &ds32, &nh32, &ng32, &dch32, &dip32};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mamba2_ssm,
                                   (unsigned int)(((size_t)d_inner + 3u) / 4u), 1, 1,
                                   128, 1, 1, 0, _vira_gpu.cu_stream, s_args, NULL) == VIRA_CUDA_SUCCESS);
  }
  if (ok && has_norm) {
    void *n_args[] = {&p_out, &w_sn->cu_buf, &di32, &ng32, &eps32};
    ok = (_vira_gpu.cuLaunchKernel(_vira_gpu.cu_k_mamba2_norm,
                                   (unsigned int)n_group, (unsigned int)M_seq, 1,
                                   256, 1, 1, 0, _vira_gpu.cu_stream, n_args, NULL) == VIRA_CUDA_SUCCESS);
  }
  if (ok) {
    _vira_gpu_mark_act_dirty_locked(s_cs, conv_state_pool);
    _vira_gpu_mark_act_dirty_locked(s_ss, ssm_state_pool);
    _vira_gpu_mark_act_dirty_locked(s_out, out);
  }
  pthread_mutex_unlock(&_vira_gpu.lock);
  return ok ? 1 : 0;
}

#endif // VIRA_GPU_H

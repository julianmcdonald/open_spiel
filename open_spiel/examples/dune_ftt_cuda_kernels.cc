#include "open_spiel/examples/dune_ftt_cuda_kernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace open_spiel {
namespace dune_ftt {

namespace {

// Minimal CUDA Driver & NVRTC C types (avoids <cuda.h> / <nvrtc.h> link deps).
using CUdevice = int;
using CUresult = int;
struct CUmod_st;
using CUmodule = CUmod_st*;
struct CUfunc_st;
using CUfunction = CUfunc_st*;
using CUstream = cudaStream_t;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct _nvrtcProgram;
using nvrtcProgram = struct _nvrtcProgram*;
using nvrtcResult = int;
constexpr nvrtcResult NVRTC_SUCCESS = 0;

struct CudaDriverApi {
  CUresult (*cuDeviceGet)(CUdevice* device, int ordinal) = nullptr;
  CUresult (*cuDeviceGetAttribute)(int* pi, int attrib, CUdevice dev) = nullptr;
  CUresult (*cuModuleLoadData)(CUmodule* module, const void* image) = nullptr;
  CUresult (*cuModuleGetFunction)(CUfunction* hfunc, CUmodule hmod,
                                  const char* name) = nullptr;
  CUresult (*cuLaunchKernel)(CUfunction f, unsigned int gridDimX,
                             unsigned int gridDimY, unsigned int gridDimZ,
                             unsigned int blockDimX, unsigned int blockDimY,
                             unsigned int blockDimZ,
                             unsigned int sharedMemBytes, CUstream hStream,
                             void** kernelParams, void** extra) = nullptr;
  CUresult (*cuGetErrorString)(CUresult error, const char** pStr) = nullptr;
};

struct NvrtcApi {
  nvrtcResult (*nvrtcVersion)(int* major, int* minor) = nullptr;
  nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram* prog, const char* src,
                                    const char* name, int numHeaders,
                                    const char* const* headers,
                                    const char* const* includeNames) = nullptr;
  nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram prog, int numOptions,
                                     const char* const* options) = nullptr;
  nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram prog, size_t* ptxSizeRet) =
      nullptr;
  nvrtcResult (*nvrtcGetPTX)(nvrtcProgram prog, char* ptx) = nullptr;
  nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram prog,
                                        size_t* logSizeRet) = nullptr;
  nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram prog, char* log) = nullptr;
  nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram* prog) = nullptr;
};

struct DeviceKernelModule {
  CUmodule module = nullptr;
  CUfunction attn_bf16 = nullptr;
  CUfunction attn_f32 = nullptr;
  CUfunction attn_bf16_int8kv = nullptr;
  CUfunction adv = nullptr;
  CUfunction copy_u32 = nullptr;
  CUfunction swiglu_fwd_f32 = nullptr;
  CUfunction swiglu_fwd_bf16 = nullptr;
  CUfunction swiglu_bwd_f32 = nullptr;
  CUfunction swiglu_bwd_bf16 = nullptr;
  CUfunction temp_qkv_rope_fwd_f32 = nullptr;
  CUfunction temp_qkv_rope_fwd_bf16 = nullptr;
  CUfunction temp_qkv_rope_bwd_f32 = nullptr;
  CUfunction temp_qkv_rope_bwd_bf16 = nullptr;
  CUfunction bf16_amax_blocks = nullptr;
  CUfunction bf16_to_fp8_e4m3 = nullptr;
  CUfunction add_rms_norm_bf16 = nullptr;
  CUfunction action_head_gather_rmsnorm_bf16 = nullptr;
  CUfunction center_and_cap_logits_bf16 = nullptr;
  CUfunction center_and_cap_logits_f32 = nullptr;
};

struct KernelRuntimeState {
  std::mutex mutex;
  bool apis_probed = false;
  bool apis_loaded = false;
  CudaDriverApi cu;
  NvrtcApi nvrtc;
  std::unordered_map<int, DeviceKernelModule> device_modules;
};

KernelRuntimeState& GetRuntimeState() {
  static KernelRuntimeState state;
  return state;
}

template <typename Fn>
bool ResolveSym(void* handle, const char* name, Fn* out) {
  void* sym = dlsym(handle, name);
  if (sym == nullptr) {
    return false;
  }
  *out = reinterpret_cast<Fn>(sym);
  return true;
}

bool LoadDriverFromHandle(void* handle, CudaDriverApi* out) {
  CudaDriverApi tmp;
  if (!ResolveSym(handle, "cuDeviceGet", &tmp.cuDeviceGet) ||
      !ResolveSym(handle, "cuDeviceGetAttribute", &tmp.cuDeviceGetAttribute) ||
      !ResolveSym(handle, "cuModuleLoadData", &tmp.cuModuleLoadData) ||
      !ResolveSym(handle, "cuModuleGetFunction", &tmp.cuModuleGetFunction) ||
      !ResolveSym(handle, "cuLaunchKernel", &tmp.cuLaunchKernel) ||
      !ResolveSym(handle, "cuGetErrorString", &tmp.cuGetErrorString)) {
    return false;
  }
  *out = tmp;
  return true;
}

bool LoadNvrtcFromHandle(void* handle, NvrtcApi* out) {
  NvrtcApi tmp;
  if (!ResolveSym(handle, "nvrtcVersion", &tmp.nvrtcVersion) ||
      !ResolveSym(handle, "nvrtcCreateProgram", &tmp.nvrtcCreateProgram) ||
      !ResolveSym(handle, "nvrtcCompileProgram", &tmp.nvrtcCompileProgram) ||
      !ResolveSym(handle, "nvrtcGetPTXSize", &tmp.nvrtcGetPTXSize) ||
      !ResolveSym(handle, "nvrtcGetPTX", &tmp.nvrtcGetPTX) ||
      !ResolveSym(handle, "nvrtcGetProgramLogSize",
                  &tmp.nvrtcGetProgramLogSize) ||
      !ResolveSym(handle, "nvrtcGetProgramLog", &tmp.nvrtcGetProgramLog) ||
      !ResolveSym(handle, "nvrtcDestroyProgram", &tmp.nvrtcDestroyProgram)) {
    return false;
  }
  *out = tmp;
  return true;
}

template <typename Loader>
bool TryLoadLibrary(const char* const* candidates, size_t count,
                    Loader&& loader) {
  for (size_t i = 0; i < count; ++i) {
    void* handle = dlopen(candidates[i], RTLD_LAZY | RTLD_LOCAL);
    if (handle != nullptr) {
      if (loader(handle)) {
        return true;
      }
      dlclose(handle);
    }
  }
  return loader(RTLD_DEFAULT);
}

bool EnsureApisLoadedLocked(KernelRuntimeState& state) {
  if (state.apis_probed) {
    return state.apis_loaded;
  }
  state.apis_probed = true;

  static constexpr const char* kDriverCandidates[] = {
      "libcuda.so.1",
      "libcuda.so",
  };
  static constexpr const char* kNvrtcCandidates[] = {
      "/home/warcr/projects/dune_drl/.venv/lib/python3.14/site-packages/"
      "nvidia/cu13/lib/libnvrtc.so.13",
      "libnvrtc.so.13",
      "libnvrtc.so.12",
      "libnvrtc.so",
  };

  const bool driver_ok = TryLoadLibrary(
      kDriverCandidates, sizeof(kDriverCandidates) / sizeof(kDriverCandidates[0]),
      [&](void* h) { return LoadDriverFromHandle(h, &state.cu); });
  const bool nvrtc_ok = TryLoadLibrary(
      kNvrtcCandidates, sizeof(kNvrtcCandidates) / sizeof(kNvrtcCandidates[0]),
      [&](void* h) { return LoadNvrtcFromHandle(h, &state.nvrtc); });

  state.apis_loaded = driver_ok && nvrtc_ok;
  return state.apis_loaded;
}

std::string FormatCuError(const CudaDriverApi& cu, CUresult err) {
  const char* msg = nullptr;
  if (cu.cuGetErrorString != nullptr &&
      cu.cuGetErrorString(err, &msg) == CUDA_SUCCESS && msg != nullptr) {
    return std::string(msg) + " (CUresult=" + std::to_string(err) + ")";
  }
  return "CUresult=" + std::to_string(err);
}

constexpr const char* kFttCudaKernelSource = R"CUDA(
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float val) {
  unsigned int u = __float_as_uint(val);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<unsigned short>((u >> 16) | 0x0040u);
  }
  unsigned int lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<unsigned short>(u >> 16);
}

template <typename T>
__device__ __forceinline__ float load_elem(const T* ptr);

template <>
__device__ __forceinline__ float load_elem<float>(const float* ptr) {
  return *ptr;
}

template <>
__device__ __forceinline__ float load_elem<unsigned short>(
    const unsigned short* ptr) {
  return bf16_to_f32(*ptr);
}

template <typename T>
__device__ __forceinline__ T pack_elem(float val);

template <>
__device__ __forceinline__ float pack_elem<float>(float val) {
  return val;
}

template <>
__device__ __forceinline__ unsigned short pack_elem<unsigned short>(float val) {
  return f32_to_bf16(val);
}

template <typename T>
__device__ __forceinline__ void ftt_kv_rope_attn_impl(
    const T* __restrict__ qkv,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    const long long* __restrict__ slots,
    const long long* __restrict__ step_pos,
    const long long* __restrict__ valid_len,
    const float* __restrict__ cos_cached,
    const float* __restrict__ sin_cached,
    T* __restrict__ out,
    long long B,
    long long F,
    long long H,
    long long W,
    long long max_rope_len) {
  long long block_idx = static_cast<long long>(blockIdx.x);
  long long h = block_idx % H;
  long long bf = block_idx / H;
  long long f = bf % F;
  long long b = bf / F;
  if (b >= B) {
    return;
  }

  int tid = static_cast<int>(threadIdx.x);
  long long out_base = ((b * F + f) * H + h) * 64LL;
  long long slot = slots[b];
  if (slot < 0) {
    T zero = pack_elem<T>(0.0f);
    out[out_base + tid] = zero;
    out[out_base + tid + 32] = zero;
    return;
  }

  long long p = step_pos[slot];
  long long p_clamped = p < 0 ? 0 : (p >= max_rope_len ? max_rope_len - 1 : p);
  long long w_idx = ((p % W) + W) % W;
  long long v_next = valid_len[slot] + 1LL;
  long long nv = v_next < 1LL ? 1LL : (v_next > W ? W : v_next);

  long long qkv_bf_base = (b * F + f) * 3LL * H * 64LL;
  long long q_off = qkv_bf_base + h * 64LL;
  long long k_off = qkv_bf_base + (H + h) * 64LL;
  long long v_off = qkv_bf_base + (2LL * H + h) * 64LL;

  float q_lo_raw = load_elem(qkv + q_off + tid);
  float q_hi_raw = load_elem(qkv + q_off + tid + 32);
  float k_lo_raw = load_elem(qkv + k_off + tid);
  float k_hi_raw = load_elem(qkv + k_off + tid + 32);
  float v_lo_raw = load_elem(qkv + v_off + tid);
  float v_hi_raw = load_elem(qkv + v_off + tid + 32);

  long long rope_off = p_clamped * 64LL;
  float c_lo = cos_cached[rope_off + tid];
  float c_hi = cos_cached[rope_off + tid + 32];
  float s_lo = sin_cached[rope_off + tid];
  float s_hi = sin_cached[rope_off + tid + 32];

  float q_lo = q_lo_raw * c_lo - q_hi_raw * s_lo;
  float q_hi = q_hi_raw * c_hi + q_lo_raw * s_hi;
  float k_lo = k_lo_raw * c_lo - k_hi_raw * s_lo;
  float k_hi = k_hi_raw * c_hi + k_lo_raw * s_hi;

  long long kv_base = ((slot * F + f) * H + h) * W * 64LL;
  long long write_off = kv_base + w_idx * 64LL;
  T k_lo_packed = pack_elem<T>(k_lo);
  T k_hi_packed = pack_elem<T>(k_hi);
  T v_lo_packed = pack_elem<T>(v_lo_raw);
  T v_hi_packed = pack_elem<T>(v_hi_raw);

  k_cache[write_off + tid] = k_lo_packed;
  k_cache[write_off + tid + 32] = k_hi_packed;
  v_cache[write_off + tid] = v_lo_packed;
  v_cache[write_off + tid + 32] = v_hi_packed;

  float k_cur_lo = load_elem(&k_lo_packed);
  float k_cur_hi = load_elem(&k_hi_packed);
  float v_cur_lo = load_elem(&v_lo_packed);
  float v_cur_hi = load_elem(&v_hi_packed);

  const float scale = 0.125f;
  float m = 0.0f;
  float l = 0.0f;
  float acc_lo = 0.0f;
  float acc_hi = 0.0f;

  for (long long w = 0; w < nv; ++w) {
    float kw_lo, kw_hi, vw_lo, vw_hi;
    if (w == w_idx) {
      kw_lo = k_cur_lo;
      kw_hi = k_cur_hi;
      vw_lo = v_cur_lo;
      vw_hi = v_cur_hi;
    } else {
      long long r_off = kv_base + w * 64LL;
      kw_lo = load_elem(k_cache + r_off + tid);
      kw_hi = load_elem(k_cache + r_off + tid + 32);
      vw_lo = load_elem(v_cache + r_off + tid);
      vw_hi = load_elem(v_cache + r_off + tid + 32);
    }

    float dot = q_lo * kw_lo + q_hi * kw_hi;
    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);

    float score = dot * scale;
    if (w == 0) {
      m = score;
      l = 1.0f;
      acc_lo = vw_lo;
      acc_hi = vw_hi;
    } else {
      float m_new = fmaxf(m, score);
      float alpha = expf(m - m_new);
      float p_w = expf(score - m_new);
      l = l * alpha + p_w;
      acc_lo = acc_lo * alpha + p_w * vw_lo;
      acc_hi = acc_hi * alpha + p_w * vw_hi;
      m = m_new;
    }
  }

  float inv_l = 1.0f / l;
  out[out_base + tid] = pack_elem<T>(acc_lo * inv_l);
  out[out_base + tid + 32] = pack_elem<T>(acc_hi * inv_l);
}

extern "C" __global__ void ftt_kv_rope_attn_bf16(
    const unsigned short* __restrict__ qkv,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    const long long* __restrict__ slots,
    const long long* __restrict__ step_pos,
    const long long* __restrict__ valid_len,
    const float* __restrict__ cos_cached,
    const float* __restrict__ sin_cached,
    unsigned short* __restrict__ out,
    long long B,
    long long F,
    long long H,
    long long W,
    long long max_rope_len) {
  ftt_kv_rope_attn_impl<unsigned short>(
      qkv, k_cache, v_cache, slots, step_pos, valid_len,
      cos_cached, sin_cached, out, B, F, H, W, max_rope_len);
}

extern "C" __global__ void ftt_kv_rope_attn_f32(
    const float* __restrict__ qkv,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const long long* __restrict__ slots,
    const long long* __restrict__ step_pos,
    const long long* __restrict__ valid_len,
    const float* __restrict__ cos_cached,
    const float* __restrict__ sin_cached,
    float* __restrict__ out,
    long long B,
    long long F,
    long long H,
    long long W,
    long long max_rope_len) {
  ftt_kv_rope_attn_impl<float>(
      qkv, k_cache, v_cache, slots, step_pos, valid_len,
      cos_cached, sin_cached, out, B, F, H, W, max_rope_len);
}

extern "C" __global__ void ftt_advance_kv_pos(
    const long long* __restrict__ slots,
    long long* __restrict__ step_pos,
    long long* __restrict__ valid_len,
    long long B,
    long long temporal_window) {
  long long i = static_cast<long long>(blockIdx.x) *
                    static_cast<long long>(blockDim.x) +
                static_cast<long long>(threadIdx.x);
  if (i >= B) {
    return;
  }
  long long slot = slots[i];
  if (slot < 0) {
    return;
  }
  step_pos[slot] += 1LL;
  long long next_v = valid_len[slot] + 1LL;
  valid_len[slot] = (next_v < temporal_window) ? next_v : temporal_window;
}

extern "C" __global__ void ftt_kv_rope_attn_bf16_int8kv(
    const unsigned short* __restrict__ qkv,
    signed char* __restrict__ k_cache_i8,
    signed char* __restrict__ v_cache_i8,
    unsigned short* __restrict__ k_scale_bf16,
    unsigned short* __restrict__ v_scale_bf16,
    const long long* __restrict__ slots,
    const long long* __restrict__ step_pos,
    const long long* __restrict__ valid_len,
    const float* __restrict__ cos_cached,
    const float* __restrict__ sin_cached,
    unsigned short* __restrict__ out,
    long long B,
    long long F,
    long long H,
    long long W,
    long long max_rope_len) {
  long long block_idx = static_cast<long long>(blockIdx.x);
  long long h = block_idx % H;
  long long bf = block_idx / H;
  long long f = bf % F;
  long long b = bf / F;
  if (b >= B) {
    return;
  }

  int tid = static_cast<int>(threadIdx.x);
  long long out_base = ((b * F + f) * H + h) * 64LL;
  long long slot = slots[b];
  if (slot < 0) {
    unsigned short zero = f32_to_bf16(0.0f);
    out[out_base + tid] = zero;
    out[out_base + tid + 32] = zero;
    return;
  }

  long long p = step_pos[slot];
  long long p_clamped = p < 0 ? 0 : (p >= max_rope_len ? max_rope_len - 1 : p);
  long long w_idx = ((p % W) + W) % W;
  long long v_next = valid_len[slot] + 1LL;
  long long nv = v_next < 1LL ? 1LL : (v_next > W ? W : v_next);

  long long qkv_bf_base = (b * F + f) * 3LL * H * 64LL;
  long long q_off = qkv_bf_base + h * 64LL;
  long long k_off = qkv_bf_base + (H + h) * 64LL;
  long long v_off = qkv_bf_base + (2LL * H + h) * 64LL;

  float q_lo_raw = bf16_to_f32(qkv[q_off + tid]);
  float q_hi_raw = bf16_to_f32(qkv[q_off + tid + 32]);
  float k_lo_raw = bf16_to_f32(qkv[k_off + tid]);
  float k_hi_raw = bf16_to_f32(qkv[k_off + tid + 32]);
  float v_lo_raw = bf16_to_f32(qkv[v_off + tid]);
  float v_hi_raw = bf16_to_f32(qkv[v_off + tid + 32]);

  long long rope_off = p_clamped * 64LL;
  float c_lo = cos_cached[rope_off + tid];
  float c_hi = cos_cached[rope_off + tid + 32];
  float s_lo = sin_cached[rope_off + tid];
  float s_hi = sin_cached[rope_off + tid + 32];

  float q_lo = q_lo_raw * c_lo - q_hi_raw * s_lo;
  float q_hi = q_hi_raw * c_hi + q_lo_raw * s_hi;
  float k_lo = k_lo_raw * c_lo - k_hi_raw * s_lo;
  float k_hi = k_hi_raw * c_hi + k_lo_raw * s_hi;

  float k_abs = fmaxf(fabsf(k_lo), fabsf(k_hi));
  k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, 16));
  k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, 8));
  k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, 4));
  k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, 2));
  k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, 1));

  float v_abs = fmaxf(fabsf(v_lo_raw), fabsf(v_hi_raw));
  v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, 16));
  v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, 8));
  v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, 4));
  v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, 2));
  v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, 1));

  unsigned short k_sc_bf = f32_to_bf16(fmaxf(k_abs * (1.0f / 127.0f), 1e-6f));
  float k_sc = bf16_to_f32(k_sc_bf);
  float inv_k_sc = 1.0f / k_sc;

  unsigned short v_sc_bf = f32_to_bf16(fmaxf(v_abs * (1.0f / 127.0f), 1e-6f));
  float v_sc = bf16_to_f32(v_sc_bf);
  float inv_v_sc = 1.0f / v_sc;

  int kq_lo = __float2int_rn(k_lo * inv_k_sc);
  if (kq_lo < -127) kq_lo = -127;
  if (kq_lo > 127) kq_lo = 127;
  int kq_hi = __float2int_rn(k_hi * inv_k_sc);
  if (kq_hi < -127) kq_hi = -127;
  if (kq_hi > 127) kq_hi = 127;

  int vq_lo = __float2int_rn(v_lo_raw * inv_v_sc);
  if (vq_lo < -127) vq_lo = -127;
  if (vq_lo > 127) vq_lo = 127;
  int vq_hi = __float2int_rn(v_hi_raw * inv_v_sc);
  if (vq_hi < -127) vq_hi = -127;
  if (vq_hi > 127) vq_hi = 127;

  int src0 = (tid & 15) * 2;
  int src1 = src0 + 1;
  bool is_hi = (tid >= 16);

  float q0_a = __shfl_sync(0xffffffffu, q_lo, src0);
  float q0_b = __shfl_sync(0xffffffffu, q_hi, src0);
  float q0 = is_hi ? q0_b : q0_a;
  float q1_a = __shfl_sync(0xffffffffu, q_lo, src1);
  float q1_b = __shfl_sync(0xffffffffu, q_hi, src1);
  float q1 = is_hi ? q1_b : q1_a;

  int k0_a = __shfl_sync(0xffffffffu, kq_lo, src0);
  int k0_b = __shfl_sync(0xffffffffu, kq_hi, src0);
  int k0 = is_hi ? k0_b : k0_a;
  int k1_a = __shfl_sync(0xffffffffu, kq_lo, src1);
  int k1_b = __shfl_sync(0xffffffffu, kq_hi, src1);
  int k1 = is_hi ? k1_b : k1_a;

  int v0_a = __shfl_sync(0xffffffffu, vq_lo, src0);
  int v0_b = __shfl_sync(0xffffffffu, vq_hi, src0);
  int v0 = is_hi ? v0_b : v0_a;
  int v1_a = __shfl_sync(0xffffffffu, vq_lo, src1);
  int v1_b = __shfl_sync(0xffffffffu, vq_hi, src1);
  int v1 = is_hi ? v1_b : v1_a;

  long long kv_base = ((slot * F + f) * H + h) * W * 64LL;
  int nv_i = static_cast<int>(nv);
  int w_i = static_cast<int>(w_idx);
  unsigned short* k_s16 = reinterpret_cast<unsigned short*>(k_cache_i8 + kv_base);
  unsigned short* v_s16 = reinterpret_cast<unsigned short*>(v_cache_i8 + kv_base);
  unsigned short pk = static_cast<unsigned short>(
      (static_cast<unsigned int>(k0) & 0xffu) |
      ((static_cast<unsigned int>(k1) & 0xffu) << 8));
  unsigned short pv = static_cast<unsigned short>(
      (static_cast<unsigned int>(v0) & 0xffu) |
      ((static_cast<unsigned int>(v1) & 0xffu) << 8));
  k_s16[w_i * 32 + tid] = pk;
  v_s16[w_i * 32 + tid] = pv;

  long long scale_base = ((slot * F + f) * H + h) * W;
  if (tid == 0) {
    k_scale_bf16[scale_base + w_i] = k_sc_bf;
    v_scale_bf16[scale_base + w_i] = v_sc_bf;
  }
  __syncwarp();

  float q0_s = q0 * 0.125f;
  float q1_s = q1 * 0.125f;

  if (nv_i <= 64) {
    float ks0 = (tid < nv_i)
                    ? ((tid == w_i) ? k_sc
                                    : bf16_to_f32(k_scale_bf16[scale_base + tid]))
                    : 0.0f;
    float ks1 = (tid + 32 < nv_i)
                    ? ((tid + 32 == w_i)
                           ? k_sc
                           : bf16_to_f32(k_scale_bf16[scale_base + tid + 32]))
                    : 0.0f;
    float vs0 = (tid < nv_i)
                    ? ((tid == w_i) ? v_sc
                                    : bf16_to_f32(v_scale_bf16[scale_base + tid]))
                    : 0.0f;
    float vs1 = (tid + 32 < nv_i)
                    ? ((tid + 32 == w_i)
                           ? v_sc
                           : bf16_to_f32(v_scale_bf16[scale_base + tid + 32]))
                    : 0.0f;

    float m = -1e30f;
    float s_lo = -1e30f;
    float s_hi = -1e30f;

    for (int w = 0; w + 3 < nv_i; w += 4) {
      unsigned short p0 = k_s16[(w + 0) * 32 + tid];
      unsigned short p1 = k_s16[(w + 1) * 32 + tid];
      unsigned short p2 = k_s16[(w + 2) * 32 + tid];
      unsigned short p3 = k_s16[(w + 3) * 32 + tid];

      float kw0_0 = static_cast<float>(static_cast<signed char>(p0 & 0xffu));
      float kw1_0 = static_cast<float>(static_cast<signed char>(p0 >> 8));
      float kw0_1 = static_cast<float>(static_cast<signed char>(p1 & 0xffu));
      float kw1_1 = static_cast<float>(static_cast<signed char>(p1 >> 8));
      float kw0_2 = static_cast<float>(static_cast<signed char>(p2 & 0xffu));
      float kw1_2 = static_cast<float>(static_cast<signed char>(p2 >> 8));
      float kw0_3 = static_cast<float>(static_cast<signed char>(p3 & 0xffu));
      float kw1_3 = static_cast<float>(static_cast<signed char>(p3 >> 8));

      float d0 = q0_s * kw0_0 + q1_s * kw1_0;
      float d1 = q0_s * kw0_1 + q1_s * kw1_1;
      float d2 = q0_s * kw0_2 + q1_s * kw1_2;
      float d3 = q0_s * kw0_3 + q1_s * kw1_3;

      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, off);
        d1 += __shfl_xor_sync(0xffffffffu, d1, off);
        d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        d3 += __shfl_xor_sync(0xffffffffu, d3, off);
      }

      float ks_src = (w < 32) ? ks0 : ks1;
      int lane_base = w & 31;
      float sc0 = d0 * __shfl_sync(0xffffffffu, ks_src, lane_base + 0);
      float sc1 = d1 * __shfl_sync(0xffffffffu, ks_src, lane_base + 1);
      float sc2 = d2 * __shfl_sync(0xffffffffu, ks_src, lane_base + 2);
      float sc3 = d3 * __shfl_sync(0xffffffffu, ks_src, lane_base + 3);

      m = fmaxf(m, fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3)));
      if (w < 32) {
        if (tid == lane_base + 0) s_lo = sc0;
        else if (tid == lane_base + 1) s_lo = sc1;
        else if (tid == lane_base + 2) s_lo = sc2;
        else if (tid == lane_base + 3) s_lo = sc3;
      } else {
        if (tid == lane_base + 0) s_hi = sc0;
        else if (tid == lane_base + 1) s_hi = sc1;
        else if (tid == lane_base + 2) s_hi = sc2;
        else if (tid == lane_base + 3) s_hi = sc3;
      }
    }

    for (int w = (nv_i & ~3); w < nv_i; ++w) {
      unsigned short p = k_s16[w * 32 + tid];
      float kw0 = static_cast<float>(static_cast<signed char>(p & 0xffu));
      float kw1 = static_cast<float>(static_cast<signed char>(p >> 8));
      float d = q0_s * kw0 + q1_s * kw1;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, off);
      }
      int lane_w = w & 31;
      float ks = __shfl_sync(0xffffffffu, (w < 32) ? ks0 : ks1, lane_w);
      float sc = d * ks;
      m = fmaxf(m, sc);
      if (tid == lane_w) {
        if (w < 32) s_lo = sc;
        else s_hi = sc;
      }
    }

    float p_lo = (tid < nv_i) ? expf(s_lo - m) : 0.0f;
    float p_hi = (tid + 32 < nv_i) ? expf(s_hi - m) : 0.0f;
    float l = p_lo + p_hi;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      l += __shfl_xor_sync(0xffffffffu, l, off);
    }
    float inv_l = 1.0f / fmaxf(l, 1e-20f);
    float w_lo = p_lo * inv_l * vs0;
    float w_hi = p_hi * inv_l * vs1;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int w = 0; w + 3 < nv_i; w += 4) {
      float w_src = (w < 32) ? w_lo : w_hi;
      int lane_base = w & 31;
      float wt0 = __shfl_sync(0xffffffffu, w_src, lane_base + 0);
      float wt1 = __shfl_sync(0xffffffffu, w_src, lane_base + 1);
      float wt2 = __shfl_sync(0xffffffffu, w_src, lane_base + 2);
      float wt3 = __shfl_sync(0xffffffffu, w_src, lane_base + 3);

      unsigned short pv0 = v_s16[(w + 0) * 32 + tid];
      unsigned short pv1 = v_s16[(w + 1) * 32 + tid];
      unsigned short pv2 = v_s16[(w + 2) * 32 + tid];
      unsigned short pv3 = v_s16[(w + 3) * 32 + tid];

      acc0 = fmaf(wt0, static_cast<float>(static_cast<signed char>(pv0 & 0xffu)), acc0);
      acc1 = fmaf(wt0, static_cast<float>(static_cast<signed char>(pv0 >> 8)), acc1);
      acc0 = fmaf(wt1, static_cast<float>(static_cast<signed char>(pv1 & 0xffu)), acc0);
      acc1 = fmaf(wt1, static_cast<float>(static_cast<signed char>(pv1 >> 8)), acc1);
      acc0 = fmaf(wt2, static_cast<float>(static_cast<signed char>(pv2 & 0xffu)), acc0);
      acc1 = fmaf(wt2, static_cast<float>(static_cast<signed char>(pv2 >> 8)), acc1);
      acc0 = fmaf(wt3, static_cast<float>(static_cast<signed char>(pv3 & 0xffu)), acc0);
      acc1 = fmaf(wt3, static_cast<float>(static_cast<signed char>(pv3 >> 8)), acc1);
    }
    for (int w = (nv_i & ~3); w < nv_i; ++w) {
      int lane_w = w & 31;
      float wt = __shfl_sync(0xffffffffu, (w < 32) ? w_lo : w_hi, lane_w);
      unsigned short pv_w = v_s16[w * 32 + tid];
      acc0 = fmaf(wt, static_cast<float>(static_cast<signed char>(pv_w & 0xffu)), acc0);
      acc1 = fmaf(wt, static_cast<float>(static_cast<signed char>(pv_w >> 8)), acc1);
    }

    unsigned int packed =
        static_cast<unsigned int>(f32_to_bf16(acc0)) |
        (static_cast<unsigned int>(f32_to_bf16(acc1)) << 16);
    reinterpret_cast<unsigned int*>(out + out_base)[tid] = packed;
  } else {
    float m = -1e30f;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int w = 0; w < nv_i; ++w) {
      unsigned short pk_w = k_s16[w * 32 + tid];
      unsigned short pv_w = v_s16[w * 32 + tid];
      float kw0 = static_cast<float>(static_cast<signed char>(pk_w & 0xffu));
      float kw1 = static_cast<float>(static_cast<signed char>(pk_w >> 8));
      float vw0 = static_cast<float>(static_cast<signed char>(pv_w & 0xffu));
      float vw1 = static_cast<float>(static_cast<signed char>(pv_w >> 8));
      float ks = (w == w_i) ? k_sc : bf16_to_f32(k_scale_bf16[scale_base + w]);
      float vs = (w == w_i) ? v_sc : bf16_to_f32(v_scale_bf16[scale_base + w]);

      float dot = q0_s * kw0 + q1_s * kw1;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
      }

      float score = dot * ks;
      if (w == 0) {
        m = score;
        l = 1.0f;
        acc0 = vs * vw0;
        acc1 = vs * vw1;
      } else {
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p_w = expf(score - m_new);
        l = l * alpha + p_w;
        float p_vs = p_w * vs;
        acc0 = acc0 * alpha + p_vs * vw0;
        acc1 = acc1 * alpha + p_vs * vw1;
        m = m_new;
      }
    }
    float inv_l = 1.0f / fmaxf(l, 1e-20f);
    unsigned int packed =
        static_cast<unsigned int>(f32_to_bf16(acc0 * inv_l)) |
        (static_cast<unsigned int>(f32_to_bf16(acc1 * inv_l)) << 16);
    reinterpret_cast<unsigned int*>(out + out_base)[tid] = packed;
  }
}

extern "C" __global__ void ftt_copy_slots_u32(
    unsigned int* __restrict__ buf,
    const long long* __restrict__ src_slots,
    const long long* __restrict__ dst_slots,
    long long num_pairs,
    long long u32_per_slot) {
  long long pair_idx = static_cast<long long>(blockIdx.y);
  if (pair_idx >= num_pairs) {
    return;
  }
  long long src = src_slots[pair_idx];
  long long dst = dst_slots[pair_idx];
  if (src == dst || src < 0 || dst < 0) {
    return;
  }
  for (long long idx = static_cast<long long>(blockIdx.x) *
                            static_cast<long long>(blockDim.x) +
                        static_cast<long long>(threadIdx.x);
       idx < u32_per_slot;
       idx += static_cast<long long>(gridDim.x) *
              static_cast<long long>(blockDim.x)) {
    buf[dst * u32_per_slot + idx] = buf[src * u32_per_slot + idx];
  }
}

template <typename T>
__device__ __forceinline__ void ftt_swiglu_fwd_impl(
    const T* __restrict__ gu,
    T* __restrict__ out,
    long long rows,
    long long H) {
  long long total = rows * H;
  long long stride = static_cast<long long>(gridDim.x) *
                     static_cast<long long>(blockDim.x);
  for (long long idx = static_cast<long long>(blockIdx.x) *
                           static_cast<long long>(blockDim.x) +
                       static_cast<long long>(threadIdx.x);
       idx < total; idx += stride) {
    long long r = idx / H;
    long long j = idx - r * H;
    long long gu_base = r * (2LL * H);
    float g = load_elem(gu + gu_base + j);
    float u = load_elem(gu + gu_base + H + j);
    float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = pack_elem<T>((g * sig) * u);
  }
}

extern "C" __global__ void ftt_swiglu_fwd_f32(
    const float* __restrict__ gu,
    float* __restrict__ out,
    long long rows,
    long long H) {
  ftt_swiglu_fwd_impl<float>(gu, out, rows, H);
}

extern "C" __global__ void ftt_swiglu_fwd_bf16(
    const unsigned short* __restrict__ gu,
    unsigned short* __restrict__ out,
    long long rows,
    long long H) {
  ftt_swiglu_fwd_impl<unsigned short>(gu, out, rows, H);
}

template <typename T>
__device__ __forceinline__ void ftt_swiglu_bwd_impl(
    const T* __restrict__ grad_out,
    const T* __restrict__ gu,
    T* __restrict__ grad_gu,
    long long rows,
    long long H) {
  long long total = rows * H;
  long long stride = static_cast<long long>(gridDim.x) *
                     static_cast<long long>(blockDim.x);
  for (long long idx = static_cast<long long>(blockIdx.x) *
                           static_cast<long long>(blockDim.x) +
                       static_cast<long long>(threadIdx.x);
       idx < total; idx += stride) {
    long long r = idx / H;
    long long j = idx - r * H;
    long long gu_base = r * (2LL * H);
    float dy = load_elem(grad_out + idx);
    float g = load_elem(gu + gu_base + j);
    float u = load_elem(gu + gu_base + H + j);
    float sig = 1.0f / (1.0f + expf(-g));
    float d_silu = sig * (1.0f + g * (1.0f - sig));
    float d_gate = dy * u * d_silu;
    float d_up = dy * g * sig;
    grad_gu[gu_base + j] = pack_elem<T>(d_gate);
    grad_gu[gu_base + H + j] = pack_elem<T>(d_up);
  }
}

extern "C" __global__ void ftt_swiglu_bwd_f32(
    const float* __restrict__ grad_out,
    const float* __restrict__ gu,
    float* __restrict__ grad_gu,
    long long rows,
    long long H) {
  ftt_swiglu_bwd_impl<float>(grad_out, gu, grad_gu, rows, H);
}

extern "C" __global__ void ftt_swiglu_bwd_bf16(
    const unsigned short* __restrict__ grad_out,
    const unsigned short* __restrict__ gu,
    unsigned short* __restrict__ grad_gu,
    long long rows,
    long long H) {
  ftt_swiglu_bwd_impl<unsigned short>(grad_out, gu, grad_gu, rows, H);
}

template <typename T>
__device__ __forceinline__ void ftt_temp_qkv_rope_fwd_impl(
    const T* __restrict__ qkv,
    const T* __restrict__ cos_bf,
    const T* __restrict__ sin_bf,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    T* __restrict__ v_out,
    long long B,
    long long T_len,
    long long F,
    long long H,
    long long head_dim) {
  long long half = head_dim >> 1;
  long long total_pairs = B * T_len * F * H * half;
  long long stride = static_cast<long long>(gridDim.x) *
                     static_cast<long long>(blockDim.x);
  for (long long idx = static_cast<long long>(blockIdx.x) *
                           static_cast<long long>(blockDim.x) +
                       static_cast<long long>(threadIdx.x);
       idx < total_pairs; idx += stride) {
    long long d = idx % half;
    long long tmp = idx / half;
    long long h = tmp % H;
    tmp /= H;
    long long f = tmp % F;
    tmp /= F;
    long long t = tmp % T_len;
    long long b = tmp / T_len;

    long long bf = b * F + f;
    long long qkv_bf_base = ((b * T_len + t) * F + f) * (3LL * H * head_dim);
    long long q_off = qkv_bf_base + h * head_dim;
    long long k_off = qkv_bf_base + (H + h) * head_dim;
    long long v_off = qkv_bf_base + (2LL * H + h) * head_dim;

    float q0 = load_elem(qkv + q_off + d);
    float q1 = load_elem(qkv + q_off + d + half);
    float k0 = load_elem(qkv + k_off + d);
    float k1 = load_elem(qkv + k_off + d + half);
    float v0 = load_elem(qkv + v_off + d);
    float v1 = load_elem(qkv + v_off + d + half);

    long long rope_off = (bf * T_len + t) * head_dim;
    float c0 = load_elem(cos_bf + rope_off + d);
    float c1 = load_elem(cos_bf + rope_off + d + half);
    float s0 = load_elem(sin_bf + rope_off + d);
    float s1 = load_elem(sin_bf + rope_off + d + half);

    long long out_off = ((bf * H + h) * T_len + t) * head_dim;
    q_out[out_off + d] = pack_elem<T>(q0 * c0 - q1 * s0);
    q_out[out_off + d + half] = pack_elem<T>(q1 * c1 + q0 * s1);
    k_out[out_off + d] = pack_elem<T>(k0 * c0 - k1 * s0);
    k_out[out_off + d + half] = pack_elem<T>(k1 * c1 + k0 * s1);
    v_out[out_off + d] = pack_elem<T>(v0);
    v_out[out_off + d + half] = pack_elem<T>(v1);
  }
}

extern "C" __global__ void ftt_temp_qkv_rope_fwd_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ cos_bf,
    const float* __restrict__ sin_bf,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    long long B,
    long long T_len,
    long long F,
    long long H,
    long long head_dim) {
  ftt_temp_qkv_rope_fwd_impl<float>(
      qkv, cos_bf, sin_bf, q_out, k_out, v_out, B, T_len, F, H, head_dim);
}

extern "C" __global__ void ftt_temp_qkv_rope_fwd_bf16(
    const unsigned short* __restrict__ qkv,
    const unsigned short* __restrict__ cos_bf,
    const unsigned short* __restrict__ sin_bf,
    unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ k_out,
    unsigned short* __restrict__ v_out,
    long long B,
    long long T_len,
    long long F,
    long long H,
    long long head_dim) {
  ftt_temp_qkv_rope_fwd_impl<unsigned short>(
      qkv, cos_bf, sin_bf, q_out, k_out, v_out, B, T_len, F, H, head_dim);
}

template <typename T>
__device__ __forceinline__ void ftt_temp_qkv_rope_bwd_impl(
    const T* __restrict__ dq_rot,
    const T* __restrict__ dk_rot,
    const T* __restrict__ dv,
    const T* __restrict__ cos_bf,
    const T* __restrict__ sin_bf,
    T* __restrict__ dqkv_out,
    long long B,
    long long T_len,
    long long F,
    long long H,
    long long head_dim) {
  long long half = head_dim >> 1;
  long long total_pairs = B * T_len * F * H * half;
  long long stride = static_cast<long long>(gridDim.x) *
                     static_cast<long long>(blockDim.x);
  for (long long idx = static_cast<long long>(blockIdx.x) *
                           static_cast<long long>(blockDim.x) +
                       static_cast<long long>(threadIdx.x);
       idx < total_pairs; idx += stride) {
    long long d = idx % half;
    long long tmp = idx / half;
    long long h = tmp % H;
    tmp /= H;
    long long f = tmp % F;
    tmp /= F;
    long long t = tmp % T_len;
    long long b = tmp / T_len;

    long long bf = b * F + f;
    long long in_off = ((bf * H + h) * T_len + t) * head_dim;
    float dq0 = load_elem(dq_rot + in_off + d);
    float dq1 = load_elem(dq_rot + in_off + d + half);
    float dk0 = load_elem(dk_rot + in_off + d);
    float dk1 = load_elem(dk_rot + in_off + d + half);
    float dv0 = load_elem(dv + in_off + d);
    float dv1 = load_elem(dv + in_off + d + half);

    long long rope_off = (bf * T_len + t) * head_dim;
    float c0 = load_elem(cos_bf + rope_off + d);
    float c1 = load_elem(cos_bf + rope_off + d + half);
    float s0 = load_elem(sin_bf + rope_off + d);
    float s1 = load_elem(sin_bf + rope_off + d + half);

    long long qkv_bf_base = ((b * T_len + t) * F + f) * (3LL * H * head_dim);
    long long q_off = qkv_bf_base + h * head_dim;
    long long k_off = qkv_bf_base + (H + h) * head_dim;
    long long v_off = qkv_bf_base + (2LL * H + h) * head_dim;

    dqkv_out[q_off + d] = pack_elem<T>(dq0 * c0 + dq1 * s1);
    dqkv_out[q_off + d + half] = pack_elem<T>(-dq0 * s0 + dq1 * c1);
    dqkv_out[k_off + d] = pack_elem<T>(dk0 * c0 + dk1 * s1);
    dqkv_out[k_off + d + half] = pack_elem<T>(-dk0 * s0 + dk1 * c1);
    dqkv_out[v_off + d] = pack_elem<T>(dv0);
    dqkv_out[v_off + d + half] = pack_elem<T>(dv1);
  }
}

extern "C" __global__ void ftt_temp_qkv_rope_bwd_f32(
    const float* __restrict__ dq_rot,
    const float* __restrict__ dk_rot,
    const float* __restrict__ dv,
    const float* __restrict__ cos_bf,
    const float* __restrict__ sin_bf,
    float* __restrict__ dqkv_out,
    long long B,
    long long T_len,
    long long F,
    long long H,
    long long head_dim) {
  ftt_temp_qkv_rope_bwd_impl<float>(
      dq_rot, dk_rot, dv, cos_bf, sin_bf, dqkv_out, B, T_len, F, H, head_dim);
}

extern "C" __global__ void ftt_temp_qkv_rope_bwd_bf16(
    const unsigned short* __restrict__ dq_rot,
    const unsigned short* __restrict__ dk_rot,
    const unsigned short* __restrict__ dv,
    const unsigned short* __restrict__ cos_bf,
    const unsigned short* __restrict__ sin_bf,
    unsigned short* __restrict__ dqkv_out,
    long long B,
    long long T_len,
    long long F,
    long long H,
    long long head_dim) {
  ftt_temp_qkv_rope_bwd_impl<unsigned short>(
      dq_rot, dk_rot, dv, cos_bf, sin_bf, dqkv_out, B, T_len, F, H, head_dim);
}

__device__ __forceinline__ unsigned char f32_to_e4m3_byte(float val) {
  unsigned int u = __float_as_uint(val);
  unsigned int sign = (u >> 24) & 0x80u;
  unsigned int abs_u = u & 0x7fffffffu;
  if (abs_u > 0x7f800000u) {
    return static_cast<unsigned char>(sign | 0x7fu);
  }
  if (abs_u >= 0x43e00000u) {
    return static_cast<unsigned char>(sign | 0x7eu);
  }
  if (abs_u <= 0x3a800000u) {
    return static_cast<unsigned char>(sign);
  }
  int exp_f32 = static_cast<int>((abs_u >> 23) & 0xffu) - 127;
  unsigned int mant_f32 = (abs_u & 0x7fffffu) | 0x800000u;
  if (exp_f32 < -6) {
    int shift = 14 - exp_f32;
    unsigned int q = mant_f32 >> shift;
    unsigned int rem = mant_f32 & ((1u << shift) - 1u);
    unsigned int half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1u) != 0u)) {
      ++q;
    }
    return static_cast<unsigned char>(sign | q);
  }
  int e_e4m3 = exp_f32 + 7;
  unsigned int mant3 = (abs_u >> 20) & 0x7u;
  unsigned int rem = abs_u & 0xfffffu;
  unsigned int half = 0x80000u;
  if (rem > half || (rem == half && (mant3 & 1u) != 0u)) {
    ++mant3;
    if (mant3 == 8u) {
      mant3 = 0u;
      ++e_e4m3;
    }
  }
  unsigned int payload = (static_cast<unsigned int>(e_e4m3) << 3) | mant3;
  if (payload > 0x7eu) {
    payload = 0x7eu;
  }
  return static_cast<unsigned char>(sign | payload);
}

__device__ __forceinline__ unsigned short f32x2_to_e4m3x2(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  unsigned short out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(b), "f"(a));
  return out;
#else
  unsigned short lo = static_cast<unsigned short>(f32_to_e4m3_byte(a));
  unsigned short hi = static_cast<unsigned short>(f32_to_e4m3_byte(b));
  return static_cast<unsigned short>(lo | (hi << 8));
#endif
}

extern "C" __global__ void ftt_bf16_amax_blocks(
    const uint4* __restrict__ src_u4,
    float* __restrict__ block_max,
    long long num_vec8) {
  float local_max = 0.0f;
  long long stride = static_cast<long long>(gridDim.x) *
                     static_cast<long long>(blockDim.x);
  for (long long i = static_cast<long long>(blockIdx.x) *
                         static_cast<long long>(blockDim.x) +
                     static_cast<long long>(threadIdx.x);
       i < num_vec8; i += stride) {
    uint4 v = src_u4[i];
    unsigned int words[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      unsigned short lo = static_cast<unsigned short>(words[k] & 0xffffu);
      unsigned short hi = static_cast<unsigned short>(words[k] >> 16);
      local_max = fmaxf(local_max, fabsf(bf16_to_f32(lo)));
      local_max = fmaxf(local_max, fabsf(bf16_to_f32(hi)));
    }
  }

  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }

  __shared__ float smem[8];
  int tid = static_cast<int>(threadIdx.x);
  int warp_id = tid >> 5;
  int lane = tid & 31;
  if (lane == 0) {
    smem[warp_id] = local_max;
  }
  __syncthreads();

  if (tid < 32) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    if (tid == 0) {
      block_max[blockIdx.x] = v;
    }
  }
}

extern "C" __global__ void ftt_bf16_to_fp8_e4m3(
    const uint4* __restrict__ src_u4,
    const float* __restrict__ block_max,
    uint2* __restrict__ dst_u2,
    float* __restrict__ scale_out,
    long long num_vec8,
    int num_blocks_red) {
  int tid = static_cast<int>(threadIdx.x);
  float v = (tid < num_blocks_red) ? block_max[tid] : 0.0f;
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }

  __shared__ float smem[8];
  int warp_id = tid >> 5;
  int lane = tid & 31;
  if (lane == 0) {
    smem[warp_id] = v;
  }
  __syncthreads();

  if (tid < 32) {
    float w = (lane < 8) ? smem[lane] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, off));
    }
    if (tid == 0) {
      smem[0] = w;
    }
  }
  __syncthreads();

  float eff_amax = fmaxf(smem[0], 1e-12f);
  float inv_scale = 440.0f / eff_amax;
  if (blockIdx.x == 0 && tid == 0) {
    *scale_out = eff_amax * (1.0f / 440.0f);
  }

  long long stride = static_cast<long long>(gridDim.x) *
                     static_cast<long long>(blockDim.x);
  for (long long i = static_cast<long long>(blockIdx.x) *
                         static_cast<long long>(blockDim.x) +
                     static_cast<long long>(tid);
       i < num_vec8; i += stride) {
    uint4 v4 = src_u4[i];
    float f0 = bf16_to_f32(static_cast<unsigned short>(v4.x & 0xffffu)) * inv_scale;
    float f1 = bf16_to_f32(static_cast<unsigned short>(v4.x >> 16)) * inv_scale;
    float f2 = bf16_to_f32(static_cast<unsigned short>(v4.y & 0xffffu)) * inv_scale;
    float f3 = bf16_to_f32(static_cast<unsigned short>(v4.y >> 16)) * inv_scale;
    float f4 = bf16_to_f32(static_cast<unsigned short>(v4.z & 0xffffu)) * inv_scale;
    float f5 = bf16_to_f32(static_cast<unsigned short>(v4.z >> 16)) * inv_scale;
    float f6 = bf16_to_f32(static_cast<unsigned short>(v4.w & 0xffffu)) * inv_scale;
    float f7 = bf16_to_f32(static_cast<unsigned short>(v4.w >> 16)) * inv_scale;
    unsigned short p0 = f32x2_to_e4m3x2(f0, f1);
    unsigned short p1 = f32x2_to_e4m3x2(f2, f3);
    unsigned short p2 = f32x2_to_e4m3x2(f4, f5);
    unsigned short p3 = f32x2_to_e4m3x2(f6, f7);
    uint2 out_u2;
    out_u2.x = static_cast<unsigned int>(p0) | (static_cast<unsigned int>(p1) << 16);
    out_u2.y = static_cast<unsigned int>(p2) | (static_cast<unsigned int>(p3) << 16);
    dst_u2[i] = out_u2;
  }
}

extern "C" __global__ void ftt_add_rms_norm_bf16(
    unsigned short* residual,
    const unsigned short* __restrict__ delta,
    const unsigned short* __restrict__ weight,
    unsigned short* out_residual,
    unsigned short* __restrict__ out_normed,
    long long rows,
    int D,
    float eps,
    int write_residual) {
  long long r = static_cast<long long>(blockIdx.x);
  if (r >= rows) {
    return;
  }
  int tid = static_cast<int>(threadIdx.x);
  long long base = r * static_cast<long long>(D);

  unsigned long long align_mask =
      reinterpret_cast<unsigned long long>(residual + base) |
      reinterpret_cast<unsigned long long>(delta + base) |
      reinterpret_cast<unsigned long long>(weight) |
      reinterpret_cast<unsigned long long>(out_normed + base) |
      (write_residual ? reinterpret_cast<unsigned long long>(out_residual + base)
                      : 0ULL);

  if (D <= 512 && (D & 7) == 0 && (align_mask & 15ULL) == 0ULL) {
    int num_vec = D >> 3;
    const uint4* r_u4 = reinterpret_cast<const uint4*>(residual + base);
    const uint4* d_u4 = reinterpret_cast<const uint4*>(delta + base);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(weight);
    uint4* or_u4 =
        write_residual ? reinterpret_cast<uint4*>(out_residual + base) : nullptr;
    uint4* on_u4 = reinterpret_cast<uint4*>(out_normed + base);

    float s_vals[2][8];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      int v_idx = c * 32 + tid;
      if (v_idx < num_vec) {
        uint4 rv = r_u4[v_idx];
        uint4 dv = d_u4[v_idx];
        unsigned int r_w[4] = {rv.x, rv.y, rv.z, rv.w};
        unsigned int d_w[4] = {dv.x, dv.y, dv.z, dv.w};
        unsigned int out_w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float r0 = bf16_to_f32(static_cast<unsigned short>(r_w[k] & 0xffffu));
          float r1 = bf16_to_f32(static_cast<unsigned short>(r_w[k] >> 16));
          float d0 = bf16_to_f32(static_cast<unsigned short>(d_w[k] & 0xffffu));
          float d1 = bf16_to_f32(static_cast<unsigned short>(d_w[k] >> 16));
          unsigned short s0_bf = f32_to_bf16(r0 + d0);
          unsigned short s1_bf = f32_to_bf16(r1 + d1);
          float s0 = bf16_to_f32(s0_bf);
          float s1 = bf16_to_f32(s1_bf);
          s_vals[c][2 * k] = s0;
          s_vals[c][2 * k + 1] = s1;
          sum_sq += s0 * s0 + s1 * s1;
          out_w[k] = static_cast<unsigned int>(s0_bf) |
                     (static_cast<unsigned int>(s1_bf) << 16);
        }
        if (write_residual) {
          uint4 ov;
          ov.x = out_w[0];
          ov.y = out_w[1];
          ov.z = out_w[2];
          ov.w = out_w[3];
          or_u4[v_idx] = ov;
        }
      }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

    #pragma unroll
    for (int c = 0; c < 2; ++c) {
      int v_idx = c * 32 + tid;
      if (v_idx < num_vec) {
        uint4 wv = w_u4[v_idx];
        unsigned int w_w[4] = {wv.x, wv.y, wv.z, wv.w};
        unsigned int out_w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          float w0 = bf16_to_f32(static_cast<unsigned short>(w_w[k] & 0xffffu));
          float w1 = bf16_to_f32(static_cast<unsigned short>(w_w[k] >> 16));
          unsigned short n0 = f32_to_bf16(s_vals[c][2 * k] * inv_rms * w0);
          unsigned short n1 = f32_to_bf16(s_vals[c][2 * k + 1] * inv_rms * w1);
          out_w[k] = static_cast<unsigned int>(n0) |
                     (static_cast<unsigned int>(n1) << 16);
        }
        uint4 nv;
        nv.x = out_w[0];
        nv.y = out_w[1];
        nv.z = out_w[2];
        nv.w = out_w[3];
        on_u4[v_idx] = nv;
      }
    }
    return;
  }

  float sum_sq = 0.0f;
  for (int d = tid; d < D; d += 32) {
    float r_val = bf16_to_f32(residual[base + d]);
    float d_val = bf16_to_f32(delta[base + d]);
    unsigned short s_bf = f32_to_bf16(r_val + d_val);
    float s_val = bf16_to_f32(s_bf);
    sum_sq += s_val * s_val;
    if (write_residual) {
      out_residual[base + d] = s_bf;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  float inv_rms = rsqrtf(sum_sq / static_cast<float>(D) + eps);

  for (int d = tid; d < D; d += 32) {
    float s_val;
    if (write_residual) {
      s_val = bf16_to_f32(out_residual[base + d]);
    } else {
      float r_val = bf16_to_f32(residual[base + d]);
      float d_val = bf16_to_f32(delta[base + d]);
      s_val = bf16_to_f32(f32_to_bf16(r_val + d_val));
    }
    float w_val = bf16_to_f32(weight[d]);
    out_normed[base + d] = f32_to_bf16(s_val * inv_rms * w_val);
  }
}

extern "C" __global__ void ftt_action_head_gather_rmsnorm_bf16(
    const unsigned short* __restrict__ h,
    const long long* __restrict__ row_idx,
    const long long* __restrict__ field_idx,
    const long long* __restrict__ action_id,
    const long long* __restrict__ card_id,
    const long long* __restrict__ space_id,
    const unsigned short* __restrict__ sem_out,
    const unsigned short* __restrict__ action_emb_w,
    const unsigned short* __restrict__ card_emb_w,
    const unsigned short* __restrict__ space_emb_w,
    const unsigned short* __restrict__ norm_w,
    unsigned short* __restrict__ out_normed,
    long long M,
    long long N,
    int F,
    int D,
    long long action_space,
    long long card_vocab,
    long long space_vocab,
    float eps) {
  long long m = static_cast<long long>(blockIdx.x);
  if (m >= M) {
    return;
  }

  long long r = row_idx[m];
  if (r < 0LL) r = 0LL;
  if (r >= N) r = N - 1LL;

  long long f = field_idx[m];
  if (f < 0LL) f = 0LL;
  if (f >= static_cast<long long>(F)) f = static_cast<long long>(F - 1);

  long long a = action_id[m];
  if (a < 0LL) a = 0LL;
  if (a >= action_space) a = action_space - 1LL;

  long long c = card_id[m];
  if (c < 0LL) c = 0LL;
  if (c >= card_vocab) c = card_vocab - 1LL;

  long long s = space_id[m];
  if (s < 0LL) s = 0LL;
  if (s >= space_vocab) s = space_vocab - 1LL;

  int tid = static_cast<int>(threadIdx.x);
  long long d_ll = static_cast<long long>(D);
  long long f_ll = static_cast<long long>(F);
  long long h_f_off = (r * f_ll + f) * d_ll;
  long long h_g_off = (r * f_ll + (f_ll - 1LL)) * d_ll;
  long long m_off = m * d_ll;
  long long a_off = a * d_ll;
  long long c_off = c * d_ll;
  long long s_off = s * d_ll;

  float local_ss = 0.0f;
  for (int d = tid; d < D; d += 256) {
    float v0 = bf16_to_f32(h[h_f_off + d]);
    float v1 = bf16_to_f32(h[h_g_off + d]);
    float a_e = bf16_to_f32(action_emb_w[a_off + d]);
    float c_e = bf16_to_f32(card_emb_w[c_off + d]);
    float s_e = bf16_to_f32(space_emb_w[s_off + d]);
    float sem = bf16_to_f32(sem_out[m_off + d]);
    float sum01 = bf16_to_f32(f32_to_bf16(a_e + c_e));
    float sum012 = bf16_to_f32(f32_to_bf16(sum01 + s_e));
    float v2 = bf16_to_f32(f32_to_bf16(sum012 + sem));
    local_ss += v0 * v0 + v1 * v1 + v2 * v2;
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_ss += __shfl_xor_sync(0xffffffffu, local_ss, off);
  }

  __shared__ float warp_sums[8];
  int warp_id = tid >> 5;
  int lane = tid & 31;
  if (lane == 0) {
    warp_sums[warp_id] = local_ss;
  }
  __syncthreads();

  if (tid == 0) {
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      total += warp_sums[w];
    }
    warp_sums[0] = total;
  }
  __syncthreads();

  float inv_rms = rsqrtf(warp_sums[0] / static_cast<float>(3 * D) + eps);
  long long out_base = m * (3LL * d_ll);
  for (int d = tid; d < D; d += 256) {
    float v0 = bf16_to_f32(h[h_f_off + d]);
    float v1 = bf16_to_f32(h[h_g_off + d]);
    float a_e = bf16_to_f32(action_emb_w[a_off + d]);
    float c_e = bf16_to_f32(card_emb_w[c_off + d]);
    float s_e = bf16_to_f32(space_emb_w[s_off + d]);
    float sem = bf16_to_f32(sem_out[m_off + d]);
    float sum01 = bf16_to_f32(f32_to_bf16(a_e + c_e));
    float sum012 = bf16_to_f32(f32_to_bf16(sum01 + s_e));
    float v2 = bf16_to_f32(f32_to_bf16(sum012 + sem));

    float w0 = bf16_to_f32(norm_w[d]);
    float w1 = bf16_to_f32(norm_w[d_ll + d]);
    float w2 = bf16_to_f32(norm_w[2LL * d_ll + d]);

    out_normed[out_base + d] = f32_to_bf16(v0 * inv_rms * w0);
    out_normed[out_base + d_ll + d] = f32_to_bf16(v1 * inv_rms * w1);
    out_normed[out_base + 2LL * d_ll + d] = f32_to_bf16(v2 * inv_rms * w2);
  }
}

template <typename T>
__device__ __forceinline__ void ftt_center_and_cap_logits_impl(
    const T* __restrict__ raw_logits,
    const long long* __restrict__ row_offsets,
    float* __restrict__ out_f32,
    int num_rows,
    float logit_cap) {
  int row = static_cast<int>(blockIdx.x);
  if (row >= num_rows) {
    return;
  }
  int tid = static_cast<int>(threadIdx.x);
  long long beg = row_offsets[row];
  long long end = row_offsets[row + 1];
  long long cnt = end - beg;
  if (cnt <= 0LL) {
    return;
  }

  float sum = 0.0f;
  for (long long idx = beg + static_cast<long long>(tid); idx < end;
       idx += 32LL) {
    sum += load_elem(raw_logits + idx);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
  }

  float mean = sum / static_cast<float>(cnt);
  bool apply_cap = (logit_cap > 0.0f);
  for (long long idx = beg + static_cast<long long>(tid); idx < end;
       idx += 32LL) {
    float c = load_elem(raw_logits + idx) - mean;
    if (apply_cap) {
      c = logit_cap * tanhf(c / logit_cap);
    }
    out_f32[idx] = c;
  }
}

extern "C" __global__ void ftt_center_and_cap_logits_bf16(
    const unsigned short* __restrict__ raw_logits,
    const long long* __restrict__ row_offsets,
    float* __restrict__ out_f32,
    int num_rows,
    float logit_cap) {
  ftt_center_and_cap_logits_impl<unsigned short>(
      raw_logits, row_offsets, out_f32, num_rows, logit_cap);
}

extern "C" __global__ void ftt_center_and_cap_logits_f32(
    const float* __restrict__ raw_logits,
    const long long* __restrict__ row_offsets,
    float* __restrict__ out_f32,
    int num_rows,
    float logit_cap) {
  ftt_center_and_cap_logits_impl<float>(
      raw_logits, row_offsets, out_f32, num_rows, logit_cap);
}
)CUDA";

const DeviceKernelModule& GetOrCompileModule(int device_index) {
  KernelRuntimeState& state = GetRuntimeState();
  std::lock_guard<std::mutex> lock(state.mutex);
  TORCH_CHECK(EnsureApisLoadedLocked(state),
              "FTT CUDA kernels could not load CUDA driver or NVRTC");

  auto it = state.device_modules.find(device_index);
  if (it != state.device_modules.end()) {
    return it->second;
  }

  CUdevice cu_dev = 0;
  CUresult cu_res = state.cu.cuDeviceGet(&cu_dev, device_index);
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuDeviceGet failed: ", FormatCuError(state.cu, cu_res));

  int maj = 0;
  int min = 0;
  cu_res = state.cu.cuDeviceGetAttribute(
      &maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cu_dev);
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuDeviceGetAttribute(MAJOR) failed: ",
              FormatCuError(state.cu, cu_res));
  cu_res = state.cu.cuDeviceGetAttribute(
      &min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cu_dev);
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuDeviceGetAttribute(MINOR) failed: ",
              FormatCuError(state.cu, cu_res));

  int arch = maj * 10 + min;
  int nvrtc_maj = 0;
  int nvrtc_min = 0;
  nvrtcResult nres = state.nvrtc.nvrtcVersion(&nvrtc_maj, &nvrtc_min);
  TORCH_CHECK(nres == NVRTC_SUCCESS,
              "nvrtcVersion failed: nvrtcResult=", nres);
  if (nvrtc_maj < 13 && arch > 89) {
    arch = 89;
  }

  nvrtcProgram prog = nullptr;
  nres = state.nvrtc.nvrtcCreateProgram(&prog, kFttCudaKernelSource,
                                        "dune_ftt_kernels.cu", 0, nullptr,
                                        nullptr);
  TORCH_CHECK(nres == NVRTC_SUCCESS,
              "nvrtcCreateProgram failed: nvrtcResult=", nres);

  std::string arch_opt = "--gpu-architecture=compute_" + std::to_string(arch);
  const char* opts[] = {arch_opt.c_str()};
  nvrtcResult compile_res = state.nvrtc.nvrtcCompileProgram(prog, 1, opts);
  if (compile_res != NVRTC_SUCCESS) {
    size_t log_size = 0;
    state.nvrtc.nvrtcGetProgramLogSize(prog, &log_size);
    std::string log(log_size, '\0');
    if (log_size > 0) {
      state.nvrtc.nvrtcGetProgramLog(prog, &log[0]);
    }
    state.nvrtc.nvrtcDestroyProgram(&prog);
    TORCH_CHECK(false, "NVRTC compilation failed (", arch_opt, "): ", log);
  }

  size_t ptx_size = 0;
  nres = state.nvrtc.nvrtcGetPTXSize(prog, &ptx_size);
  if (nres != NVRTC_SUCCESS) {
    state.nvrtc.nvrtcDestroyProgram(&prog);
    TORCH_CHECK(false, "nvrtcGetPTXSize failed: nvrtcResult=", nres);
  }
  std::vector<char> ptx(ptx_size);
  nres = state.nvrtc.nvrtcGetPTX(prog, ptx.data());
  state.nvrtc.nvrtcDestroyProgram(&prog);
  TORCH_CHECK(nres == NVRTC_SUCCESS, "nvrtcGetPTX failed: nvrtcResult=", nres);

  DeviceKernelModule mod;
  cu_res = state.cu.cuModuleLoadData(&mod.module, ptx.data());
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuModuleLoadData failed: ", FormatCuError(state.cu, cu_res));

  cu_res = state.cu.cuModuleGetFunction(&mod.attn_bf16, mod.module,
                                        "ftt_kv_rope_attn_bf16");
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuModuleGetFunction(ftt_kv_rope_attn_bf16) failed: ",
              FormatCuError(state.cu, cu_res));

  cu_res = state.cu.cuModuleGetFunction(&mod.attn_f32, mod.module,
                                        "ftt_kv_rope_attn_f32");
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuModuleGetFunction(ftt_kv_rope_attn_f32) failed: ",
              FormatCuError(state.cu, cu_res));

  cu_res = state.cu.cuModuleGetFunction(&mod.attn_bf16_int8kv, mod.module,
                                        "ftt_kv_rope_attn_bf16_int8kv");
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuModuleGetFunction(ftt_kv_rope_attn_bf16_int8kv) failed: ",
              FormatCuError(state.cu, cu_res));

  cu_res = state.cu.cuModuleGetFunction(&mod.adv, mod.module,
                                        "ftt_advance_kv_pos");
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuModuleGetFunction(ftt_advance_kv_pos) failed: ",
              FormatCuError(state.cu, cu_res));

  cu_res = state.cu.cuModuleGetFunction(&mod.copy_u32, mod.module,
                                        "ftt_copy_slots_u32");
  TORCH_CHECK(cu_res == CUDA_SUCCESS,
              "cuModuleGetFunction(ftt_copy_slots_u32) failed: ",
              FormatCuError(state.cu, cu_res));

  auto load_fn = [&](CUfunction* dst, const char* name) {
    CUresult r = state.cu.cuModuleGetFunction(dst, mod.module, name);
    TORCH_CHECK(r == CUDA_SUCCESS,
                "cuModuleGetFunction(", name, ") failed: ",
                FormatCuError(state.cu, r));
  };
  load_fn(&mod.swiglu_fwd_f32, "ftt_swiglu_fwd_f32");
  load_fn(&mod.swiglu_fwd_bf16, "ftt_swiglu_fwd_bf16");
  load_fn(&mod.swiglu_bwd_f32, "ftt_swiglu_bwd_f32");
  load_fn(&mod.swiglu_bwd_bf16, "ftt_swiglu_bwd_bf16");
  load_fn(&mod.temp_qkv_rope_fwd_f32, "ftt_temp_qkv_rope_fwd_f32");
  load_fn(&mod.temp_qkv_rope_fwd_bf16, "ftt_temp_qkv_rope_fwd_bf16");
  load_fn(&mod.temp_qkv_rope_bwd_f32, "ftt_temp_qkv_rope_bwd_f32");
  load_fn(&mod.temp_qkv_rope_bwd_bf16, "ftt_temp_qkv_rope_bwd_bf16");
  load_fn(&mod.bf16_amax_blocks, "ftt_bf16_amax_blocks");
  load_fn(&mod.bf16_to_fp8_e4m3, "ftt_bf16_to_fp8_e4m3");
  load_fn(&mod.add_rms_norm_bf16, "ftt_add_rms_norm_bf16");
  load_fn(&mod.action_head_gather_rmsnorm_bf16,
          "ftt_action_head_gather_rmsnorm_bf16");
  load_fn(&mod.center_and_cap_logits_bf16, "ftt_center_and_cap_logits_bf16");
  load_fn(&mod.center_and_cap_logits_f32, "ftt_center_and_cap_logits_f32");

  auto inserted = state.device_modules.emplace(device_index, mod);
  return inserted.first->second;
}

}  // namespace

bool FttCudaKernelsAvailable() {
  if (!torch::cuda::is_available()) {
    return false;
  }
  KernelRuntimeState& state = GetRuntimeState();
  std::lock_guard<std::mutex> lock(state.mutex);
  return EnsureApisLoadedLocked(state);
}

void LaunchFttKvRopeAttnKernel(
    const torch::Tensor& qkv, torch::Tensor& k_cache, torch::Tensor& v_cache,
    const torch::Tensor& slots, const torch::Tensor& step_pos,
    const torch::Tensor& valid_len, const torch::Tensor& cos_cached,
    const torch::Tensor& sin_cached, torch::Tensor& out) {
  TORCH_CHECK(FttCudaKernelsAvailable(),
              "LaunchFttKvRopeAttnKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
  const c10::Device dev = qkv.device();
  const auto dtype = qkv.scalar_type();
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kBFloat16,
              "qkv must have float32 or bfloat16 dtype");

  TORCH_CHECK(qkv.dim() == 5 && qkv.size(2) == 3 && qkv.size(4) == 64 &&
                  qkv.is_contiguous(),
              "qkv must be contiguous [B, F, 3, H, 64]");
  const int64_t B = qkv.size(0);
  const int64_t F = qkv.size(1);
  const int64_t H = qkv.size(3);

  TORCH_CHECK(k_cache.device() == dev && k_cache.scalar_type() == dtype &&
                  k_cache.dim() == 5 && k_cache.is_contiguous() &&
                  k_cache.size(1) == F && k_cache.size(2) == H &&
                  k_cache.size(3) > 0 && k_cache.size(4) == 64,
              "k_cache must be contiguous [max_slots, F, H, W, 64] matching "
              "qkv device/dtype");
  TORCH_CHECK(v_cache.device() == dev && v_cache.scalar_type() == dtype &&
                  v_cache.sizes() == k_cache.sizes() && v_cache.is_contiguous(),
              "v_cache must be contiguous with same shape/device/dtype as "
              "k_cache");
  const int64_t max_slots = k_cache.size(0);
  const int64_t W = k_cache.size(3);
  TORCH_CHECK(max_slots > 0, "k_cache max_slots must be positive");

  TORCH_CHECK(slots.device() == dev && slots.scalar_type() == torch::kInt64 &&
                  slots.dim() == 1 && slots.size(0) == B &&
                  slots.is_contiguous(),
              "slots must be contiguous int64 [B] on qkv device");
  TORCH_CHECK(step_pos.device() == dev &&
                  step_pos.scalar_type() == torch::kInt64 &&
                  step_pos.dim() == 1 && step_pos.size(0) == max_slots &&
                  step_pos.is_contiguous(),
              "step_pos must be contiguous int64 [max_slots] on qkv device");
  TORCH_CHECK(valid_len.device() == dev &&
                  valid_len.scalar_type() == torch::kInt64 &&
                  valid_len.dim() == 1 && valid_len.size(0) == max_slots &&
                  valid_len.is_contiguous(),
              "valid_len must be contiguous int64 [max_slots] on qkv device");

  TORCH_CHECK(cos_cached.device() == dev &&
                  cos_cached.scalar_type() == torch::kFloat32 &&
                  cos_cached.dim() == 2 && cos_cached.size(0) > 0 &&
                  cos_cached.size(1) == 64 && cos_cached.is_contiguous(),
              "cos_cached must be contiguous float32 [max_rope_len, 64] on qkv "
              "device");
  TORCH_CHECK(sin_cached.device() == dev &&
                  sin_cached.scalar_type() == torch::kFloat32 &&
                  sin_cached.sizes() == cos_cached.sizes() &&
                  sin_cached.is_contiguous(),
              "sin_cached must be contiguous float32 matching cos_cached");
  const int64_t max_rope_len = cos_cached.size(0);

  TORCH_CHECK(out.device() == dev && out.scalar_type() == dtype &&
                  out.dim() == 4 && out.size(0) == B && out.size(1) == F &&
                  out.size(2) == H && out.size(3) == 64 && out.is_contiguous(),
              "out must be contiguous [B, F, H, 64] matching qkv device/dtype");

  if (B == 0 || F == 0 || H == 0) {
    return;
  }

  const int64_t grid_x = B * F * H;
  TORCH_CHECK(grid_x <= std::numeric_limits<unsigned int>::max(),
              "LaunchFttKvRopeAttnKernel gridDimX overflow");

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());
  CUfunction fn = (dtype == torch::kBFloat16) ? mod.attn_bf16 : mod.attn_f32;

  const void* qkv_ptr = qkv.data_ptr();
  void* k_ptr = k_cache.data_ptr();
  void* v_ptr = v_cache.data_ptr();
  const void* slots_ptr = slots.data_ptr();
  const void* step_pos_ptr = step_pos.data_ptr();
  const void* valid_len_ptr = valid_len.data_ptr();
  const void* cos_ptr = cos_cached.data_ptr();
  const void* sin_ptr = sin_cached.data_ptr();
  void* out_ptr = out.data_ptr();
  long long b_ll = B;
  long long f_ll = F;
  long long h_ll = H;
  long long w_ll = W;
  long long max_rope_ll = max_rope_len;

  void* params[] = {&qkv_ptr,  &k_ptr,      &v_ptr,        &slots_ptr,
                    &step_pos_ptr, &valid_len_ptr, &cos_ptr, &sin_ptr,
                    &out_ptr,  &b_ll,       &f_ll,         &h_ll,
                    &w_ll,     &max_rope_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      fn, static_cast<unsigned int>(grid_x), 1u, 1u, 32u, 1u, 1u, 0u, stream,
      params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_kv_rope_attn) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttAdvanceKvPosKernel(const torch::Tensor& slots,
                                 torch::Tensor& step_pos,
                                 torch::Tensor& valid_len,
                                 int64_t temporal_window) {
  TORCH_CHECK(FttCudaKernelsAvailable(),
              "LaunchFttAdvanceKvPosKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(temporal_window > 0, "temporal_window must be positive");
  TORCH_CHECK(slots.is_cuda(), "slots must be a CUDA tensor");
  const c10::Device dev = slots.device();

  TORCH_CHECK(slots.dim() == 1 && slots.scalar_type() == torch::kInt64 &&
                  slots.is_contiguous(),
              "slots must be contiguous int64 [B] on CUDA");
  TORCH_CHECK(step_pos.device() == dev && step_pos.dim() == 1 &&
                  step_pos.scalar_type() == torch::kInt64 &&
                  step_pos.is_contiguous(),
              "step_pos must be contiguous int64 [max_slots] on slots device");
  TORCH_CHECK(valid_len.device() == dev && valid_len.dim() == 1 &&
                  valid_len.scalar_type() == torch::kInt64 &&
                  valid_len.is_contiguous() &&
                  valid_len.size(0) == step_pos.size(0),
              "valid_len must be contiguous int64 [max_slots] matching "
              "step_pos");

  const int64_t B = slots.size(0);
  if (B == 0) {
    return;
  }

  const int64_t grid_x = (B + 255) / 256;
  TORCH_CHECK(grid_x <= std::numeric_limits<unsigned int>::max(),
              "LaunchFttAdvanceKvPosKernel gridDimX overflow");

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());

  const void* slots_ptr = slots.data_ptr();
  void* step_pos_ptr = step_pos.data_ptr();
  void* valid_len_ptr = valid_len.data_ptr();
  long long b_ll = B;
  long long w_ll = temporal_window;

  void* params[] = {&slots_ptr, &step_pos_ptr, &valid_len_ptr, &b_ll, &w_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      mod.adv, static_cast<unsigned int>(grid_x), 1u, 1u, 256u, 1u, 1u, 0u,
      stream, params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_advance_kv_pos) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttKvRopeAttnInt8KvKernel(
    const torch::Tensor& qkv,
    torch::Tensor& k_cache_i8, torch::Tensor& v_cache_i8,
    torch::Tensor& k_scale_bf16, torch::Tensor& v_scale_bf16,
    const torch::Tensor& slots, const torch::Tensor& step_pos,
    const torch::Tensor& valid_len, const torch::Tensor& cos_cached,
    const torch::Tensor& sin_cached, torch::Tensor& out) {
  TORCH_CHECK(
      FttCudaKernelsAvailable(),
      "LaunchFttKvRopeAttnInt8KvKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
  const c10::Device dev = qkv.device();
  TORCH_CHECK(qkv.scalar_type() == torch::kBFloat16,
              "qkv must have bfloat16 dtype");

  TORCH_CHECK(qkv.dim() == 5 && qkv.size(2) == 3 && qkv.size(4) == 64 &&
                  qkv.is_contiguous(),
              "qkv must be contiguous [B, F, 3, H, 64]");
  const int64_t B = qkv.size(0);
  const int64_t F = qkv.size(1);
  const int64_t H = qkv.size(3);

  TORCH_CHECK(k_cache_i8.device() == dev &&
                  k_cache_i8.scalar_type() == torch::kInt8 &&
                  k_cache_i8.dim() == 5 && k_cache_i8.is_contiguous() &&
                  k_cache_i8.size(1) == F && k_cache_i8.size(2) == H &&
                  k_cache_i8.size(3) > 0 && k_cache_i8.size(4) == 64,
              "k_cache_i8 must be contiguous int8 [max_slots, F, H, W, 64] on "
              "qkv device");
  TORCH_CHECK(v_cache_i8.device() == dev &&
                  v_cache_i8.scalar_type() == torch::kInt8 &&
                  v_cache_i8.sizes() == k_cache_i8.sizes() &&
                  v_cache_i8.is_contiguous(),
              "v_cache_i8 must be contiguous int8 matching k_cache_i8");
  const int64_t max_slots = k_cache_i8.size(0);
  const int64_t W = k_cache_i8.size(3);
  TORCH_CHECK(max_slots > 0, "k_cache_i8 max_slots must be positive");

  TORCH_CHECK(k_scale_bf16.device() == dev &&
                  k_scale_bf16.scalar_type() == torch::kBFloat16 &&
                  k_scale_bf16.dim() == 4 && k_scale_bf16.is_contiguous() &&
                  k_scale_bf16.size(0) == max_slots &&
                  k_scale_bf16.size(1) == F && k_scale_bf16.size(2) == H &&
                  k_scale_bf16.size(3) == W,
              "k_scale_bf16 must be contiguous bfloat16 [max_slots, F, H, W] "
              "on qkv device");
  TORCH_CHECK(v_scale_bf16.device() == dev &&
                  v_scale_bf16.scalar_type() == torch::kBFloat16 &&
                  v_scale_bf16.sizes() == k_scale_bf16.sizes() &&
                  v_scale_bf16.is_contiguous(),
              "v_scale_bf16 must be contiguous bfloat16 matching k_scale_bf16");

  TORCH_CHECK(slots.device() == dev && slots.scalar_type() == torch::kInt64 &&
                  slots.dim() == 1 && slots.size(0) == B &&
                  slots.is_contiguous(),
              "slots must be contiguous int64 [B] on qkv device");
  TORCH_CHECK(step_pos.device() == dev &&
                  step_pos.scalar_type() == torch::kInt64 &&
                  step_pos.dim() == 1 && step_pos.size(0) == max_slots &&
                  step_pos.is_contiguous(),
              "step_pos must be contiguous int64 [max_slots] on qkv device");
  TORCH_CHECK(valid_len.device() == dev &&
                  valid_len.scalar_type() == torch::kInt64 &&
                  valid_len.dim() == 1 && valid_len.size(0) == max_slots &&
                  valid_len.is_contiguous(),
              "valid_len must be contiguous int64 [max_slots] on qkv device");

  TORCH_CHECK(cos_cached.device() == dev &&
                  cos_cached.scalar_type() == torch::kFloat32 &&
                  cos_cached.dim() == 2 && cos_cached.size(0) > 0 &&
                  cos_cached.size(1) == 64 && cos_cached.is_contiguous(),
              "cos_cached must be contiguous float32 [max_rope_len, 64] on qkv "
              "device");
  TORCH_CHECK(sin_cached.device() == dev &&
                  sin_cached.scalar_type() == torch::kFloat32 &&
                  sin_cached.sizes() == cos_cached.sizes() &&
                  sin_cached.is_contiguous(),
              "sin_cached must be contiguous float32 matching cos_cached");
  const int64_t max_rope_len = cos_cached.size(0);

  TORCH_CHECK(out.device() == dev && out.scalar_type() == torch::kBFloat16 &&
                  out.dim() == 4 && out.size(0) == B && out.size(1) == F &&
                  out.size(2) == H && out.size(3) == 64 && out.is_contiguous(),
              "out must be contiguous bfloat16 [B, F, H, 64] on qkv device");

  if (B == 0 || F == 0 || H == 0) {
    return;
  }

  const int64_t grid_x = B * F * H;
  TORCH_CHECK(grid_x <= std::numeric_limits<unsigned int>::max(),
              "LaunchFttKvRopeAttnInt8KvKernel gridDimX overflow");

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());

  const void* qkv_ptr = qkv.data_ptr();
  void* k_ptr = k_cache_i8.data_ptr();
  void* v_ptr = v_cache_i8.data_ptr();
  void* ks_ptr = k_scale_bf16.data_ptr();
  void* vs_ptr = v_scale_bf16.data_ptr();
  const void* slots_ptr = slots.data_ptr();
  const void* step_pos_ptr = step_pos.data_ptr();
  const void* valid_len_ptr = valid_len.data_ptr();
  const void* cos_ptr = cos_cached.data_ptr();
  const void* sin_ptr = sin_cached.data_ptr();
  void* out_ptr = out.data_ptr();
  long long b_ll = B;
  long long f_ll = F;
  long long h_ll = H;
  long long w_ll = W;
  long long max_rope_ll = max_rope_len;

  void* params[] = {&qkv_ptr,  &k_ptr,      &v_ptr,        &ks_ptr,
                    &vs_ptr,   &slots_ptr,  &step_pos_ptr, &valid_len_ptr,
                    &cos_ptr,  &sin_ptr,    &out_ptr,      &b_ll,
                    &f_ll,     &h_ll,       &w_ll,         &max_rope_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      mod.attn_bf16_int8kv, static_cast<unsigned int>(grid_x), 1u, 1u, 32u, 1u,
      1u, 0u, stream, params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_kv_rope_attn_bf16_int8kv) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttCopySlotsBytesKernel(
    torch::Tensor& buf,
    const torch::Tensor& src_slots,
    const torch::Tensor& dst_slots) {
  TORCH_CHECK(FttCudaKernelsAvailable(),
              "LaunchFttCopySlotsBytesKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(buf.is_cuda() && buf.is_contiguous() && buf.dim() >= 1,
              "buf must be a contiguous CUDA tensor with dim >= 1");
  const c10::Device dev = buf.device();
  TORCH_CHECK(src_slots.device() == dev &&
                  src_slots.scalar_type() == torch::kInt64 &&
                  src_slots.dim() == 1 && src_slots.is_contiguous(),
              "src_slots must be contiguous int64 [N] on buf device");
  TORCH_CHECK(dst_slots.device() == dev &&
                  dst_slots.scalar_type() == torch::kInt64 &&
                  dst_slots.dim() == 1 && dst_slots.is_contiguous() &&
                  dst_slots.size(0) == src_slots.size(0),
              "dst_slots must be contiguous int64 matching src_slots");

  const int64_t num_pairs = src_slots.size(0);
  if (num_pairs == 0 || buf.numel() == 0) {
    return;
  }
  TORCH_CHECK(buf.size(0) > 0, "buf size(0) must be positive");
  const int64_t row_bytes =
      (buf.numel() / buf.size(0)) * static_cast<int64_t>(buf.element_size());
  TORCH_CHECK(row_bytes % 4 == 0,
              "LaunchFttCopySlotsBytesKernel requires row_bytes divisible by 4");
  const int64_t u32_per_slot = row_bytes / 4;
  if (u32_per_slot == 0) {
    return;
  }

  TORCH_CHECK(num_pairs <= 65535,
              "LaunchFttCopySlotsBytesKernel num_pairs exceeds gridDim.y limit");
  const int64_t grid_x =
      std::min<int64_t>((u32_per_slot + 255) / 256, 65535);

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());

  void* buf_ptr = buf.data_ptr();
  const void* src_ptr = src_slots.data_ptr();
  const void* dst_ptr = dst_slots.data_ptr();
  long long num_pairs_ll = num_pairs;
  long long u32_per_slot_ll = u32_per_slot;

  void* params[] = {&buf_ptr, &src_ptr, &dst_ptr, &num_pairs_ll,
                    &u32_per_slot_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      mod.copy_u32, static_cast<unsigned int>(grid_x),
      static_cast<unsigned int>(num_pairs), 1u, 256u, 1u, 1u, 0u, stream,
      params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_copy_slots_u32) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttSwiGluFwdKernel(const torch::Tensor& gu, torch::Tensor& out) {
  TORCH_CHECK(FttCudaKernelsAvailable(),
              "LaunchFttSwiGluFwdKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(gu.is_cuda(), "gu must be a CUDA tensor");
  const c10::Device dev = gu.device();
  const auto dtype = gu.scalar_type();
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kBFloat16,
              "gu must have float32 or bfloat16 dtype");
  TORCH_CHECK(gu.dim() >= 1 && gu.size(-1) % 2 == 0 && gu.is_contiguous(),
              "gu must be contiguous [..., 2*H]");
  const int64_t H = gu.size(-1) / 2;

  TORCH_CHECK(out.device() == dev && out.scalar_type() == dtype &&
                  out.is_contiguous() && out.dim() == gu.dim() &&
                  out.size(-1) == H,
              "out must be contiguous [..., H] matching gu device/dtype");
  int64_t rows = 1;
  for (int64_t d = 0; d < gu.dim() - 1; ++d) {
    TORCH_CHECK(out.size(d) == gu.size(d),
                "out leading shape mismatch with gu at dim ", d);
    rows *= gu.size(d);
  }
  if (rows == 0 || H == 0) {
    return;
  }

  const int64_t total = rows * H;
  const int64_t grid_x = std::min<int64_t>((total + 255) / 256, 1048576);

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());
  CUfunction fn =
      (dtype == torch::kBFloat16) ? mod.swiglu_fwd_bf16 : mod.swiglu_fwd_f32;

  const void* gu_ptr = gu.data_ptr();
  void* out_ptr = out.data_ptr();
  long long rows_ll = rows;
  long long h_ll = H;
  void* params[] = {&gu_ptr, &out_ptr, &rows_ll, &h_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      fn, static_cast<unsigned int>(grid_x), 1u, 1u, 256u, 1u, 1u, 0u, stream,
      params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_swiglu_fwd) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttSwiGluBwdKernel(const torch::Tensor& grad_out,
                              const torch::Tensor& gu,
                              torch::Tensor& grad_gu) {
  TORCH_CHECK(FttCudaKernelsAvailable(),
              "LaunchFttSwiGluBwdKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(gu.is_cuda(), "gu must be a CUDA tensor");
  const c10::Device dev = gu.device();
  const auto dtype = gu.scalar_type();
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kBFloat16,
              "gu must have float32 or bfloat16 dtype");
  TORCH_CHECK(gu.dim() >= 1 && gu.size(-1) % 2 == 0 && gu.is_contiguous(),
              "gu must be contiguous [..., 2*H]");
  const int64_t H = gu.size(-1) / 2;

  TORCH_CHECK(grad_out.device() == dev && grad_out.scalar_type() == dtype &&
                  grad_out.is_contiguous() && grad_out.dim() == gu.dim() &&
                  grad_out.size(-1) == H,
              "grad_out must be contiguous [..., H] matching gu device/dtype");
  TORCH_CHECK(grad_gu.device() == dev && grad_gu.scalar_type() == dtype &&
                  grad_gu.is_contiguous() && grad_gu.sizes() == gu.sizes(),
              "grad_gu must be contiguous matching gu shape/device/dtype");
  int64_t rows = 1;
  for (int64_t d = 0; d < gu.dim() - 1; ++d) {
    TORCH_CHECK(grad_out.size(d) == gu.size(d),
                "grad_out leading shape mismatch with gu at dim ", d);
    rows *= gu.size(d);
  }
  if (rows == 0 || H == 0) {
    return;
  }

  const int64_t total = rows * H;
  const int64_t grid_x = std::min<int64_t>((total + 255) / 256, 1048576);

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());
  CUfunction fn =
      (dtype == torch::kBFloat16) ? mod.swiglu_bwd_bf16 : mod.swiglu_bwd_f32;

  const void* dy_ptr = grad_out.data_ptr();
  const void* gu_ptr = gu.data_ptr();
  void* dgu_ptr = grad_gu.data_ptr();
  long long rows_ll = rows;
  long long h_ll = H;
  void* params[] = {&dy_ptr, &gu_ptr, &dgu_ptr, &rows_ll, &h_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      fn, static_cast<unsigned int>(grid_x), 1u, 1u, 256u, 1u, 1u, 0u, stream,
      params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_swiglu_bwd) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttTempQkvPermuteRopeFwdKernel(
    const torch::Tensor& qkv, const torch::Tensor& cos_bf,
    const torch::Tensor& sin_bf, int64_t B, int64_t T, int64_t F, int64_t H,
    int64_t head_dim, torch::Tensor& q_out, torch::Tensor& k_out,
    torch::Tensor& v_out) {
  TORCH_CHECK(
      FttCudaKernelsAvailable(),
      "LaunchFttTempQkvPermuteRopeFwdKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(B >= 0 && T >= 0 && F >= 0 && H > 0 && head_dim > 0 &&
                  head_dim % 2 == 0,
              "Invalid dimensions for LaunchFttTempQkvPermuteRopeFwdKernel");
  TORCH_CHECK(qkv.is_cuda(), "qkv must be a CUDA tensor");
  const c10::Device dev = qkv.device();
  const auto dtype = qkv.scalar_type();
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kBFloat16,
              "qkv must have float32 or bfloat16 dtype");
  TORCH_CHECK(qkv.dim() == 4 && qkv.size(0) == B && qkv.size(1) == T &&
                  qkv.size(2) == F && qkv.size(3) == 3 * H * head_dim &&
                  qkv.is_contiguous(),
              "qkv must be contiguous [B, T, F, 3*H*head_dim]");

  auto check_rope_tensor = [&](const torch::Tensor& t, const char* name) {
    const bool shape_ok =
        (t.dim() == 4 && t.size(0) == B * F && t.size(1) == 1 &&
         t.size(2) == T && t.size(3) == head_dim) ||
        (t.dim() == 3 && t.size(0) == B * F && t.size(1) == T &&
         t.size(2) == head_dim);
    TORCH_CHECK(t.device() == dev && t.scalar_type() == dtype &&
                    t.is_contiguous() && shape_ok,
                name,
                " must be contiguous [B*F, 1, T, head_dim] or "
                "[B*F, T, head_dim] matching qkv device/dtype");
  };
  check_rope_tensor(cos_bf, "cos_bf");
  check_rope_tensor(sin_bf, "sin_bf");

  auto check_out_tensor = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device() == dev && t.scalar_type() == dtype &&
                    t.is_contiguous() && t.dim() == 4 && t.size(0) == B * F &&
                    t.size(1) == H && t.size(2) == T && t.size(3) == head_dim,
                name,
                " must be contiguous [B*F, H, T, head_dim] matching qkv "
                "device/dtype");
  };
  check_out_tensor(q_out, "q_out");
  check_out_tensor(k_out, "k_out");
  check_out_tensor(v_out, "v_out");

  if (B == 0 || T == 0 || F == 0) {
    return;
  }

  const int64_t half = head_dim / 2;
  const int64_t total_pairs = B * T * F * H * half;
  const int64_t grid_x =
      std::min<int64_t>((total_pairs + 255) / 256, 1048576);

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());
  CUfunction fn = (dtype == torch::kBFloat16) ? mod.temp_qkv_rope_fwd_bf16
                                              : mod.temp_qkv_rope_fwd_f32;

  const void* qkv_ptr = qkv.data_ptr();
  const void* cos_ptr = cos_bf.data_ptr();
  const void* sin_ptr = sin_bf.data_ptr();
  void* q_ptr = q_out.data_ptr();
  void* k_ptr = k_out.data_ptr();
  void* v_ptr = v_out.data_ptr();
  long long b_ll = B;
  long long t_ll = T;
  long long f_ll = F;
  long long h_ll = H;
  long long hd_ll = head_dim;

  void* params[] = {&qkv_ptr, &cos_ptr, &sin_ptr, &q_ptr, &k_ptr, &v_ptr,
                    &b_ll,    &t_ll,    &f_ll,    &h_ll,  &hd_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      fn, static_cast<unsigned int>(grid_x), 1u, 1u, 256u, 1u, 1u, 0u, stream,
      params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_temp_qkv_rope_fwd) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttTempQkvPermuteRopeBwdKernel(
    const torch::Tensor& dq_rot, const torch::Tensor& dk_rot,
    const torch::Tensor& dv, const torch::Tensor& cos_bf,
    const torch::Tensor& sin_bf, int64_t B, int64_t T, int64_t F, int64_t H,
    int64_t head_dim, torch::Tensor& dqkv_out) {
  TORCH_CHECK(
      FttCudaKernelsAvailable(),
      "LaunchFttTempQkvPermuteRopeBwdKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(B >= 0 && T >= 0 && F >= 0 && H > 0 && head_dim > 0 &&
                  head_dim % 2 == 0,
              "Invalid dimensions for LaunchFttTempQkvPermuteRopeBwdKernel");
  TORCH_CHECK(dq_rot.is_cuda(), "dq_rot must be a CUDA tensor");
  const c10::Device dev = dq_rot.device();
  const auto dtype = dq_rot.scalar_type();
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kBFloat16,
              "dq_rot must have float32 or bfloat16 dtype");

  auto check_in_tensor = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device() == dev && t.scalar_type() == dtype &&
                    t.is_contiguous() && t.dim() == 4 && t.size(0) == B * F &&
                    t.size(1) == H && t.size(2) == T && t.size(3) == head_dim,
                name,
                " must be contiguous [B*F, H, T, head_dim] matching dq_rot "
                "device/dtype");
  };
  check_in_tensor(dq_rot, "dq_rot");
  check_in_tensor(dk_rot, "dk_rot");
  check_in_tensor(dv, "dv");

  auto check_rope_tensor = [&](const torch::Tensor& t, const char* name) {
    const bool shape_ok =
        (t.dim() == 4 && t.size(0) == B * F && t.size(1) == 1 &&
         t.size(2) == T && t.size(3) == head_dim) ||
        (t.dim() == 3 && t.size(0) == B * F && t.size(1) == T &&
         t.size(2) == head_dim);
    TORCH_CHECK(t.device() == dev && t.scalar_type() == dtype &&
                    t.is_contiguous() && shape_ok,
                name,
                " must be contiguous [B*F, 1, T, head_dim] or "
                "[B*F, T, head_dim] matching dq_rot device/dtype");
  };
  check_rope_tensor(cos_bf, "cos_bf");
  check_rope_tensor(sin_bf, "sin_bf");

  TORCH_CHECK(dqkv_out.device() == dev && dqkv_out.scalar_type() == dtype &&
                  dqkv_out.is_contiguous() && dqkv_out.dim() == 4 &&
                  dqkv_out.size(0) == B && dqkv_out.size(1) == T &&
                  dqkv_out.size(2) == F &&
                  dqkv_out.size(3) == 3 * H * head_dim,
              "dqkv_out must be contiguous [B, T, F, 3*H*head_dim] matching "
              "dq_rot device/dtype");

  if (B == 0 || T == 0 || F == 0) {
    return;
  }

  const int64_t half = head_dim / 2;
  const int64_t total_pairs = B * T * F * H * half;
  const int64_t grid_x =
      std::min<int64_t>((total_pairs + 255) / 256, 1048576);

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());
  CUfunction fn = (dtype == torch::kBFloat16) ? mod.temp_qkv_rope_bwd_bf16
                                              : mod.temp_qkv_rope_bwd_f32;

  const void* dq_ptr = dq_rot.data_ptr();
  const void* dk_ptr = dk_rot.data_ptr();
  const void* dv_ptr = dv.data_ptr();
  const void* cos_ptr = cos_bf.data_ptr();
  const void* sin_ptr = sin_bf.data_ptr();
  void* dqkv_ptr = dqkv_out.data_ptr();
  long long b_ll = B;
  long long t_ll = T;
  long long f_ll = F;
  long long h_ll = H;
  long long hd_ll = head_dim;

  void* params[] = {&dq_ptr, &dk_ptr, &dv_ptr, &cos_ptr, &sin_ptr, &dqkv_ptr,
                    &b_ll,   &t_ll,   &f_ll,   &h_ll,    &hd_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      fn, static_cast<unsigned int>(grid_x), 1u, 1u, 256u, 1u, 1u, 0u, stream,
      params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_temp_qkv_rope_bwd) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttQuantizeBf16ToFp8Kernel(const torch::Tensor& x_bf16,
                                      torch::Tensor& x_fp8,
                                      torch::Tensor& x_scale_f32) {
  TORCH_CHECK(
      FttCudaKernelsAvailable(),
      "LaunchFttQuantizeBf16ToFp8Kernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(x_bf16.is_cuda(), "x_bf16 must be a CUDA tensor");
  TORCH_CHECK(x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.is_contiguous(),
              "x_bf16 must be contiguous bfloat16");
  const c10::Device dev = x_bf16.device();
  TORCH_CHECK(x_fp8.device() == dev &&
                  x_fp8.scalar_type() == torch::kFloat8_e4m3fn &&
                  x_fp8.is_contiguous() && x_fp8.numel() == x_bf16.numel(),
              "x_fp8 must be contiguous float8_e4m3fn matching x_bf16 numel/device");
  TORCH_CHECK(x_scale_f32.device() == dev &&
                  x_scale_f32.scalar_type() == torch::kFloat32 &&
                  x_scale_f32.is_contiguous() && x_scale_f32.numel() == 1,
              "x_scale_f32 must be contiguous float32 with numel == 1 on x_bf16 device");

  const int64_t numel = x_bf16.numel();
  if (numel == 0) {
    x_scale_f32.fill_(1e-12f * (1.0f / 440.0f));
    return;
  }

  TORCH_CHECK(numel % 8 == 0,
              "LaunchFttQuantizeBf16ToFp8Kernel requires numel divisible by 8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x_bf16.data_ptr()) % 16 == 0,
              "LaunchFttQuantizeBf16ToFp8Kernel requires 16-byte aligned x_bf16");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x_fp8.data_ptr()) % 8 == 0,
              "LaunchFttQuantizeBf16ToFp8Kernel requires 8-byte aligned x_fp8");

  const int64_t num_vec8 = numel / 8;
  const int64_t red_blocks = std::min<int64_t>(128, (num_vec8 + 255) / 256);
  const int64_t quant_blocks =
      std::min<int64_t>((num_vec8 + 255) / 256, 65535);

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());

  torch::Tensor block_max =
      torch::empty({red_blocks}, x_bf16.options().dtype(torch::kFloat32));

  const void* src_ptr = x_bf16.data_ptr();
  void* block_max_ptr = block_max.data_ptr();
  long long num_vec8_ll = num_vec8;
  void* params1[] = {&src_ptr, &block_max_ptr, &num_vec8_ll};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      mod.bf16_amax_blocks, static_cast<unsigned int>(red_blocks), 1u, 1u, 256u,
      1u, 1u, 0u, stream, params1, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_bf16_amax_blocks) failed: ",
              FormatCuError(state.cu, res));

  const void* block_max_cptr = block_max.data_ptr();
  void* dst_ptr = x_fp8.data_ptr();
  void* scale_ptr = x_scale_f32.data_ptr();
  int num_blocks_red = static_cast<int>(red_blocks);
  void* params2[] = {&src_ptr,   &block_max_cptr, &dst_ptr,
                     &scale_ptr, &num_vec8_ll,    &num_blocks_red};

  res = state.cu.cuLaunchKernel(
      mod.bf16_to_fp8_e4m3, static_cast<unsigned int>(quant_blocks), 1u, 1u,
      256u, 1u, 1u, 0u, stream, params2, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_bf16_to_fp8_e4m3) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttAddRmsNormKernel(
    const torch::Tensor& residual,
    const torch::Tensor& delta,
    const torch::Tensor& weight,
    double eps,
    torch::Tensor& out_residual,
    torch::Tensor& out_normed,
    bool write_residual) {
  TORCH_CHECK(FttCudaKernelsAvailable(),
              "LaunchFttAddRmsNormKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(residual.is_cuda(), "residual must be a CUDA tensor");
  const c10::Device dev = residual.device();
  TORCH_CHECK(residual.scalar_type() == torch::kBFloat16 &&
                  residual.dim() >= 1 && residual.is_contiguous(),
              "residual must be contiguous bfloat16 [..., D]");
  const int64_t D = residual.size(-1);
  TORCH_CHECK(D > 0 && D <= std::numeric_limits<int>::max(),
              "residual D must be positive and fit in int");

  auto check_match = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device() == dev && t.scalar_type() == torch::kBFloat16 &&
                    t.is_contiguous() && t.sizes() == residual.sizes(),
                name,
                " must be contiguous bfloat16 matching residual shape/device");
  };
  check_match(delta, "delta");
  check_match(out_residual, "out_residual");
  check_match(out_normed, "out_normed");

  TORCH_CHECK(weight.device() == dev &&
                  weight.scalar_type() == torch::kBFloat16 &&
                  weight.dim() == 1 && weight.size(0) == D &&
                  weight.is_contiguous(),
              "weight must be contiguous bfloat16 [D] on residual device");

  const int64_t rows = residual.numel() / D;
  if (rows == 0) {
    return;
  }
  TORCH_CHECK(rows <= std::numeric_limits<unsigned int>::max(),
              "LaunchFttAddRmsNormKernel gridDimX overflow");

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());

  void* res_ptr = residual.data_ptr();
  const void* delta_ptr = delta.data_ptr();
  const void* w_ptr = weight.data_ptr();
  void* out_res_ptr = out_residual.data_ptr();
  void* out_norm_ptr = out_normed.data_ptr();
  long long rows_ll = rows;
  int d_i = static_cast<int>(D);
  float eps_f = static_cast<float>(eps);
  int write_res_i = write_residual ? 1 : 0;

  void* params[] = {&res_ptr,      &delta_ptr, &w_ptr, &out_res_ptr,
                    &out_norm_ptr, &rows_ll,   &d_i,   &eps_f,
                    &write_res_i};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      mod.add_rms_norm_bf16, static_cast<unsigned int>(rows), 1u, 1u, 32u, 1u,
      1u, 0u, stream, params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_add_rms_norm_bf16) failed: ",
              FormatCuError(state.cu, res));
}

void LaunchFttActionHeadGatherRmsNormKernel(
    const torch::Tensor& h,
    const torch::Tensor& row_idx,
    const torch::Tensor& field_idx,
    const torch::Tensor& action_id,
    const torch::Tensor& card_id,
    const torch::Tensor& space_id,
    const torch::Tensor& sem_out,
    const torch::Tensor& action_emb_w,
    const torch::Tensor& card_emb_w,
    const torch::Tensor& space_emb_w,
    const torch::Tensor& norm_w,
    double eps,
    torch::Tensor& out_normed) {
  TORCH_CHECK(
      FttCudaKernelsAvailable(),
      "LaunchFttActionHeadGatherRmsNormKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(h.is_cuda(), "h must be a CUDA tensor");
  const c10::Device dev = h.device();
  TORCH_CHECK(h.scalar_type() == torch::kBFloat16 && h.dim() == 3 &&
                  h.is_contiguous(),
              "h must be contiguous bfloat16 [N, F, D]");
  const int64_t N = h.size(0);
  const int64_t F = h.size(1);
  const int64_t D = h.size(2);
  TORCH_CHECK(F > 0 && F <= std::numeric_limits<int>::max() &&
                  D > 0 && D <= std::numeric_limits<int>::max(),
              "h F and D must be positive and fit in int");

  TORCH_CHECK(row_idx.device() == dev &&
                  row_idx.scalar_type() == torch::kInt64 &&
                  row_idx.dim() == 1 && row_idx.is_contiguous(),
              "row_idx must be contiguous int64 [M] on h device");
  const int64_t M = row_idx.size(0);

  auto check_idx = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device() == dev && t.scalar_type() == torch::kInt64 &&
                    t.dim() == 1 && t.size(0) == M && t.is_contiguous(),
                name, " must be contiguous int64 [M] on h device");
  };
  check_idx(field_idx, "field_idx");
  check_idx(action_id, "action_id");
  check_idx(card_id, "card_id");
  check_idx(space_id, "space_id");

  TORCH_CHECK(sem_out.device() == dev &&
                  sem_out.scalar_type() == torch::kBFloat16 &&
                  sem_out.dim() == 2 && sem_out.size(0) == M &&
                  sem_out.size(1) == D && sem_out.is_contiguous(),
              "sem_out must be contiguous bfloat16 [M, D] on h device");

  auto check_emb = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device() == dev && t.scalar_type() == torch::kBFloat16 &&
                    t.dim() == 2 && t.size(0) > 0 && t.size(1) == D &&
                    t.is_contiguous(),
                name, " must be contiguous bfloat16 [vocab > 0, D] on h device");
  };
  check_emb(action_emb_w, "action_emb_w");
  check_emb(card_emb_w, "card_emb_w");
  check_emb(space_emb_w, "space_emb_w");

  TORCH_CHECK(norm_w.device() == dev &&
                  norm_w.scalar_type() == torch::kBFloat16 &&
                  norm_w.dim() == 1 && norm_w.size(0) == 3 * D &&
                  norm_w.is_contiguous(),
              "norm_w must be contiguous bfloat16 [3*D] on h device");
  TORCH_CHECK(out_normed.device() == dev &&
                  out_normed.scalar_type() == torch::kBFloat16 &&
                  out_normed.dim() == 2 && out_normed.size(0) == M &&
                  out_normed.size(1) == 3 * D && out_normed.is_contiguous(),
              "out_normed must be contiguous bfloat16 [M, 3*D] on h device");

  if (M == 0) {
    return;
  }
  TORCH_CHECK(N > 0, "h batch size N must be positive when M > 0");
  TORCH_CHECK(M <= std::numeric_limits<unsigned int>::max(),
              "LaunchFttActionHeadGatherRmsNormKernel gridDimX overflow");

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());

  const void* h_ptr = h.data_ptr();
  const void* row_ptr = row_idx.data_ptr();
  const void* fld_ptr = field_idx.data_ptr();
  const void* act_ptr = action_id.data_ptr();
  const void* card_ptr = card_id.data_ptr();
  const void* space_ptr = space_id.data_ptr();
  const void* sem_ptr = sem_out.data_ptr();
  const void* act_w_ptr = action_emb_w.data_ptr();
  const void* card_w_ptr = card_emb_w.data_ptr();
  const void* space_w_ptr = space_emb_w.data_ptr();
  const void* norm_w_ptr = norm_w.data_ptr();
  void* out_ptr = out_normed.data_ptr();
  long long m_ll = M;
  long long n_ll = N;
  int f_i = static_cast<int>(F);
  int d_i = static_cast<int>(D);
  long long action_space_ll = action_emb_w.size(0);
  long long card_vocab_ll = card_emb_w.size(0);
  long long space_vocab_ll = space_emb_w.size(0);
  float eps_f = static_cast<float>(eps);

  void* params[] = {&h_ptr,           &row_ptr,    &fld_ptr,
                    &act_ptr,         &card_ptr,   &space_ptr,
                    &sem_ptr,         &act_w_ptr,  &card_w_ptr,
                    &space_w_ptr,     &norm_w_ptr, &out_ptr,
                    &m_ll,            &n_ll,       &f_i,
                    &d_i,             &action_space_ll,
                    &card_vocab_ll,   &space_vocab_ll,
                    &eps_f};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      mod.action_head_gather_rmsnorm_bf16, static_cast<unsigned int>(M), 1u, 1u,
      256u, 1u, 1u, 0u, stream, params, nullptr);
  TORCH_CHECK(
      res == CUDA_SUCCESS,
      "cuLaunchKernel(ftt_action_head_gather_rmsnorm_bf16) failed: ",
      FormatCuError(state.cu, res));
}

void LaunchFttCenterAndCapPackedLogitsKernel(
    const torch::Tensor& raw_logits,
    const torch::Tensor& row_offsets,
    int64_t num_rows,
    float logit_cap,
    torch::Tensor& out_f32) {
  TORCH_CHECK(
      FttCudaKernelsAvailable(),
      "LaunchFttCenterAndCapPackedLogitsKernel: FTT CUDA kernels are unavailable");
  TORCH_CHECK(num_rows >= 0 && num_rows <= std::numeric_limits<int>::max(),
              "Invalid num_rows for LaunchFttCenterAndCapPackedLogitsKernel");
  TORCH_CHECK(raw_logits.is_cuda(), "raw_logits must be a CUDA tensor");
  const c10::Device dev = raw_logits.device();
  const auto dtype = raw_logits.scalar_type();
  TORCH_CHECK(dtype == torch::kFloat32 || dtype == torch::kBFloat16,
              "raw_logits must have float32 or bfloat16 dtype");
  TORCH_CHECK(raw_logits.dim() == 1 && raw_logits.is_contiguous(),
              "raw_logits must be contiguous 1D [M]");
  const int64_t M = raw_logits.size(0);

  TORCH_CHECK(row_offsets.device() == dev &&
                  row_offsets.scalar_type() == torch::kInt64 &&
                  row_offsets.dim() == 1 &&
                  row_offsets.size(0) == num_rows + 1 &&
                  row_offsets.is_contiguous(),
              "row_offsets must be contiguous int64 [num_rows + 1] on "
              "raw_logits device");
  TORCH_CHECK(out_f32.device() == dev &&
                  out_f32.scalar_type() == torch::kFloat32 &&
                  out_f32.dim() == 1 && out_f32.size(0) == M &&
                  out_f32.is_contiguous(),
              "out_f32 must be contiguous float32 [M] on raw_logits device");

  if (M == 0 || num_rows == 0) {
    return;
  }

  c10::DeviceGuard device_guard(dev);
  CUstream stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
  const DeviceKernelModule& mod = GetOrCompileModule(dev.index());
  CUfunction fn = (dtype == torch::kBFloat16) ? mod.center_and_cap_logits_bf16
                                              : mod.center_and_cap_logits_f32;

  const void* raw_ptr = raw_logits.data_ptr();
  const void* off_ptr = row_offsets.data_ptr();
  void* out_ptr = out_f32.data_ptr();
  int num_rows_i = static_cast<int>(num_rows);
  float cap_f = logit_cap;
  void* params[] = {&raw_ptr, &off_ptr, &out_ptr, &num_rows_i, &cap_f};

  KernelRuntimeState& state = GetRuntimeState();
  CUresult res = state.cu.cuLaunchKernel(
      fn, static_cast<unsigned int>(num_rows), 1u, 1u, 32u, 1u, 1u, 0u, stream,
      params, nullptr);
  TORCH_CHECK(res == CUDA_SUCCESS,
              "cuLaunchKernel(ftt_center_and_cap_logits) failed: ",
              FormatCuError(state.cu, res));
}

}  // namespace dune_ftt
}  // namespace open_spiel

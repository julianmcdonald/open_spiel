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

  long long kv_base = ((slot * F + f) * H + h) * W * 64LL;
  long long write_off = kv_base + w_idx * 64LL;
  k_cache_i8[write_off + tid] = static_cast<signed char>(kq_lo);
  k_cache_i8[write_off + tid + 32] = static_cast<signed char>(kq_hi);
  v_cache_i8[write_off + tid] = static_cast<signed char>(vq_lo);
  v_cache_i8[write_off + tid + 32] = static_cast<signed char>(vq_hi);

  long long scale_base = ((slot * F + f) * H + h) * W;
  if (tid == 0) {
    k_scale_bf16[scale_base + w_idx] = k_sc_bf;
    v_scale_bf16[scale_base + w_idx] = v_sc_bf;
  }
  __syncwarp();

  const float attn_scale = 0.125f;
  float m = 0.0f;
  float l = 0.0f;
  float acc_lo = 0.0f;
  float acc_hi = 0.0f;

  for (long long w = 0; w < nv; ++w) {
    float kw_lo, kw_hi, vw_lo, vw_hi, ks, vs;
    if (w == w_idx) {
      kw_lo = static_cast<float>(kq_lo);
      kw_hi = static_cast<float>(kq_hi);
      vw_lo = static_cast<float>(vq_lo);
      vw_hi = static_cast<float>(vq_hi);
      ks = k_sc;
      vs = v_sc;
    } else {
      long long r_off = kv_base + w * 64LL;
      kw_lo = static_cast<float>(k_cache_i8[r_off + tid]);
      kw_hi = static_cast<float>(k_cache_i8[r_off + tid + 32]);
      vw_lo = static_cast<float>(v_cache_i8[r_off + tid]);
      vw_hi = static_cast<float>(v_cache_i8[r_off + tid + 32]);
      ks = bf16_to_f32(k_scale_bf16[scale_base + w]);
      vs = bf16_to_f32(v_scale_bf16[scale_base + w]);
    }

    float dot_raw = q_lo * kw_lo + q_hi * kw_hi;
    dot_raw += __shfl_xor_sync(0xffffffffu, dot_raw, 16);
    dot_raw += __shfl_xor_sync(0xffffffffu, dot_raw, 8);
    dot_raw += __shfl_xor_sync(0xffffffffu, dot_raw, 4);
    dot_raw += __shfl_xor_sync(0xffffffffu, dot_raw, 2);
    dot_raw += __shfl_xor_sync(0xffffffffu, dot_raw, 1);

    float score = dot_raw * ks * attn_scale;
    if (w == 0) {
      m = score;
      l = 1.0f;
      acc_lo = vs * vw_lo;
      acc_hi = vs * vw_hi;
    } else {
      float m_new = fmaxf(m, score);
      float alpha = expf(m - m_new);
      float p_w = expf(score - m_new);
      l = l * alpha + p_w;
      float p_vs = p_w * vs;
      acc_lo = acc_lo * alpha + p_vs * vw_lo;
      acc_hi = acc_hi * alpha + p_vs * vw_hi;
      m = m_new;
    }
  }

  float inv_l = 1.0f / l;
  out[out_base + tid] = f32_to_bf16(acc_lo * inv_l);
  out[out_base + tid + 32] = f32_to_bf16(acc_hi * inv_l);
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

}  // namespace dune_ftt
}  // namespace open_spiel

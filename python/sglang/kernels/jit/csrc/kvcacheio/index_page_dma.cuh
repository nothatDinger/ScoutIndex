#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "cuda_memcpy_batch.cuh"
#include <vector>

namespace sglang {

namespace index_dma {

// Independent intervals can use one copy-engine submission. Stream order is
// required: the last writer of a host key may be an earlier GPU compressor.
inline bool try_copy_batch(
    uint8_t* src, uint8_t* dst, const int64_t* bounds, int64_t count, int64_t page_bytes, cudaStream_t stream) {
#if !defined(USE_ROCM) && defined(CUDA_VERSION) && CUDA_VERSION >= 12080
  static const auto copy_fn = [] {
    int driver = 0;
    host::RuntimeDeviceCheck(cudaDriverGetVersion(&driver));
    return driver >= 12080 ? get_cuda_memcpy_batch_async() : nullptr;
  }();
  if (copy_fn == nullptr || stream == nullptr || stream == cudaStreamLegacy) {
    return false;
  }
  thread_local std::vector<void*> sources, destinations;
  thread_local std::vector<size_t> sizes;
  sources.resize(count);
  destinations.resize(count);
  sizes.resize(count);
  for (int64_t i = 0; i < count; ++i) {
    const auto first = bounds[2 * i], end = bounds[2 * i + 1];
    const auto offset = first * page_bytes;
    sources[i] = src + offset;
    destinations[i] = dst + offset;
    sizes[i] = (end - first) * page_bytes;
  }
  size_t first_copy = 0;
  cudaMemcpyAttributes attrs{};
  attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
  auto err = call_cuda_memcpy_batch_async(
      copy_fn, destinations.data(), sources.data(), sizes.data(), count, &attrs, &first_copy, 1, stream);
  if (err == cudaErrorNotSupported || err == cudaErrorCallRequiresNewerDriver || err == cudaErrorInvalidValue) {
    (void)cudaGetLastError();
    return false;
  }
  host::RuntimeDeviceCheck(err);
  return true;
#else
  return false;
#endif
}

// ranges holds sorted, disjoint [first_page, end_page) pairs on the CPU.
inline void
submit(tvm::ffi::TensorView src, tvm::ffi::TensorView dst, tvm::ffi::TensorView ranges, cudaStream_t stream) {
  using namespace host;
  auto pages = SymbolicSize{"pages"}, bytes = SymbolicSize{"bytes"};
  TensorMatcher({pages, bytes}).with_dtype<uint8_t>().with_device<kDLCPU, kDLGPUHost>().verify(src);
  TensorMatcher({pages, bytes}).with_dtype<uint8_t>().with_device<kDLGPU>().verify(dst);
  TensorMatcher({-1, 2}).with_dtype<int64_t>().with_device<kDLCPU>().verify(ranges);
  auto* source = static_cast<uint8_t*>(src.data_ptr());
  auto* target = static_cast<uint8_t*>(dst.data_ptr());
  const auto* bounds = static_cast<const int64_t*>(ranges.data_ptr());
  const auto page_bytes = src.size(1);
  // Check the complete plan before submitting any DMA from this layer.
  for (int64_t i = 0; i < ranges.size(0); ++i) {
    const auto first = bounds[2 * i], end = bounds[2 * i + 1];
    RuntimeCheck(0 <= first && first < end && end <= src.size(0), "index DMA page range out of bounds");
    RuntimeCheck(i == 0 || bounds[2 * i - 1] <= first, "index DMA ranges must be sorted and disjoint");
  }
  if (ranges.size(0) > 1 && try_copy_batch(source, target, bounds, ranges.size(0), page_bytes, stream)) {
    return;
  }
  for (int64_t i = 0; i < ranges.size(0); ++i) {
    const auto first = bounds[2 * i], end = bounds[2 * i + 1];
    const auto offset = first * page_bytes;
    RuntimeDeviceCheck(
        cudaMemcpyAsync(target + offset, source + offset, (end - first) * page_bytes, cudaMemcpyHostToDevice, stream));
  }
}

}  // namespace index_dma

inline void copy_index_page_ranges(tvm::ffi::TensorView src, tvm::ffi::TensorView dst, tvm::ffi::TensorView ranges) {
  index_dma::submit(src, dst, ranges, host::LaunchKernel::resolve_device(dst.device()));
}

// Called between graph segments on the live compute stream. Both events and
// the transfer stream belong to the cache and outlive every graph replay.
inline void prefetch_index_page_ranges(
    tvm::ffi::TensorView src,
    tvm::ffi::TensorView dst,
    tvm::ffi::TensorView ranges,
    int64_t transfer_stream,
    int64_t slot_free,
    int64_t slot_ready) {
  auto transfer = reinterpret_cast<cudaStream_t>(transfer_stream);
  auto released = reinterpret_cast<cudaEvent_t>(slot_free);
  auto ready = reinterpret_cast<cudaEvent_t>(slot_ready);
  host::RuntimeCheck(transfer && released && ready, "index DMA requires initialized stream and event handles");
  host::RuntimeDeviceCheck(cudaEventRecord(released, host::LaunchKernel::resolve_device(dst.device())));
  host::RuntimeDeviceCheck(cudaStreamWaitEvent(transfer, released, 0));
  index_dma::submit(src, dst, ranges, transfer);
  // A padding-only TP shard can have no pages. Consumers still need a fresh record.
  host::RuntimeDeviceCheck(cudaEventRecord(ready, transfer));
}

}  // namespace sglang

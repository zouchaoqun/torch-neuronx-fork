#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

#include "torch_neuronx/csrc/core/allocator/NeuronCachingAllocator.h"
#include "torch_neuronx/csrc/core/allocator/ScalarDeviceMemoryCache.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"

// Scalar cache tests that count or fail heap allocations. The heap watch below replaces the
// global operator new and operator delete for the whole test binary, and so stops ASan from
// checking new / delete mismatches in it. These tests have their own target for that reason.

using namespace c10_neuron;

// Global operator new for this test binary: counts this thread's allocations while a
// HeapAllocationWatch is alive, and fails the one that the watch names.
namespace {
thread_local bool g_watching_heap = false;
thread_local size_t g_heap_allocations = 0;
thread_local size_t g_failing_heap_allocation = SIZE_MAX;

class HeapAllocationWatch {
 public:
  explicit HeapAllocationWatch(size_t failing_allocation = SIZE_MAX) {
    g_heap_allocations = 0;
    g_failing_heap_allocation = failing_allocation;
    g_watching_heap = true;
  }
  ~HeapAllocationWatch() { g_watching_heap = false; }
  size_t allocations() const { return g_heap_allocations; }
};
}  // namespace

void* operator new(std::size_t size) {
  if (g_watching_heap && g_heap_allocations++ == g_failing_heap_allocation) {
    throw std::bad_alloc();
  }
  if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
    return ptr;
  }
  throw std::bad_alloc();
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace {
ScalarKey MakeKey(const void* data, size_t size) {
  ScalarKey key{};
  std::memcpy(key.bits.data(), data, size);
  return key;
}
}  // namespace

TEST(ScalarDeviceMemoryCacheHeapTest, AHitAllocatesNothing) {
  // Eager dispatch looks up every scalar argument, so a hit must not allocate.
  ScalarDeviceMemoryCache cache(/*device_id=*/0);
  int64_t val = 4123;
  auto key = MakeKey(&val, sizeof(val));
  auto [va, is_new] = cache.GetOrReserveVA(key, sizeof(val));
  ASSERT_TRUE(is_new);

  std::pair<void*, bool> hit{};
  size_t allocations = 0;
  {
    HeapAllocationWatch watch;
    hit = cache.GetOrReserveVA(key, sizeof(val));
    allocations = watch.allocations();
  }
  EXPECT_EQ(allocations, 0u);
  EXPECT_FALSE(hit.second);
  EXPECT_EQ(hit.first, va);
}

TEST(ScalarDeviceMemoryCacheHeapTest, RecordingAScalarOnAnotherStreamAllocatesNothing) {
  // A scalar entry records the default stream. A tensor that another stream made can be
  // recorded on that stream. The cache owns the slot, so that record must not allocate.
  ScalarDeviceMemoryCache cache(/*device_id=*/0);
  int64_t val = 4127;
  auto [va, is_new] = cache.GetOrReserveVA(MakeKey(&val, sizeof(val)), sizeof(val));
  ASSERT_TRUE(is_new);
  const c10::Device device(c10::DeviceType::PrivateUse1, 0);
  c10::DataPtr data_ptr(va, device);
  const c10::Stream other_stream(c10::Stream::UNSAFE, device, /*stream_id=*/32);

  size_t allocations = 0;
  {
    HeapAllocationWatch watch;
    NeuronCachingAllocator::recordStream(data_ptr, other_stream);
    allocations = watch.allocations();
  }
  EXPECT_EQ(allocations, 0u);
}

TEST(ScalarDeviceMemoryCacheHeapTest, AFailedAllocationOnAMissLeavesNoRegistration) {
  // Fail each heap allocation of a miss in turn, the registration's included. A miss that throws
  // must leave no cache entry: the next caller reserves the value again and counts one miss.
  // Each try is a first use: a new cache on a device that has no stats yet.
  static int next_cold_device = 64;
  auto& registry = at::neuron::metrics::DeviceMemoryStatsRegistry::Instance();
  int64_t val = 4125;
  auto key = MakeKey(&val, sizeof(val));
  size_t failing = 0;
  for (;; ++failing) {
    ASSERT_LT(failing, 16u) << "a miss should finish within 16 allocations";
    const int device = next_cold_device++;
    ScalarDeviceMemoryCache cache(device);
    std::pair<void*, bool> result{};
    bool threw = false;
    {
      HeapAllocationWatch watch(failing);
      try {
        result = cache.GetOrReserveVA(key, sizeof(val));
      } catch (const std::bad_alloc&) {
        threw = true;
      }
    }
    if (!threw) {
      EXPECT_TRUE(result.second);
      EXPECT_EQ(cache.Size(), 1u);
      const auto stats = registry.GetMemoryStats(device);
      EXPECT_EQ(stats.num_scalar_cache_misses, 1);
      EXPECT_EQ(stats.scalar_cache_size, 1);
      EXPECT_EQ(stats.num_scalar_cache_hits, 0);
      break;
    }
    EXPECT_EQ(cache.Size(), 0u) << "allocation " << failing;
    auto retry = cache.GetOrReserveVA(key, sizeof(val));
    EXPECT_TRUE(retry.second) << "allocation " << failing;
    const auto stats = registry.GetMemoryStats(device);
    EXPECT_EQ(stats.num_scalar_cache_misses, 1) << "allocation " << failing;
    EXPECT_EQ(stats.scalar_cache_size, 1) << "allocation " << failing;
    EXPECT_EQ(stats.num_scalar_cache_hits, 0) << "allocation " << failing;
  }
  EXPECT_GT(failing, 0u) << "the miss made no allocation to fail";
}

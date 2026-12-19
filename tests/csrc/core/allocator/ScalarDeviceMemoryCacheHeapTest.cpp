#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#include "torch_neuronx/csrc/core/allocator/NeuronCachingAllocator.h"
#include "torch_neuronx/csrc/core/allocator/ScalarDeviceMemoryCache.h"
#include "torch_neuronx/csrc/core/metrics/NeuronMetrics.h"

// Scalar cache tests that count or fail heap allocations. The heap watch below replaces the
// global operator new and operator delete for the whole test binary, and so stops ASan from
// checking new / delete mismatches in it. These tests have their own target for that reason.

using namespace c10_neuron;

// Global operator new for this test binary: counts this thread's allocations while a
// HeapAllocationWatch is alive, and fails the one that the watch names. It also records the size
// and the block of each counted allocation. A block stays recorded until it is freed, also after
// the watch ends. The records are fixed arrays, so they make no heap allocation.
namespace {
constexpr size_t kMaxWatchedAllocations = 32;
thread_local bool g_watching_heap = false;
thread_local size_t g_heap_allocations = 0;
thread_local size_t g_failing_heap_allocation = SIZE_MAX;
thread_local size_t g_allocation_sizes[kMaxWatchedAllocations];
thread_local void* g_unfreed_blocks[kMaxWatchedAllocations];
thread_local size_t g_unfreed_block_count = 0;

class HeapAllocationWatch {
 public:
  explicit HeapAllocationWatch(size_t failing_allocation = SIZE_MAX) {
    g_heap_allocations = 0;
    g_unfreed_block_count = 0;
    g_failing_heap_allocation = failing_allocation;
    g_watching_heap = true;
  }
  ~HeapAllocationWatch() { g_watching_heap = false; }
  size_t allocations() const { return g_heap_allocations; }
};

// The sizes of the allocations that the last watch counted, in order.
std::vector<size_t> WatchedAllocationSizes() {
  return std::vector<size_t>(
      g_allocation_sizes,
      g_allocation_sizes + std::min(g_heap_allocations, kMaxWatchedAllocations));
}

// The blocks that the last watch recorded and that are not freed yet, other than `kept`.
size_t UnfreedWatchedBlocks(const void* kept) {
  return static_cast<size_t>(std::count_if(g_unfreed_blocks,
                                           g_unfreed_blocks + g_unfreed_block_count,
                                           [kept](const void* block) { return block != kept; }));
}

void ForgetFreedBlock(void* ptr) noexcept {
  for (size_t i = 0; i < g_unfreed_block_count; ++i) {
    if (g_unfreed_blocks[i] == ptr) {
      g_unfreed_blocks[i] = g_unfreed_blocks[--g_unfreed_block_count];
      return;
    }
  }
}
}  // namespace

void* operator new(std::size_t size) {
  const bool watched = g_watching_heap;
  if (watched) {
    const size_t index = g_heap_allocations++;
    if (index < kMaxWatchedAllocations) {
      g_allocation_sizes[index] = size;
    }
    if (index == g_failing_heap_allocation) {
      throw std::bad_alloc();
    }
  }
  void* ptr = std::malloc(size == 0 ? 1 : size);
  if (!ptr) {
    throw std::bad_alloc();
  }
  if (watched && g_unfreed_block_count < kMaxWatchedAllocations) {
    g_unfreed_blocks[g_unfreed_block_count++] = ptr;
  }
  return ptr;
}
void operator delete(void* ptr) noexcept {
  ForgetFreedBlock(ptr);
  std::free(ptr);
}
void operator delete(void* ptr, std::size_t) noexcept {
  ForgetFreedBlock(ptr);
  std::free(ptr);
}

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

TEST(ScalarDeviceMemoryCacheHeapTest, AFailedMissFreesItsAllocationsAndCanBeRetried) {
  // Fail each heap allocation of a miss in turn, the registration's included. A miss that throws
  // must free each block that it allocated and leave no cache entry. The next caller then
  // reserves the value again and counts one miss.
  // Each trial starts from the same state: a new cache for a device with no stats, and the same
  // allocator registry. Each trial must make the allocations of a miss that fails nothing, up to
  // the failed one. The warm-up makes the first-use allocations of the two registries, so no
  // trial fails them.
  auto& stats_registry = at::neuron::metrics::DeviceMemoryStatsRegistry::Instance();
  constexpr int kMaxTrials = 16;
  constexpr int kFirstDevice = 64;
  constexpr int kWarmUpDevice = kFirstDevice + kMaxTrials + 1;
  int64_t val = 4125;
  const auto key = MakeKey(&val, sizeof(val));
  stats_registry.GetDeviceStats(kWarmUpDevice);
  {
    ScalarDeviceMemoryCache cache(kWarmUpDevice);
    cache.GetOrReserveVA(key, sizeof(val));
  }

  int device = kFirstDevice;
  std::vector<size_t> reference;
  {
    ScalarDeviceMemoryCache cache(device);
    std::pair<void*, bool> result{};
    {
      HeapAllocationWatch watch;
      result = cache.GetOrReserveVA(key, sizeof(val));
    }
    reference = WatchedAllocationSizes();
    EXPECT_TRUE(result.second);
    EXPECT_EQ(cache.Size(), 1u);
    const auto stats = stats_registry.GetMemoryStats(device);
    EXPECT_EQ(stats.num_scalar_cache_misses, 1);
    EXPECT_EQ(stats.scalar_cache_size, 1);
    EXPECT_EQ(stats.num_scalar_cache_hits, 0);
  }
  ASSERT_GT(reference.size(), 0u) << "the miss made no allocation to fail";
  ASSERT_LE(reference.size(), static_cast<size_t>(kMaxTrials))
      << "a miss should finish within 16 allocations";

  for (size_t failing = 0; failing < reference.size(); ++failing) {
    ++device;
    std::optional<ScalarDeviceMemoryCache> cache(std::in_place, device);
    bool threw = false;
    {
      HeapAllocationWatch watch(failing);
      try {
        cache->GetOrReserveVA(key, sizeof(val));
      } catch (const std::bad_alloc&) {
        threw = true;
      }
    }
    const auto sizes = WatchedAllocationSizes();
    ASSERT_TRUE(threw) << "allocation " << failing;
    ASSERT_TRUE(
        std::equal(sizes.begin(), sizes.end(), reference.begin(), reference.begin() + failing + 1))
        << "allocation " << failing << ": the trial did not start from the same state";

    EXPECT_EQ(cache->Size(), 0u) << "allocation " << failing;
    auto retry = cache->GetOrReserveVA(key, sizeof(val));
    EXPECT_TRUE(retry.second) << "allocation " << failing;
    const auto stats = stats_registry.GetMemoryStats(device);
    EXPECT_EQ(stats.num_scalar_cache_misses, 1) << "allocation " << failing;
    EXPECT_EQ(stats.scalar_cache_size, 1) << "allocation " << failing;
    EXPECT_EQ(stats.num_scalar_cache_hits, 0) << "allocation " << failing;

    // The cache frees the buckets of its map when it is destroyed. The registry keeps the stats
    // of the device for the process.
    const void* device_stats = &stats_registry.GetDeviceStats(device);
    cache.reset();
    EXPECT_EQ(UnfreedWatchedBlocks(device_stats), 0u) << "allocation " << failing;
  }
}

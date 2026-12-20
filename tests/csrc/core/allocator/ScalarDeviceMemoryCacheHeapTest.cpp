#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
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

namespace {
// The failed-miss tests need a device with no stats for each trial: on a device's first miss,
// a cache that gets the stats on a miss allocates them, and that allocation must be failed
// too. The stats registry keeps the stats of a device for the life of the process, so each
// sweep runs in a new process, also when --gtest_repeat runs the tests again. Each trial in it
// takes a new device id. Device 0 is for the other tests.
constexpr int kMaxTrials = 16;
// The reference miss and up to kMaxTrials trials take the ids before kLastSweepDevice.
constexpr int kLastSweepDevice = kMaxTrials + 2;
int g_next_sweep_device = 1;

int NewSweepDevice() { return g_next_sweep_device++; }

// A death test process reports no failures, so this prints them to stderr, which the test
// prints when the process exits with another code than 0.
void PrintFailuresToStderr() {
  const ::testing::TestResult* result =
      ::testing::UnitTest::GetInstance()->current_test_info()->result();
  for (int i = 0; i < result->total_part_count(); ++i) {
    const ::testing::TestPartResult& part = result->GetTestPartResult(i);
    if (part.failed()) {
      std::fprintf(stderr, "%s:%d: %s\n", part.file_name() ? part.file_name() : "?",
                   part.line_number(), part.message());
    }
  }
}

// Runs `sweep` in a new process, which exits with 1 if a check in it failed. A sanitizer that
// recovers from a report lets the process continue, and std::_Exit skips the exit-time checks.
// Thus the process can exit with 0 after a report, so a report in its stderr fails the test.
void RunInANewProcess(void (*sweep)()) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        sweep();
        PrintFailuresToStderr();
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0),
      ::testing::Not(::testing::ContainsRegex("Sanitizer|runtime error:")));
}

// Makes the first-use allocations of the two registries, so that no trial fails them: it grows
// the stats vector past every trial device, and gives the allocator registry its buckets with
// one miss on a cache that it then destroys. Then records the sizes of the allocations of a
// miss that fails nothing, on a new device, and checks its result.
std::vector<size_t> WarmUpAndRecordAMiss(const ScalarKey& key, size_t size) {
  auto& stats_registry = at::neuron::metrics::DeviceMemoryStatsRegistry::Instance();
  stats_registry.GetDeviceStats(kLastSweepDevice);
  {
    ScalarDeviceMemoryCache cache(kLastSweepDevice);
    cache.GetOrReserveVA(key, size);
  }
  const int device = NewSweepDevice();
  ScalarDeviceMemoryCache cache(device);
  std::pair<void*, bool> result{};
  {
    HeapAllocationWatch watch;
    result = cache.GetOrReserveVA(key, size);
  }
  auto sizes = WatchedAllocationSizes();
  EXPECT_TRUE(result.second);
  EXPECT_EQ(cache.Size(), 1u);
  const auto stats = stats_registry.GetMemoryStats(device);
  EXPECT_EQ(stats.num_scalar_cache_misses, 1);
  EXPECT_EQ(stats.scalar_cache_size, 1);
  EXPECT_EQ(stats.num_scalar_cache_hits, 0);
  return sizes;
}
}  // namespace

TEST(ScalarDeviceMemoryCacheHeapTest, AFailedMissLeavesNoEntryAndFreesItsAllocations) {
  // Fail each heap allocation of a miss in turn, the registration's included. A miss that throws
  // must leave no cache entry, count no miss, and free each block that it allocated.
  // Each trial starts from the same state: a new cache for a new device with no stats, and the
  // same allocator registry. Each trial must make the allocations of a miss that fails nothing,
  // up to the failed one. The sweep runs in a new process, so each run starts with no stats.
  RunInANewProcess([] {
    auto& stats_registry = at::neuron::metrics::DeviceMemoryStatsRegistry::Instance();
    int64_t val = 4125;
    const auto key = MakeKey(&val, sizeof(val));
    const std::vector<size_t> reference = WarmUpAndRecordAMiss(key, sizeof(val));
    ASSERT_GT(reference.size(), 0u) << "the miss made no allocation to fail";
    ASSERT_LE(reference.size(), static_cast<size_t>(kMaxTrials))
        << "a miss should finish within 16 allocations";

    for (size_t failing = 0; failing < reference.size(); ++failing) {
      const int device = NewSweepDevice();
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
      ASSERT_TRUE(std::equal(sizes.begin(), sizes.end(), reference.begin(),
                             reference.begin() + failing + 1))
          << "allocation " << failing << ": the trial did not start from the same state";

      EXPECT_EQ(cache->Size(), 0u) << "allocation " << failing;
      const auto stats = stats_registry.GetMemoryStats(device);
      EXPECT_EQ(stats.num_scalar_cache_misses, 0) << "allocation " << failing;
      EXPECT_EQ(stats.scalar_cache_size, 0) << "allocation " << failing;

      // Check the blocks before a new miss. A new miss can get the same VA again, and its
      // registration replaces a registry entry that the failed miss left. The cache frees the
      // buckets of its map when it is destroyed. The registry keeps the device stats.
      const void* device_stats = &stats_registry.GetDeviceStats(device);
      cache.reset();
      EXPECT_EQ(UnfreedWatchedBlocks(device_stats), 0u) << "allocation " << failing;
    }
  });
}

TEST(ScalarDeviceMemoryCacheHeapTest, ARetryOfAFailedMissOnTheSameCacheSucceeds) {
  // Fail each heap allocation of a miss in turn, then ask the same cache for the same key again.
  // The retry must miss again and get a slot: a VA, is_new, and one miss counted in all. These
  // trials do not check the blocks: the retry can get the VA that the failed miss unmapped, and
  // its registration replaces a registry entry that the failed miss left. The test above checks
  // the blocks before any new miss.
  RunInANewProcess([] {
    auto& stats_registry = at::neuron::metrics::DeviceMemoryStatsRegistry::Instance();
    int64_t val = 4126;
    const auto key = MakeKey(&val, sizeof(val));
    const std::vector<size_t> reference = WarmUpAndRecordAMiss(key, sizeof(val));
    ASSERT_GT(reference.size(), 0u) << "the miss made no allocation to fail";
    ASSERT_LE(reference.size(), static_cast<size_t>(kMaxTrials))
        << "a miss should finish within 16 allocations";

    for (size_t failing = 0; failing < reference.size(); ++failing) {
      const int device = NewSweepDevice();
      ScalarDeviceMemoryCache cache(device);
      bool threw = false;
      {
        HeapAllocationWatch watch(failing);
        try {
          cache.GetOrReserveVA(key, sizeof(val));
        } catch (const std::bad_alloc&) {
          threw = true;
        }
      }
      ASSERT_TRUE(threw) << "allocation " << failing;

      const auto [va, is_new] = cache.GetOrReserveVA(key, sizeof(val));
      EXPECT_NE(va, nullptr) << "allocation " << failing;
      EXPECT_TRUE(is_new) << "allocation " << failing;
      EXPECT_EQ(cache.Size(), 1u) << "allocation " << failing;
      const auto stats = stats_registry.GetMemoryStats(device);
      EXPECT_EQ(stats.num_scalar_cache_misses, 1) << "allocation " << failing;
      EXPECT_EQ(stats.scalar_cache_size, 1) << "allocation " << failing;
      EXPECT_EQ(stats.num_scalar_cache_hits, 0) << "allocation " << failing;
    }
  });
}

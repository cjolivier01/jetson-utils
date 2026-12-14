#include "RingBuffer.h"

#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>

namespace {
unsigned allocations = 0, releases = 0, fail_at = 0;
void Require(bool condition, const char* message) {
	if (!condition) {
		std::fprintf(stderr, "%s\n", message);
		std::exit(1);
	}
}
}

extern "C" cudaError_t cudaMallocAsync(void** pointer, size_t bytes, cudaStream_t stream) {
#if defined(JETSON_USE_HIP) || defined(JUT_INCLUDE_HIP_HEADERS)
	const char* symbol = "hipMallocAsync";
#else
	const char* symbol = "cudaMallocAsync";
#endif
	static const auto actual = reinterpret_cast<cudaError_t (*)(void**, size_t, cudaStream_t)>(dlsym(RTLD_NEXT, symbol));
	Require(actual, "Cannot find the runtime allocator");
	if (++allocations == fail_at) {
		*pointer = nullptr;
		return cudaErrorMemoryAllocation;
	}
	return actual(pointer, bytes, stream);
}
extern "C" cudaError_t cudaFreeAsync(void* pointer, cudaStream_t stream) {
#if defined(JETSON_USE_HIP) || defined(JUT_INCLUDE_HIP_HEADERS)
	const char* symbol = "hipFreeAsync";
#else
	const char* symbol = "cudaFreeAsync";
#endif
	static const auto actual = reinterpret_cast<cudaError_t (*)(void*, cudaStream_t)>(dlsym(RTLD_NEXT, symbol));
	Require(actual, "Cannot find the runtime release");
	if (pointer)
		++releases;
	return actual(pointer, stream);
}

int main() {
	Require(cudaSetDevice(0) == cudaSuccess, "Cannot select GPU");
	{
		RingBuffer buffers;
		fail_at = 2;
		Require(!buffers.Alloc(3, 4096), "Partial allocation should fail");
		Require(releases == 1, "Partial failure leaked its first allocation");
		fail_at = 0;
		Require(buffers.Alloc(3, 4096), "Retry should allocate a complete ring");
		Require(allocations == 5, "Retry incorrectly reused freed slots");
		buffers.Free();
		Require(releases == 4, "Free should retire every slot");
		Require(buffers.Alloc(3, 4096), "Same-size allocation after Free should work");
		Require(allocations == 8, "Free left stale size metadata");
		Require(buffers.Alloc(2, 4096, RingBuffer::ZeroCopy), "Mapped transition should work");
		Require(releases == 7, "Changing memory kind leaked device slots");
		Require(buffers.Alloc(2, 4096), "Device transition should work");
	}
	Require(releases == 9, "Destruction leaked device slots");
}

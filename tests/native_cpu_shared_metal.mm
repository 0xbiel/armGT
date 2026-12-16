// Read a guest-written word and write a completion label through the same direct-memory pages.
#import <Metal/Metal.h>
#include "armgt/native_memory_backing.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const size_t page = 0x4000;
    int fd = armgt::OpenNativeMemoryBacking(argv[1], O_RDWR);
    if (fd < 0) { perror("open direct memory in Metal peer"); return 1; }
    void* bytes = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_SHARED, fd, page);
    close(fd);
    if (bytes == MAP_FAILED) { perror("map direct memory in Metal peer"); return 1; }
    bool valid = false;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLBuffer> shared = [device newBufferWithBytesNoCopy:bytes length:page
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
        id<MTLBuffer> observed = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        if (shared && observed && cmd) {
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            [blit copyFromBuffer:shared sourceOffset:0 toBuffer:observed destinationOffset:0 size:4];
            [blit fillBuffer:shared range:NSMakeRange(4, 4) value:0x2a];
            [blit endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            valid = cmd.status == MTLCommandBufferStatusCompleted &&
                    *static_cast<const uint32_t*>(observed.contents) == 0x12345678u;
            if (!valid) std::fprintf(stderr, "Metal peer observed %#x (status %lu)\n",
                *static_cast<const uint32_t*>(observed.contents), static_cast<unsigned long>(cmd.status));
        }
    }
    munmap(bytes, page);
    return valid ? 0 : 1;
}

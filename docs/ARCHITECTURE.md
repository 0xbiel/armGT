# armGT architecture

## Native game and Direct Metal

The standard Apple Silicon build enables the arm64 shadGT compiler bridge and disables the optional shadGT Vulkan renderer. The native launcher starts two arm64 processes. `armgt-game` executes the ahead-of-time compiled game with `libarmgt_runtime.dylib`. `armgt-daemon` decodes PM4, translates GCN to SPIR-V and then to Metal Shading Language, and presents frames through Metal. The game's CPU services expose seven logical processors by default. The Mac scheduler chooses which physical cores run the threads.

The native launcher creates a shared memory object and unlinks its name immediately. Both processes keep a descriptor. The renderer can use Metal buffers backed by the same pages for eligible bindings. Tiled images, incompatible formats and reads that require synchronization can still need copies. When the game writes a watched page, the renderer must invalidate affected resources before reusing them. A newly requested write watch needs acknowledgement and a successful comparison before the renderer trusts it.

The [protocol](../protocol/include/armgt/protocol.hpp) defines the shared session. A 4,096-slot ring carries 256-byte guest commands to the daemon. A 2,048-slot ring carries notifications back. Synchronous calls use a separate mailbox. The regions table has 16,384 slots including the VideoOut scratch slot. Each process maintains its own virtual mappings and page protections.

## Graphics and asynchronous compute

The guest interface accepts seven compute pipes and 56 queue slots. The remaining PS4 pipe is reserved for system software. The Metal backend schedules guest work across graphics and compute command queues. A guest queue ID does not imply a dedicated Apple GPU engine.

* The renderer checks guest address ranges and Metal buffer ranges, and follows texture views to the underlying Metal texture. Independent dispatches can share a concurrent compute encoder. A read after a write, a write after a read or overlapping writes require ordering. Unknown accesses and release dependencies also force ordering. See [the dispatch checks](../metal-backend/src/metal_compute_hazards.h).
* Shared events order work across the graphics and compute queues. Recording a packet, finishing GPU work, notifying the guest and displaying a drawable are separate events. The default launcher waits for a required pipeline to compile before drawing it.
* DMA copies register their source bytes as reads on the submitting command buffer. The renderer checks every overlapping [read range](../metal-backend/src/metal_uma_reads.h) before overwriting a destination, even when a shared Metal buffer view has been replaced. An ACE copy can wait on a graphics signal. The CPU fallback submits overlapping readers and waits for them before publishing the new bytes, including through file aliases.
* A compute shader can declare an open-ended buffer even when it reads just a few words. The [buffer analysis](../metal-backend/src/metal_shader_buffer_bounds.cpp) checks every load and observable length comparison before narrowing a read. Each proof records which workgroup coordinates matter. For example, a bound derived only from Z can be reused when the X and Y counts increase. Indirect dispatch, nonzero origins, writes, swizzled views and unproven indices keep their original ranges.
* When graphics and ACE both have work queued, graphics runs first and yields at a work boundary after about 190 µs of the default 800 µs poll. The scheduler then services compute. This interval bounds a scheduling decision. A single operation can take longer.
* The bridge samples the wake sequence before polling completions. A GPU notification can arrive without a new packet. A change in that sequence prevents the bridge from sleeping through the notification. The bridge disconnects outstanding callbacks before releasing the session mapping.
* `ARMGT_ACE_CONCURRENT=0` disables concurrent dispatch within the compute encoder. `ARMGT_METAL_ASYNC_COMPUTE=0` disables asynchronous compute execution. These are diagnostic controls. Compare [frame timings](NATIVE-RACING.md) and check for rejected work before evaluating a change.

## Raster encoding and texture selection

When asynchronous compute is enabled and the backend has an ACE queue, it submits graphics work at the next pass boundary after 8 passes or 128 draws. The other configuration uses 24 passes or 384 draws. `ARMGT_METAL_PASSES_PER_CB` and `ARMGT_METAL_DRAWS_PER_CB` override each limit independently. Setting either variable to zero disables that limit.

An ACE copy signals a shared event after the blit. A graphics compute dispatch that binds shared memory waits for that event if it uses the destination or overwrites the source. It can still use disjoint buffers while the copy runs.

The renderer keeps a zero-copy Metal buffer across an unrelated mapping change when the original guest mapping still covers the entire view. Replacing a mapping invalidates the view even when its address and slot are reused. Views that span several mappings are rebuilt after a mapping change. The sampled texture cache gives frequently bound textures up to four passes through its eviction list before reclaiming them.

The submit thread resolves and validates draw resources. For longer passes a single worker can then issue the Metal render commands while the submit thread prepares later batches. The worker takes ownership of entire batches, including the arrays behind borrowed resource spans. It holds the Metal resources until encoding catches up. The submit thread drains the worker before a draw outside this path, a switch to geometry or tessellation, or the end of the pass. The queue holds at most 24 batches of up to 128 draws. Set `ARMGT_METAL_RASTER_WORKER=0` for a synchronous comparison.

Some post-tessellation shaders select a texture with a lane broadcast. For recognized tables of up to 32 two-dimensional float textures, the compiler [lowers the guarded sample](../metal-backend/src/metal_image_table.cpp) to a switch in the GPU shader. The renderer reads the guest descriptors at draw time. Each table row has its own validity bit. Invalid rows retain the shader's original fallback.

## Original renderer design

The following historical proposal describes the early proxy, backing files and Vulkan implementation. Its wire sizes and milestones predate the native game process.

<details>
<summary>Original split-process design</summary>

## 1. Design Goals

1. **Zero Rosetta 2 on the GPU thread:** Run PM4 decoding, SRT flattening, GCN→SPIR-V recompilation, buffer/texture/pipeline management, and Vulkan/Metal encoding as native `arm64-apple-darwin` machine code.
2. **Zero Wine / `winevulkan` in the graphics path:** `armgt-daemon` `dlopen`s native `arm64` `libMoltenVK.dylib` (and opens a native macOS Metal/SDL3 surface) directly.
3. **Eliminate recorder SRT self-faults by construction:** Because `armgt-daemon` maps guest Direct/Flexible Memory backing files into its *own* arm64 address space without `PROT_NONE` read-watch protections, SRT walkers and PM4 parsers read guest memory directly and consult `armGT`'s in-process 16 KiB GPU-dirty bitmap instead of faulting through Wine VEH / Mach exceptions.
4. **Incremental adoption with RyGT7:** `libarmgt_client` compiles for **both** Win64 x86-64 (can plug into RyGT7's existing `libSceVideoOut.prx` inside NotProton immediately via `Z:\tmp\armgt.shm`) and native macOS x86-64 (for a future Wine-free Mach-O port).

## 2. Shared-Memory Wire Protocol (`armgt_protocol`)

All wire structures in `protocol/include/armgt/protocol.hpp` are fixed-width, naturally aligned, little-endian, and `static_assert`-checked to guarantee ABI identity across `arm64-apple-darwin` and `x86_64-windows` / `x86_64-apple-darwin`:

- **`SharedSessionLayout`**:
  - Cache-line separated `ring_write_idx` / `ring_read_idx` for a lock-free 4096-slot SPSC ring (`256 B` fixed `CommandPacket` slots) carrying async GNM submissions (`SubmitCommandBuffers`, `SubmitAndFlipCommandBuffers`, `DingDong`).
  - Dedicated `RpcMailbox` for synchronous operations (`AttachSession`, `MapBackingRegion`, `UnmapBackingRegion`, `ProtectGuestRegion`, `SubmitDone`, `VideoOutGetFlipStatus`, `GuestFaultRead`, `GuestFaultWrite`, `QueryStats`, `ShutdownDaemon`).
  - `BackingRegionDesc[256]` table holding POSIX paths, offsets, sizes, and guest virtual base addresses of shared backing files.

## 3. Zero-Copy Guest Memory Coherency

- RyGT7's `WindowsPhysicalBacking` already backs PS4 Direct Memory with host files on disk (`backing/`).
- When the guest maps a region, it registers the POSIX path + guest VAddr in `BackingRegionDesc` and issues `MapBackingRegion`.
- `armgt-daemon` calls `mmap(..., MAP_SHARED, fd, offset)` into its native arm64 address space. Both processes view the exact same Apple Silicon unified physical pages with zero copies.
- Guest-side page protections (`VirtualProtect` / `mprotect`) stay local to the guest's page table. When a guest CPU thread faults on a GPU-watched address, it calls `GuestFaultRead`/`GuestFaultWrite` over `RpcMailbox`:
  - If the 16 KiB page range has **no pending GPU writes**, `armgt-daemon` replies immediately (`fault_clean_hits`, ~microseconds, zero GPU flush!).
  - If the page range **has pending GPU writes**, `armgt-daemon` downloads/flushes GPU output directly into the shared backing page, clears the dirty bit, and wakes the guest thread.

## 4. Roadmap to Full GT7 Rendering on armGT

- **Milestone 1 (Complete in this repo):** Protocol, lock-free ring + RPC mailbox, zero-copy `GuestMemoryMap`, native arm64 PM4 scanner, direct arm64 `MoltenVK` driver context, cross-platform `armgt_client` (POSIX + Win32), native arm64 `shadGT` GCN→SPIR-V recompiler bridge, and cross-process E2E + Vulkan verification suite.
- **Milestone 2:** Port `shadGT`'s `video_core` (`Liverpool`, `Vulkan::Rasterizer`, `BufferCache`, `TextureCache`, `PipelineCache`, `Presenter`) onto `GuestMemoryMap` inside `armgt-daemon` (replacing in-process raw pointer dereferences with `GuestMemoryMap::Translate`).
- **Milestone 3:** Build a thin Win64 `libSceVideoOut.prx` proxy linking `libarmgt_client` to drive real GT7 World Map / Options / Blue Moon Bay frames through native arm64 `armgt-daemon` and measure A/B FPS against in-process Rosetta `shadGT`.
- **Milestone 4:** Pair `armgt-daemon` with a native macOS x86-64 Mach-O guest host (`MacOsElfPatcher` + `libc`/`libkernel`) to drop Wine/NotProton completely.

</details>

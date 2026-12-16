"""Check a full guest range before a host-side memory access."""


def accessible_prefix(cpu, address, size, permission):
    start = address
    end = address + size
    for first, last, perms in sorted(cpu.mem_regions()):
        if first > address:
            break
        if address <= last:
            if perms & permission != permission:
                break
            address = min(end, last + 1)
            if address == end:
                break
    return address - start


def permitted(cpu, address, size, permission):
    return accessible_prefix(cpu, address, size, permission) == size


def base_ps4_memory_sizes(cpu, proc):
    """Return direct and application-flexible pool sizes for a retail base PS4."""
    from unicorn import UC_PROT_READ

    def read(address, size):
        if not permitted(cpu, address, size, UC_PROT_READ):
            raise ValueError(f"unreadable process memory parameter at {address:#x}")
        return int.from_bytes(cpu.mem_read(address, size), "little")

    return retail_memory_pools(read, proc)


def retail_memory_pools(read, proc):
    mib = 1 << 20
    flexible = 448 * mib
    extended = True
    if proc:
        proc_size = read(proc, 8)
        sdk = read(proc + 16, 8)
        mem = read(proc + 64, 8) if proc_size >= 72 else 0
        mem_size = read(mem, 8) if mem else 0
        requested = read(mem + 16, 8) if mem_size >= 24 else 0
        if requested:
            flexible = read(requested, 8)
        if sdk < 0x05000000:
            flag = read(mem + 40, 8) if mem_size >= 48 else 0
            extended = flag and read(flag, 1)
    total = (5248 if extended else 5120) * mib
    direct = total - 64 * mib - flexible
    if direct < 0:
        raise ValueError("requested flexible memory exceeds the base PS4 pool")
    return direct, flexible

"""Guest system-module state and the retail random-number service."""

import secrets

from guest_memory import permitted
from unicorn import UC_PROT_WRITE


class SystemModules:
    RANDOM = 0xBA
    INVALID_ID = 0x805A1000
    NOT_LOADED = 0x805A1001
    RANDOM_INVALID = 0x817C0016

    def __init__(self, cpu):
        self.cpu = cpu
        self.references = {self.RANDOM: 0}

    def install(self, kernel):
        for nid, fn in (
            ("fMP5NHUOaMk", self.is_loaded),
            ("g8cM39EUZ6o", self.load),
            ("eR2bZFAAU0Q", self.unload),
        ):
            kernel.bind(
                nid, fn, argc=1, library="libSceSysmodule", module="libSceSysmodule"
            )
        kernel.bind(
            "PI7jIZj4pcE",
            self.random_bytes,
            argc=2,
            library="libSceRandom",
            module="libSceRandom",
        )

    def is_loaded(self, module):
        module &= 0xFFFF  # OrbisSysModule is u16.
        if module not in self.references:
            return self.INVALID_ID
        return 0 if self.references[module] else self.NOT_LOADED

    def load(self, module):
        module &= 0xFFFF
        if module not in self.references:
            raise ValueError(f"unsupported system module load {module:#x}")
        self.references[module] += 1
        return 0

    def unload(self, module):
        module &= 0xFFFF
        if error := self.is_loaded(module):
            return error
        self.references[module] -= 1
        return 0

    def random_bytes(self, pointer, size):
        if self.is_loaded(self.RANDOM):
            raise ValueError(
                "guest called sceRandomGetRandomNumber before loading libSceRandom"
            )
        if size > 64:
            return self.RANDOM_INVALID
        if size:
            if not permitted(self.cpu, pointer, size, UC_PROT_WRITE):
                raise ValueError("unwritable sceRandomGetRandomNumber buffer")
            self.cpu.mem_write(pointer, secrets.token_bytes(size))
        return 0

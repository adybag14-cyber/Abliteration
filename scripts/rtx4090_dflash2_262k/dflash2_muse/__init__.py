"""Native SM89 Muse-Glimmer DFlash-2. Importing the package never probes a GPU."""
__all__ = ["DFlash2Engine", "DFlash2SpeculativeDecoder", "FastSuffixMatcher", "TAPS", "pack_q4_linear_from_hf"]


def __getattr__(name):
    if name in __all__:
        from . import dflash2_engine
        return getattr(dflash2_engine, name)
    raise AttributeError(name)


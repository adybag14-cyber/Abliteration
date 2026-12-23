"""Long-context verifier. Lazy loading permits a fresh CPU build before DLL import."""
from .layout import DFLASH2_TAPS, TAPS, NgramSpeculator, accepted_predictions, linear_layout, mask_tensor, tree_layout

__all__ = ["MuseGlimmer262KSpecEngine", "NgramSpeculator", "accepted_predictions",
           "linear_layout", "tree_layout", "mask_tensor", "TAPS", "DFLASH2_TAPS"]


def __getattr__(name):
    if name == "MuseGlimmer262KSpecEngine":
        from .long_spec_engine import MuseGlimmer262KSpecEngine
        return MuseGlimmer262KSpecEngine
    raise AttributeError(name)

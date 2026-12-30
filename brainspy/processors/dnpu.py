"""
Deprecated module, kept so that existing code and saved models keep working.

Dopant Network Processing Units (DNPUs) are now called Reconfigurable Nonlinear
Processing Units (RNPUs). Use brainspy.processors.rnpu.RNPU instead of
brainspy.processors.dnpu.DNPU.
"""
import warnings

from brainspy.processors.rnpu import RNPU, merge_electrode_data  # noqa: F401


class DNPU(RNPU):
    """
    Deprecated alias of brainspy.processors.rnpu.RNPU. It behaves exactly like RNPU,
    but shows a warning when it is created. Models saved with this class can still be
    loaded.
    """
    def __init__(self, *args, **kwargs):
        warnings.warn(
            "DNPU has been renamed to RNPU. Use "
            "'from brainspy.processors.rnpu import RNPU' instead. "
            "DNPU will be removed in a future version.",
            FutureWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)

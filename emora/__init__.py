"""EMORA engineering package.

Only additive, correctness-critical entry points live here: the frozen
validation reproduction harness (``emora.eval.baseline``) and the protected
test-split guard (``emora.protection``). Neither module changes Mark 3
behaviour; both import the frozen training/evaluation code unmodified.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"

"""
Feature engineering and transformation utilities.
"""
import numpy as np

def encode_cyp3a4(cyp_value: float | int) -> np.ndarray:
    """
    One-hot encodes the CYP3A4 enzyme categorical index into a 4-dimensional binary vector:
    [0: Non-substrate, 1: Substrate, 2: Inhibitor, 3: Inducer]
    """
    encoding = np.zeros(4)
    idx = int(cyp_value)
    if 0 <= idx < 4:
        encoding[idx] = 1.0
    return encoding

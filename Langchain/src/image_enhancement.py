"""Optional, conservative visual enhancement for viewing derivatives.

Never modifies or replaces the original extracted evidence image.
"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_for_viewing(image_bgr: np.ndarray) -> np.ndarray:
    """Create a mildly enhanced viewing derivative without generative alteration.

    Operations:
    1. Mild non-local-means denoising.
    2. Gentle CLAHE on the luminance channel (LAB space).
    3. Conservative unsharp mask for visual readability.
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Cannot enhance an empty image.")

    # 1. Mild denoising on a copy
    denoised = cv2.fastNlMeansDenoisingColored(
        image_bgr.copy(), None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21
    )

    # 2. Gentle local contrast on L channel
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    lab_enhanced = cv2.merge((l_enhanced, a_chan, b_chan))
    contrast_bgr = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    # 3. Conservative unsharp mask
    blurred = cv2.GaussianBlur(contrast_bgr, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(contrast_bgr, 1.20, blurred, -0.20, 0)
    return sharpened

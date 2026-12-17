"""Calibrate partly turned heads in the head's own frame, independent of picture tilt."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Profile:
    checkpoint: str
    folder: str
    power: int = 6
    raw_agreement: bool = False
    multiview: str | None = None
    adaptive_fusion: bool = False


PROFILES = {
    "shared": Profile("pose_net_hq_calibrated", "pose_calibrated"),
    # Concentrate the correction on nearly frontal views. Keep the original
    # solver agreement decision so a small correction cannot remove a blend.
    "danbooru": Profile("pose_net_danbooru_calibrated", "pose_calibrated_danbooru", 12, True),
}
PROFILES["danbooru-multi"] = replace(PROFILES["danbooru"], folder="pose_danbooru_multi", multiview="danbooru")
PROFILES["hq-multi"] = replace(PROFILES["shared"], folder="pose_hq_multi", multiview="hq")
PROFILES["hq-adaptive"] = replace(PROFILES["hq-multi"], folder="pose_hq_adaptive", adaptive_fusion=True)


def correct(rotations, strength, profile=PROFILES["shared"]):
    """Apply a small local Y rotation. Strength is in degrees, not the actual turn."""
    if not strength:
        return rotations
    # The last row is the camera axis in head coordinates. Its x component
    # changes sign under a mirror. Taper the correction away near profiles
    # and extreme pitches, where the frontal yaw bias doesn't hold.
    x, _, z = rotations[:, 2, :].T
    delta = strength * x * np.maximum(z, 0) ** profile.power
    turn = Rotation.from_euler("y", delta[:, None], degrees=True).as_matrix()
    return (rotations @ turn).astype(rotations.dtype)


def fit(predicted, truth, weights, profile=PROFILES["shared"]):
    """Minimize confidence-weighted mean rotation error on train-split pairs."""
    if not len(predicted) or predicted.shape != truth.shape or len(weights) != len(truth):
        raise ValueError("Expected matching, nonempty training rotations and weights")
    pred = predicted.astype(np.float64)
    target = Rotation.from_matrix(truth).inv()

    def loss(strength):
        error = target * Rotation.from_matrix(correct(pred, strength, profile))
        return np.average(error.magnitude(), weights=weights)

    # max |x * z**power| for power >= 6 is ~0.238. Limit changes to <8 degrees.
    result = minimize_scalar(loss, bounds=(-32, 32), method="bounded")
    if not result.success:
        raise ValueError("Could not fit yaw calibration")
    return float(result.x) if result.fun < loss(0) else 0.0

import numpy as np


def rotation_error(R1: np.ndarray, R2: np.ndarray) -> float:
    return float(np.rad2deg(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1.0, 1.0))))


def direction_error(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle between two translation directions, up to sign."""
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-8:
        return 90.0
    e = float(np.rad2deg(np.arccos(np.clip(v1 @ v2 / n, -1.0, 1.0))))
    return min(e, 180 - e)


def relative_pose_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[list[float], list[float]]:
    """Rotation and translation-direction errors (degrees) of the relative poses of all frame pairs;
    ``pred`` and ``gt`` are (N, 3, 4) camera-from-world."""
    def relative(E: np.ndarray, i: int, j: int) -> tuple[np.ndarray, np.ndarray]:
        R = E[j, :, :3] @ E[i, :, :3].T
        return R, E[j, :, 3] - R @ E[i, :, 3]

    r_err, t_err = [], []
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            (R_pred, t_pred), (R_gt, t_gt) = relative(pred, i, j), relative(gt, i, j)
            r_err.append(rotation_error(R_pred, R_gt))
            t_err.append(direction_error(t_pred, t_gt))
    return r_err, t_err


def auc(errors: np.ndarray, max_threshold: int) -> float:
    """Area under the accuracy curve at the integer thresholds 1, ..., ``max_threshold`` degrees."""
    hist, _ = np.histogram(errors, bins=np.arange(max_threshold + 1))
    return float(np.mean(np.cumsum(hist / len(errors))))


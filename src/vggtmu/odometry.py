"""Visual odometry: keyframe blocks run jointly, single frames tracked against the latest block, and a pose
graph over the keyframes with a scale per block and loop closures. Needs ``gtsam`` (``pip install vggtmu[odometry]``).

1. Keyframes: a frame becomes a keyframe if the highest cosine similarity of its DINOv3 class token to the
   keyframes it would share a block with lies within ``keyframe_similarity``, or if it is dissimilar and twice
   the median keyframe spacing after the previous keyframe.
2. Blocks: every ``keyframe_stride * window_size`` keyframes, the latest ``window_size`` keyframes are run
   jointly. Their poses come from pose averaging over the confident edges; frames that fall out of the
   connected part are dropped and the block is rerun. The block is aligned to the trajectory by a RANSAC
   Sim(3) on the keyframes it shares with the earlier blocks, and its predicted metric scale is a prior on
   its scale in the pose graph.
3. Tracking: other frames attend to the cached tokens of the latest block, and their poses relative to its
   keyframes are fused, weighted by the predicted information matrices.
4. Pose graph: iSAM2 over the keyframes, with the confident relative poses of every block as factors in the
   block's scale, weighted by their information matrices under a Huber loss. Tracked frames are re-posed
   from their keyframes after every update.
5. Loop closure: every ``loop_interval`` blocks, a new keyframe is run jointly with up to ``window_size - 1``
   earlier keyframes, outside its own blocks, of class-token similarity at least ``loop_similarity``.
"""

from dataclasses import dataclass, field
from typing import Literal

import gtsam
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from .geometry import affine_inverse, encoding_to_hmat, information_matrix
from .model import ReferenceCache, VGGTMu
from .solver import averaging

HUBER_K = 3.55


@dataclass(frozen=True)
class Factor:
    """The pose of ``target`` relative to ``source`` (source-to-target), in the unit of ``context``."""

    source: int
    target: int
    measurement: np.ndarray  # (4, 4)
    information: np.ndarray  # (6, 6) over [translation, rotation]
    context: int


@dataclass
class Sim3:
    rotation: np.ndarray
    translation: np.ndarray
    scale: float

    def apply(self, poses: np.ndarray) -> np.ndarray:
        out = poses.copy()
        out[:, :3, :3] = self.rotation @ poses[:, :3, :3]
        out[:, :3, 3] = self.scale * (self.rotation @ poses[:, :3, 3].T).T + self.translation
        return out


def _non_collinear(points: np.ndarray) -> bool:
    return len(points) >= 3 and np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[1] > 1e-8


def _umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    w = np.full(len(src), 1.0 / len(src))
    src_mean, dst_mean = (w[:, None] * src).sum(0), (w[:, None] * dst).sum(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    U, S, Vt = np.linalg.svd((w[:, None] * dst_c).T @ src_c)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[-1, -1] = -1
    variance = float((w[:, None] * np.square(src_c)).sum())
    if variance < 1e-12:
        raise ValueError("source points have zero extent")
    scale = float(np.trace(np.diag(S) @ D) / variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Sim(3) scale is not positive")
    R = U @ D @ Vt
    return R, dst_mean - scale * R @ src_mean, scale


def _residuals(src: np.ndarray, dst: np.ndarray, sim: tuple) -> np.ndarray:
    R, t, s = sim
    return np.linalg.norm(s * (R @ src.T).T + t - dst, axis=1)


def align_sim3(src: np.ndarray, dst: np.ndarray, threshold_ratio: float, iterations: int, seed: int) -> Sim3:
    """RANSAC Sim(3) taking the camera-to-world poses ``src`` to ``dst``, on the camera centres. The inlier
    threshold is ``threshold_ratio`` times the 70th percentile of the distances between the ``dst`` centres."""
    a, b = src[:, :3, 3], dst[:, :3, 3]
    distances = np.linalg.norm(b[:, None] - b[None], axis=-1)[np.triu_indices(len(b), k=1)]
    distances = distances[np.isfinite(distances)]
    threshold = max(1e-5, threshold_ratio * max(np.percentile(distances, 70.0) if len(distances) else 0.0, 1e-3))
    best, best_key = None, None
    if _non_collinear(a) and _non_collinear(b):
        rng = np.random.default_rng(seed)
        p = np.full(len(a), 1.0 / len(a))
        for _ in range(iterations):
            sample = rng.choice(len(a), size=3, replace=False, p=p)
            if not _non_collinear(a[sample]) or not _non_collinear(b[sample]):
                continue
            try:
                sim = _umeyama(a[sample], b[sample])
            except (ValueError, np.linalg.LinAlgError):
                continue
            residuals = _residuals(a, b, sim)
            inliers = residuals <= threshold
            if inliers.sum() < 3:
                continue
            key = (int(inliers.sum()), -float(np.median(residuals[inliers])))
            if best_key is None or key > best_key:
                best, best_key = inliers, key
    if best is not None:
        inliers = best
        for _ in range(2):
            inliers = _residuals(a, b, _umeyama(a[inliers], b[inliers])) <= threshold
            if inliers.sum() < 3:
                break
        else:
            return Sim3(*_umeyama(a[inliers], b[inliers]))
    # Fallback: the rotation of the first cameras and the scale of the centre offsets from the first camera.
    R = dst[0, :3, :3] @ src[0, :3, :3].T
    da, db = (R @ (a - a[0]).T).T, b - b[0]
    denominator = float(np.square(da).sum())
    scale = float((np.linalg.norm(da, axis=1) * np.linalg.norm(db, axis=1)).sum() / denominator) if denominator > 1e-12 else 1.0
    scale = max(scale, 1e-8)
    return Sim3(R, b[0] - scale * R @ a[0], scale)


def _to_pose3(T: np.ndarray) -> gtsam.Pose3:
    return gtsam.Pose3(gtsam.Rot3(T[:3, :3]), gtsam.Point3(*T[:3, 3]))


def _from_pose3(pose: gtsam.Pose3) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = pose.rotation().matrix()
    T[:3, 3] = np.asarray(pose.translation())
    return T


def _scaled(measurement: np.ndarray, information: np.ndarray, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """A factor in the global unit."""
    measurement = measurement.copy()
    measurement[:3, 3] *= scale
    inverse = np.array([1.0 / scale] * 3 + [1.0] * 3)
    return measurement, inverse[:, None] * information * inverse[None, :]


def _scale_aware_error(target: gtsam.Pose3, source: gtsam.Pose3, log_scale: float, measurement: gtsam.Pose3) -> tuple:
    """Residual Log(measurement^-1 [R, exp(-log_scale) t]) of the predicted source-to-target pose
    ``target^-1 source``, ordered [translation, rotation] as the information matrices, and its Jacobians with
    respect to ``target``, ``source`` (in GTSAM's tangent order) and ``log_scale``."""
    d_target, d_source = np.empty((6, 6), order="F"), np.empty((6, 6), order="F")
    predicted = target.between(source, d_target, d_source)
    inverse_scale = np.exp(-log_scale)
    global_T = predicted.matrix()
    local_T = global_T.copy()
    local_T[:3, 3] *= inverse_scale
    d_measurement, d_local = np.empty((6, 6), order="F"), np.empty((6, 6), order="F")
    error_pose = measurement.between(_to_pose3(local_T), d_measurement, d_local)
    d_log = np.empty((6, 6), order="F")
    error = gtsam.Pose3.Logmap(error_pose, d_log)
    local_from_global = np.eye(6)
    local_from_global[3:, 3:] *= inverse_scale
    local_from_log_scale = np.zeros((6, 1))
    local_from_log_scale[3:, 0] = -(global_T[:3, :3].T @ local_T[:3, 3])
    d_error = d_log @ d_local
    order = [3, 4, 5, 0, 1, 2]
    return (
        error[order],
        (d_error @ local_from_global @ d_target)[order],
        (d_error @ local_from_global @ d_source)[order],
        (d_error @ local_from_log_scale)[order],
    )


class PoseGraph:
    """Incremental iSAM2 graph over camera-to-world keyframe poses and the log scale of each block."""

    def __init__(self, scale_prior_sigma: float = 0.5, factorization: Literal["CHOLESKY", "QR"] = "CHOLESKY") -> None:
        params = gtsam.ISAM2Params()
        params.setRelinearizeThreshold(0.01)
        params.setFactorization(factorization)
        params.relinearizeSkip = 1
        self._isam = gtsam.ISAM2(params)
        self._scale_prior_sigma = scale_prior_sigma
        self._keys: dict[int, int] = {}
        self._scale_keys: dict[int, int] = {}
        self._inserted: set[tuple[int, int, int]] = set()
        self._callbacks = []

    def update(
        self, initial: dict[int, np.ndarray], factors: list[Factor], scales: dict[int, float], priors: dict[int, float]
    ) -> tuple[dict[int, np.ndarray], dict[int, float]]:
        """Adds the frames of ``initial`` connected to the graph and the new ``factors`` between graph frames.
        Returns the optimized poses and scales."""
        existing = set(self._keys)
        factors = [f for f in factors if f.source in initial and f.target in initial and f.context in scales]
        new = self._connected(initial, existing, factors)
        for frame in new:
            self._keys[frame] = gtsam.symbol("x", len(self._keys))
        pending, pending_ids = [], set()
        for f in factors:
            fid = (min(f.source, f.target), max(f.source, f.target), f.context)
            if f.source in self._keys and f.target in self._keys and fid not in self._inserted and fid not in pending_ids:
                pending_ids.add(fid)
                pending.append(f)
        pending_contexts = {f.context for f in pending}
        new_contexts = [c for c in scales if c in pending_contexts and c not in self._scale_keys]
        for c in new_contexts:
            self._scale_keys[c] = gtsam.symbol("s", c)

        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        for frame in new:
            values.insert(self._keys[frame], _to_pose3(initial[frame]))
        for c in new_contexts:
            values.insert(self._scale_keys[c], float(np.log(scales[c])))
            first = len(self._scale_keys) == len(new_contexts) and c == new_contexts[0]  # fixes the gauge
            sigma = 1e-6 if first else self._scale_prior_sigma
            prior = float(np.log(priors.get(c, scales[c])))
            graph.add(gtsam.PriorFactorDouble(self._scale_keys[c], prior, gtsam.noiseModel.Isotropic.Sigma(1, sigma)))
        for f in pending:
            noise = gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Huber.Create(HUBER_K),
                gtsam.noiseModel.Gaussian.Information(0.5 * (f.information + f.information.T)),
            )
            keys = [self._keys[f.target], self._keys[f.source], self._scale_keys[f.context]]
            measurement = _to_pose3(f.measurement)

            def error(_, v, jacobians, keys=keys, measurement=measurement):
                e, *J = _scale_aware_error(v.atPose3(keys[0]), v.atPose3(keys[1]), v.atDouble(keys[2]), measurement)
                if jacobians is not None:
                    jacobians[0], jacobians[1], jacobians[2] = J
                return e

            self._callbacks.append(error)
            graph.add(gtsam.CustomFactor(noise, keys, error))
        if not existing and new:
            prior = gtsam.noiseModel.Diagonal.Sigmas(np.ones(6) * 1e-6)
            graph.add(gtsam.PriorFactorPose3(self._keys[new[0]], _to_pose3(initial[new[0]]), prior))
        if graph.size() or not values.empty():
            self._isam.update(graph, values)
            self._inserted.update(pending_ids)
        estimate = self._isam.calculateEstimate()
        poses = {frame: _from_pose3(estimate.atPose3(key)) for frame, key in self._keys.items()}
        return poses, {c: float(np.exp(estimate.atDouble(key))) for c, key in self._scale_keys.items()}

    @staticmethod
    def _connected(initial: dict[int, np.ndarray], existing: set[int], factors: list[Factor]) -> list[int]:
        """The new frames connected to the graph by ``factors`` (or, for an empty graph, the largest component)."""
        new = [frame for frame in initial if frame not in existing]
        adjacency = {frame: set() for frame in initial}
        for f in factors:
            adjacency[f.source].add(f.target)
            adjacency[f.target].add(f.source)
        components, unvisited = [], set(new)
        while unvisited:
            start = next(frame for frame in new if frame in unvisited)
            component, frontier, anchored = {start}, [start], False
            while frontier:
                for neighbour in adjacency[frontier.pop()]:
                    if neighbour in existing:
                        anchored = True
                    elif neighbour in unvisited and neighbour not in component:
                        component.add(neighbour)
                        frontier.append(neighbour)
            unvisited -= component
            components.append((component, anchored))
        if existing:
            kept = {frame for component, anchored in components if anchored for frame in component}
        else:
            kept = max((component for component, _ in components), key=len, default=set())
        return [frame for frame in new if frame in kept]


def _component(start: int, factors: list[Factor]) -> set[int]:
    adjacency: dict[int, set[int]] = {start: set()}
    for f in factors:
        adjacency.setdefault(f.source, set()).add(f.target)
        adjacency.setdefault(f.target, set()).add(f.source)
    component, frontier = {start}, [start]
    while frontier:
        for neighbour in adjacency.get(frontier.pop(), ()):
            if neighbour not in component:
                component.add(neighbour)
                frontier.append(neighbour)
    return component


def _fuse(candidates: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """Average of candidate camera-to-world poses, weighted by the mean diagonal of the translation and
    (marginal) rotation precisions."""
    precision_t = precision[..., :3, :3]
    precision_r = precision[..., 3:, 3:] - (precision[..., 3:, :3] @ np.linalg.inv(precision_t)) @ precision[..., :3, 3:]
    weights = []
    for P in (precision_t, precision_r):
        w = np.nan_to_num(np.diagonal(P, axis1=-2, axis2=-1).mean(-1), nan=0.0, posinf=1e8, neginf=0.0).clip(1e-8)
        weights.append(w / w.sum())
    q = Rotation.from_matrix(candidates[:, :3, :3]).as_quat()
    q = (weights[1][:, None] * q * np.where((q * q[:1]).sum(-1, keepdims=True) < 0, -1, 1)).sum(0)
    q /= max(np.linalg.norm(q), 1e-8)
    fused = np.eye(4, dtype=candidates.dtype)
    fused[:3, :3] = Rotation.from_quat(q).as_matrix()
    fused[:3, 3] = (weights[0][:, None] * candidates[:, :3, 3]).sum(0)
    return fused


@dataclass
class _Block:
    poses: np.ndarray  # camera-to-world, in the block's unit
    cache: ReferenceCache
    kept: tuple[int, ...]  # positions of the frames that were kept
    factors: list[Factor]
    scale: float  # predicted metric scale


@dataclass
class _LoopState:
    """Keyframe images, tokens and blocks, for loop closure."""

    images: dict[int, torch.Tensor] = field(default_factory=dict)
    tokens: dict[int, torch.Tensor] = field(default_factory=dict)
    block_frames: dict[int, frozenset[int]] = field(default_factory=dict)
    blocks_of: dict[int, set[int]] = field(default_factory=dict)
    pending: list[int] = field(default_factory=list)
    completed: int = 0


class Odometry:
    """Camera-to-world poses of a stream of frames (``add``), in metres, with OpenCV camera axes.

    >>> vo = Odometry(VGGTMu.from_pretrained().cuda())
    >>> for image in images:  # (3, H, W) in [0, 1], all of the same size
    ...     vo.add(image)
    >>> poses = vo.finish()  # (N, 4, 4)
    """

    def __init__(
        self,
        model: VGGTMu,
        window_size: int = 16,
        keyframe_stride: float = 0.25,
        confidence: float = 0.9,
        keyframe_similarity: tuple[float, float] = (0.85, 0.95),
        loop_interval: int = 4,
        loop_similarity: float = 0.85,
        sim3_threshold: float = 0.05,
        sim3_iterations: int = 64,
        scale_prior_sigma: float = 0.5,
        compile: bool = True,
        seed: int = 0,
    ) -> None:
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.window_size = window_size
        self.stride = round(keyframe_stride * window_size)
        assert window_size >= 3 and 1 <= self.stride < window_size
        self.confidence = confidence
        self.keyframe_similarity = keyframe_similarity
        self.loop_interval = loop_interval
        self.loop_similarity = loop_similarity
        self.sim3_threshold = sim3_threshold
        self.sim3_iterations = sim3_iterations
        self.seed = seed
        self.compiled = compile and self.device.type == "cuda"
        self._query = (
            torch.compile(model.query, fullgraph=True, dynamic=False, options={"emulate_precision_casts": True, "triton.cudagraphs": True})
            if self.compiled
            else model.query
        )
        self._graph = PoseGraph(scale_prior_sigma, "QR" if loop_interval else "CHOLESKY")
        self._loop = _LoopState()
        self._count = 0
        self._images: dict[int, torch.Tensor] = {}  # until no later block needs them
        self._poses: list[np.ndarray] = []
        self._keyframes: list[int] = []
        self._graph_frames: set[int] = set()
        self._descriptors: dict[int, torch.Tensor] = {}
        self._tokens: dict[int, torch.Tensor] = {}
        self._joint_factors: list[Factor] = []
        self._query_factors: dict[int, list[Factor]] = {}
        self._scales: dict[int, float] = {}
        self._priors: dict[int, float] = {}
        self._contexts = 0
        self._reference: tuple[int, ...] = ()
        self._reference_images: torch.Tensor | None = None
        self._reference_poses: np.ndarray | None = None
        self._reference_context: int | None = None
        self._cache: ReferenceCache | None = None
        self._query_cls: torch.Tensor | None = None
        self._aligned = 0
        self._next_block = window_size + self.stride

    @property
    def initialized(self) -> bool:
        """Whether the first block has been run; frames get poses from then on."""
        return self._reference_images is not None

    @property
    def poses(self) -> np.ndarray:
        return np.stack(self._poses) if self._poses else np.empty((0, 4, 4))

    @torch.inference_mode()
    def warmup(self, image: torch.Tensor) -> None:
        """Compiles the tracking for the size of ``image``."""
        if not self.compiled:
            return
        cache = ReferenceCache()
        self.model(image[None].expand(self.window_size, -1, -1, -1).contiguous().to(self.device), cache=cache)
        self._mark_dynamic(cache)
        for _ in range(3):
            torch.compiler.cudagraph_mark_step_begin()
            self._query(image[None].to(self.device), cache)
        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def add(self, image: torch.Tensor) -> None:
        """Adds a (3, H, W) frame in [0, 1]."""
        i = self._count
        self._count += 1
        image = image.detach().cpu()
        if not self.initialized:
            self._images[i] = image
            self._select_keyframe(i, image)
            if len(self._keyframes) >= self.window_size:
                self._initialize()
            return
        self._poses.append(self._track(i, image))
        self._images[i] = image
        if not self._select_keyframe(i, image):
            self._tokens.pop(i, None)
        if len(self._keyframes) < self._next_block:
            return
        if self._align_block(tuple(self._keyframes[-self.window_size :])) is None:
            return
        self._aligned = len(self._keyframes)
        self._next_block = self._aligned + self.stride
        retain_from = self._keyframes[self._next_start()]
        for k in [k for k in self._images if k < retain_from]:
            del self._images[k]

    @torch.inference_mode()
    def finish(self) -> np.ndarray:
        """Runs the last, partial block and returns the (N, 4, 4) camera-to-world poses of all frames."""
        if not self._count:
            return self.poses
        if not self.initialized:
            self._finish_uninitialized()
            return self.poses
        if len(self._keyframes) > self._aligned:
            start = self._next_start()
            block = tuple(self._keyframes[start : start + self.window_size])
            if len(block) >= 3:
                self._align_block(block)
        self._retrack()
        return self.poses

    # Keyframes

    def _select_keyframe(self, i: int, image: torch.Tensor) -> bool:
        if self.initialized:
            descriptor = self._query_cls
        else:
            tokens, descriptor = self._dino(image)
        covisible = self._keyframes[max(0, (self._next_block if self.initialized else self.window_size) - self.window_size) :]
        if covisible:
            similarity = float((torch.stack([self._descriptors[k] for k in covisible]) @ descriptor).max())
            if not self._accept(i, similarity):
                return False
        self._descriptors[i] = descriptor
        if not self.initialized:
            self._tokens[i] = tokens.detach()
        self._keyframes.append(i)
        return True

    def _accept(self, i: int, similarity: float) -> bool:
        low, high = self.keyframe_similarity
        if low < similarity < high:
            return True
        if similarity > low or len(self._keyframes) < 2:
            return False
        return i - self._keyframes[-1] >= 2.0 * float(np.median(np.diff(self._keyframes)))

    def _demote(self, frames: list[int]) -> None:
        demoted = set(frames)
        dropped = {k for k in self._keyframes if k in demoted}
        self._keyframes = [k for k in self._keyframes if k not in demoted]
        for k in dropped - self._graph_frames:
            self._descriptors.pop(k, None)
            self._tokens.pop(k, None)

    def _next_start(self) -> int:
        """Index in ``_keyframes`` of the first keyframe of the next block."""
        return min(len(self._keyframes) - 1, max(0, self._aligned - self.window_size + self.stride))

    def _dino(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = image[None, None].to(self.device, non_blocking=True)
        with self.model._autocast(images):
            tokens, cls = self.model.encode(images, cls=True)
        return tokens[0, 0], F.normalize(cls[0, 0].float(), dim=-1).cpu()

    # Blocks

    def _new_context(self) -> int:
        self._contexts += 1
        return self._contexts - 1

    def _block_tokens(self, images: torch.Tensor, frames: tuple[int, ...]) -> torch.Tensor:
        """Encoder tokens of the frames, reused where available."""
        known = dict(zip(self._reference, self._cache.tokens[0])) if self._cache is not None else {}
        for k in frames:
            if k not in known and k in self._tokens:
                known[k] = self._tokens[k]
        missing = [p for p, k in enumerate(frames) if k not in known]
        if missing:
            images = images[missing].to(self.device, non_blocking=True)[None]
            with self.model._autocast(images):
                for p, tokens in zip(missing, self.model.encode(images)[0]):
                    known[frames[p]] = tokens
        return torch.stack([known[k] for k in frames])[None]

    def _run_block(self, images: torch.Tensor, frames: tuple[int, ...], context: int, tokens: torch.Tensor) -> _Block:
        """Runs the frames jointly, and again without the frames outside the connected part, until all are kept."""
        kept = tuple(range(len(frames)))
        images, tokens = images.to(self.device, non_blocking=True), tokens.to(self.device, non_blocking=True)
        self._cache = None
        while True:
            cache = ReferenceCache()
            out = self.model(images, tokens=tokens, cache=cache)
            component = self._block_component(out, tuple(frames[p] for p in kept))
            if len(component) == len(kept):
                break
            kept = tuple(kept[p] for p in component)
            images, tokens = images[list(component)], tokens[:, list(component)]
        scale = float(self.model.scale_head(cache.feat).exp().item())
        frames = tuple(frames[p] for p in kept)
        return _Block(self._solve(out, tuple(range(len(kept)))), cache, kept, self._factors(out, frames, context), scale)

    def _accepted(self, out: dict) -> torch.Tensor:
        N = out["rel_conf"].shape[-1]
        return ~torch.eye(N, dtype=torch.bool, device=out["rel_conf"].device) & (torch.sigmoid(out["rel_conf"][0]) > self.confidence)

    def _block_component(self, out: dict, frames: tuple[int, ...]) -> tuple[int, ...]:
        """The connected part of the confident edges that has the most graph keyframes, then the most frames."""
        adjacency = [set() for _ in frames]
        for a, b in zip(*(x.tolist() for x in self._accepted(out).nonzero(as_tuple=True))):
            adjacency[a].add(b)
            adjacency[b].add(a)
        components, unseen = [], set(range(len(frames)))
        while unseen:
            start = min(unseen)
            component, frontier = {start}, [start]
            unseen.remove(start)
            while frontier:
                neighbours = adjacency[frontier.pop()] & unseen
                unseen -= neighbours
                component |= neighbours
                frontier.extend(neighbours)
            components.append(tuple(sorted(component)))
        in_graph = {p for p, k in enumerate(frames) if k in self._graph_frames}
        candidates = [c for c in components if in_graph & set(c)] or components
        return max(candidates, key=lambda c: (len(in_graph & set(c)), len(c), -c[0]))

    def _solve(self, out: dict, positions: tuple[int, ...]) -> np.ndarray:
        """Camera-to-world poses of the frames at ``positions`` by pose averaging."""
        if len(positions) == 1:
            return np.eye(4)[None]
        p = list(positions)
        sub = {k: out[k][:, p][:, :, p] for k in ("rel_pose_enc", "rel_conf", "rel_l_params")}
        enc = averaging(sub["rel_pose_enc"], sub["rel_conf"], sub["rel_l_params"], self.confidence)
        return affine_inverse(encoding_to_hmat(enc)[0]).float().cpu().numpy().astype(np.float64)

    def _factors(self, out: dict, frames: tuple[int, ...], context: int) -> list[Factor]:
        rel = encoding_to_hmat(out["rel_pose_enc"])[0]
        L, _ = information_matrix(out["rel_l_params"][0])
        information = L @ L.mT
        a, b = self._accepted(out).nonzero(as_tuple=True)
        rel = rel[a, b].float().cpu().numpy().astype(np.float64)
        information = information[a, b].float().cpu().numpy().astype(np.float64)
        return [Factor(frames[i], frames[j], rel[n], information[n], context) for n, (i, j) in enumerate(zip(a.tolist(), b.tolist()))]

    def _initialize(self) -> None:
        frames = tuple(self._keyframes)
        images = torch.stack([self._images[k] for k in frames])
        tokens = self._block_tokens(images, frames)
        context = self._new_context()
        block = self._run_block(images, frames, context, tokens)
        self._demote([k for p, k in enumerate(self._keyframes) if p not in set(block.kept)])
        if len(block.kept) < 3:
            return
        frames = tuple(frames[p] for p in block.kept)
        self._start(images[list(block.kept)], frames, context, tokens[:, list(block.kept)], block, range(self._count))

    def _finish_uninitialized(self) -> None:
        """The stream ended before the first block filled: up to ``window_size`` frames spread over it are run
        jointly and the others are tracked."""
        if self._count == 1:
            self._poses.append(np.eye(4))
            self._update_graph((0,), None)
            return
        frames = tuple(dict.fromkeys(np.linspace(0, self._count - 1, min(self._count, self.window_size)).round().astype(int).tolist()))
        images = torch.stack([self._images[k] for k in frames])
        tokens = self._block_tokens(images, frames)
        context = self._new_context()
        block = self._run_block(images, frames, context, tokens)
        frames = tuple(frames[p] for p in block.kept)
        self._start(images[list(block.kept)], frames, context, tokens[:, list(block.kept)], block, range(self._count), close_loops=False)

    def _start(self, images, frames, context, tokens, block: _Block, buffered, close_loops: bool = True) -> None:
        """Takes a first block as the reference and poses the frames received so far."""
        poses = block.poses.copy()
        poses[:, :3, 3] *= block.scale or 1.0
        if self.loop_interval:
            self._record_block(images, frames, context, tokens)
        self._joint_factors.extend(block.factors)
        self._scales[context] = self._priors[context] = block.scale or 1.0
        self._promote(images, poses, frames, context, block.cache)
        block_poses = dict(zip(frames, poses))
        self._aligned = len(self._keyframes)
        for k in buffered:
            pose = block_poses.get(k)
            if pose is None:
                pose = self._track(k, self._images[k])
                self._tokens.pop(k, None)
            self._poses.append(pose)
        self._update_graph(frames, context)
        if close_loops:
            self._loop_closure()

    def _align_block(self, frames: tuple[int, ...]) -> Sim3 | None:
        previous_tokens = self._cache.tokens
        images = torch.stack([self._images[k] for k in frames])
        tokens = self._block_tokens(images, frames)
        context = self._new_context()
        block = self._run_block(images, frames, context, tokens)
        kept = set(block.kept)
        self._demote([k for p, k in enumerate(frames) if p not in kept and k not in self._graph_frames])
        if len(block.kept) < 3:
            self._cache = self._reference_cache(self._reference_images, previous_tokens)
            return None
        p = list(block.kept)
        frames, images, tokens = tuple(frames[i] for i in p), images[p], tokens[:, p]
        if self.loop_interval:
            self._record_block(images, frames, context, tokens)
        self._joint_factors.extend(block.factors)
        overlap = [s for s, k in enumerate(frames) if k in self._graph_frames]
        local, known = block.poses[overlap], np.stack([self._poses[frames[s]] for s in overlap]) if overlap else np.empty((0, 4, 4))
        if not (_non_collinear(local[:, :3, 3]) and _non_collinear(known[:, :3, 3])):
            local, known = block.poses, np.stack([self._poses[k] for k in frames])
        sim = align_sim3(local, known, self.sim3_threshold, self.sim3_iterations, self.seed + len(self._poses))
        aligned = sim.apply(block.poses)
        for k, pose in zip(frames, aligned):
            self._poses[k] = pose
        self._scales[context] = sim.scale
        self._priors[context] = block.scale or sim.scale
        self._promote(images, aligned, frames, context, block.cache)
        self._update_graph(frames, context)
        self._loop_closure()
        return sim

    def _reference_cache(self, images: torch.Tensor, tokens: torch.Tensor) -> ReferenceCache:
        cache = ReferenceCache()
        self.model(images.to(self.device, non_blocking=True), tokens=tokens.to(self.device, non_blocking=True), cache=cache)
        if self.compiled:
            self._mark_dynamic(cache)
        return cache

    def _promote(self, images: torch.Tensor, poses: np.ndarray, frames: tuple[int, ...], context: int, cache: ReferenceCache) -> None:
        """Makes the block the one that new frames are tracked against."""
        self._reference_images = images.detach().cpu()
        self._reference_poses = poses.copy()
        self._reference = frames
        self._reference_context = context
        self._cache = cache
        if self.compiled:
            self._mark_dynamic(cache)
        for k in frames:
            self._tokens.pop(k, None)

    @staticmethod
    def _mark_dynamic(cache: ReferenceCache) -> None:
        """Compile the tracking once for any number of cached frames."""
        for k, v in cache.kv + cache.head_kv:
            torch._dynamo.mark_dynamic(k, 2)
            torch._dynamo.mark_dynamic(v, 2)
        torch._dynamo.mark_dynamic(cache.pose_enc, 1)
        torch._dynamo.mark_dynamic(cache.feat, 1)

    # Tracking

    def _track(self, i: int, image: torch.Tensor) -> np.ndarray:
        """The pose of a frame from its poses relative to the keyframes of the reference block."""
        if self.compiled:
            torch.compiler.cudagraph_mark_step_begin()
        out = self._query(image[None].to(self.device, non_blocking=True), self._cache)
        self._tokens[i] = out["tokens"][0, 0].clone() if self.compiled else out["tokens"][0, 0]
        self._query_cls = F.normalize(out["cls"][0, 0].float().cpu(), dim=-1)
        rel = encoding_to_hmat(out["rel_pose_enc"][0].float().cpu())
        L, _ = information_matrix(out["rel_l_params"][0].float().cpu())
        precision = (L @ L.mT).numpy()
        rel = rel.numpy()
        confidence = torch.sigmoid(out["rel_conf"][0].float().cpu()).numpy()
        accepted = confidence >= self.confidence
        for r in np.flatnonzero(accepted).tolist():
            factor = Factor(i, self._reference[r], rel[r].astype(np.float64), precision[r].astype(np.float64), self._reference_context)
            self._query_factors.setdefault(i, []).append(factor)
        valid = accepted.copy()
        if not valid.any():
            valid[np.argmax(confidence)] = True
        scale = self._scales[self._reference_context]
        rel = rel[valid].copy()
        rel[:, :3, 3] *= scale
        inverse = np.array([1.0 / scale] * 3 + [1.0] * 3, dtype=precision.dtype)
        precision = inverse[None, :, None] * precision[valid] * inverse[None, None, :]
        return _fuse(self._reference_poses.astype(rel.dtype)[valid] @ rel, precision).astype(np.float64)

    def _retrack(self, changed: set[int] | None = None, changed_contexts: set[int] | None = None) -> None:
        """Re-poses the tracked frames from the current keyframe poses and block scales (all frames when
        ``changed`` is None, else those relative to changed keyframes or blocks)."""
        for i, factors in self._query_factors.items():
            if i in self._graph_frames:
                continue
            usable = [f for f in factors if f.target in self._graph_frames and f.context in self._scales]
            if not usable:
                continue
            if changed is not None and not any(f.target in changed or f.context in changed_contexts for f in usable):
                continue
            candidates, information = [], []
            for f in usable:
                measurement, info = _scaled(f.measurement, f.information, self._scales[f.context])
                candidates.append(self._poses[f.target] @ measurement)
                information.append(info)
            self._poses[i] = _fuse(np.stack(candidates), np.stack(information))

    def _update_graph(self, frames: tuple[int, ...], context: int | None) -> None:
        initial = {k: self._poses[k] for k in sorted(self._graph_frames | set(frames))}
        previous_scales = self._scales.copy()
        poses, scales = self._graph.update(initial, self._joint_factors, self._scales, self._priors)
        self._graph_frames = set(poses)
        changed = set()
        for k, pose in poses.items():
            if not np.allclose(self._poses[k], pose, atol=1e-10, rtol=1e-10):
                changed.add(k)
            self._poses[k] = pose
        self._scales.update(scales)
        changed_contexts = {c for c, s in scales.items() if not np.isclose(previous_scales.get(c, s), s)}
        if self._reference:
            self._reference_poses = np.stack([self._poses[k] for k in self._reference])
        self._retrack(changed, changed_contexts)

    # Loop closure

    def _record_block(self, images: torch.Tensor, frames: tuple[int, ...], context: int, tokens: torch.Tensor) -> None:
        loop = self._loop
        loop.block_frames[context] = frozenset(frames)
        for image, k, t in zip(images, frames, tokens[0]):
            loop.blocks_of.setdefault(k, set()).add(context)
            if k not in loop.images:
                loop.pending.append(k)
            loop.images.setdefault(k, image.detach().cpu())
            loop.tokens.setdefault(k, t.detach().cpu())
        for image, k in zip(images, frames):
            if k not in self._descriptors:
                self._descriptors[k] = self._dino(image)[1]
        loop.completed += 1

    def _loop_closure(self) -> None:
        loop = self._loop
        if not self.loop_interval or loop.completed % self.loop_interval:
            return
        selection = self._loop_query(self._graph_frames & self._descriptors.keys())
        loop.pending.clear()
        if selection is None:
            return
        frames = selection
        images = torch.stack([loop.images[k] for k in frames])
        tokens = torch.stack([loop.tokens[k] for k in frames])[None]
        context = self._new_context()
        out = self.model(images.to(self.device, non_blocking=True), tokens=tokens.to(self.device, non_blocking=True))
        factors = self._factors(out, frames, context)
        component = _component(frames[0], factors)
        slots = [s for s, k in enumerate(frames) if k in component]
        local = np.broadcast_to(np.eye(4), (len(frames), 4, 4)).copy()
        local[slots] = self._solve(out, tuple(slots))
        local, known = local[slots], np.stack([self._poses[frames[s]] for s in slots])
        if len(slots) < 3 or not _non_collinear(local[:, :3, 3]) or not _non_collinear(known[:, :3, 3]):
            return
        sim = align_sim3(local, known, self.sim3_threshold, self.sim3_iterations, self.seed + context)
        self._joint_factors.extend(f for f in factors if f.source in component and f.target in component)
        self._scales[context] = self._priors[context] = sim.scale
        self._update_graph(tuple(frames[s] for s in slots), context)

    def _loop_query(self, graph_keyframes: set[int]) -> tuple[int, ...] | None:
        """The new keyframe with the most similar earlier keyframes outside its blocks, followed by them."""
        loop, best = self._loop, None
        for q in loop.pending:
            if q not in graph_keyframes:
                continue
            neighbours = set().union(*(loop.block_frames[c] for c in loop.blocks_of[q]))
            candidates = tuple(sorted(graph_keyframes - neighbours))
            if len(candidates) < 2:
                continue
            similarity = torch.stack([self._descriptors[k] for k in candidates]) @ self._descriptors[q]
            accepted = (similarity >= self.loop_similarity).nonzero(as_tuple=True)[0].tolist()
            if len(accepted) < 2:
                continue
            top = torch.topk(similarity[accepted], min(len(accepted), self.window_size - 1))
            score = float(top.values.sum())
            if best is None or score > best[0]:
                best = (score, (q, *(candidates[accepted[s]] for s in top.indices.tolist())))
        return None if best is None else best[1]

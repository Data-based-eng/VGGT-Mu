"""Global SfM on IMC 2023: VGGT-μ's poses and focals seed COLMAP, which triangulates the verified SIFT matches and
bundle-adjusts. Rotation averaging, global positioning and incremental registration are not used."""

import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pycolmap
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from ..io import crop_aspect, load_images, target_size

SCENES = ("british_museum", "pantheon_exterior", "brandenburg_gate", "taj_mahal", "colosseum_exterior")
THRESHOLDS = (0.5, 1.0, 5.0, 10.0)
MIN_BASELINE = 0.02


def build_database(colmap: str, images: Path, workspace: Path) -> Path:
    """GPU SIFT and exhaustive matching, verified with the global mapper's two-view thresholds."""
    database = workspace / "database.db"
    if not database.exists():
        workspace.mkdir(parents=True, exist_ok=True)
        args = "--use_gpu 1 --feature sift --quality high --random_seed 42 --default_random_seed 42 --mapper global"
        args += " --extraction 1 --matching 1 --sparse 0 --dense 0"
        command = [colmap, "automatic_reconstructor", "--image_path", images, "--workspace_path", workspace]
        subprocess.run(command + args.split(), check=True)
    return database


@torch.no_grad()
def predict_cameras(model, paths: list[Path], resolution: int = 256) -> dict[str, tuple[np.ndarray, float]]:
    """Camera-from-world (3, 4) and focal length in original pixels per image name, from one forward pass."""
    out = model.predict(load_images(paths, resolution)[None].cuda())
    extrinsics, K = out["extrinsics"][0].double().cpu().numpy(), out["intrinsics"][0].double().cpu().numpy()
    cameras = {}
    for i, path in enumerate(paths):
        with Image.open(path) as image:
            w, h = crop_aspect(image).size
        th, tw = target_size(w, h, resolution)
        cameras[path.name] = extrinsics[i], 0.5 * (K[i, 0, 0] * w / tw + K[i, 1, 1] * h / th)
    return cameras


def seed_reconstruction(database: Path, cameras: dict[str, tuple[np.ndarray, float]]) -> pycolmap.Reconstruction:
    """The database's cameras and image ids with the predicted poses and focals, and no points."""
    with pycolmap.Database.open(str(database)) as db:
        db_cameras, db_images = db.read_all_cameras(), db.read_all_images()
    focals = {image.camera_id: cameras[image.name][1] for image in db_images}
    rec = pycolmap.Reconstruction()
    for camera in db_cameras:
        params = camera.params.copy()
        params[camera.focal_length_idxs()] = focals.get(camera.camera_id, params[camera.focal_length_idxs()])
        rec.add_camera_with_trivial_rig(
            pycolmap.Camera(camera_id=camera.camera_id, model=camera.model, width=camera.width, height=camera.height, params=params)
        )
    for db_image in db_images:
        image = pycolmap.Image(name=db_image.name, camera_id=db_image.camera_id)
        image.image_id = db_image.image_id
        rec.add_image_with_trivial_frame(image)
        pose = cameras[db_image.name][0]
        frame_id = rec.image(db_image.image_id).frame_id
        rec.frame(frame_id).set_cam_from_world(db_image.camera_id, pycolmap.Rigid3d(pycolmap.Rotation3d(pose[:, :3]), pose[:, 3]))
        rec.register_frame(frame_id)
    return rec


def _ba_options(loss: pycolmap.LossFunctionType, max_iterations: int) -> pycolmap.BundleAdjustmentOptions:
    ba = pycolmap.BundleAdjustmentOptions()
    ba.min_track_length = 3
    ba.print_summary = False
    ba.refine_focal_length = True
    ba.refine_extra_params = True
    ba.refine_principal_point = False
    ba.ceres.loss_function_type = loss
    ba.ceres.loss_function_scale = 1.0
    ba.ceres.solver_options.function_tolerance = 1e-4
    ba.ceres.solver_options.max_num_iterations = max_iterations
    return ba


def refine(rec: pycolmap.Reconstruction, database: Path, passes: int = 2) -> pycolmap.Reconstruction:
    """Triangulate under the given poses, then ``passes`` x (merge, Huber BA, merge, filter) and a final least-squares BA."""
    options = pycolmap.DatabaseCacheOptions()
    options.min_num_matches = 15
    options.image_names = {image.name for image in rec.images.values()}
    with pycolmap.Database.open(str(database)) as db:
        mapper = pycolmap.IncrementalMapper(pycolmap.DatabaseCache.create(db, options))
    mapper.begin_reconstruction(rec)
    rec = mapper.reconstruction

    tri = pycolmap.IncrementalTriangulatorOptions()
    tri.complete_max_reproj_error = 15.0
    tri.merge_max_reproj_error = 15.0
    tri.min_angle = 1.0
    for image_id in sorted(rec.reg_image_ids()):
        mapper.triangulate_image(tri, image_id)

    ba = _ba_options(pycolmap.LossFunctionType.HUBER, 50)
    ba.ceres.solver_options.max_linear_solver_iterations = 100
    mapper.iterative_global_refinement(passes, 0.0005, pycolmap.IncrementalMapperOptions(), ba, tri, True)

    config = pycolmap.BundleAdjustmentConfig()
    for image_id in rec.reg_image_ids():
        config.add_image(image_id)
    config.fix_gauge(pycolmap.BundleAdjustmentGauge.TWO_CAMS_FROM_WORLD)
    pycolmap.create_default_bundle_adjuster(_ba_options(pycolmap.LossFunctionType.TRIVIAL, 200), config, rec).solve()
    return rec


def read_ground_truth(scene: Path) -> dict[str, np.ndarray]:
    """Camera-from-world (3, 4) per image from the scene's ``sfm/`` model (its points are not needed and not always valid)."""
    with tempfile.TemporaryDirectory() as tmp:
        for file in (scene / "sfm").iterdir():
            if file.name != "points3D.txt":
                (Path(tmp) / file.name).symlink_to(file.resolve())
        (Path(tmp) / "points3D.txt").touch()
        rec = pycolmap.Reconstruction(tmp)
    names = {path.name for path in (scene / "images").iterdir()}
    return {image.name: image.cam_from_world().matrix() for image in rec.images.values() if image.name in names}


def relative_errors(gt: dict[str, np.ndarray], rec: pycolmap.Reconstruction) -> np.ndarray:
    """max(rotation, translation-direction) error in degrees of every ordered pair of ground-truth images; pairs with an
    unregistered image fail, pairs closer than ``MIN_BASELINE`` only get a rotation error (COLMAP's benchmark)."""
    pred = {image.name: image.cam_from_world().matrix() for image in rec.images.values() if image.has_pose}
    names = list(gt)
    ok = np.array([name in pred for name in names])
    P_gt = np.stack([gt[n] for n in names])
    P = np.stack([pred.get(n, gt[n]) for n in names])

    def relative(P):
        R, t = P[:, :, :3], P[:, :, 3]
        R_ij = R[:, None] @ R[None].transpose(0, 1, 3, 2)
        return R_ij, t[:, None] - (R_ij @ t[None, :, :, None])[..., 0]

    (R, t), (R_gt, t_gt) = relative(P), relative(P_gt)
    dR = np.rad2deg(Rotation.from_matrix((R.transpose(0, 1, 3, 2) @ R_gt).reshape(-1, 3, 3)).magnitude()).reshape(R.shape[:2])
    cos = (t * t_gt).sum(-1) / np.maximum(np.linalg.norm(t, axis=-1) * np.linalg.norm(t_gt, axis=-1), 1e-12)
    dt = np.where(np.linalg.norm(t_gt, axis=-1) < MIN_BASELINE, 0.0, np.rad2deg(np.arccos(np.clip(cos, -1, 1))))
    err = np.where(ok[:, None] & ok[None], np.maximum(dt, dR), np.inf)
    return err[~np.eye(len(names), dtype=bool)]


def auc(errors: np.ndarray, thresholds=THRESHOLDS, min_error: float = MIN_BASELINE) -> list[float]:
    """Area under the recall curve up to each threshold, in percent; errors below ``min_error`` count as zero."""
    errors = np.sort(errors)
    recall = np.arange(1, len(errors) + 1) / len(errors)
    i = np.searchsorted(errors, min_error, side="right")
    recall, errors = np.r_[i / len(errors), i / len(errors), recall[i:]], np.r_[0, min_error, errors[i:]]
    out = []
    for t in thresholds:
        last = np.searchsorted(errors, t, side="right")
        out.append(100 * float(np.trapezoid(np.r_[recall[:last], recall[last - 1]], x=np.r_[errors[:last], t]) / t))
    return out


def sfm_imc(
    model, root: str = "data/imc2023/train/phototourism", workspace: str = "runs/sfm", colmap: str = "colmap", scenes=SCENES
) -> dict:
    """Relative-pose AUC at 0.5, 1, 5 and 10 degrees per scene and their mean. Time covers inference and refinement;
    feature extraction and matching are shared with the baselines and excluded."""
    results = {}
    for name in scenes:
        scene = Path(root) / name
        database = build_database(colmap, scene / "images", Path(workspace) / name)
        with pycolmap.Database.open(str(database)) as db:
            paths = [scene / "images" / n for n in sorted(image.name for image in db.read_all_images())]
        start = time.perf_counter()
        rec = refine(seed_reconstruction(database, predict_cameras(model, paths)), database)
        seconds = time.perf_counter() - start
        (sparse := Path(workspace) / name / "sparse").mkdir(exist_ok=True)
        rec.write(str(sparse))
        aucs = auc(relative_errors(read_ground_truth(scene), rec))
        results[name] = {**{f"auc@{t:g}": a for t, a in zip(THRESHOLDS, aucs)}, "registered": rec.num_reg_images(), "seconds": seconds}
        print(name, {k: round(v, 2) for k, v in results[name].items()})
    results["mean"] = {k: float(np.mean([r[k] for r in results.values()])) for k in results[scenes[0]]}
    return results

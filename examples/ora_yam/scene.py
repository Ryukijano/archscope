"""Ora's bimanual YAM station in Isaac Sim, as an archscope scene.

Imports abc_sim's own flattened bottles scene (two YAM arms, six bottles, bin)
so geometry and joint names match the policy's kinematics model, then adds the
three cameras Ora was trained on. Isaac renders and simulates; Ora's own
MuJoCo + mink code (omni_yam.kinematics, in embodiment.py) owns the kinematics.

    ISAAC_PYTHON -m archscope.isaac.server --scene examples/ora_yam/scene.py:build_scene [--seed 0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from conventions import (ASSETS, ROBOT, CAMERA_HW, CAMERA_LABELS, ORA_CAMERA_KEYS, CELL_WALLS, dof_to_policy, gravcomp_bodies, home_state, load_cameras, mjcf_drives,
                     policy_to_dof, scene_xml, seed_info)  # noqa: E402

USD_OUT = ASSETS / "usd"
CONTROL_DT = 1.0 / 30.0  # Ora's trained control period
PHYSICS_DT = 1.0 / 600.0  # 20 physics steps per control step
HERE = Path(__file__).resolve().parent


def _log(msg: str) -> None:
    print(f"[ora_yam scene] {msg}", flush=True)


def import_scene(seed: int = 0):
    """Import the abc_sim MJCF for ``seed`` into a fresh stage; return the stage and its USD path."""
    import omni.usd
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("isaacsim.asset.importer.mjcf")
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

    xml = scene_xml(seed)
    usd_path = USD_OUT / xml.stem / f"{xml.stem}.usda"
    if usd_path.exists() and usd_path.stat().st_mtime >= xml.stat().st_mtime:
        _log(f"reusing {usd_path}")
    else:  # the importer picks a fresh folder when one exists, so import only when the MJCF is newer
        USD_OUT.mkdir(parents=True, exist_ok=True)
        cfg = MJCFImporterConfig(mjcf_path=str(xml), usd_path=str(USD_OUT), fix_base=True, import_scene=True)
        usd_path = Path(MJCFImporter(cfg).import_mjcf())
        _log(f"imported {usd_path}")
    usd_path = str(usd_path)
    ctx = omni.usd.get_context()
    ctx.open_stage(usd_path)
    stage = ctx.get_stage()
    if stage is None:
        raise RuntimeError("stage did not open")
    # The importer puts physics in a variant and selects none; Isaac needs the PhysX one.
    for prim in stage.GetPseudoRoot().GetChildren():
        variants = prim.GetVariantSets()
        if variants.HasVariantSet("Physics"):
            variants.GetVariantSet("Physics").SetVariantSelection("physx")
            _log(f"physics variant physx on {prim.GetPath()}")
    return stage, usd_path


def hide_collision_only(stage, usd_path: str) -> int:
    """Hide what MuJoCo never draws: geoms in group 3 (collision only) and zero-opacity geoms.

    The importer keeps MuJoCo groups only in the unselected ``mujoco`` physics
    payload, so read that layer directly. Hidden prims keep their colliders.
    """
    from pxr import Sdf, UsdGeom

    layer = Sdf.Layer.FindOrOpen(str(Path(usd_path).parent / "payloads" / "Physics" / "mujoco.usda"))
    group3 = set()
    if layer is not None:
        def visit(spec):
            attr = spec.attributes.get("mjc:group")
            if attr is not None and attr.default == 3:
                group3.add(str(spec.path))
            for child in spec.nameChildren:
                visit(child)
        for root in layer.rootPrims:
            visit(root)
    hidden = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        opacity = UsdGeom.Gprim(prim).GetDisplayOpacityAttr().Get()
        transparent = opacity is not None and len(opacity) > 0 and max(opacity) == 0.0
        wall = any(part in CELL_WALLS for part in prim.GetPath().pathString.split("/"))
        if str(prim.GetPath()) in group3 or transparent or wall:
            UsdGeom.Imageable(prim).CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            hidden += 1
    return hidden


def apply_layout(stage, by_name: dict[str, str], seed: int = 0) -> int:
    """Place every free body (bottles, bin) where abc_sim's reset for this seed puts it."""
    from pxr import Gf, Sdf, UsdGeom

    placed = 0
    for name, pose in seed_info(seed)["free_bodies"].items():
        path = by_name.get(name)
        if path is None:
            raise KeyError(f"free body {name!r} not in the stage")
        prim = stage.GetPrimAtPath(path)
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        w, x, y, z = pose["quat_wxyz"]
        # Reuse the precision the importer authored; a mismatched type is a USD error.
        t_attr, o_attr = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
        t_float = t_attr and t_attr.GetTypeName() == Sdf.ValueTypeNames.Float3
        o_float = o_attr and o_attr.GetTypeName() == Sdf.ValueTypeNames.Quatf
        t_prec = UsdGeom.XformOp.PrecisionFloat if t_float else UsdGeom.XformOp.PrecisionDouble
        o_prec = UsdGeom.XformOp.PrecisionFloat if o_float else UsdGeom.XformOp.PrecisionDouble
        xf.AddTranslateOp(t_prec).Set((Gf.Vec3f if t_float else Gf.Vec3d)(*pose["pos"]))
        quat = Gf.Quatf(w, Gf.Vec3f(x, y, z)) if o_float else Gf.Quatd(w, Gf.Vec3d(x, y, z))
        xf.AddOrientOp(o_prec).Set(quat)
        placed += 1
    return placed


def gravity_compensate(stage, arm_roots: list[str], seed: int = 0) -> int:
    """Match MuJoCo: arm links are gravity-compensated (``gravcomp=1``) and the camera mounts are massless.

    PhysX gives a body without mass properties a default mass, so the wrist
    camera bodies would hang off the arm under gravity. Disabling gravity on
    every rigid body in both arm subtrees reproduces the MuJoCo statics.
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    expected = set(gravcomp_bodies(scene_xml(seed)))
    done = set()
    for root in arm_roots:
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr().Set(True)
                done.add(prim.GetName())
    missing = expected - done
    if missing:
        raise KeyError(f"gravity-compensated MuJoCo bodies not found under the arms: {sorted(missing)}")
    return len(done)


def find_prims(stage):
    """Articulation roots and a name -> path map for every prim."""
    from pxr import UsdPhysics

    roots, by_name = [], {}
    for prim in stage.Traverse():
        by_name.setdefault(prim.GetName(), str(prim.GetPath()))
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            roots.append(str(prim.GetPath()))
    return roots, by_name


def add_lights(stage) -> None:
    from pxr import Gf, UsdGeom, UsdLux

    UsdLux.DomeLight.Define(stage, "/World/OraDome").CreateIntensityAttr(900.0)
    key = UsdLux.DistantLight.Define(stage, "/World/OraKey")
    key.CreateIntensityAttr(2200.0)
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-50.0, 15.0, 0.0))


def add_cameras(stage, by_name: dict[str, str], seed: int = 0) -> dict[str, str]:
    """Create Ora's three cameras under their abc_sim parent bodies. Returns key -> prim path."""
    from pxr import Gf, UsdGeom

    h, w = CAMERA_HW
    paths = {}
    for spec in load_cameras(seed).values():
        parent = by_name.get(spec.body)
        if parent is None:
            raise KeyError(f"camera body {spec.body!r} not found in the imported stage")
        path = f"{parent}/ora_{spec.ora_key}"
        cam = UsdGeom.Camera.Define(stage, path)
        lens = spec.usd_lens(h, w)
        cam.CreateFocalLengthAttr(lens["focal_length"])
        cam.CreateHorizontalApertureAttr(lens["horizontal_aperture"])
        cam.CreateVerticalApertureAttr(lens["vertical_aperture"])
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
        xf = UsdGeom.Xformable(cam.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*spec.pos_local))
        qw, qx, qy, qz = spec.quat_local_wxyz
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
        paths[spec.ora_key] = path
        _log(f"camera {spec.ora_key} under {parent} fovy={spec.fovy_deg}")
    return paths


VIEW_CAMERA = "/World/ViewCamera"
DEFAULT_VIEW = {"eye": (1.55, -1.05, 1.5), "target": (0.42, 0.0, 0.82)}


def set_view_camera(eye, target) -> None:
    """Point the viewport camera from ``eye`` at ``target`` (world metres, z up)."""
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(VIEW_CAMERA))
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(view)


def add_view_camera() -> None:
    """A three-quarter view of both arms for the browser viewport (not seen by Ora)."""
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    cam = UsdGeom.Camera.Define(stage, VIEW_CAMERA)
    cam.CreateFocalLengthAttr(16.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
    set_view_camera(DEFAULT_VIEW["eye"], DEFAULT_VIEW["target"])
    try:
        import omni.kit.viewport.utility as vu

        viewport = vu.get_active_viewport()
        if viewport is not None:
            viewport.camera_path = VIEW_CAMERA
    except Exception as exc:  # noqa: BLE001 - headless runs have no viewport
        _log(f"viewport camera skipped: {exc}")


class Station:
    """The running scene: joint state in and out in Ora's 14-D convention, three camera frames."""

    def __init__(self, world, articulation_paths: list[str], camera_paths: dict[str, str], drives: dict[str, dict]):
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.sensors.camera import Camera

        self.world, self.drives = world, drives
        self.arts = [SingleArticulation(prim_path=p, name=f"yam_{i}") for i, p in enumerate(articulation_paths)]
        h, w = CAMERA_HW
        self.cameras = {k: Camera(prim_path=p, resolution=(w, h)) for k, p in camera_paths.items()}

    def initialize(self) -> None:
        for art in self.arts:
            art.initialize()
        for cam in self.cameras.values():
            cam.initialize()
        self.dof_names = [n for art in self.arts for n in art.dof_names]
        _log(f"dofs ({len(self.dof_names)}): {self.dof_names}")
        # Ora's MuJoCo actuators: kp/kd in SI units (the tensor API uses N·m/rad for revolute joints).
        for art in self.arts:
            names = list(art.dof_names)
            gains = [self.drives.get(n) or self.drives[n.replace("right_finger", "left_finger")] for n in names]
            kps = np.array([[g["kp"] for g in gains]], dtype=np.float32)
            kds = np.array([[g["kd"] for g in gains]], dtype=np.float32)
            efforts = np.array([[g["max_force"] or 1e3 for g in gains]], dtype=np.float32)
            art._articulation_view.set_gains(kps=kps, kds=kds)
            art._articulation_view.set_max_efforts(efforts)
            _log(f"gains {art.name}: kp={kps.round(1).tolist()[0]} kd={kds.round(2).tolist()[0]}")

    def _split(self, values: np.ndarray):
        start = 0
        for art in self.arts:
            n = len(art.dof_names)
            yield art, values[start : start + n]
            start += n

    def set_joints(self, q14: np.ndarray, *, teleport: bool = False) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        target = policy_to_dof(q14, self.dof_names)
        for art, part in self._split(target):
            current = art.get_joint_positions()
            part = np.where(np.isnan(part), current, part).astype(np.float32)
            if teleport:
                art.set_joint_positions(part)
                art.set_joint_velocities(np.zeros_like(part))
            art.apply_action(ArticulationAction(joint_positions=part))

    def joint_state(self) -> np.ndarray:
        positions = np.concatenate([art.get_joint_positions() for art in self.arts])
        return dof_to_policy(positions, self.dof_names)

    def frames(self) -> dict[str, np.ndarray]:
        out = {}
        for key, cam in self.cameras.items():
            rgba = cam.get_rgba()
            if rgba is None or rgba.size == 0:
                raise RuntimeError(f"camera {key} returned no frame")
            out[key] = np.ascontiguousarray(rgba[..., :3]).astype(np.uint8)
        return out


ARM_ROOTS = ("left_arm", "right_arm")


def build(seed: int = 0):
    """Import the scene, then create the World on that stage (opening a stage invalidates an earlier World)."""
    from isaacsim.core.api import World

    stage, usd_path = import_scene(seed)
    roots, by_name = find_prims(stage)
    _log(f"hid {hide_collision_only(stage, usd_path)} collision-only prims; placed {apply_layout(stage, by_name, seed)} free bodies (seed {seed})")
    arms = sorted((r for r in roots if r.rsplit("/", 1)[-1] in ARM_ROOTS), key=lambda r: ARM_ROOTS.index(r.rsplit("/", 1)[-1]))
    _log(f"articulation roots: {len(roots)}; arms: {arms}")
    if len(arms) != 2:
        raise RuntimeError(f"expected left_arm and right_arm articulations, found {roots}")
    _log(f"gravity disabled on {gravity_compensate(stage, arms, seed)} arm bodies (MuJoCo gravcomp + massless mounts)")
    add_lights(stage)
    cams = add_cameras(stage, by_name, seed)
    world = World(stage_units_in_meters=1.0, physics_dt=PHYSICS_DT, rendering_dt=CONTROL_DT)
    return world, Station(world, arms, cams, mjcf_drives(scene_xml(seed)))




class Scene:
    """What archscope.isaac.server needs: the world, the robot, and how to describe the scene."""

    control_dt, physics_dt, view_camera = CONTROL_DT, PHYSICS_DT, VIEW_CAMERA

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self.world, self.robot = build(seed)
        add_view_camera()
        self.world.reset()
        self.robot.initialize()
        self.free_bodies = list(seed_info(seed)["free_bodies"])

    def home(self) -> np.ndarray:
        return home_state(self.seed)

    def set_view(self, eye, target) -> None:
        set_view_camera(eye, target)

    def info(self) -> dict:
        seed = seed_info(self.seed)
        h, w = CAMERA_HW
        return {
            "robot": ROBOT,
            "cameras": [{"key": k, "label": CAMERA_LABELS[k], "height": h, "width": w} for k in ORA_CAMERA_KEYS.values()],
            "scene": {"task": seed["task"], "suggested_prompt": seed["prompt"]},
            "simulator": "Isaac Sim (PhysX), lock-step: physics advances only while a chunk plays",
            "embodiment": f"{HERE / 'embodiment.py'}:YamBimanual",
            "view": {"target": list(DEFAULT_VIEW["target"]), "dist": 1.69, "yaw": -42.9, "pitch": 23.7},
        }

    def debug(self) -> dict:
        measured = self.robot.joint_state()
        gains = []
        for art in self.robot.arts:
            kps, kds = art._articulation_view.get_gains()
            gains.append({"kp": np.asarray(kps).round(3).tolist(), "kd": np.asarray(kds).round(3).tolist()})
        return {"gains": gains, "joints": measured.tolist(), "world_time": float(self.world.current_time)}


def build_scene(argv: list[str]) -> Scene:
    parser = argparse.ArgumentParser(prog="ora_yam scene")
    parser.add_argument("--seed", type=int, default=0)
    return Scene(parser.parse_args(argv).seed)

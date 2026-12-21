"""The LeRobot integration's parts that run without LeRobot: the robot adapter, the policy's refusals, reading
success, the one-thread station, and (with mujoco installed) the view camera's projection.

The integration itself is checked against ``lerobot-eval`` by ``scripts/lerobot_parity.py``, which needs LeRobot
and its simulators.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import math
import threading
import types
import unittest

import numpy as np

from archscope.lerobot.embodiment import GRIP_STEPS, JOG_STEP_M, SETTLE_STEPS, LeRobotRobot
from archscope.lerobot.policy import _refusal
from archscope.lerobot.robots import ROBOTS
from archscope.lerobot.station import _succeeded
from archscope.robot.interfaces import check_compatible
from archscope.robot.station import OneThreadStation
from archscope.robot.types import Camera, PolicySpec, StationInfo
from tests.fake_station import FakeStation


def libero_info(env: str = "libero") -> StationInfo:
    robot = ROBOTS["libero"]
    return StationInfo(
        robot=robot.robot,
        cameras=(Camera("image", 360, 360), Camera("image2", 360, 360)),
        dof_names=robot.state_names,
        actions=robot.action_names,
        control_dt=0.05,
        simulator=f"LeRobot {env} (libero_object, task 0)",
    )


class RobotAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.robot = LeRobotRobot(libero_info())
        # x y z, rotation, fingers 3 cm apart: open 0.375 of the 8 cm span
        self.state = np.array([0.1, 0.2, 0.9, 0.0, 0.0, 0.0, 0.015, -0.015])

    def test_kinds_count_columns_so_a_mismatched_policy_is_refused(self) -> None:
        spec = PolicySpec(
            name="p",
            cameras=(Camera("image", 256, 256),),
            state_kind="lerobot.state.8",
            state_dim=8,
            action_kind="lerobot.action.7",
            action_dim=7,
            chunk_steps=10,
        )
        self.assertEqual(check_compatible(spec, self.robot, libero_info()), [])
        aloha = PolicySpec(**{**spec.__dict__, "state_kind": "lerobot.state.14", "action_kind": "lerobot.action.14"})
        self.assertEqual(len(check_compatible(aloha, self.robot, libero_info())), 2)

    def test_actions_pass_through_unchanged(self) -> None:
        chunk = np.random.default_rng(0).normal(size=(10, 7)).astype(np.float32)
        np.testing.assert_array_equal(self.robot.plan(chunk, "lerobot.action.7", self.state, self.state, None), chunk)

    def test_pose_and_opening_come_from_the_state(self) -> None:
        pose = self.robot.poses(self.state)["arm"]
        self.assertEqual(pose.pos, (0.1, 0.2, 0.9))
        self.assertAlmostEqual(pose.gripper, 0.375)

    def test_holding_keeps_the_last_gripper_command_and_sends_no_motion(self) -> None:
        self.robot.plan(np.tile([0.3, 0, 0, 0, 0, 0, 1.0], (3, 1)), "", self.state, self.state, None)
        np.testing.assert_array_equal(self.robot.hold(self.state), [[0, 0, 0, 0, 0, 0, 1.0]])

    def test_jog_splits_the_move_into_one_centimetre_targets_then_settles(self) -> None:
        rows = self.robot.jog(self.state, "arm", np.array([0.05, 0.0, -0.02]), grip=None)
        steps = math.ceil(0.05 / JOG_STEP_M)
        self.assertEqual(len(rows), steps + SETTLE_STEPS)
        scale = ROBOTS["libero"].delta_scale_m
        np.testing.assert_allclose(rows[:steps, :3].sum(0) * scale, [0.05, 0.0, -0.02], atol=1e-6)
        np.testing.assert_array_equal(rows[steps:, :6], 0)

    def test_closing_the_gripper_waits_for_it(self) -> None:
        rows = self.robot.jog(self.state, "arm", np.zeros(3), grip=0.0)
        self.assertEqual(len(rows), 1 + GRIP_STEPS)
        self.assertTrue((rows[:, 6] == 1.0).all(), "grip 0 means closed, which LIBERO commands with +1")

    def test_a_simulator_without_a_table_entry_runs_but_cannot_hold_or_jog(self) -> None:
        info = StationInfo(
            robot="r",
            cameras=(Camera("top", 64, 64),),
            dof_names=("state[0]", "state[1]"),
            actions=("action[0]",),
            control_dt=0.1,
            simulator="LeRobot pusht (pusht, task 0)",
        )
        robot = LeRobotRobot(info)
        self.assertEqual((robot.state_kind, robot.action_kinds), ("lerobot.state.2", ("lerobot.action.1",)))
        self.assertFalse(robot.can_jog)
        self.assertEqual(robot.poses(np.zeros(2)), {})
        with self.assertRaises(NotImplementedError):
            robot.hold(np.zeros(2))


class CommandLine(unittest.TestCase):
    def test_the_lerobot_commands_reach_their_own_options(self) -> None:
        from archscope import cli

        for part, option in (("station", "--task-id"), ("policy", "--rename")):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as exit_:
                cli.main(["lerobot", part, "--help"])
            self.assertEqual(exit_.exception.code, 0)
            self.assertIn(f"archscope lerobot {part}", out.getvalue())
            self.assertIn(option, out.getvalue())
            self.assertIn("--key", out.getvalue())


class PolicyRefusals(unittest.TestCase):
    def config(self, **fields) -> types.SimpleNamespace:
        return types.SimpleNamespace(**{"n_obs_steps": 1, "n_action_steps": 10, **fields})

    def test_a_plain_action_queue_is_accepted(self) -> None:
        self.assertEqual(_refusal(self.config(temporal_ensemble_coeff=None)), "")

    def test_policies_that_would_run_differently_from_lerobot_eval_are_refused(self) -> None:
        self.assertIn("past observations", _refusal(self.config(n_obs_steps=2)))
        self.assertIn("ensembles", _refusal(self.config(temporal_ensemble_coeff=0.01)))
        self.assertIn("real-time chunking", _refusal(self.config(rtc_config=types.SimpleNamespace(enabled=True))))
        self.assertIn("no action queue", _refusal(types.SimpleNamespace(n_obs_steps=1)))


class Success(unittest.TestCase):
    def test_read_as_lerobot_eval_reads_it(self) -> None:
        self.assertTrue(_succeeded({"final_info": {"is_success": np.array([True])}}))
        self.assertFalse(_succeeded({"final_info": {"is_success": np.array([False])}}))
        self.assertTrue(_succeeded({"final_info": [None, {"is_success": True}]}))
        self.assertTrue(_succeeded({"is_success": np.array([True])}))
        self.assertFalse(_succeeded({}))


class OneThread(unittest.TestCase):
    def test_every_call_runs_on_the_thread_that_built_the_station(self) -> None:
        seen: set[int] = set()

        class Watched(FakeStation):
            def observe(self, depth=()):
                seen.add(threading.get_ident())
                return super().observe(depth)

            def state(self):
                seen.add(threading.get_ident())
                return super().state()

            def view(self, quality=80):
                seen.add(threading.get_ident())
                return super().view(quality)

        station = OneThreadStation(Watched)
        callers = [
            threading.Thread(target=lambda: (station.observe(), station.state(), station.view())) for _ in range(4)
        ]
        for t in callers:
            t.start()
        for t in callers:
            t.join()
        self.assertEqual(len(seen), 1)
        self.assertNotIn(threading.get_ident(), seen)

    def test_errors_reach_the_caller(self) -> None:
        station = OneThreadStation(FakeStation)
        with self.assertRaises(KeyError):
            station.set_body("no such block", [0, 0, 0])

    def test_a_station_that_fails_to_build_fails_the_constructor(self) -> None:
        def broken() -> FakeStation:
            raise RuntimeError("no simulator")

        with self.assertRaisesRegex(RuntimeError, "no simulator"):
            OneThreadStation(broken)


SPHERE_SCENE = """
<mujoco>
  <visual><global offwidth="320" offheight="240"/></visual>
  <asset><material name="glow" emission="1" rgba="1 0 0 1"/></asset>
  <worldbody>
    <light pos="0 0 3"/>
    <body name="ball" pos="0.3 -0.2 0.1"><freejoint/><geom type="sphere" size="0.02" material="glow"/></body>
  </worldbody>
</mujoco>
"""


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "mujoco is not installed")
class ViewCamera(unittest.TestCase):
    def setUp(self) -> None:
        import mujoco

        from archscope.lerobot.mujoco_scene import MujocoScene

        model = mujoco.MjModel.from_xml_string(SPHERE_SCENE)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        try:
            self.scene = MujocoScene(model, data, height=240, width=320)
        except Exception as exc:  # no OpenGL on this machine
            self.skipTest(f"MuJoCo cannot render here: {exc}")
        self.addCleanup(self.scene.close)

    def red_centre(self) -> np.ndarray:
        image = self.scene.render().astype(int)
        red = (image[..., 0] > 150) & (image[..., 1] < 80) & (image[..., 2] < 80)
        self.assertGreater(red.sum(), 5, "the ball is not in view")
        rows, cols = np.nonzero(red)
        return np.array([cols.mean(), rows.mean()])

    def test_projection_lands_on_the_rendered_ball_from_several_views(self) -> None:
        for eye in ([1.0, 0.5, 0.8], [-0.4, -0.9, 0.5], [0.3, -0.2, 1.2]):
            self.scene.look(eye, [0.3, -0.2, 0.1])
            uv, depth = self.scene.geometry().project(np.array([0.3, -0.2, 0.1]))
            self.assertGreater(depth, 0)
            np.testing.assert_allclose(uv, self.red_centre(), atol=1.5, err_msg=f"eye {eye}")

    def test_the_home_view_round_trips_through_the_pages_yaw_and_pitch(self) -> None:
        home = self.scene.home()
        yaw, pitch = np.radians(home["yaw"]), np.radians(home["pitch"])
        offset = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
        eye = np.asarray(home["target"]) + home["dist"] * offset
        before = self.scene.render()
        self.scene.look(eye.tolist(), home["target"])
        self.assertLess(np.abs(self.scene.render().astype(int) - before.astype(int)).mean(), 1.0)

    def test_moving_a_free_body(self) -> None:
        self.scene.set_body("ball", [0.0, 0.0, 0.3])
        self.assertEqual([b.pos for b in self.scene.bodies()], [(0.0, 0.0, 0.3)])
        with self.assertRaises(KeyError):
            self.scene.set_body("table", [0, 0, 0])

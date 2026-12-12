"""StateRule and the state-deploy bundle (subgoal.state_deploy): decisions from estimates only, no simulator."""
from pathlib import Path
import unittest
from unittest import mock

import numpy as np

FINAL = Path('checkpoints/final')
WORLD_MODEL = [p for p in (Path('checkpoints/jepa/smwm-c3/model.pt'), Path('checkpoints/stack-baseline/smwm-c3.pt'))
               if p.exists()]


def estimate(**over):
    """One frame of estimates: four boxes in their slots, the hand high above the table, nothing held."""
    e = dict(edge=np.array([1, 0, 2, 1]), tall=np.array([.9, .1, .1, .9]), material=np.array([0, 1, 2, 0]),
             box_pos=np.array([[-.17, -.15, .042], [-.17, .15, .027], [-.34, -.15, .027], [-.34, .15, .042]]),
             on_tower=np.zeros(4), lost=np.zeros(4), short_lies=np.array([0., 1, 1, 0]), held=np.zeros(4),
             grip=np.zeros(4), touch=np.zeros(4), placing=np.zeros(4), tipped=np.zeros(4),
             grasp_xy=np.array([.35, .30, .40, .45]), grasp_pose_dist=np.full(4, .3), hand_dz=np.full(4, .3),
             over_dz=np.full(4, .1), carry_dz=np.full(4, -.1), place_xy=np.full(4, .4), set_down_gap=np.full(4, .1),
             closure=np.zeros(4), fingers_open=np.ones(4), wrist=np.array([.0, .0, .35]), tower_top=0.,
             target_xy=np.array([.16, 0.]), settled=0.)
    e.update(over)
    return e


class StateRuleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from types import SimpleNamespace
        from assignment.training.subgoal.grasp_postures import Postures
        from assignment.training.subgoal.state_deploy import robot_constants
        rb = robot_constants()
        cls.robot = SimpleNamespace(joint_names=rb['joint_names'], low=np.array(rb['low']), high=np.array(rb['high']),
                                    rotation=np.array(rb['rotation']), qids=np.array(rb['qids']),
                                    object_qids=rb['object_qids'], postures=Postures.load())
        cls.bands = {'order': 'short_nearest', 'switching': 'v3.1'}

    def rule(self):
        from assignment.training.subgoal.state_deploy import StateRule
        return StateRule(self.robot, self.bands, .01)

    def test_specs_from_the_first_frame(self):
        r = self.rule()
        r.step(estimate(), None)
        sizes = [o.size for o in r.scene.objects]
        self.assertEqual(sizes[0], (.055, .055, .085))
        self.assertEqual(sizes[1], (.05, .05, .055))
        self.assertEqual(sizes[2], (.06, .06, .055))
        self.assertEqual([o.material for o in r.scene.objects], ['blue', 'orange', 'purple', 'blue'])

    def test_short_nearest_grasp_sequence_and_class(self):
        from assignment.training.subgoal.decision import CLASS_ID, OFF_SLOT
        r = self.rule()
        emit, _ = r.step(estimate(), None)
        self.assertEqual(emit, ('pre_descend', 1))                 # short boxes 1, 2: box 1 is nearer
        self.assertEqual(r.class_id(emit, estimate()), CLASS_ID[('pre_descend', 1)])
        emit, _ = r.step(estimate(grasp_xy=np.array([.35, .01, .40, .45]), over_dz=np.full(4, -.02),
                                  hand_dz=np.full(4, .05)), None)
        self.assertEqual(emit, ('pre_close', 1))
        emit, _ = r.step(estimate(grasp_xy=np.array([.35, .005, .40, .45]), grasp_pose_dist=np.array([.3, .005, .3, .3]),
                                  hand_dz=np.full(4, .0), closure=np.array([0, .5, 0, 0])), None)
        self.assertEqual(emit, ('pre_lift', 1))
        moved = estimate()['box_pos'].copy()
        moved[1, :2] += .05                                         # box 1 pushed off its slot
        self.assertEqual(r.class_id(('pre_close', 1), estimate(box_pos=moved)), CLASS_ID[('pre_close', OFF_SLOT)])

    def at_pose(self, closure):
        return estimate(grasp_xy=np.array([.35, .005, .40, .45]), grasp_pose_dist=np.array([.3, .005, .3, .3]),
                        hand_dz=np.full(4, .0), closure=np.array([0, closure, 0, 0]))

    def to_close(self, r):
        r.step(estimate(), None)
        return r.step(estimate(grasp_xy=np.array([.35, .01, .40, .45]), over_dz=np.full(4, -.02)), None)[0]

    def test_closed_band_guard(self):
        from assignment.training.subgoal.state_deploy import StateRule
        r = self.rule()
        self.to_close(r)
        self.assertEqual(r.step(self.at_pose(.9), None)[0], ('pre_transport', 1))      # default band: 0.85 lifts at 0.9
        g = StateRule(self.robot, self.bands, .01, closed=(.95, .70))
        self.to_close(g)
        self.assertEqual(g.step(self.at_pose(.9), None)[0], ('pre_lift', 1))           # guarded: not yet closed
        self.assertEqual(g.step(self.at_pose(.97), None)[0], ('pre_transport', 1))

    def test_lift_needs_confirmation(self):
        from assignment.training.subgoal.state_deploy import StateRule
        g = StateRule(self.robot, self.bands, .01, confirm=2)
        self.assertEqual(self.to_close(g), ('pre_close', 1))
        emit, info = g.step(self.at_pose(.97), None)
        self.assertEqual(emit, ('pre_close', 1))                                        # proposed once: held
        self.assertTrue(info['state_rule'].endswith('confirming'))
        self.assertEqual(g.step(self.at_pose(.97), None)[0], ('pre_transport', 1))     # twice in a row: lift
        h = StateRule(self.robot, self.bands, .01, confirm=2)
        self.to_close(h)
        h.step(self.at_pose(.97), None)
        self.assertEqual(h.step(self.at_pose(.5), None)[0], ('pre_lift', 1))            # proposal dropped
        self.assertIsNone(h.pending)

    def test_backward_change_needs_two_blocks(self):
        r = self.rule()
        r.step(estimate(), None)
        close = estimate(grasp_xy=np.array([.35, .01, .40, .45]), over_dz=np.full(4, -.02))
        self.assertEqual(r.step(close, None)[0], ('pre_close', 1))
        emit, info = r.step(estimate(), None)                      # the hand moved away: backward, held once
        self.assertEqual(emit, ('pre_close', 1))
        self.assertTrue(info['state_rule'].endswith('held_back'))
        self.assertEqual(r.step(estimate(), None)[0], ('pre_descend', 1))


def _gpu():
    import torch
    return torch.cuda.is_available()


@unittest.skipUnless((FINAL/'state.pt').exists(), 'needs checkpoints/final/state.pt')
class BundleTest(unittest.TestCase):
    def test_robot_constants_match_the_robot_model(self):
        import torch
        from assignment.training.subgoal.state_deploy import SCHEMA, robot_constants
        bundle = torch.load(FINAL/'state.pt', map_location='cpu', weights_only=False)
        self.assertEqual(bundle['schema'], SCHEMA)
        self.assertEqual(bundle['robot'], robot_constants())

    @unittest.skipUnless(WORLD_MODEL and _gpu(), 'needs the world model and a GPU')
    def test_agent_uses_no_simulator(self):
        """Building the agent and acting must never create or read a MuJoCo model, data or renderer."""
        import mujoco
        from assignment.training.planning.agent import StateSubgoalAgent

        def used(*args, **kwargs):
            raise AssertionError('the agent used the simulator')
        names = ('mj_step', 'mj_forward', 'mj_kinematics', 'mj_copyData', 'MjModel', 'MjData', 'Renderer')
        with mock.patch.multiple(mujoco, **{n: used for n in names}):
            agent = StateSubgoalAgent(FINAL/'policy.pt', 'cuda', state=FINAL/'state.pt', world_model=WORLD_MODEL[0],
                                      candidates=2, generate=16, execute=1, policy_goal=True, state_confirm=2)
            agent.reset(seed=0)
            rng = np.random.default_rng(0)
            for _ in range(3):
                block = agent.step(rng.integers(0, 256, (128, 256, 3), dtype=np.uint8))
        self.assertEqual(block.shape, (5, 25))


if __name__ == '__main__':
    unittest.main()

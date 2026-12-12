"""The state route at deployment: the agent sees camera frames only. No simulator is created, stepped or read.

Every block, for each episode:
  1. estimate the rule's quantities from the frame and the latents: each quantity from the input that predicts it
     better on val (the pixel model, state_pixels.py, or a latent probe, state_probes.py; chosen by `export`);
     the static box specs (height, material, edge) once, from the first frame;
  2. run the relative-form rule (state_probes.rel_decision: v3.1's raw decision on relative quantities), then the
     rules' memory: v3.1's latent progress (rules._latent_switch, with d measured against this agent's own goal and
     reach = subgoal_reach) and the hysteresis (forward at once, backward after 2 consecutive blocks);
  3. turn the emitted (type, box) into G2-B's decision class (the box by its starting slot while it rests there)
     and make the g1 latent with G2-B's class-conditioned regressor (99% right given the class).

  python -m assignment.training.subgoal.state_deploy export --data dataset/subgoal/c2 \\
      --latent checkpoints/probe/state-c2-small checkpoints/probe/state-c2 --pixel checkpoints/probe/state-pix-c2-rel \\
      --regressor checkpoints/subgoal/g2-b/best.pt --out checkpoints/final/state.pt

The bundle is self-contained: estimator weights, the subgoal regressor, the calibrated hand postures, and the fixed
robot constants (joint names, limits, wrist orientation), which `export` reads once from the robot model.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from assignment.training.subgoal import state_probes as sp

GOAL_XY = np.array([.16, 0.])
GOAL_HALF = .085
GAP2 = 39.6
SCHEMA = 'state-deploy-v2'
_CACHE = {}


# ------------------------------------------------------------------------------------------------ export

def robot_constants():
    """Fixed constants of the robot model, the same in every scene. Export time only: the agent reads them from the
    bundle and never builds a simulator."""
    from cube_pick.varied_boxes import VariedBoxEnv
    env = VariedBoxEnv(seed=0, resolution=128)
    out = dict(joint_names=list(env.joint_names), low=env.low.tolist(), high=env.high.tolist(),
               rotation=np.asarray(env.rotation, float).tolist(), qids=np.asarray(env.qids).tolist(),
               object_qids=[int(q) for q in env.object_qids])
    env.close()
    return out


def self_contained(bundle, encoder, postures):
    """Add everything load_bundle needs besides this file: regressor, postures, robot constants, ViT config."""
    reg = torch.load(bundle['regressor'], map_location='cpu', weights_only=False)
    if 'regressor' not in reg:
        raise ValueError(f'{bundle["regressor"]}: need a model-B (two-stage) checkpoint for its regressor')
    out = dict(bundle, schema=SCHEMA, postures=json.loads(Path(postures).read_text()), robot=robot_constants(),
               regressor=dict(config=reg['config'], state_dict=reg['regressor'],
                              gap2=float(reg['info'].get('gap2') or GAP2), source=str(bundle['regressor'])))
    out['pixel'] = dict(bundle['pixel'],
                        encoder_config=torch.load(encoder, map_location='cpu', weights_only=False)['config'])
    return out


def cmd_upgrade(args):
    """Turn a state-deploy-v1 bundle (paths to other files inside) into a self-contained one; same weights."""
    bundle = torch.load(args.bundle, map_location='cpu', weights_only=False)
    if bundle.get('schema') != 'state-deploy-v1':
        raise ValueError(f'{args.bundle} is not a state-deploy-v1 bundle')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(self_contained(bundle, args.encoder, args.postures), args.out)
    print(f'wrote {args.out} ({args.out.stat().st_size/1e6:.0f} MB)')


def cmd_export(args):
    """Bundle everything the agent needs into one file (no dataset needed at deployment)."""
    from assignment.training.subgoal import state_pixels as px
    device = 'cuda'
    data = sp.Data(args.data)
    data.z_mean, data.z_std = sp._to_device(data, device)
    vp = json.loads((args.pixel/'val_loss.json').read_text())
    use, latent = {}, {}
    for name in sp.PROBES:
        cands = [(sp._best_val(Path(d)/name/'train.log'), Path(d)) for d in args.latent if (Path(d)/name/'probe.pt').exists()]
        vl, d = min(cands) if cands else (math.inf, None)
        use[name] = 'pixel' if vp.get(name, math.inf) < vl else 'latent'
        if use[name] == 'latent':
            latent[name] = torch.load(d/name/'probe.pt', map_location='cpu', weights_only=False)
    ck = torch.load(args.pixel/'best.pt', map_location='cpu', weights_only=False)
    T = px._targets(data, norm=ck.get('norm'))
    zz = np.asarray(data.z, np.float32)
    zm, zs = ck['z_norm'] if 'z_norm' in ck else (zz[~data.val].mean(0), zz[~data.val].std(0)+1e-6)
    pixel = dict(specs=ck['specs'], state_dict=ck['state_dict'],
                 norm={n: dict(mu=t[2], sd=t[3], kind=t[4], transform=t[5]) for n, t in T.items()},
                 z_mean=np.asarray(zm, np.float32), z_std=np.asarray(zs, np.float32))
    idx = json.loads((args.data/'index.json').read_text())
    out = dict(use=use, latent=latent, pixel=pixel, regressor=str(args.regressor),
               bands=idx.get('rule_bands') or {}, sources=dict(data=str(args.data), pixel=str(args.pixel),
                                                               latent=[str(d) for d in args.latent]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(self_contained(out, args.encoder, args.postures), args.out)
    print(f'wrote {args.out}: pixel for {sorted(n for n, u in use.items() if u == "pixel")}; '
          f'latent for {sorted(n for n, u in use.items() if u == "latent")}')


# ------------------------------------------------------------------------------------------------ estimator

class StateEstimator:
    """Batched estimates of every PROBES quantity, in target units (state_probes.predict's format)."""

    def __init__(self, bundle, device='cuda'):
        from assignment.training.subgoal.state_pixels import PixelStateNet
        self.device, self.use = device, bundle['use']
        px = bundle['pixel']
        self.pixel = PixelStateNet(px['specs'], encoder_config=px['encoder_config']).to(device)
        self.pixel.load_state_dict(px['state_dict'])
        self.pixel.eval()
        self.pnorm = px['norm']
        self.pz = (torch.tensor(px['z_mean'], device=device), torch.tensor(px['z_std'], device=device))
        self.probes = {}
        for name, ck in bundle['latent'].items():
            mode, kind = ck['mode'], ck['kind']
            net = sp.make_mlp({'0': 1, 't3': 3, '0t3': 4}[mode]*192, ck['k']*3 if kind == 'cls3' else ck['k'],
                              ck.get('width', 512), ck.get('depth', 2)).to(device)
            net.load_state_dict(ck['state_dict'])
            net.eval()
            self.probes[name] = (net, ck, torch.tensor(ck['z_mean'], device=device),
                                 torch.tensor(ck['z_std'], device=device))

    @staticmethod
    def _finish(name, kind, p, mu, sd, transform):
        if kind == 'reg':
            out = sp.inverse_t(p*sd+mu, transform)
        elif kind == 'bin':
            out = 1/(1+np.exp(-np.clip(p, -50, 50)))
        else:
            out = p.reshape(len(p), -1, 3).argmax(-1)
        if name == 'box_pos':
            return out.reshape(len(out), 4, 3)
        return out[:, 0] if out.shape[1] == 1 else out

    @torch.no_grad()
    def __call__(self, frames_t, frames_0, z0, zt, zt1, zt2):
        """frames_*: uint8 (B, 128, 256, 3) numpy; z*: (B, 192) raw latents (torch, on device)."""
        out = {}
        if 'pixel' in self.use.values():
            ft = torch.from_numpy(np.ascontiguousarray(frames_t)).to(self.device)
            f0 = torch.from_numpy(np.ascontiguousarray(frames_0)).to(self.device)
            m, s = self.pz
            ctx = torch.cat([(zt1.float()-m)/s, (zt2.float()-m)/s], -1).half().float()
            with torch.autocast('cuda', torch.bfloat16):
                raw = self.pixel(ft, f0, ctx)
            for name, u in self.use.items():
                if u != 'pixel':
                    continue
                nm = self.pnorm[name]
                p = raw[name].float().reshape(len(ft), -1).cpu().numpy()
                out[name] = self._finish(name, nm['kind'], p, nm['mu'], nm['sd'], nm['transform'])
        for name, (net, ck, m, s) in self.probes.items():
            parts = {'0': [z0], 't3': [zt, zt1, zt2], '0t3': [z0, zt, zt1, zt2]}[ck['mode']]
            x = torch.cat([((z.float()-m)/s).half().float() for z in parts], -1)
            p = net(x).float().cpu().numpy()
            out[name] = self._finish(name, ck['kind'], p, ck['mu'], ck['sd'], ck['transform'])
        return out


def load_bundle(path, device='cuda'):
    """(bundle, estimator, regressor, robot constants, gap2), cached per process. Reads only this file."""
    key = (str(path), device)
    if key not in _CACHE:
        from assignment.training.subgoal.grasp_postures import Postures
        from assignment.training.subgoal.subgoal_net import SubgoalNet, SubgoalNetConfig
        bundle = torch.load(path, map_location='cpu', weights_only=False)
        if bundle.get('schema') != SCHEMA:
            raise ValueError(f'{path} is not a {SCHEMA} bundle (state_deploy export / upgrade)')
        reg = bundle['regressor']
        regressor = SubgoalNet(SubgoalNetConfig(**reg['config'])).to(device)
        regressor.load_state_dict(reg['state_dict'])
        rb = bundle['robot']
        robot = SimpleNamespace(joint_names=list(rb['joint_names']), low=np.array(rb['low']), high=np.array(rb['high']),
                                rotation=np.array(rb['rotation']), qids=np.array(rb['qids']),
                                object_qids=list(rb['object_qids']), postures=Postures(bundle['postures']))
        _CACHE[key] = (bundle, StateEstimator(bundle, device), regressor.eval(), robot, float(reg['gap2']))
    return _CACHE[key]


# ------------------------------------------------------------------------------------------------ per-episode rule

LIFT_FROM = ('pre_close', 'pre_lift')                       # an open or closing hand at the box ...
LIFT_TO = ('pre_transport', 'pre_lower', 'pre_release')      # ... becomes a carry target: a lift
RELEASE_FROM = LIFT_TO                                       # a carry target ...
RELEASE_TO = ('pre_retreat', 'pre_return')                   # ... becomes an open hand on the same box: a release


class StateRule:
    """The relative-form rule with v3.1's memory, for one episode, on estimates only.

    Deployment-only guards against estimate noise (defaults: no guard):
      closed   (enter, stay) closure band of the "closed" test, replacing the rules' (0.85, 0.70). Without it, 44% of
               the agent's lifts started while the true closure was still below 0.85; 0.95 cuts the offline false
               "closed" rate on pre_lift frames from 5.4% to 0.7%.
      confirm  blocks a lift or a release on the same box must be proposed in a row before it is emitted (1 = at
               once)."""

    def __init__(self, robot, bands, reach, closed=None, confirm=1):
        from assignment.training.subgoal import rules
        b = dict(bands)
        b['reach_d'] = float(reach)
        if closed is not None:
            b['closed'] = tuple(float(v) for v in closed)
        self.bands = rules.Bands.from_dict(b)
        self.robot = robot
        self.scene = None
        self.memory = rules.Memory()
        self.first_xy = None
        self.confirm = int(confirm)
        self.pending = None        # (proposed lift / release, consecutive blocks)

    @staticmethod
    def guarded(prev, emit):
        """Is prev -> emit a lift or a release of the same box?"""
        if prev is None or prev[1] != emit[1]:
            return False
        return (prev[0] in LIFT_FROM and emit[0] in LIFT_TO) or (prev[0] in RELEASE_FROM and emit[0] in RELEASE_TO)

    def _scene(self, est):
        """Scene from the first frame's estimates: box specs (height, material, edge), robot constants."""
        from cube_pick.mixed_stacking import ObjectSpec
        from assignment.training.subgoal import rules
        from assignment.training.subgoal.grasp_postures import FLEX, grasp_profile
        objects = []
        for b in range(4):
            edge = sp.EDGES[int(est['edge'][b])]
            h = .085 if est['tall'][b] > .5 else .055
            shape = 'cube' if math.isclose(edge, h) else 'cuboid'
            objects.append(ObjectSpec(shape, (edge, edge, h), sp.MATERIALS[int(est['material'][b])],
                                      tuple(float(v) for v in est['box_pos'][b, :2])))
        fake = SimpleNamespace(config=SimpleNamespace(objects=objects), joint_names=self.robot.joint_names,
                               low=self.robot.low, high=self.robot.high)
        order = sorted(range(4), key=lambda i: (objects[i].size[2], -objects[i].mass))
        return rules.Scene(objects=objects, goal=GOAL_XY.copy(), half=GOAL_HALF, order=order,
                           profiles=[grasp_profile(fake, i) for i in range(4)], rotation=self.robot.rotation,
                           qids=self.robot.qids, object_qids=self.robot.object_qids,
                           finger_flex=np.array([n.endswith(FLEX) for n in self.robot.joint_names[3:]]),
                           postures=self.robot.postures, bands=self.bands)

    def _inputs(self, est):
        """rel_decision's inputs (one row) from the estimates and the estimated static specs."""
        sc = self.scene
        tall = np.array([o.size[2] > .07 for o in sc.objects])
        edge = np.array([o.size[0] for o in sc.objects])
        placed, lost = est['on_tower'] > .5, est['lost'] > .5
        hlies = np.where(tall & (est['short_lies'] > .5), edge, np.where(tall, .085, .055))
        x = dict(held=est['held'] > .5, grip=est['grip'] > .5, touch=est['touch'] > .5, placed=placed, lost=lost,
                 on_support=est['placing'] > .5, tipped=(est['tipped'] > .5) & ~placed & ~lost, hlies=hlies,
                 gxy=est['grasp_xy'], gpd=est['grasp_pose_dist'], hand_dz=est['hand_dz'], over_dz=est['over_dz'],
                 carry_dz=est['carry_dz'], place_xy=est['place_xy'], gap=est['set_down_gap'], closure=est['closure'],
                 fopen=est['fingers_open'] > .5, box_y=est['box_pos'][:, 1], box_z=est['box_pos'][:, 2]+hlies/2,
                 wrist=est['wrist'], top_height=est['tower_top'], target_xy=est['target_xy'])
        return {k: np.asarray(v)[None] for k, v in x.items()}

    def step(self, est, d):
        """est: this episode's estimates (single row); d: ||z - previous goal||^2 / gap2 (None at the start).
        Returns ((type, box), info)."""
        from assignment.training.subgoal import rules
        from assignment.training.subgoal.state_probes import rel_decision
        first = self.scene is None
        if first:
            self.scene = self._scene(est)
            self.first_xy = est['box_pos'][:, :2].copy()
        x = self._inputs(est)
        mem = self.memory
        settled = bool(est['settled'] > .5) and not first
        new = rel_decision(x, 0, self.scene, mem.prev, settled)
        mem.reach_d = d
        pose = np.zeros((4, 7))
        pose[:, :3] = est['box_pos']
        pose[:, 3] = 1.
        state = SimpleNamespace(pose=pose, wrist=np.asarray(est['wrist'], float), placed=x['placed'][0],
                                lost=x['lost'][0], tipped=x['tipped'][0], height=x['hlies'][0], grip=x['grip'][0])
        rule = 'raw'
        latent, rule = rules._latent_switch(new, rule, state, self.scene, mem)
        if latent is not None:
            emit, mem.back = latent, None
        elif rules._forward(new, mem.prev):
            emit, mem.back = new, None
        else:
            count = mem.back[2]+1 if mem.back is not None and mem.back[:2] == new else 1
            mem.back = (new[0], new[1], count)
            emit = new if count >= 2 else mem.prev
            if count >= 2:
                mem.back = None
            else:
                rule += ':held_back'
        if self.confirm > 1 and self.guarded(mem.prev, emit):
            count = self.pending[1]+1 if self.pending is not None and self.pending[0] == emit else 1
            if count < self.confirm:
                self.pending = (emit, count)
                emit = mem.prev
                rule += ':confirming'
            else:
                self.pending = None
        else:
            self.pending = None
        mem.prev = emit
        return emit, dict(state_decision=f'{emit[0]}/{emit[1]}', state_raw=f'{new[0]}/{new[1]}', state_rule=rule)

    def class_id(self, emit, est):
        """G2-B's decision class: grasp types by the target box's starting slot while it rests there (else off)."""
        from assignment.training.subgoal.decision import CLASS_ID, GRASP, OFF_SLOT
        t, b = emit
        if t not in GRASP:
            return CLASS_ID[(t, None)]
        start = self.first_xy[b]
        slot = int(start[0] < -.25)*2+int(start[1] > 0)
        p = est['box_pos'][b]
        at = np.linalg.norm(p[:2]-start) < .03 and p[2] < .07 and np.linalg.norm(p[:2]-GOAL_XY) > .06
        return CLASS_ID[(t, slot if at else OFF_SLOT)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('export')
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--latent', type=Path, nargs='+', required=True)
    a.add_argument('--pixel', type=Path, required=True)
    a.add_argument('--regressor', type=Path, required=True, help='a G2-B (model B) checkpoint: its regressor makes g1')
    a.add_argument('--out', type=Path, required=True)
    u = sub.add_parser('upgrade', help='make a v1 bundle self-contained (same weights)')
    u.add_argument('--bundle', type=Path, required=True)
    u.add_argument('--out', type=Path, required=True)
    for q in (a, u):
        q.add_argument('--encoder', type=Path, default=Path('checkpoints/stack-baseline/smwm-c3.pt'),
                       help='world model whose ViT the pixel estimator fine-tuned (only its config is copied)')
        q.add_argument('--postures', type=Path, default=Path(sp.POSTURES))
    args = p.parse_args()
    dict(export=cmd_export, upgrade=cmd_upgrade)[args.cmd](args)


if __name__ == '__main__':
    main()

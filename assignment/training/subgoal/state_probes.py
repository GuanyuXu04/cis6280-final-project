"""Per-quantity latent probes for the state the rule oracle reads.

The rules (rules.py) decide from privileged simulator state. This module asks, quantity by quantity, how well the
frozen encoder latent z carries that state: one small MLP per quantity, trained on a subgoal-data-v1 folder
(subgoal.pack) and judged where the rules' thresholds act, not by a frame average.

  labels   recompute the rules' block-end state from the stored qpos (one MuJoCo forward per frame: geometry
           and contact existence are exact; contact forces are not, since qvel and the commanded targets are
           not stored, so the force-based grip is not a label here). Also re-runs rules.raw_decision on that
           one-frame state, with the stored previous emitted decision as memory, to measure how far a
           block-end-only rule is from the stored v3.1 decision.
  train    one probe per quantity (list PROBES), readable log + TensorBoard per probe, best val checkpoint.
  report   per-probe errors on val (all frames and decision frames), threshold agreement per rule test, and
           the rule's next-box choice and raw decision replayed on probe outputs.

  python -m assignment.training.subgoal.state_probes labels --data dataset/subgoal/c2
  python -m assignment.training.subgoal.state_probes train --data dataset/subgoal/c2 --out checkpoints/probe/state-c2
  python -m assignment.training.subgoal.state_probes report --data dataset/subgoal/c2 \
      --latent checkpoints/probe/state-c2-small checkpoints/probe/state-c2 --pixel checkpoints/probe/state-pix-c2 \
      --out checkpoints/probe
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import time

import numpy as np

LABELS = 'state_labels.npz'
MATERIALS = ('blue', 'orange', 'purple')
EDGES = (.050, .055, .060)
POSTURES = 'assets/grasp_postures.json'


# ------------------------------------------------------------------------------------------------ labels

def _episode_labels(job):
    """Labels for one episode: dict of arrays (length, ...)."""
    import mujoco
    from cube_pick.varied_boxes import VariedBoxEnv, varied_box_scene
    from assignment.training.subgoal import rules
    from assignment.training.subgoal.grasp_postures import Postures
    from assignment.training.subgoal.labels import TYPES
    data, seed, start, length, bands = job
    q = np.asarray(np.load(Path(data)/'qpos.npy', mmap_mode='r')[start:start+length], np.float64)
    t1 = np.asarray(np.load(Path(data)/'type1.npy', mmap_mode='r')[start:start+length])
    b1 = np.asarray(np.load(Path(data)/'box1.npy', mmap_mode='r')[start:start+length])
    env = VariedBoxEnv(config=varied_box_scene(seed), resolution=128)
    scene = rules.Scene.from_env(env, postures=Postures.load(POSTURES), bands=rules.Bands.from_dict(bands))
    flex = scene.finger_flex
    n = len(scene.objects)
    out = {k: [] for k in ('wrist', 'closure', 'fdev', 'fopen', 'pos', 'tilt', 'hlies', 'bottom', 'top', 'held',
                           'touch', 'grip', 'lost', 'tipped', 'placed', 'on_support', 'top_height', 'target_xy', 'gpd',
                           'gxy', 'hand_dz', 'carry_dz', 'place_xy', 'gap', 'settle', 'rec_type', 'rec_box',
                           'rec_rule')}
    prev_f = None
    for t in range(length):
        env.data.qpos[:] = q[t]
        env.data.qvel[:] = 0
        env.data.ctrl[:] = q[t, :25]
        mujoco.mj_forward(env.model, env.data)
        row = env.privileged()
        s = rules.predicates([row], q[t], scene)
        tilt = np.zeros(n)
        for i in range(n):
            R = rules._quat_mat(s.pose[i, 3:])
            spec = scene.objects[i]
            up = abs(R[2, 2]) if not math.isclose(spec.size[0], spec.size[2]) else np.abs(R[2]).max()
            tilt[i] = math.degrees(math.acos(min(1., up)))
        clo = [rules.closure(s, scene, b) for b in range(n)]
        dev = [float(np.abs(s.fingers[flex]-scene.profiles[b]['open'][flex]).mean()) for b in range(n)]
        gpd = [float(np.linalg.norm(s.wrist-(s.pose[b, :3]-scene.box_offset(b, 'pre_close', s.height[b]))))
               for b in range(n)]
        hand = [s.wrist+scene.offset(b) for b in range(n)]
        clear = [scene.clearance(b, s.top_height, s.height[b]) for b in range(n)]
        out['wrist'].append(s.wrist)
        out['closure'].append(clo)
        out['fdev'].append(dev)
        out['fopen'].append([d < scene.bands.finger_open for d in dev])
        out['pos'].append(s.pose[:, :3])
        out['tilt'].append(tilt)
        out['hlies'].append(s.height)
        out['bottom'].append(s.bounds[:, 0, 2])
        out['top'].append(s.bounds[:, 1, 2])
        for k in ('held', 'touch', 'grip', 'lost', 'tipped', 'placed', 'on_support'):
            out[k].append(getattr(s, k))
        out['top_height'].append(s.top_height)
        out['target_xy'].append(s.target_xy)
        out['gpd'].append(gpd)
        out['gxy'].append([rules.grasp_distance(s, scene, b) for b in range(n)])
        out['hand_dz'].append([hand[b][2]-s.pose[b, 2] for b in range(n)])
        out['carry_dz'].append([s.pose[b, 2]-clear[b] for b in range(n)])
        out['place_xy'].append(np.linalg.norm(s.pose[:, :2]-s.target_xy, axis=-1))
        out['gap'].append(s.bounds[:, 0, 2]-s.top_height)
        out['settle'].append(np.nan if prev_f is None else float(np.abs(s.fingers-prev_f)[flex].max()))
        mem = rules.Memory(prev=None if t == 0 else (TYPES[t1[t-1]], int(b1[t-1])), fingers_prev=prev_f)
        rt, rb, rr = rules.raw_decision(s, scene, mem)
        out['rec_type'].append(TYPES.index(rt))
        out['rec_box'].append(rb)
        out['rec_rule'].append(rr.split(':')[0])
        prev_f = s.fingers.copy()
    res = {k: np.asarray(v) for k, v in out.items()}
    res['edge'] = np.array([[o.size[0] for o in scene.objects]]*length)
    res['tall'] = np.array([[o.size[2] > .07 for o in scene.objects]]*length)
    res['material'] = np.array([[MATERIALS.index(o.material) for o in scene.objects]]*length)
    return res


def cmd_labels(args):
    idx = json.loads((args.data/'index.json').read_text())
    bands = idx.get('rule_bands') or {}
    jobs = [(str(args.data), int(e['scene_seed']), int(e['start']), int(e['length']), bands) for e in idx['episodes']]
    if args.limit:
        jobs = jobs[:args.limit]
    t0 = time.time()
    parts = []
    with ProcessPoolExecutor(args.workers) as pool:
        for k, r in enumerate(pool.map(_episode_labels, jobs, chunksize=4)):
            parts.append(r)
            if (k+1) % 250 == 0 or k+1 == len(jobs):
                print(f'labels {k+1:5d}/{len(jobs)} episodes | {time.time()-t0:5.0f} s', flush=True)
    rules_seen = sorted({r for p in parts for r in p['rec_rule']})
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != 'rec_rule'}
    out['rec_rule'] = np.concatenate([[rules_seen.index(r) for r in p['rec_rule']] for p in parts]).astype(np.int16)
    out = {k: (v.astype(np.float32) if v.dtype.kind == 'f' else v) for k, v in out.items()}
    path = args.data/(LABELS if not args.limit else f'state_labels-limit{args.limit}.npz')
    np.savez(path, rule_names=np.array(rules_seen), **out)
    n = len(out['wrist'])
    print(f'wrote {path} ({n:,} rows, {len(jobs)} episodes, {time.time()-t0:.0f} s)')


# ------------------------------------------------------------------------------------------------ data

class Data:
    """z, episode structure, stored decisions and the state labels of a subgoal-data-v1 folder."""

    def __init__(self, path):
        from assignment.training.subgoal.labels import TYPES, gen_split
        path = Path(path)
        self.path = path
        idx = json.loads((path/'index.json').read_text())
        self.z = np.load(path/'z.npy', mmap_mode='r')
        n = len(self.z)
        self.n = n
        episode, first, val = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, bool)
        for i, e in enumerate(idx['episodes']):
            s, m = int(e['start']), int(e['length'])
            episode[s:s+m], first[s:s+m] = i, s
            val[s:s+m] = (e.get('split') or gen_split(e['scene_seed'])) == 'val'
        self.episode, self.first, self.val = episode, first, val
        t = np.arange(n)
        self.prev1 = np.maximum(t-1, first)
        self.prev2 = np.maximum(t-2, first)
        self.type1 = np.load(path/'type1.npy').astype(np.int64)
        self.box1 = np.load(path/'box1.npy').astype(np.int64)
        self.type1_raw = np.load(path/'type1_raw.npy').astype(np.int64)
        self.box1_raw = np.load(path/'box1_raw.npy').astype(np.int64)
        self.types = TYPES
        changed = np.r_[True, (self.type1[1:] != self.type1[:-1]) | (self.box1[1:] != self.box1[:-1])]
        self.decision = changed | (t == first)                 # first frame of each (type1, box1) segment
        with np.load(path/LABELS) as f:
            self.lab = {k: f[k] for k in f.files}

    def type_is(self, *names, raw=False):
        ids = [self.types.index(n) for n in names]
        return np.isin(self.type1_raw if raw else self.type1, ids)


# ------------------------------------------------------------------------------------------------ probes

# name: (target key, kind, input, transform). kind: reg | bin | cls3. Per-box targets have 4 columns.
# input: '0' first frame only (static per episode), 't3' last 3 block latents, '0t3' first frame + last 3.
PROBES = {
    'tall': ('tall', 'bin', '0', None),
    'material': ('material', 'cls3', '0', None),
    'edge': ('edge_cls', 'cls3', '0', None),
    'wrist': ('wrist', 'reg', 't3', None),
    'closure': ('closure', 'reg', '0t3', None),
    'fingers_open': ('fopen', 'bin', '0t3', None),
    'settled': ('settled', 'bin', 't3', None),
    'box_pos': ('pos', 'reg', '0t3', None),
    'tipped': ('tipped_raw', 'bin', '0t3', None),
    'short_lies': ('short_lies', 'bin', '0t3', None),
    'bottom': ('bottom', 'reg', '0t3', None),
    'held': ('held', 'bin', '0t3', None),
    'touch': ('touch', 'bin', '0t3', None),
    'grip': ('grip', 'bin', '0t3', None),
    'placing': ('on_support', 'bin', '0t3', None),
    'lost': ('lost', 'bin', '0t3', None),
    'on_tower': ('placed', 'bin', '0t3', None),
    'tower_top': ('top_height', 'reg', '0t3', None),
    'grasp_pose_dist': ('gpd', 'reg', '0t3', 'log'),
    'grasp_xy': ('gxy', 'reg', '0t3', 'log'),
    'set_down_gap': ('gap_held', 'reg', '0t3', None),
    # relative quantities the rule thresholds directly: estimated as such, not composed from absolute poses
    'place_xy': ('place_xy_inhand', 'reg', '0t3', 'log'),    # box in the hand: xy distance to the tower target
    'carry_dz': ('carry_inhand', 'reg', '0t3', None),        # box in the hand: centre z minus its clearance
    'hand_dz': ('hand_dz_c', 'reg', '0t3', None),            # hand grasp point z minus box centre z (clipped)
    'over_dz': ('over_dz_c', 'reg', '0t3', None),            # hand grasp point z minus the box's clearance (clipped)
    'target_xy': ('target_xy', 'reg', '0t3', None),          # place target: top tower box xy, or the zone centre
}
CLIP = .1                   # m: clipped relative heights (only their sign and the first few cm matter)
LOG_EPS = .005


def targets(data, key):
    """(target (N, K) float, mask (N, K) bool) for a PROBES target key."""
    lab = data.lab
    if key == 'edge_cls':
        y = np.rint((lab['edge']-.05)/.005).astype(np.float32)
    elif key == 'settled':
        s = lab['settle'][:, None]
        return (s < .03).astype(np.float32), np.isfinite(s)
    elif key == 'tipped_raw':
        y = (lab['tilt'] > 25.).astype(np.float32)
    elif key == 'short_lies':
        y = (lab['hlies'] < .07).astype(np.float32)
    elif key == 'gap_held':
        g = lab['gap'].copy()
        m = lab['held'].astype(bool)
        return np.where(m, g, 0.).astype(np.float32), m
    elif key in ('place_xy_inhand', 'carry_inhand'):
        g = lab['place_xy' if key == 'place_xy_inhand' else 'carry_dz'].copy()
        g = g if key == 'place_xy_inhand' else np.clip(g, -CLIP, CLIP)
        m = lab['held'].astype(bool) | lab['grip'].astype(bool)
        return np.where(m, g, 0.).astype(np.float32), m
    elif key == 'hand_dz_c':
        y = np.clip(lab['hand_dz'], -CLIP, CLIP)
    elif key == 'over_dz_c':
        y = np.clip(lab['hand_dz']+lab['carry_dz'], -CLIP, CLIP)
    else:
        y = lab[key].astype(np.float32)
    y = y.reshape(len(y), -1)
    return y, np.isfinite(y)


def inputs(data, mode, rows):
    import torch
    z = data.zt
    parts = {'0': [data.first_t[rows]], 't3': [rows, data.prev1_t[rows], data.prev2_t[rows]],
             '0t3': [data.first_t[rows], rows, data.prev1_t[rows], data.prev2_t[rows]]}[mode]
    return torch.cat([z[p] for p in parts], -1).float()


def make_mlp(d_in, d_out, width=512, depth=2):
    from torch import nn
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.GELU(), nn.Dropout(.1)]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, d_out))


def forward_t(y, transform):
    return np.log(np.maximum(y, 0)+LOG_EPS) if transform == 'log' else y


def inverse_t(y, transform):
    return np.exp(y)-LOG_EPS if transform == 'log' else y


def _to_device(data, device):
    import torch
    zz = np.asarray(data.z, np.float32)
    mu, sd = zz[~data.val].mean(0), zz[~data.val].std(0)+1e-6
    data.zt = torch.from_numpy(((zz-mu)/sd).astype(np.float16)).to(device)
    for k in ('first', 'prev1', 'prev2'):
        setattr(data, f'{k}_t', torch.from_numpy(getattr(data, k)).to(device))
    return mu, sd


def train_probe(data, name, out, steps, batch, device, width=512, depth=2, lr=1e-3, log_every=500, eval_every=2000,
                over=None):
    import torch
    import torch.nn.functional as F
    from assignment.training.trainlog import TrainLogger
    key, kind, mode, transform = PROBES[name]
    y, m = targets(data, key)
    y = forward_t(y, transform) if kind == 'reg' else y
    k = y.shape[1]
    tr = np.flatnonzero(~data.val & m.any(1))
    va = np.flatnonzero(data.val & m.any(1))
    if kind == 'reg':
        mu = np.array([y[tr][m[tr][:, j], j].mean() for j in range(k)], np.float32)
        sd = np.array([y[tr][m[tr][:, j], j].std()+1e-6 for j in range(k)], np.float32)
    else:
        mu, sd = np.zeros(k, np.float32), np.ones(k, np.float32)
    yt = torch.from_numpy(np.where(m, (y-mu)/sd, 0).astype(np.float32)).to(device)
    mt = torch.from_numpy(m).to(device)
    d_in = {'0': 1, 't3': 3, '0t3': 4}[mode]*data.zt.shape[1]
    d_out = k*3 if kind == 'cls3' else k
    net = make_mlp(d_in, d_out, width, depth).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05)
    log = TrainLogger(out/name, steps)
    log.info(f'probe {name}: target {key} ({kind}, {k} col), input {mode}, MLP {depth} x {width}, {steps} steps, '
             f'train rows {len(tr):,} | val rows {len(va):,}')

    def loss_fn(pred, yy, mm):
        if kind == 'reg':
            l = (pred-yy)**2
        elif kind == 'bin':
            l = F.binary_cross_entropy_with_logits(pred, yy, reduction='none')
        else:
            l = F.cross_entropy(pred.view(-1, k, 3).transpose(1, 2), yy.long(), reduction='none')
        return (l*mm).sum()/mm.sum().clamp(min=1)

    tr_t = torch.from_numpy(tr).to(device)
    va_t = torch.from_numpy(va).to(device)
    if over is not None:            # (row mask, share): those rows make share of every batch
        oa, ob = torch.from_numpy(tr[over[0][tr]]).to(device), torch.from_numpy(tr[~over[0][tr]]).to(device)
        ka = int(round(over[1]*batch)) if len(oa) and len(ob) else 0
        log.info(f'oversample: {len(oa):,} train rows make {ka} of {batch} per batch')
    best, best_state = math.inf, None
    for step in range(1, steps+1):
        net.train()
        if over is not None and ka:
            rows = torch.cat([oa[torch.randint(len(oa), (ka,), device=device)],
                              ob[torch.randint(len(ob), (batch-ka,), device=device)]])
        else:
            rows = tr_t[torch.randint(len(tr_t), (batch,), device=device)]
        loss = loss_fn(net(inputs(data, mode, rows)), yt[rows], mt[rows])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0:
            log.train(step, loss=float(loss), lr=sched.get_last_lr()[0])
        if step % eval_every == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                tot, cnt = 0., 0
                for s in range(0, len(va_t), 32768):
                    rr = va_t[s:s+32768]
                    tot += float(loss_fn(net(inputs(data, mode, rr)), yt[rr], mt[rr]))*len(rr)
                    cnt += len(rr)
                vl = tot/cnt
                rr = tr_t[torch.randint(len(tr_t), (32768,), device=device)]
                tl = float(loss_fn(net(inputs(data, mode, rr)), yt[rr], mt[rr]))
            log.val(step, loss=vl, train_loss=tl)
            if vl < best:
                best, best_state = vl, {kk: v.detach().clone() for kk, v in net.state_dict().items()}
    log.info(f'best val loss {best:.4f}')
    log.close()
    net.load_state_dict(best_state)
    torch.save(dict(name=name, key=key, kind=kind, mode=mode, transform=transform, k=k, mu=mu, sd=sd, width=width, depth=depth,
                    z_mean=data.z_mean, z_std=data.z_std, state_dict=net.state_dict()), out/name/'probe.pt')
    return net


def predict(data, name, net, device):
    """Probe outputs for every row, in target units: reg -> values, bin -> probability, cls3 -> class id."""
    import torch
    key, kind, mode, transform = PROBES[name]
    ck = torch.load(Path(data.out)/name/'probe.pt', map_location=device, weights_only=False)
    if net is None:
        k = ck['k']
        net = make_mlp({'0': 1, 't3': 3, '0t3': 4}[mode]*data.zt.shape[1], k*3 if kind == 'cls3' else k,
                       ck.get('width', 512), ck.get('depth', 2)).to(device)
        net.load_state_dict(ck['state_dict'])
    net.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, data.n, 65536):
            rows = torch.arange(s, min(s+65536, data.n), device=device)
            outs.append(net(inputs(data, mode, rows)).float().cpu().numpy())
    p = np.concatenate(outs)
    if kind == 'reg':
        out = inverse_t(p*ck['sd']+ck['mu'], transform)
    elif kind == 'bin':
        out = 1/(1+np.exp(-np.clip(p, -50, 50)))
    else:
        out = p.reshape(len(p), -1, 3).argmax(-1)
    if name == 'box_pos':
        return out.reshape(len(out), 4, 3)
    return out[:, 0] if out.shape[1] == 1 else out


def cmd_train(args):
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data = Data(args.data)
    data.out = args.out
    data.z_mean, data.z_std = _to_device(data, device)
    names = args.only or list(PROBES)
    args.out.mkdir(parents=True, exist_ok=True)
    over = None
    if args.oversample:
        from assignment.training.subgoal.state_pixels import episode_match
        over = (episode_match(data, args.oversample[0]), float(args.oversample[1]))
    for name in names:
        t0 = time.time()
        train_probe(data, name, args.out, args.steps, args.batch, device, args.width, args.depth, args.lr, over=over)
        print(f'== {name} done in {time.time()-t0:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------ frames

FRAMES = 'frames.u8'        # (R, 128, 256, 3) uint8 memmap of re-rendered block frames
FRAME_ROWS = 'frames_rows.npy'


def _render_worker(job):
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import mujoco
    from cube_pick.varied_boxes import VariedBoxEnv, varied_box_scene
    data, eps, total = job
    q = np.load(Path(data)/'qpos.npy', mmap_mode='r')
    out = np.memmap(Path(data)/FRAMES, np.uint8, 'r+', shape=(total, 128, 256, 3))
    for seed, rows, slots in eps:
        env = VariedBoxEnv(config=varied_box_scene(seed), resolution=128)
        for r, k in zip(rows, slots):
            env.data.qpos[:] = q[r]
            env.data.qvel[:] = 0
            mujoco.mj_forward(env.model, env.data)
            out[k] = np.concatenate(list(env.render()), axis=1)
        env.close()
    out.flush()
    return len(eps)


def cmd_render(args):
    """Re-render block frames from the stored qpos (bit-identical to the observations: the encoder gives the
    stored z back to 5e-5 gap2): every frame of val episodes, every --stride-th frame of train episodes.
    --reuse FOLDER: episodes that FOLDER (an already rendered pack) also holds, by id, copy its frames (the same rows
    it rendered); only the other episodes are rendered."""
    import multiprocessing as mp
    idx = json.loads((args.data/'index.json').read_text())
    from assignment.training.subgoal.labels import gen_split
    old = None
    if args.reuse:
        ridx = json.loads((args.reuse/'index.json').read_text())
        rrows = np.load(args.reuse/FRAME_ROWS)
        old = {e['id']: (int(e['start']), int(e['length'])) for e in ridx['episodes']}
    rows, eps, copy_src, copy_dst = [], [], [], []
    for e in idx['episodes']:
        s, m = int(e['start']), int(e['length'])
        if old is not None and e.get('id') in old:
            s0, m0 = old[e['id']]
            if m0 != m:
                raise ValueError(f"{e['id']}: {m} rows here, {m0} in {args.reuse}")
            a, b = np.searchsorted(rrows, s0), np.searchsorted(rrows, s0+m)
            copy_src.append(np.arange(a, b))
            copy_dst.append(np.arange(len(rows), len(rows)+b-a))
            rows += list(rrows[a:b]-s0+s)
            continue
        val = (e.get('split') or gen_split(e['scene_seed'])) == 'val'
        rr = list(range(s, s+m)) if val else list(range(s, s+m, args.stride))
        eps.append((int(e['scene_seed']), rr, list(range(len(rows), len(rows)+len(rr)))))
        rows += rr
    total = len(rows)
    np.save(args.data/FRAME_ROWS, np.asarray(rows, np.int64))
    out = np.memmap(args.data/FRAMES, np.uint8, 'w+', shape=(total, 128, 256, 3))
    if copy_src:
        src, dst = np.concatenate(copy_src), np.concatenate(copy_dst)
        rmm = np.memmap(args.reuse/FRAMES, np.uint8, 'r', shape=(len(rrows), 128, 256, 3))
        t0 = time.time()
        for i in range(0, len(src), 4096):
            a, b = src[i:i+4096], dst[i:i+4096]
            if a[-1]-a[0] == len(a)-1 and b[-1]-b[0] == len(b)-1:      # contiguous: plain slices
                out[b[0]:b[-1]+1] = rmm[a[0]:a[-1]+1]
            else:
                out[b] = rmm[a]
        out.flush()
        print(f'copied {len(src):,} frames of {len(copy_src)} episodes from {args.reuse} ({time.time()-t0:.0f} s)',
              flush=True)
    del out
    total_new = sum(len(e[1]) for e in eps)
    print(f'rendering {total_new:,} of {total:,} frames ({total*128*256*3/1e9:.1f} GB in all) with {args.workers} '
          f'processes', flush=True)
    if not eps:
        print(f'wrote {args.data/FRAMES}')
        return
    chunks = [eps[i::args.workers*8] for i in range(args.workers*8)]
    t0, done = time.time(), 0
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for n in pool.imap_unordered(_render_worker, [(str(args.data), c, total) for c in chunks]):
            done += n
            print(f'render {done:5d}/{len(eps)} episodes | {time.time()-t0:5.0f} s', flush=True)
    print(f'wrote {args.data/FRAMES} ({time.time()-t0:.0f} s)')


# ------------------------------------------------------------------------------------------------ report

def _pct(x):
    return f'{100*x:5.1f}%' if np.isfinite(x) else '   n/a'


def _mm(x):
    return f'{1000*x:6.1f}' if np.isfinite(x) else '   n/a'

REPLAY_NEEDS = ('box_pos', 'bottom', 'short_lies', 'wrist', 'closure', 'fingers_open', 'settled', 'held', 'grip',
                'touch', 'placing', 'on_tower', 'lost', 'tipped', 'tower_top')
REPLAY_GROUPS = {
    'wrist': ('wrist',),
    'fingers (closure, open, settled)': ('closure', 'fopen', 'settled'),
    'box positions + bottoms': ('pos', 'bottom'),
    'held / grip / touch': ('held', 'grip', 'touch'),
    'tower (on_tower, placing, top)': ('placed', 'on_support', 'top_height'),
    'lost / tipped / height as lies': ('lost', 'tipped', 'hlies'),
}


def replay_sources(data, P, true):
    """Per-row state for replay(): the block-end truth, or every quantity from its probe."""
    lab = data.lab
    if true:
        return dict(pos=lab['pos'], bottom=lab['bottom'], hlies=lab['hlies'], wrist=lab['wrist'],
                    closure=lab['closure'], fopen=lab['fopen'].astype(bool), settled=lab['settle'] < .03,
                    held=lab['held'].astype(bool), grip=lab['grip'].astype(bool), touch=lab['touch'].astype(bool),
                    on_support=lab['on_support'].astype(bool), placed=lab['placed'].astype(bool),
                    lost=lab['lost'].astype(bool), tipped=lab['tipped'].astype(bool), top_height=lab['top_height'])
    placed, lost = P['on_tower'] > .5, P['lost'] > .5
    spec_h = np.where(lab['tall'], .085, .055)         # static spec: the true one (static probes are reported apart)
    hlies = np.where(lab['tall'] & (P['short_lies'] > .5), lab['edge'], spec_h)
    return dict(pos=P['box_pos'], bottom=P['bottom'], hlies=hlies,
                wrist=P['wrist'], closure=P['closure'], fopen=P['fingers_open'] > .5, settled=P['settled'] > .5,
                held=P['held'] > .5, grip=P['grip'] > .5, touch=P['touch'] > .5, on_support=P['placing'] > .5,
                placed=placed, lost=lost, tipped=(P['tipped'] > .5) & ~placed & ~lost, top_height=P['tower_top'])


def _scenes(path, data, rows):
    from cube_pick.varied_boxes import VariedBoxEnv, varied_box_scene
    from assignment.training.subgoal import rules
    from assignment.training.subgoal.grasp_postures import Postures
    idx = json.loads((Path(path)/'index.json').read_text())
    bands = rules.Bands.from_dict(idx.get('rule_bands') or {})
    postures = Postures.load(POSTURES)
    out = {}
    for e in np.unique(data.episode[rows]):
        env = VariedBoxEnv(config=varied_box_scene(int(idx['episodes'][e]['scene_seed'])), resolution=128)
        out[e] = rules.Scene.from_env(env, postures=postures, bands=bands)
    return out


def replay(data, rows, src, scenes, sequential=False):
    """(len(rows), 2) [type id, box] of rules.raw_decision on the state in src, with the stored previous emitted
    decision as memory. closure / fingers_open / settled are taken from src instead of finger joints.
    sequential: rows are whole episodes in order; the memory is the replay's own previous emitted decision, and the
    rules' hysteresis applies (forward at once, backward after 2 consecutive blocks; no v3.1 latent layer)."""
    from assignment.training.subgoal import rules
    from assignment.training.subgoal.labels import TYPES
    orig = rules.closure, rules.fingers_open
    rules.closure = lambda state, scene, b: float(state.clo[b])
    rules.fingers_open = lambda state, scene, b: bool(state.fop[b])
    zeros, ones = np.zeros(22), np.ones(22)
    out = np.zeros((len(rows), 2), np.int64)
    try:
        for i, r in enumerate(rows):
            scene = scenes[data.episode[r]]
            pose = np.zeros((4, 7))
            pose[:, :3] = src['pos'][r]
            pose[:, 3] = 1.
            h = src['hlies'][r]
            bounds = np.zeros((4, 2, 3))
            bounds[:, 0, 2] = src['bottom'][r]
            bounds[:, 1, 2] = src['bottom'][r]+h
            placed = src['placed'][r]
            ids = np.flatnonzero(placed)
            top = int(ids[np.argmax(bounds[ids, 1, 2])]) if len(ids) else None
            st = rules.State(pose=pose, bounds=bounds, held=src['held'][r], grip=src['grip'][r], touch=src['touch'][r],
                             touch_now=src['touch'][r], members=placed, official=placed, pending=np.zeros(4, bool),
                             lost=src['lost'][r], tipped=src['tipped'][r], height=h, on_support=src['on_support'][r],
                             placed=placed, top=top, top_height=float(src['top_height'][r]) if top is not None else 0.,
                             target_xy=pose[top, :2].copy() if top is not None else scene.goal.copy(),
                             wrist=np.asarray(src['wrist'][r], float), fingers=zeros)
            st.clo, st.fop = src['closure'][r], src['fopen'][r]
            first = r == data.first[r]
            fp = None if first else (zeros if src['settled'][r] else ones)
            if not sequential:
                mem = rules.Memory(prev=None if first else (TYPES[data.type1[r-1]], int(data.box1[r-1])), fingers_prev=fp)
                t, b, _ = rules.raw_decision(st, scene, mem)
                out[i] = TYPES.index(t), b
                continue
            if first:
                seq = rules.Memory()
            seq.fingers_prev = fp
            t, b, _ = rules.raw_decision(st, scene, seq)
            new = (t, b)
            if rules._forward(new, seq.prev):
                emit, seq.back = new, None
            else:
                count = seq.back[2]+1 if seq.back is not None and seq.back[:2] == new else 1
                seq.back = (t, b, count)
                emit = new if count >= 2 else seq.prev
                if count >= 2:
                    seq.back = None
            seq.prev = emit
            out[i] = TYPES.index(emit[0]), emit[1]
    finally:
        rules.closure, rules.fingers_open = orig
    return out

# ------------------------------------------------------------------------------------------------ relative-form rule

REL_GROUPS = {
    'wrist': ('wrist',),
    'fingers (closure, open, settled)': ('closure', 'fopen', 'settled'),
    'hand-box relations (gxy, gpd, hand_dz, over_dz)': ('gxy', 'gpd', 'hand_dz', 'over_dz'),
    'held-box relations (place_xy, gap, carry_dz)': ('place_xy', 'gap', 'carry_dz'),
    'held / grip / touch': ('held', 'grip', 'touch'),
    'tower (on_tower, placing, top, target)': ('placed', 'on_support', 'top_height', 'target_xy', 'box_z'),
    'lost / tipped / height as lies': ('lost', 'tipped', 'hlies'),
}
REL_NEEDS = ('wrist', 'closure', 'fingers_open', 'settled', 'held', 'grip', 'touch', 'placing', 'on_tower', 'lost',
             'tipped', 'short_lies', 'tower_top', 'grasp_pose_dist', 'grasp_xy', 'set_down_gap', 'place_xy', 'carry_dz',
             'hand_dz', 'over_dz', 'target_xy', 'box_pos')


def rel_sources(data, P, true):
    """Per-row inputs of rel_decision: the block-end truth, or the estimates in P."""
    lab = data.lab
    if true:
        return dict(held=lab['held'].astype(bool), grip=lab['grip'].astype(bool), touch=lab['touch'].astype(bool),
                    placed=lab['placed'].astype(bool), lost=lab['lost'].astype(bool),
                    on_support=lab['on_support'].astype(bool), tipped=lab['tipped'].astype(bool), hlies=lab['hlies'],
                    gxy=lab['gxy'], gpd=lab['gpd'], hand_dz=lab['hand_dz'], over_dz=lab['hand_dz']+lab['carry_dz'],
                    carry_dz=lab['carry_dz'], place_xy=lab['place_xy'], gap=lab['gap'], closure=lab['closure'],
                    fopen=lab['fopen'].astype(bool), settled=lab['settle'] < .03, box_y=lab['pos'][:, :, 1],
                    box_z=lab['top'], wrist=lab['wrist'], top_height=lab['top_height'], target_xy=lab['target_xy'])
    placed, lost = P['on_tower'] > .5, P['lost'] > .5
    spec_h = np.where(lab['tall'], .085, .055)         # static spec: the true one (static estimates reported apart)
    hlies = np.where(lab['tall'] & (P['short_lies'] > .5), lab['edge'], spec_h)
    return dict(held=P['held'] > .5, grip=P['grip'] > .5, touch=P['touch'] > .5, placed=placed, lost=lost,
                on_support=P['placing'] > .5, tipped=(P['tipped'] > .5) & ~placed & ~lost, hlies=hlies,
                gxy=P['grasp_xy'], gpd=P['grasp_pose_dist'], hand_dz=P['hand_dz'], over_dz=P['over_dz'],
                carry_dz=P['carry_dz'], place_xy=P['place_xy'], gap=P['set_down_gap'], closure=P['closure'],
                fopen=P['fingers_open'] > .5, settled=P['settled'] > .5, box_y=P['box_pos'][:, :, 1],
                box_z=P['box_pos'][:, :, 2]+hlies/2, wrist=P['wrist'], top_height=P['tower_top'],
                target_xy=P['target_xy'])


def rel_decision(x, r, scene, prev, settled):
    """rules.raw_decision (v3 / v3.1 path, kf8) with every geometric test reading one relative quantity of row r:
      in hand   place_xy (xy to the tower target), gap (bottom above the tower top), carry_dz (centre minus clearance)
      grasp     gxy (grasp point xy to the box), gpd (wrist to the grasp pose), hand_dz (grasp point z minus box z),
                over_dz (grasp point z minus the box's clearance)
    The thresholds are v3.1's (scene.bands). The hand-near-the-tower guard (rule 3) still composes the wrist, the
    tower top and the target xy (bands of 3-6 cm). Returns (type, box)."""
    from assignment.training.subgoal.rules import SHORT_M, _band, _in
    bands = scene.bands
    held, grip, placed, lost = x['held'][r], x['grip'][r], x['placed'][r], x['lost'][r]
    on_support, fopen, closure = x['on_support'][r], x['fopen'][r], x['closure'][r]
    n = len(held)
    in_hand = [i for i in range(n) if not placed[i] and not lost[i] and not on_support[i] and (held[i] or grip[i])]
    if in_hand:
        b = max(in_hand, key=lambda i: (held[i], x['box_z'][r][i]))
        if x['place_xy'][r][b] <= bands.place_xy[1] and \
                x['gap'][r][b] <= _band(bands.set_down, _in(prev, ('pre_retreat', 'pre_return'), b)):
            return ('pre_return', b) if fopen[b] else ('pre_retreat', b)
        if not held[b]:
            if closure[b] >= _band(bands.closed, _in(prev, ('pre_transport', 'pre_lower', 'pre_release'), b)):
                return 'pre_transport', b
            if prev is not None and settled:
                return 'pre_transport', b
            return 'pre_lift', b
        if x['place_xy'][r][b] <= _band(bands.place_xy, _in(prev, ('pre_release', 'pre_retreat'), b)) and \
                x['gap'][r][b] > -.005:
            return 'pre_release', b
        if x['carry_dz'][r][b] >= -_band(bands.carry_z, _in(prev, ('pre_lower', 'pre_release'), b)):
            return 'pre_lower', b
        return 'pre_transport', b
    placing = np.flatnonzero(on_support)
    if len(placing):
        b = int(placing[0])
        return ('pre_return', b) if fopen[b] else ('pre_retreat', b)
    # next box: short_nearest on gxy, ties to the smaller y; upright before tipped
    active = None
    for tip in (False, True):
        cand = [b for b in scene.order if not placed[b] and not lost[b] and bool(x['tipped'][r][b]) == tip]
        if not cand:
            continue
        if bands.order == 'short_nearest':
            cand = [b for b in cand if x['hlies'][r][b] < SHORT_M] or cand
        d = np.array([x['gxy'][r][b] for b in cand])
        k = np.argsort(d, kind='stable')
        active = cand[k[0]]
        if len(cand) > 1 and d[k[1]]-d[k[0]] < bands.order_tie:
            a, c = cand[k[0]], cand[k[1]]
            active = a if x['box_y'][r][a] <= x['box_y'][r][c] else c
        break
    ids = np.flatnonzero(placed)
    top = int(ids[np.argmax(x['box_z'][r][ids])]) if len(ids) else None
    wrist, top_h = np.asarray(x['wrist'][r], float), float(x['top_height'][r]) if len(ids) else 0.
    if active is None:
        t = top if top is not None else scene.order[-1]
        if top is not None and not fopen[top] and wrist[2]+scene.offset(top)[2] < top_h:
            return 'pre_retreat', t
        return 'pre_return', t
    if top is not None:
        hand = wrist+scene.offset(top)
        d_tower = float(np.linalg.norm(hand[:2]-x['target_xy'][r]))
        ret = max(.18, top_h+.06)+.04-scene.offset(top)[2]
        lowest = min(ret, max(.18, top_h+x['hlies'][r][active]+.06)-scene.offset(active)[2])
        low = wrist[2] < lowest-_band(bands.return_low, _in(prev, ('pre_return', 'pre_retreat')))
        touching = bool((x['touch'][r] & placed).any())
        if touching or (low and d_tower < bands.near_tower_xy and d_tower < x['gxy'][r][active]-.01):
            if not fopen[top] and hand[2] < top_h:
                return 'pre_retreat', top
            return 'pre_return', top
    b = active
    c = closure[b]
    closed = c >= _band(bands.closed, _in(prev, ('pre_transport',), b))
    near = x['gxy'][r][b] < .03 and abs(x['hand_dz'][r][b]) < .03
    if x['gpd'][r][b] < _band(bands.grasp_pose3, _in(prev, ('pre_lift', 'pre_transport'), b)):
        return ('pre_transport', b) if closed else ('pre_lift', b)
    if near and closed:
        return 'pre_close', b
    if near and c > .3:
        return 'pre_lift', b
    if x['gxy'][r][b] < _band(bands.grasp_xy, _in(prev, ('pre_close', 'pre_lift'), b)) and x['over_dz'][r][b] <= .01:
        return 'pre_close', b
    return 'pre_descend', b


def rel_replay(data, rows, x, scenes, sequential=False):
    """As replay(), with rel_decision on the relative quantities in x."""
    from assignment.training.subgoal import rules
    from assignment.training.subgoal.labels import TYPES
    out = np.zeros((len(rows), 2), np.int64)
    seq = None
    for i, r in enumerate(rows):
        scene = scenes[data.episode[r]]
        first = r == data.first[r]
        settled = bool(x['settled'][r]) and not first
        if not sequential:
            prev = None if first else (TYPES[data.type1[r-1]], int(data.box1[r-1]))
            t, b = rel_decision(x, r, scene, prev, settled)
            out[i] = TYPES.index(t), b
            continue
        if first:
            seq = rules.Memory()
        t, b = rel_decision(x, r, scene, seq.prev, settled)
        new = (t, b)
        if rules._forward(new, seq.prev):
            emit, seq.back = new, None
        else:
            count = seq.back[2]+1 if seq.back is not None and seq.back[:2] == new else 1
            seq.back = (t, b, count)
            emit = new if count >= 2 else seq.prev
            if count >= 2:
                seq.back = None
        seq.prev = emit
        out[i] = TYPES.index(emit[0]), emit[1]
    return out



def _classes(data, rows, dec):
    """G2-B decision classes (subgoal/decision.py) of (type id, box) decisions on whole-episode rows."""
    from assignment.training.subgoal.decision import decision_classes
    q = np.asarray(np.load(Path(data.path)/'qpos.npy', mmap_mode='r')[rows])
    first = np.searchsorted(rows, data.first[rows])
    return decision_classes(dec[:, 0], dec[:, 1], q, first)


def g2b_reference(data, path, device):
    """G2-B's decision classifier on the same val frames, scored in class space against the stored state-only
    decision: (all-frame accuracy, decision-frame accuracy)."""
    import torch
    from assignment.training.subgoal.subgoal_net import load_subgoal_net
    model, _ = load_subgoal_net(path, device)
    cfg = model.classifier.cfg
    rows = np.flatnonzero(data.val)
    t = np.arange(data.n)
    hist = [np.maximum(t-k, data.first) for k in range(cfg.context-1, -1, -1)]
    cols = ([data.first] if cfg.first_frame else [])+hist
    z = np.asarray(data.z)
    pred = []
    with torch.no_grad():
        for i in range(0, len(rows), 8192):
            r = rows[i:i+8192]
            ctx = torch.from_numpy(np.stack([z[c[r]] for c in cols], 1).astype(np.float32)).to(device)
            pred.append(model.classifier(ctx).argmax(-1).cpu().numpy())
    pred = np.concatenate(pred)
    true = _classes(data, rows, np.stack([data.type1_raw, data.box1_raw], 1)[rows])
    d = data.decision[rows]
    return (pred == true).mean(), (pred == true)[d].mean()


def _best_val(log_path):
    for line in reversed(Path(log_path).read_text().splitlines()):
        if 'best val loss' in line:
            return float(line.split('best val loss')[1].split()[0])
    return math.inf


def load_latent(data, dirs, device):
    """Per probe, the checkpoint (among dirs) with the lowest val loss: (predictions, val losses, chosen dir)."""
    P, V, D = {}, {}, {}
    for name in PROBES:
        cands = [(_best_val(Path(d)/name/'train.log'), Path(d)) for d in dirs if (Path(d)/name/'probe.pt').exists()]
        if not cands:
            continue
        v, d = min(cands)
        data.out = d
        P[name], V[name], D[name] = predict(data, name, None, device), v, d.name
    return P, V, D


def evaluate_source(data, P, scenes, lab_rows=None):
    """[(section, label, value string)] for one source of state estimates."""
    lab, va, dec = data.lab, data.val, data.decision & data.val
    rows = np.arange(data.n)
    b1 = np.clip(data.box1, 0, 3)
    out = []

    def put(sec, label, val):
        out.append((sec, label, val))
    first_val = np.unique(data.first[va])
    sec = 'static (first frame, per box)'
    if 'tall' in P:
        put(sec, 'tall vs short', _pct(((P['tall'][first_val] > .5) == lab['tall'][first_val]).mean()))
    if 'material' in P:
        put(sec, 'material (colour)', _pct((P['material'][first_val] == lab['material'][first_val]).mean()))
    if 'edge' in P:
        t = np.rint((lab['edge'][first_val]-.05)/.005)
        p = P['edge'][first_val]
        put(sec, 'edge 50/55/60', _pct((p == t).mean()))
        put(sec, 'edge: 60 mm vs not', _pct(((p == 2) == (t == 2)).mean()))
    sec = 'continuous, median / p90 (all val | decision frames)'

    def err(label, p, ref, mask=None, scale=1000., fmt='{:.1f}'):
        e = np.abs(p-ref)
        e = np.linalg.norm(e, axis=-1) if e.ndim > 1 else e
        vals = []
        for s in (va, dec):
            s = s if mask is None else s & mask
            ee = e[s]
            vals.append(f'{fmt.format(np.median(ee)*scale)} / {fmt.format(np.quantile(ee, .9)*scale)}' if len(ee) else 'n/a')
        put(sec, label, f'{vals[0]} | {vals[1]}')
    if 'wrist' in P:
        err('wrist (mm)', P['wrist'], lab['wrist'])
    if 'closure' in P:
        err('closure of box1 (closure units)', P['closure'][rows, b1], lab['closure'][rows, b1], scale=1., fmt='{:.3f}')
    if 'tower_top' in P:
        err('tower top height (mm)', P['tower_top'], lab['top_height'])
    if 'grasp_pose_dist' in P:
        err('grasp-pose distance of box1, < 5 cm (mm)', P['grasp_pose_dist'][rows, b1], lab['gpd'][rows, b1],
            mask=lab['gpd'][rows, b1] < .05)
    if 'set_down_gap' in P:
        held_b = lab['held'][rows, b1].astype(bool)
        err('set-down gap of held box1, < 5 cm (mm)', P['set_down_gap'][rows, b1], lab['gap'][rows, b1],
            mask=held_b & (lab['gap'][rows, b1] < .05))
    if 'box_pos' in P:
        e = np.linalg.norm(P['box_pos']-lab['pos'], axis=-1)
        start = lab['pos'][data.first]
        in_slot = np.linalg.norm(lab['pos'][:, :, :2]-start[:, :, :2], axis=-1) < .01
        held, placed = lab['held'].astype(bool), lab['placed'].astype(bool)
        for label, m in (('still in its slot', in_slot), ('held', held), ('on the tower', placed),
                         ('elsewhere (dropped, fallen, tipped)', ~in_slot & ~held & ~placed)):
            s = va[:, None] & m
            put(sec, f'box position, {label} (mm)', f'{1000*np.median(e[s]):.1f} / {1000*np.quantile(e[s], .9):.1f}')
    sec = 'binary per box: accuracy | within 2 blocks of a change'
    ep_same = data.episode[:, None] == np.r_[-1, data.episode[:-1]][:, None]
    for name, ref in (('held', lab['held']), ('grip', lab['grip']), ('touch', lab['touch']),
                      ('placing', lab['on_support']), ('on_tower', lab['placed']), ('lost', lab['lost']),
                      ('tipped', lab['tilt'] > 25.), ('short_lies', lab['hlies'] < .07), ('fingers_open', lab['fopen'])):
        if name not in P:
            continue
        ref = ref.astype(bool)
        p = P[name] > .5
        flip = np.r_[np.zeros((1, ref.shape[1]), bool), ref[1:] != ref[:-1]] & ep_same
        near = np.zeros_like(flip)
        for s in (-2, -1, 0, 1, 2):
            near |= np.roll(flip, s, 0)
        m = va[:, None] & near
        put(sec, f'{name} (positive {_pct(ref[va].mean()).strip()})', f'{_pct((p == ref)[va].mean())} | {_pct((p == ref)[m].mean())}')
    if 'settled' in P:
        s = lab['settle']
        m = va & np.isfinite(s) & data.type_is('pre_lift')
        put(sec, 'settled, pre_lift frames', _pct(((P['settled'] > .5) == (s < .03))[m].mean()))
    sec = 'rule tests where they act: agreement (all | decision frames)'

    def test(label, ref, pred, sel):
        s, sd_ = sel & va, sel & dec
        put(sec, label, f'{_pct((ref == pred)[s].mean())} | {_pct((ref == pred)[sd_].mean()) if sd_.any() else "n/a"}')
    if 'closure' in P:
        c, cp = lab['closure'][rows, b1], P['closure'][rows, b1]
        test('closed >= 0.85 [pre_lift, pre_transport]', c >= .85, cp >= .85, data.type_is('pre_lift', 'pre_transport'))
        test('closing > 0.3 [pre_close, pre_lift]', c > .3, cp > .3, data.type_is('pre_close', 'pre_lift'))
        test('closure <= 0.5 (v3 release) [retreat, return]', c <= .5, cp <= .5, data.type_is('pre_retreat', 'pre_return'))
    if 'fingers_open' in P:
        test('fingers open (v3.1 release) [retreat, return]', lab['fopen'][rows, b1].astype(bool),
             P['fingers_open'][rows, b1] > .5, data.type_is('pre_retreat', 'pre_return'))
    if 'grasp_pose_dist' in P:
        g, gp = lab['gpd'][rows, b1], P['grasp_pose_dist'][rows, b1]
        test('grasp pose < 12 mm [pre_close, pre_lift]', g < .012, gp < .012, data.type_is('pre_close', 'pre_lift'))
    if 'set_down_gap' in P:
        g, gp = lab['gap'][rows, b1], P['set_down_gap'][rows, b1]
        test('set down <= 6 mm [release, retreat; held]', g <= .006, gp <= .006,
             data.type_is('pre_release', 'pre_retreat') & lab['held'][rows, b1].astype(bool))
    if 'held' in P:
        test('held(box1) [all]', lab['held'][rows, b1].astype(bool), P['held'][rows, b1] > .5, np.ones(data.n, bool))
    if all(n in P for n in REPLAY_NEEDS):
        sec = 'rule raw decision replayed on the estimates: = truth replay (all | decision frames)'
        vrows = np.flatnonzero(va)
        truth = replay_sources(data, P, True)
        if not hasattr(data, '_rt'):
            data._rt = replay(data, vrows, truth, scenes)
        rt = data._rt
        probe = replay_sources(data, P, False)
        rp = replay(data, vrows, probe, scenes)
        ok = (rp == rt).all(1)
        d = dec[vrows]
        nb = d & data.type_is('pre_descend')[vrows]
        put(sec, 'every quantity estimated', f'{_pct(ok.mean())} | {_pct(ok[d].mean())}')
        if not hasattr(data, '_rts'):
            data._rts = replay(data, vrows, truth, scenes, sequential=True)
        rts = data._rts
        rps = replay(data, vrows, probe, scenes, sequential=True)
        ep = data.episode[vrows]
        dseq = np.r_[True, (rts[1:] != rts[:-1]).any(1) | (ep[1:] != ep[:-1])]
        oks = (rps == rts).all(1)
        near = oks.copy()
        for s_ in (-1, 1):
            sh = np.roll(rps, s_, 0)
            same_ep = np.roll(ep, s_) == ep
            near |= (sh == rts).all(1) & same_ep
        put(sec, 'sequential, own memory + hysteresis: all frames', _pct(oks.mean()))
        put(sec, '... at its decision frames: exact | within 1 block', f'{_pct(oks[dseq].mean())} | {_pct(near[dseq].mean())}')
        put(sec, 'next box (pre_descend decision frames)', _pct((rp[nb, 1] == rt[nb, 1]).mean()))
        for g, keys in REPLAY_GROUPS.items():
            mix = dict(probe)
            mix.update({k: truth[k] for k in keys})
            okm = (replay(data, vrows, mix, scenes) == rt).all(1)
            put(sec, f'... with {g} from the truth', f'{_pct(okm.mean())} | {_pct(okm[d].mean())}')
    if all(n in P for n in REL_NEEDS):
        sec = 'relative-form rule (= v3.1 raw decision on the truth): agreement with the truth'
        vrows = np.flatnonzero(va)
        if not hasattr(data, '_rel_truth'):
            xt = rel_sources(data, P, True)
            data._rel_truth = (rel_replay(data, vrows, xt, scenes), rel_replay(data, vrows, xt, scenes, sequential=True))
        rt, rts = data._rel_truth
        xe = rel_sources(data, P, False)
        rp = rel_replay(data, vrows, xe, scenes)
        rps = rel_replay(data, vrows, xe, scenes, sequential=True)
        d = dec[vrows]
        ok = (rp == rt).all(1)
        put(sec, 'previous decision from the data: all | decision frames', f'{_pct(ok.mean())} | {_pct(ok[d].mean())}')
        cls_t, cls_p = _classes(data, vrows, rt), _classes(data, vrows, rp)
        put(sec, '... in G2-B class space: all | decision frames', f'{_pct((cls_t == cls_p).mean())} | {_pct((cls_t == cls_p)[d].mean())}')
        ep = data.episode[vrows]
        dseq = np.r_[True, (rts[1:] != rts[:-1]).any(1) | (ep[1:] != ep[:-1])]
        oks = (rps == rts).all(1)
        near = oks.copy()
        for s_ in (-1, 1):
            near |= (np.roll(rps, s_, 0) == rts).all(1) & (np.roll(ep, s_) == ep)
        put(sec, 'sequential, own memory + hysteresis: all frames', _pct(oks.mean()))
        put(sec, '... at its decision frames: exact | within 1 block', f'{_pct(oks[dseq].mean())} | {_pct(near[dseq].mean())}')
        nb = d & data.type_is('pre_descend')[vrows]
        put(sec, 'next box (pre_descend decision frames)', _pct((rp[nb, 1] == rt[nb, 1]).mean()))
        for g, keys in REL_GROUPS.items():
            mix = dict(xe)
            xt_ = rel_sources(data, P, True)
            mix.update({k: xt_[k] for k in keys})
            okm = (rel_replay(data, vrows, mix, scenes) == rt).all(1)
            put(sec, f'... with {g} from the truth', f'{_pct(okm.mean())} | {_pct(okm[d].mean())}')
    return out


def cmd_report(args):
    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    data = Data(args.data)
    data.z_mean, data.z_std = _to_device(data, device)
    va = data.val
    lab = data.lab
    srcs = {}
    PL, VL, DL = load_latent(data, args.latent, device)
    srcs['latent'] = PL
    lines = [f'State estimates on {args.data} (val {va.sum():,} frames, {(data.decision & va).sum():,} decision frames)', '']
    rec_ok = (lab['rec_type'] == data.type1_raw) & (lab['rec_box'] == data.box1_raw)
    lines.append(f'Block-end recompute of the v3.1 raw decision (true state, no control-step debounce) = stored: '
                 f'{_pct(rec_ok[va].mean())} all, {_pct(rec_ok[data.decision & va].mean())} decision frames')
    lines.append('')
    if args.pixel:
        with np.load(Path(args.pixel)/'pred.npz') as f:
            PP = {k: f[k] for k in f.files}
        VP = json.loads((Path(args.pixel)/'val_loss.json').read_text())
        srcs['pixel'] = PP
        best = {n: (PP[n] if VP.get(n, math.inf) < VL.get(n, math.inf) else PL[n]) for n in PL}
        srcs['best of the two'] = best
        lines.append('Val loss per quantity (same targets and normalisation; lower is better; latent: better of the '
                     'probe sizes):')
        lines.append(f'  {"quantity":18s} {"latent":>9s} {"pixel":>9s}  winner  (latent probe size)')
        for n in PL:
            vp = VP.get(n, math.nan)
            lines.append(f'  {n:18s} {VL[n]:9.4f} {vp:9.4f}  {"pixel " if vp < VL[n] else "latent"}  ({DL[n]})')
        lines.append('')
    if args.g2b:
        a, d = g2b_reference(data, args.g2b, device)
        lines.append(f'Reference, G2-B decision classifier ({args.g2b}) on the same frames, class space: all {_pct(a)} | '
                     f'decision frames {_pct(d)}')
        lines.append('')
    scenes = _scenes(args.data, data, np.flatnonzero(va))
    res = {k: evaluate_source(data, P, scenes) for k, P in srcs.items()}
    names = list(res)
    order = []
    for n in names:
        for sec, label, _ in res[n]:
            if (sec, label) not in order:
                order.append((sec, label))
    val = {n: {(sec, label): v for sec, label, v in res[n]} for n in names}
    sec_prev = None
    w = 52
    for sec, label in order:
        if sec != sec_prev:
            lines.append(sec)
            lines.append(f'  {"":{w}s} ' + ' '.join(f'{n:>26s}' for n in names))
            sec_prev = sec
        lines.append(f'  {label:{w}s} ' + ' '.join(f'{val[n].get((sec, label), "n/a"):>26s}' for n in names))
    text = '\n'.join(lines)
    print(text)
    (Path(args.out)/'report.txt').write_text(text+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('labels')
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--workers', type=int, default=12)
    a.add_argument('--limit', type=int, default=0, help='first N episodes only (smoke test)')
    a = sub.add_parser('render')
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--stride', type=int, default=3)
    a.add_argument('--reuse', type=Path, default=None, help='rendered pack whose episodes (by id) are copied, not rendered')
    a.add_argument('--workers', type=int, default=3)
    a = sub.add_parser('train')
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--only', nargs='+', choices=list(PROBES))
    a.add_argument('--steps', type=int, default=30000)
    a.add_argument('--batch', type=int, default=4096)
    a.add_argument('--width', type=int, default=1024)
    a.add_argument('--depth', type=int, default=3)
    a.add_argument('--lr', type=float, default=1e-3)
    a.add_argument('--oversample', nargs=2, metavar=('PATTERN', 'SHARE'), default=None,
                   help='episodes whose id starts with PATTERN/ make SHARE of every batch')
    a = sub.add_parser('report')
    a.add_argument('--data', type=Path, required=True)
    a.add_argument('--latent', type=Path, nargs='+', required=True, help='latent probe folders (best per quantity)')
    a.add_argument('--pixel', type=Path, help='state_pixels output folder (pred.npz, val_loss.json)')
    a.add_argument('--g2b', type=Path, help='a G2-B checkpoint (model B): its classifier as the reference')
    a.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    dict(labels=cmd_labels, render=cmd_render, train=cmd_train, report=cmd_report)[args.cmd](args)


if __name__ == '__main__':
    main()

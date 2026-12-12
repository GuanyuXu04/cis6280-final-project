"""Train the subgoal network (subgoal_net.py): last C latents -> the rule's next subgoal latent g1.

Two models (--model): 'l2' (A) one regressor, ||g1_hat - g1||^2; 'cls' (B) a classifier over decision
classes (subgoal/decision.py; target: the rules' state-only decision type1_raw/box1_raw when the data has it) plus
a class-conditioned regressor trained on the emitted decision (teacher forced). Two networks, two losses, no weight
between them. --first-frame adds the episode's first latent z_0 to the input. Every eval prints ONE line:
  loss train / val (gap2 units) | decision train / val | at switch train / val [| class val, at switch]
"decision" = the final latent picks the right label: its nearest rule g1 within the episode has the frame's own
(type1, box1). "at switch" = the first block after a label change. best.pt = the best val decision at switch.
The hold (g1_hat = z_t) and nearest-neighbour baselines are printed once; the error tables go to metrics.json.

Loss: ||g1_hat - g1||^2 in raw latent space (the planner's distance), mean over the batch. Nothing else:
no second subgoal, no auxiliary heads, no loss weights, no dropout. The same loss in z-scored units (divided
by the per-dimension latent std) is logged next to it. Validation is by scene (index.json `split`, i.e.
labels.gen_split), and best.pt keeps the lowest validation loss (the only regularizer).

Data: one or more subgoal-data-v1 folders written by subgoal/pack.py (rule-labelled rollouts):
  z g1 (F,192) f16, type1 box1 (F,) int8, flags (F,) uint16 (bit0 post-failure, bit1 recovery active,
  bit2 net-driven), episode (F,) int32, index.json episodes [{id, scene_seed, split, start, length}].

Every eval (on val scenes) logs, distances as ||.||^2 / gap2 (gap2 = 39.6, the median squared distance
between consecutive scripted keyframes; the planner counts a subgoal as reached below 0.25):
  loss, loss_z                validation loss (raw, z-scored)
  train_eval_loss, gen_ratio  the same loss on a fixed subset of training frames, val / train
  err1_med/p90, reached_frac  g1 error; share of frames with err1 < 0.25
  nn_err1_med                 nearest-neighbour baseline: g1 of the training frame whose current latent is
                              closest (on --nn-queries val frames; computed once)
  hold_err1_med               baseline g1_hat = current latent (how far the target is)
  tables                      g1 error by blocks to / since the nearest switch of (type1, box1) within the
                              episode ("averaging at switches" check: `next` is the error against the
                              following segment's target), by type1, by flags and by input novelty (nearest
                              training frame distance / gap2).

Outputs in --out: best.pt (lowest val loss; use this one in the planner), final.pt, metrics.json
(best and final reports), train.log (readable), tb/ (tensorboard --logdir OUT/tb), curves.png.

  python -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c0 --out checkpoints/subgoal/g0

DAgger fine-tune of the state route's regressor: --init a model-B checkpoint, --regressor-only (the
classifier is copied unchanged; the state agent does not use it), --oversample PATTERN SHARE (episodes whose id
starts with PATTERN/ make SHARE of every batch). Each eval then prints the regressor's error given the true class
(gap2: mean / median / p90) on val rows of the oversampled episodes and of the rest, before / after the first
failure; step 0 is evaluated before any update (the shift of the initial model). best.pt = the lowest mean of the
two groups' val means.
  python -m assignment.training.subgoal.train_subgoal --data dataset/subgoal/c2d1 --init checkpoints/subgoal/g2-b/best.pt \
      --regressor-only --oversample d1-a 0.5 --steps 10000 --lr 1e-4 --out checkpoints/subgoal/g3-reg
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from assignment.training.subgoal.labels import TYPES, gen_split
from assignment.training.subgoal.subgoal_net import SubgoalNet, SubgoalNetConfig, save_subgoal_net
from assignment.training.trainlog import TrainLogger

GAP2_V2 = 39.60417175292969          # median squared consecutive-keyframe distance (generator v2)
REACHED = .25
NOVELTY_EDGES = (.0031, .0225, .0605, .12, .25)
SWITCH_EDGES = (1, 2, 3, 5, 10, 20)  # buckets 1 | 2 | 3 | 4-5 | 6-10 | 11-20 | >20 | none
FLAG_BITS = dict(post_failure=1, recovery=2, net_driven=4)
ARRAYS = ('z', 'g1', 'type1', 'box1', 'flags', 'episode')
OPTIONAL = ('qpos', 'type1_raw', 'box1_raw')   # decision targets for --model cls (pack writes them when present)
WARMUP, WEIGHT_DECAY = 500, 1e-2     # fixed optimizer settings (AdamW, cosine decay after a linear warmup)


# ----------------------------------------------------------------------------------------------- data

def _episode_frames(episodes, n_frames):
    """Per frame: episode index and the frame index of its episode's first frame."""
    episode, first = np.full(n_frames, -1, np.int64), np.zeros(n_frames, np.int64)
    for i, e in enumerate(episodes):
        s, n = int(e['start']), int(e['length'])
        episode[s:s+n], first[s:s+n] = i, s
    if (episode < 0).any():
        raise ValueError(f'{(episode < 0).sum()} frames belong to no episode in index.json')
    return episode, first


def load_dataset(path):
    """subgoal-data-v1 folder -> dict of per-frame arrays (z g1 type1 box1 flags episode first usable),
    the episode list (id scene_seed split start length) and metadata."""
    path = Path(path)
    idx = json.loads((path/'index.json').read_text())
    if idx.get('schema') != 'subgoal-data-v1':
        raise ValueError(f'{path}: expected a subgoal-data-v1 folder (subgoal.pack), got {idx.get("schema")!r}')
    a = {k: np.load(path/f'{k}.npy', mmap_mode='r') for k in ARRAYS}
    n = len(a['z'])
    for k, v in a.items():
        if len(v) != n:
            raise ValueError(f'{path}/{k}.npy has {len(v)} rows, z.npy has {n}')
    episodes = [dict(id=e.get('id', i), scene_seed=int(e['scene_seed']),
                     split=e.get('split') or gen_split(e['scene_seed']), start=int(e['start']), length=int(e['length']))
                for i, e in enumerate(idx['episodes'])]
    episode, first = _episode_frames(episodes, n)
    # episode.npy may hold list positions or episode ids: either way it must be constant per episode.
    stored = np.asarray(a['episode']).astype(np.int64)
    if (stored != stored[first]).any():
        raise ValueError(f'{path}/episode.npy disagrees with the start/length ranges in index.json')
    g1 = np.asarray(a['g1'], np.float16)
    finite = np.isfinite(g1.astype(np.float32)).all(-1)
    opt = {k: np.asarray(np.load(path/f'{k}.npy', mmap_mode='r')) for k in OPTIONAL if (path/f'{k}.npy').exists()}
    return dict(z=np.asarray(a['z'], np.float16), g1=g1, type1=np.asarray(a['type1'], np.int8),
                box1=np.asarray(a['box1'], np.int8), flags=np.asarray(a['flags'], np.uint16), episode=episode,
                first=first, usable=finite, episodes=episodes, encoder=idx.get('encoder'), gap2=idx.get('gap2'),
                skipped_nonfinite=int((~finite).sum()), rule_bands=idx.get('rule_bands'), **opt)


def switch_distances(label, episode):
    """Per frame: blocks to the next change of `label` within the episode (1 = last frame before
    the switch; -1 if none) and blocks since the last change (1 = first frame after it; -1 if the
    current segment started with the episode). label: (F,) int64, episode: (F,) int64."""
    n = len(label)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    new_ep = np.r_[True, episode[1:] != episode[:-1]]
    new_seg = new_ep | np.r_[True, label[1:] != label[:-1]]
    seg_start = np.maximum.accumulate(np.where(new_seg, np.arange(n), 0))
    seg_id = np.cumsum(new_seg)-1
    starts = np.flatnonzero(new_seg)
    ends = np.r_[starts[1:], n]                  # first frame after each segment
    seg_end = ends[seg_id]
    ep_last = np.r_[np.flatnonzero(new_ep)[1:], n]
    ep_end = ep_last[np.cumsum(new_ep)-1]
    to_next = np.where(seg_end < ep_end, seg_end-np.arange(n), -1)
    since = np.where(new_ep[seg_start], -1, np.arange(n)-seg_start+1)
    return to_next.astype(np.int64), since.astype(np.int64)


class Data:
    """GPU-resident frames of one or more data folders, split by scene into train / val rows."""

    def __init__(self, paths, context, device, fraction=1., seed=0, first_frame=False, classes=False):
        parts = [load_dataset(p) for p in paths]
        self.first_frame = first_frame
        self.parts = [{k: v for k, v in p.items() if not isinstance(v, np.ndarray)} for p in parts]
        offs, eoffs = np.cumsum([0]+[len(p['z']) for p in parts]), np.cumsum([0]+[len(p['episodes']) for p in parts])
        cat = lambda k: np.concatenate([p[k] for p in parts])
        self.episodes = [e for p in parts for e in p['episodes']]
        episode = np.concatenate([p['episode']+eo for p, eo in zip(parts, eoffs)])
        first = np.concatenate([p['first']+o for p, o in zip(parts, offs)])
        usable = cat('usable')
        self.source = np.concatenate([np.full(len(p['z']), i) for i, p in enumerate(parts)])
        val = np.array([e['split'] == 'val' for e in self.episodes])[episode]
        if not val.any():   # tiny sets: hold out the scene with the largest seed
            seeds = np.array([e['scene_seed'] for e in self.episodes])
            val = seeds[episode] == seeds.max()
        rows = np.flatnonzero(usable)
        train_rows, self.val_rows = rows[~val[rows]], rows[val[rows]]
        scene = np.array([e['scene_seed'] for e in self.episodes])[episode]
        train_scenes = np.unique(scene[train_rows])
        self.all_train_scenes = len(train_scenes)
        if fraction < 1:
            pick = np.random.default_rng(seed).permutation(train_scenes)[:max(1, round(fraction*len(train_scenes)))]
            train_rows = train_rows[np.isin(scene[train_rows], pick)]
            train_scenes = np.sort(pick)
        self.train_rows = train_rows
        self.train_scenes, self.val_scenes = len(train_scenes), len(np.unique(scene[self.val_rows]))
        self.episode, self.flags = episode, cat('flags')
        # global first row and length of every episode (index.json starts are per folder)
        u, idx, cnt = np.unique(episode, return_index=True, return_counts=True)
        self.ep_start, self.ep_len = np.zeros(len(self.episodes), np.int64), np.zeros(len(self.episodes), np.int64)
        self.ep_start[u], self.ep_len[u] = idx, cnt
        self.type1, self.box1 = cat('type1'), cat('box1')
        label = self.type1.astype(np.int64)*256+self.box1.astype(np.int64)
        self.to_switch, self.since_switch = switch_distances(label, episode)
        nxt = np.arange(len(label))+self.to_switch
        self.next_target = np.where((self.to_switch > 0) & usable[np.minimum(nxt, len(label)-1)], nxt, -1)
        self.device = device
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(device)
        self.z, self.g1, self.first = t(cat('z')), t(cat('g1')), t(first)
        self.label = t(label)                      # (type1, box1) of the emitted rule g1, for the decision metric
        self.cls_emit = self.cls_raw = None
        if classes:
            from assignment.training.subgoal.decision import decision_classes
            qpos = cat('qpos') if all('qpos' in p for p in parts) else None
            raw = all('type1_raw' in p and 'box1_raw' in p for p in parts)
            self.cls_emit = t(decision_classes(self.type1, self.box1, qpos, first))
            self.cls_raw = t(decision_classes(cat('type1_raw'), cat('box1_raw'), qpos, first)) if raw else self.cls_emit
            self.raw_targets = raw
        self.back = torch.arange(context-1, -1, -1, device=device)
        self.mean, self.std = self._stats(self.train_rows)
        encoders = {p['encoder'] for p in parts if p['encoder']}
        self.encoder = encoders.pop() if len(encoders) == 1 else (sorted(encoders) if encoders else None)

    def _stats(self, rows, chunk=262144):
        s = torch.zeros(self.z.shape[1], dtype=torch.float64, device=self.device)
        s2 = torch.zeros_like(s)
        for i in range(0, len(rows), chunk):
            x = self.z[torch.from_numpy(rows[i:i+chunk]).to(self.device)].double()
            s, s2 = s+x.sum(0), s2+x.square().sum(0)
        mean = s/max(len(rows), 1)
        return mean.float().cpu().numpy(), (s2/max(len(rows), 1)-mean.square()).clamp_min(0).sqrt().float().cpu().numpy()

    def batch(self, rows):
        """rows: (B,) device int64 -> ctx (B, C, D) (earlier frames clamped to the episode start; with first_frame
        the episode's first latent is prepended: (B, 1+C, D)), g1 (B, D)."""
        ctx = self.z[torch.maximum(rows[:, None]-self.back, self.first[rows][:, None])].float()
        if self.first_frame:
            ctx = torch.cat([self.z[self.first[rows]][:, None].float(), ctx], 1)
        return ctx, self.g1[rows].float()


# ----------------------------------------------------------------------------------------------- loss

def subgoal_loss(model, ctx, g1):
    """Mean over the batch of ||g1_hat - g1||^2 (raw latents). Returns (loss, terms) with loss_z, the same
    error in z-scored units."""
    d = model(ctx)-g1
    loss = d.square().sum(-1).mean()
    with torch.no_grad():
        z = (d/model.z_std).square().sum(-1).mean()
    return loss, dict(loss_z=float(z))


@torch.no_grad()
def loss_on(model, data, rows, chunk=16384):
    """Loss and terms on fixed rows."""
    was = model.training
    model.eval()
    total, terms = 0., {}
    for i in range(0, len(rows), chunk):
        r = rows[i:i+chunk]
        loss, t = subgoal_loss(model, *data.batch(r))
        total += float(loss)*len(r)
        for k, v in t.items():
            terms[k] = terms.get(k, 0.)+v*len(r)
    model.train(was)
    return total/len(rows), {k: v/len(rows) for k, v in terms.items()}


# ----------------------------------------------------------------------------------------- diagnostics

def nearest_rows(queries, bank, chunk_q=1024, chunk_b=131072):
    """Index into bank of the nearest row (L2) and the squared distance, for each query row."""
    center = bank[:min(len(bank), 65536)].float().mean(0)   # centring keeps the cdist precise
    best_d = torch.full((len(queries),), float('inf'), device=queries.device)
    best_i = torch.zeros(len(queries), dtype=torch.int64, device=queries.device)
    for i in range(0, len(queries), chunk_q):
        q = queries[i:i+chunk_q].float()-center
        for j in range(0, len(bank), chunk_b):
            d = torch.cdist(q, bank[j:j+chunk_b].float()-center).square()
            v, k = d.min(-1)
            better = v < best_d[i:i+chunk_q]
            best_d[i:i+chunk_q] = torch.where(better, v, best_d[i:i+chunk_q])
            best_i[i:i+chunk_q] = torch.where(better, k+j, best_i[i:i+chunk_q])
    return best_i, best_d


class Baselines:
    """Model-independent references, computed once on a fixed subsample of val frames: the
    nearest-neighbour baseline and the input novelty."""

    def __init__(self, data, gap2, queries=20000, seed=0):
        g = np.random.default_rng(seed+1)
        v = data.val_rows
        self.rows = np.sort(v if len(v) <= queries else g.choice(v, queries, replace=False))
        dev = data.device
        rq, rb = torch.from_numpy(self.rows).to(dev), torch.from_numpy(data.train_rows).to(dev)
        idx, d = nearest_rows(data.z[rq], data.z[rb])
        self.novelty = (d/gap2).cpu().numpy()
        self.nn_err1 = ((data.g1[rb[idx]].float()-data.g1[rq].float()).square().sum(-1)/gap2).cpu().numpy()
        self.bank_size = len(rb)


def _q(x, p):
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if len(x) else None


def _bucket_labels(edges):
    labels, lo = [], 1
    for e in edges:
        labels.append(str(e) if e == lo else f'{lo}-{e}')
        lo = e+1
    return labels+[f'>{edges[-1]}', 'none']


def _bucket(dist, edges):
    """dist >= 1 or -1 (none) -> bucket index (len(edges)+1 = none)."""
    b = np.searchsorted(np.asarray(edges), dist, side='left')
    return np.where(dist < 1, len(edges)+1, b)


@torch.no_grad()
def predict_errors(model, data, rows, gap2, chunk=16384):
    """Per row: g1 error (gap2 units) and the error against the next segment's target (nan if none)."""
    was = model.training
    model.eval()
    e1, en = [], []
    nxt_all = torch.from_numpy(data.next_target).to(data.device)
    for i in range(0, len(rows), chunk):
        r = torch.from_numpy(rows[i:i+chunk]).to(data.device)
        ctx, g1 = data.batch(r)
        p1 = model(ctx)
        e1.append((p1-g1).square().sum(-1)/gap2)
        nxt = nxt_all[r]
        dn = (p1-data.g1[nxt.clamp_min(0)].float()).square().sum(-1)/gap2
        en.append(torch.where(nxt >= 0, dn, torch.full_like(dn, float('nan'))))
    model.train(was)
    cat = lambda x: torch.cat(x).cpu().numpy() if x else np.zeros(0, np.float32)
    return cat(e1), cat(en)


def diagnose(model, data, gap2, base, max_rows=200000, seed=0):
    """Full held-out report (see the module docstring)."""
    rows = data.val_rows
    if len(rows) > max_rows:
        rows = np.sort(np.random.default_rng(seed+2).choice(rows, max_rows, replace=False))
    e1, en = predict_errors(model, data, rows, gap2)
    r = torch.from_numpy(rows).to(data.device)
    hold = ((data.z[r].float()-data.g1[r].float()).square().sum(-1)/gap2).cpu().numpy()
    rep = dict(rows=int(len(rows)), err1_med=_q(e1, 50), err1_p90=_q(e1, 90), err1_mean=float(e1.mean()),
               reached_frac=float((e1 < REACHED).mean()), hold_err1_med=_q(hold, 50))
    flags = data.flags[rows]
    for name, bit in FLAG_BITS.items():
        m = (flags & bit) > 0
        rep[f'err1_{name}_med'] = _q(e1[m], 50)
        rep[f'{name}_frac'] = float(m.mean())
    labels = _bucket_labels(SWITCH_EDGES)
    for key, dist in (('to_switch', data.to_switch[rows]), ('since_switch', data.since_switch[rows])):
        b = _bucket(dist, SWITCH_EDGES)
        rep[f'by_{key}'] = {labels[k]: dict(share=float((b == k).mean()), err1_med=_q(e1[b == k], 50),
                                             err1_mean=float(e1[b == k].mean()), err1_p90=_q(e1[b == k], 90),
                                             **(dict(next_med=_q(en[b == k], 50)) if key == 'to_switch' else {}))
                            for k in range(len(labels)) if (b == k).any()}
    t1 = data.type1[rows]
    rep['by_type1'] = {(TYPES[t] if 0 <= t < len(TYPES) else 'none'): dict(
        share=float((t1 == t).mean()), err1_med=_q(e1[t1 == t], 50), err1_p90=_q(e1[t1 == t], 90))
        for t in np.unique(t1)}
    # Model errors on the baseline subsample (paired with the nearest-neighbour baseline).
    s1, _ = predict_errors(model, data, base.rows, gap2)
    rep.update(nn_err1_med=_q(base.nn_err1, 50), nn_err1_p90=_q(base.nn_err1, 90),
               nn_reached_frac=float((base.nn_err1 < REACHED).mean()), sub_err1_med=_q(s1, 50),
               sub_rows=int(len(base.rows)), nn_bank=int(base.bank_size), novelty_med=_q(base.novelty, 50),
               novelty_p95=_q(base.novelty, 95), novelty_p99=_q(base.novelty, 99))
    edges = np.asarray(NOVELTY_EDGES)
    nb = np.searchsorted(edges, base.novelty, side='right')
    names = [f'<{edges[0]:g}'] + [f'{a:g}-{b:g}' for a, b in zip(edges[:-1], edges[1:])] + [f'>{edges[-1]:g}']
    rep['by_novelty'] = {names[k]: dict(share=float((nb == k).mean()), err1_med=_q(s1[nb == k], 50),
                                        nn_err1_med=_q(base.nn_err1[nb == k], 50))
                         for k in range(len(names)) if (nb == k).any()}
    return rep


def _f(x):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.4f}'


def log_tables(log, rep):
    t = rep['by_to_switch']
    log.info('      g1 error by blocks to switch (median [mean] err1 | next = vs the following target, share): ' +
             ' | '.join(f'{k}: {_f(v["err1_med"])} [{_f(v["err1_mean"])}] next {_f(v.get("next_med"))} '
                        f'({100*v["share"]:.0f}%)' for k, v in t.items()))
    log.info('      g1 error by blocks since switch (median [mean], share): ' +
             ' | '.join(f'{k}: {_f(v["err1_med"])} [{_f(v["err1_mean"])}] ({100*v["share"]:.0f}%)'
                        for k, v in rep['by_since_switch'].items()))
    log.info('      g1 error by type1 (median, p90, share): ' +
             ' | '.join(f'{k} {_f(v["err1_med"])}/{_f(v["err1_p90"])} ({100*v["share"]:.0f}%)'
                        for k, v in rep['by_type1'].items()))
    log.info('      g1 error by flag (median, share): ' +
             ' | '.join(f'{k} {_f(rep[f"err1_{k}_med"])} ({100*rep[f"{k}_frac"]:.0f}%)' for k in FLAG_BITS))
    log.info(f'      g1 error by input novelty (model / nearest-neighbour median, share; novelty median '
             f'{_f(rep["novelty_med"])} p95 {_f(rep["novelty_p95"])} p99 {_f(rep["novelty_p99"])}, '
             f'{rep["sub_rows"]:,} val frames vs {rep["nn_bank"]:,} train frames): ' +
             ' | '.join(f'{k}: {_f(v["err1_med"])} / {_f(v["nn_err1_med"])} ({100*v["share"]:.0f}%)'
                        for k, v in rep['by_novelty'].items()))


def tb_tables(log, step, rep):
    w = getattr(log, 'writers', {}).get('val')
    if w is None:
        return
    for key in ('by_to_switch', 'by_since_switch', 'by_type1', 'by_novelty'):
        for k, v in rep[key].items():
            if v.get('err1_med') is not None:
                w.add_scalar(f'{key[3:]}/{k}', v['err1_med'], step)


# ------------------------------------------------------------------------------------------------ main

@torch.no_grad()
def predict(model, data, rows, chunk=16384):
    """Final latents (B: regressor on the classifier's argmax) and, for B, the predicted classes, on rows."""
    was = model.training
    model.eval()
    goals, classes = [], []
    for i in range(0, len(rows), chunk):
        ctx, _ = data.batch(rows[i:i+chunk])
        if hasattr(model, 'classifier'):
            out = model.predict_all(ctx)
            goals.append(out['goal'])
            classes.append(out['cls'])
        else:
            goals.append(model(ctx))
    model.train(was)
    return torch.cat(goals), (torch.cat(classes) if classes else None)


@torch.no_grad()
def decision_correct(data, rows, goals):
    """Per row: the episode's rule g1 nearest to the predicted latent carries the row's own (type1, box1)."""
    rows_np = rows.cpu().numpy()
    eps = data.episode[rows_np]
    out = torch.zeros(len(rows), dtype=torch.bool, device=goals.device)
    for e in np.unique(eps):
        q = torch.from_numpy(np.flatnonzero(eps == e)).to(goals.device)
        s, n = int(data.ep_start[e]), int(data.ep_len[e])
        j = torch.cdist(goals[q].float(), data.g1[s:s+n].float()).argmin(1)
        out[q] = data.label[s+j] == data.label[rows[q]]
    return out


def report_on(model, data, rows, gap2):
    """loss (gap2 units), decision accuracy all / at switch, and for B class accuracy all / at switch."""
    goals, classes = predict(model, data, rows)
    g1 = data.g1[rows].float()
    err = (goals-g1).square().sum(-1)/gap2
    ok = decision_correct(data, rows, goals)
    sw = torch.from_numpy(data.since_switch[rows.cpu().numpy()] == 1).to(ok.device)
    out = dict(loss=float(err.mean()), dec=float(ok.float().mean()), dec_switch=float(ok[sw].float().mean()) if sw.any() else None)
    if classes is not None:
        c = classes == data.cls_raw[rows]
        out.update(cls=float(c.float().mean()), cls_switch=float(c[sw].float().mean()) if sw.any() else None)
    return out


def _pct(x):
    return 'n/a' if x is None else f'{100*x:.1f}%'


def eval_line(step, steps, tr, va):
    line = (f'val  {step:>{len(str(steps))}d}/{steps} | loss train {tr["loss"]:.4f} val {va["loss"]:.4f} | '
            f'decision train {_pct(tr["dec"])} val {_pct(va["dec"])} | '
            f'at switch train {_pct(tr["dec_switch"])} val {_pct(va["dec_switch"])}')
    if 'cls' in va:
        line += f' | class val {_pct(va["cls"])}, at switch {_pct(va["cls_switch"])}'
    return line


def episode_rows(data, rows, n_episodes, seed):
    """All rows of up to n_episodes episodes drawn from rows (whole episodes: the decision metric needs them)."""
    eps = np.unique(data.episode[rows])
    pick = np.random.default_rng(seed).permutation(eps)[:n_episodes]
    return np.sort(rows[np.isin(data.episode[rows], pick)])


def episode_match(data, pattern):
    """Per row: its episode id starts with pattern/ (e.g. 'd1-a' for the DAgger round-1 folder)."""
    ids = np.array([str(e['id']).startswith(pattern+'/') for e in data.episodes])
    return ids[data.episode]


def batch_sampler(train_rows, match, share, batch, device, gen):
    """() -> (batch,) device rows: uniform over train_rows, or SHARE of the batch from the matching rows."""
    rows = torch.from_numpy(train_rows).to(device)
    if match is None:
        return lambda: rows[torch.randint(len(rows), (batch,), device=device, generator=gen)]
    a = torch.from_numpy(train_rows[match[train_rows]]).to(device)
    b = torch.from_numpy(train_rows[~match[train_rows]]).to(device)
    if not len(a) or not len(b):
        raise SystemExit(f'--oversample needs rows on both sides, got {len(a)} / {len(b)}')
    ka = int(round(share*batch))
    return lambda: torch.cat([a[torch.randint(len(a), (ka,), device=device, generator=gen)],
                              b[torch.randint(len(b), (batch-ka,), device=device, generator=gen)]])


@torch.no_grad()
def regressor_errors(reg, data, rows, gap2, chunk=16384):
    """Per row: ||reg(ctx, true class) - g1||^2 / gap2 (the state agent's case: the class comes from the rule)."""
    was = reg.training
    reg.eval()
    out = []
    for i in range(0, len(rows), chunk):
        r = torch.from_numpy(rows[i:i+chunk]).to(data.device)
        ctx, g1 = data.batch(r)
        out.append(((reg(ctx, data.cls_emit[r])-g1).square().sum(-1)/gap2).float().cpu().numpy())
    reg.train(was)
    return np.concatenate(out) if out else np.zeros(0)


def regressor_report(reg, data, groups, gap2):
    """groups: name -> rows. Returns name -> (mean, median, p90)."""
    out = {}
    for name, rows in groups.items():
        e = regressor_errors(reg, data, rows, gap2)
        out[name] = (float(e.mean()), float(np.median(e)), float(np.percentile(e, 90))) if len(e) else (math.nan,)*3
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, nargs='+', required=True, help='subgoal.pack output folders')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--model', choices=('l2', 'cls'), default='l2',
                   help="'l2' (A) plain regressor; 'cls' (B) decision classifier + class-conditioned regressor")
    p.add_argument('--context', type=int, default=3, help='Input latents (current + C-1 previous blocks)')
    p.add_argument('--first-frame', action='store_true', help="Also feed the episode's first latent z_0")
    p.add_argument('--width', type=int, default=1024)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--fraction', type=float, default=1., help='Train on this share of the training scenes')
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=200)
    p.add_argument('--gap2', type=float, default=GAP2_V2, help='Distance unit for the reports')
    p.add_argument('--nn-queries', type=int, default=20000, help='Val frames for the nearest-neighbour baseline')
    p.add_argument('--eval-rows', type=int, default=200000, help='Val frames for the final diagnostics')
    p.add_argument('--train-eval-episodes', type=int, default=300, help='Train episodes scored at every eval')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--init', type=Path, default=None, help='model-B checkpoint to start from (keeps its normalization)')
    p.add_argument('--regressor-only', action='store_true',
                   help='train only the class-conditioned regressor (model B; the classifier is kept as loaded)')
    p.add_argument('--oversample', nargs=2, metavar=('PATTERN', 'SHARE'), default=None,
                   help='episodes whose id starts with PATTERN/ make SHARE of every training batch')
    return p.parse_args(argv)


def _optimizer(params, args):
    opt = torch.optim.AdamW(params, args.lr, betas=(.9, .95), weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/WARMUP)*.5*(1+math.cos(
        math.pi*min(1., s/args.steps))))
    return opt, sched


def regressor_only(args, data, clf, reg, match, gap2, log, two):
    """Train the class-conditioned regressor alone (teacher-forced class); eval = its error given the true class."""
    from assignment.training.subgoal.subgoal_net import save_two_stage
    device = args.device
    post = (data.flags & 1).astype(bool)
    va, rng = data.val_rows, np.random.default_rng(args.seed)
    tr_eval = np.sort(rng.choice(data.train_rows, min(65536, len(data.train_rows)), replace=False))
    m = match if match is not None else np.zeros(len(data.flags), bool)
    tag = args.oversample[0] if args.oversample else 'new'
    groups = {'train': tr_eval, 'val base': va[~m[va]], 'val base post': va[~m[va] & post[va]],
              f'val {tag}': va[m[va]], f'val {tag} post': va[m[va] & post[va]]}
    groups = {k: v for k, v in groups.items() if len(v)}
    log.info('eval groups (rows): ' + ', '.join(f'{k} {len(v):,}' for k, v in groups.items()) +
             ' | numbers: regressor error given the true class, gap2 mean / median / p90')
    opt, sched = _optimizer(reg.parameters(), args)
    info = dict(args={k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()}, gap2=gap2, model='cls', regressor_only=True,
                data=[str(d) for d in args.data], init=str(args.init) if args.init else None)
    sample = batch_sampler(data.train_rows, match, float(args.oversample[1]) if args.oversample else 0.,
                           args.batch, device, torch.Generator(device).manual_seed(args.seed))
    best, history = None, []

    def evaluate(step):
        nonlocal best
        rep = regressor_report(reg, data, groups, gap2)
        sel = [rep[k][0] for k in rep if k in ('val base', f'val {tag}')]
        key = float(np.mean(sel))
        line = f'val  {step:>{len(str(args.steps))}d}/{args.steps} | ' + ' | '.join(
            f'{k} {v[0]:.4f} / {v[1]:.4f} / {v[2]:.3f}' for k, v in rep.items())
        log._record('val', step, {k.replace(' ', '_'): v[0] for k, v in rep.items()} | dict(select=key))
        if best is None or key < best[0]:          # step 0 (the init) is the first candidate
            best = (key, step)
            save_two_stage(args.out/'best.pt', clf, reg, dict(info, step=step, eval=rep))
            line += ' | best'
        log.info(line)
        history.append(dict(step=step, select=key, **{k: v for k, v in rep.items()}))

    evaluate(0)
    running = []
    for step in range(1, args.steps+1):
        rows = sample()
        ctx, g1 = data.batch(rows)
        l2 = (reg(ctx, data.cls_emit[rows])-g1).square().sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        l2.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(reg.parameters(), 1.))
        opt.step()
        sched.step()
        running.append((float(l2.detach())/gap2, grad))
        if step % args.log_every == 0 or step == args.steps:
            r = np.mean(running, 0)
            running = []
            log.train(step, loss=float(r[0]), lr=sched.get_last_lr()[0], grad=float(r[1]))
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)
            for w in log.writers.values():
                w.flush()
            log.plot()
    save_two_stage(args.out/'final.pt', clf, reg, dict(info, step=args.steps))
    (args.out/'metrics.json').write_text(json.dumps(dict(history=history, info=info), indent=1, default=float))
    log.info(f'best step {best[1]} (best.pt): selection {best[0]:.4f} (mean of the val base / val {tag} means)')
    log.close()
    return best, history


def main(argv=None):
    from dataclasses import replace
    from assignment.training.subgoal.decision import N_CLASSES, NAMES
    from assignment.training.subgoal.subgoal_net import DecisionNet, TwoStage, save_two_stage
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    init = None
    if args.init is not None:
        from assignment.training.subgoal.subgoal_net import load_subgoal_net
        init, _ = load_subgoal_net(args.init, args.device)
        if not hasattr(init, 'regressor'):
            raise SystemExit(f'--init {args.init}: need a model-B (two-stage) checkpoint')
        c = init.regressor.cfg
        args.model, args.context, args.first_frame, args.width, args.depth = 'cls', c.context, c.first_frame, c.width, c.depth
    if args.regressor_only and args.model != 'cls':
        raise SystemExit('--regressor-only needs --model cls (or --init a model-B checkpoint)')
    device, gap2, two = args.device, args.gap2, args.model == 'cls'
    log = TrainLogger(args.out, args.steps)
    log.info('train_subgoal ' + ' '.join(f'--{k.replace("_", "-")} ' + (' '.join(map(str, v)) if isinstance(v, list) else str(v))
                                         for k, v in vars(args).items() if v not in (None, [], False)))
    data = Data(args.data, args.context, device, args.fraction, args.seed, first_frame=args.first_frame, classes=two)
    counts = np.bincount(data.source[data.train_rows], minlength=len(args.data))
    for i, (path, part) in enumerate(zip(args.data, data.parts)):
        extra = f', rule bands {part.get("rule_bands")}'
        if part.get('gap2') and abs(float(part['gap2'])-gap2) > 1e-3*gap2:
            extra += f', its own gap2 {float(part["gap2"]):.2f} (reports use {gap2:.2f})'
        if part['skipped_nonfinite']:
            extra += f', {part["skipped_nonfinite"]:,} frames with non-finite g1 skipped'
        log.info(f'data {i}: {path} ({len(part["episodes"]):,} episodes, {counts[i]:,} train frames{extra})')
    if not len(data.train_rows) or not len(data.val_rows):
        raise SystemExit(f'need train and val frames, got {len(data.train_rows)} / {len(data.val_rows)}')
    log.info(f'train frames {len(data.train_rows):,} ({data.train_scenes} of {data.all_train_scenes} scenes, '
             f'fraction {args.fraction:g}) | val frames {len(data.val_rows):,} ({data.val_scenes} scenes) | '
             f'gap2 {gap2:.2f}')
    cfg = SubgoalNetConfig(latent_dim=data.z.shape[1], context=args.context, width=args.width, depth=args.depth,
                           first_frame=args.first_frame, n_classes=N_CLASSES if two else 0)
    if init is not None:
        cfg = init.regressor.cfg
        reg, clf = init.regressor.train(), init.classifier.train()
        log.info(f'init from {args.init} (its latent normalization kept)')
    else:
        reg = SubgoalNet(cfg).to(device)
        reg.set_normalization(data.mean, data.std)
        clf = None
    if two and clf is None:
        clf = DecisionNet(cfg).to(device)
        clf.set_normalization(data.mean, data.std)
    if two:
        target = 'the rules\' state-only decision' if data.raw_targets else 'the emitted decision (no type1_raw in the data)'
        log.info(f'model B: classifier over {N_CLASSES} decision classes ({target}) + class-conditioned regressor')
    model = TwoStage(clf, reg) if two else reg
    log.info(f'model {"B (cls)" if two else "A (l2)"}: inputs {cfg.inputs} latents (z_0: {args.first_frame}), width '
             f'{cfg.width}, depth {cfg.depth}, {sum(p.numel() for p in model.parameters())/1e6:.1f} M parameters')
    match = None
    if args.oversample:
        match = episode_match(data, args.oversample[0])
        log.info(f'oversample {args.oversample[0]}: {match[data.train_rows].sum():,} of {len(data.train_rows):,} train '
                 f'frames make {float(args.oversample[1]):.0%} of every batch; val {match[data.val_rows].sum():,} of '
                 f'{len(data.val_rows):,}')
    if args.regressor_only:
        return regressor_only(args, data, clf, reg, match, gap2, log, two)
    # fixed evaluation rows: every val frame, and whole train episodes
    dev = lambda r: torch.from_numpy(r).to(device)
    va_rows, tr_rows = dev(data.val_rows), dev(episode_rows(data, data.train_rows, args.train_eval_episodes, args.seed))
    # baselines, once: hold (g1_hat = z_t) and nearest neighbour (g1 of the nearest training frame)
    base = Baselines(data, gap2, args.nn_queries, args.seed)
    q = dev(base.rows)
    hold_ok = decision_correct(data, va_rows, data.z[va_rows].float())
    nn_goal = data.g1[dev(data.train_rows)[dev(nearest_rows(data.z[q], data.z[dev(data.train_rows)])[0].cpu().numpy())]]
    nn_ok = decision_correct(data, q, nn_goal)
    sw_va = torch.from_numpy(data.since_switch[data.val_rows] == 1).to(device)
    sw_q = torch.from_numpy(data.since_switch[base.rows] == 1).to(device)
    log.info(f'baselines on val: hold (g1_hat = z_t) decision {_pct(float(hold_ok.float().mean()))}, at switch '
             f'{_pct(float(hold_ok[sw_va].float().mean()))} | nearest neighbour ({len(base.rows):,} frames) decision '
             f'{_pct(float(nn_ok.float().mean()))}, at switch {_pct(float(nn_ok[sw_q].float().mean()))}')
    opts = [_optimizer(reg.parameters(), args)] + ([_optimizer(clf.parameters(), args)] if two else [])
    info = dict(args={k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                      for k, v in vars(args).items()},
                gap2=gap2, types=list(TYPES), encoder=data.encoder, world_model=data.encoder, model=args.model,
                classes=list(NAMES) if two else None, rule_bands=[p.get('rule_bands') for p in data.parts],
                data=[str(d) for d in args.data], train_frames=int(len(data.train_rows)),
                val_frames=int(len(data.val_rows)), train_scenes=int(data.train_scenes),
                val_scenes=int(data.val_scenes))

    def save(path, step, rep):
        meta = dict(info, step=step, eval=rep)
        if two:
            save_two_stage(path, clf, reg, meta)
        else:
            save_subgoal_net(path, reg, meta)

    gen = torch.Generator(device).manual_seed(args.seed)
    train_rows = torch.from_numpy(data.train_rows).to(device)
    best_key, best_step, best_state, best_eval = None, 0, None, None
    running = []
    for step in range(1, args.steps+1):
        rows = train_rows[torch.randint(len(train_rows), (args.batch,), device=device, generator=gen)]
        ctx, g1 = data.batch(rows)
        l2 = (reg(ctx, data.cls_emit[rows] if two else None)-g1).square().sum(-1).mean()
        terms = dict(loss=float(l2)/gap2)
        opt, sched = opts[0]
        opt.zero_grad(set_to_none=True)
        l2.backward()
        terms['grad'] = float(torch.nn.utils.clip_grad_norm_(reg.parameters(), 1.))
        opt.step()
        sched.step()
        if two:
            ce = torch.nn.functional.cross_entropy(clf(ctx), data.cls_raw[rows])
            opt, sched = opts[1]
            opt.zero_grad(set_to_none=True)
            ce.backward()
            torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.)
            opt.step()
            sched.step()
            terms['ce'] = float(ce)
        running.append(terms)
        if step % args.log_every == 0 or step == args.steps:
            mean = {k: float(np.mean([r[k] for r in running])) for k in running[0]}
            running = []
            log.train(step, loss=mean.pop('loss'), lr=opts[0][1].get_last_lr()[0], **mean)
        if step % args.eval_every == 0 or step == args.steps:
            tr, va = report_on(model, data, tr_rows, gap2), report_on(model, data, va_rows, gap2)
            log._record('val', step, {f'{k}_val': v for k, v in va.items()} | {f'{k}_train': v for k, v in tr.items()})
            key = (va['dec_switch'] if va['dec_switch'] is not None else va['dec'], -va['loss'])
            line = eval_line(step, args.steps, tr, va)
            if best_key is None or key > best_key:
                best_key, best_step, best_eval = key, step, dict(train=tr, val=va)
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                save(args.out/'best.pt', step, best_eval)
                line += ' | best'
            log.info(line)
            for w in log.writers.values():
                w.flush()
            log.plot()
    final_eval = dict(train=tr, val=va)
    save(args.out/'final.pt', step, final_eval)
    final_report = dict(diagnose(model, data, gap2, base, args.eval_rows, args.seed), step=step, **final_eval)
    model.load_state_dict(best_state)
    best_report = dict(diagnose(model, data, gap2, base, args.eval_rows, args.seed), step=best_step, **best_eval)
    (args.out/'metrics.json').write_text(json.dumps(dict(best=best_report, final=final_report, info=info), indent=1,
                                                    default=float))
    b = best_eval['val']
    log.info(f'best step {best_step} (best.pt): val decision {_pct(b["dec"])}, at switch {_pct(b["dec_switch"])}, '
             f'loss {b["loss"]:.4f}' + (f', class {_pct(b["cls"])}, at switch {_pct(b["cls_switch"])}' if two else '') +
             f'; final step {step} (final.pt): val decision {_pct(va["dec"])}, at switch {_pct(va["dec_switch"])}')
    log.info('error tables (by blocks to / since a switch, by type, by input novelty): metrics.json')
    log.close()
    return best_report, final_report


if __name__ == '__main__':
    main()

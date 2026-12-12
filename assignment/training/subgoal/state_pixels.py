"""Pixel-input counterpart of the latent state probes (state_probes.py).

Same targets, same normalisation and the same per-quantity losses as the latent probes, so their val losses
compare directly. The input differs only where the question is: the latent probes read z_0, z_t, z_t-1, z_t-2;
this model reads the pixels of frame t and of the episode's first frame (box identity: box b starts in slot b),
plus z_t-1, z_t-2 for motion.

Model: the smwm-c3 ViT-Tiny (patch 8, all 512 patch tokens + CLS), fine-tuned; the first frame goes through the
same weights without gradient. A 2-layer transformer decoder with 5 queries (one per box, one global) reads the
tokens of both frames and two context tokens; each quantity has its own linear head and its own loss (box
quantities from the box queries, wrist / tower top / settled from the global query). One shared backbone instead
of one network per quantity: 21 fine-tunes would take ~10 h.

  python -m assignment.training.subgoal.state_pixels train --data dataset/subgoal/c2 --out checkpoints/probe/state-pix-c2
  python -m assignment.training.subgoal.state_pixels predict --data dataset/subgoal/c2 --out checkpoints/probe/state-pix-c2

DAgger fine-tune: --init a best.pt, --norm-source PATTERN (target and latent normalisation from the train
rows of episodes whose id starts with PATTERN/, i.e. the init model's own), --oversample PATTERN SHARE (those
episodes make SHARE of every batch). Val is scored on two groups (the oversampled episodes and the rest), each with
its own total, and at step 0 before any update; best.pt = the lowest mean of the two totals. best.pt stores the
normalisation, so predict and state_deploy export use it.
  python -m assignment.training.subgoal.state_pixels train --data dataset/subgoal/c2d1 --out checkpoints/probe/state-pix-c2d1 \
      --init checkpoints/probe/state-pix-c2-rel/best.pt --norm-source c2-a --oversample d1-a 0.5 --steps 6000
"""
import argparse
import copy
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from assignment.training.subgoal import state_probes as sp

ENCODER = 'checkpoints/stack-baseline/smwm-c3.pt'
GLOBAL = ('wrist', 'settled', 'tower_top', 'target_xy')


class Frames(torch.utils.data.Dataset):
    def __init__(self, data_path, rows, frame_of, first):
        self.path, self.rows, self.frame_of, self.first = Path(data_path), rows, frame_of, first
        self.mm = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mm is None:
            n = int(self.frame_of.max())+1
            self.mm = np.memmap(self.path/sp.FRAMES, np.uint8, 'r', shape=(n, 128, 256, 3))
        r = self.rows[i]
        return (torch.from_numpy(np.array(self.mm[self.frame_of[r]])), torch.from_numpy(np.array(self.mm[self.frame_of[self.first[r]]])),
                int(r))


class PixelStateNet(nn.Module):
    def __init__(self, specs, encoder=ENCODER, dim=192, encoder_config=None):
        """encoder: world-model checkpoint whose ViT is fine-tuned. encoder_config (a JEPAConfig dict) builds the
        same architecture without that file, for a state_dict loaded right after (deployment)."""
        super().__init__()
        from assignment.training.training.jepa import JEPAConfig, StackJEPA, load_model
        jepa = load_model(encoder, 'cpu')[0] if encoder_config is None else StackJEPA(JEPAConfig(**encoder_config))
        self.vit = copy.deepcopy(jepa.encoder)
        self.register_buffer('pixel_mean', jepa.pixel_mean.clone())
        self.register_buffer('pixel_std', jepa.pixel_std.clone())
        self.kind = nn.Parameter(torch.zeros(3, dim))
        nn.init.trunc_normal_(self.kind, std=.02)
        self.ctx = nn.Linear(2*192, 2*dim)
        self.queries = nn.Parameter(torch.randn(5, dim)*.02)
        layer = nn.TransformerDecoderLayer(dim, 4, 4*dim, dropout=.1, batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, 2)
        self.norm = nn.LayerNorm(dim)
        self.specs = specs                     # name -> (kind, k, per_box)
        self.heads = nn.ModuleDict({n: nn.Linear(dim, self._out(*s)) for n, s in specs.items()})

    @staticmethod
    def _out(kind, k, per_box):
        per = (k//4 if per_box else k)
        return per*3 if kind == 'cls3' else per

    def tokens(self, frames):
        v = self.vit
        x = frames.permute(0, 3, 1, 2).float()/255
        x = (x-self.pixel_mean)/self.pixel_std
        x = v.embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([v.cls.expand(len(x), -1, -1), x], 1)+v.pos
        for block in v.blocks:
            x = block(x)
        return v.norm(x)

    def forward(self, frame_t, frame_0, ctx):
        tt = self.tokens(frame_t)+self.kind[0]
        with torch.no_grad():
            t0 = self.tokens(frame_0)
        t0 = t0+self.kind[1]
        c = self.ctx(ctx).view(len(ctx), 2, -1)+self.kind[2]
        q = self.decoder(self.queries.expand(len(tt), -1, -1), torch.cat([tt, t0, c], 1))
        q = self.norm(q)
        out = {}
        for n, (kind, k, per_box) in self.specs.items():
            h = self.heads[n]
            if per_box:
                y = h(q[:, :4])                               # (B, 4, per)
                out[n] = y if kind == 'cls3' else y.reshape(len(y), -1)
            else:
                out[n] = h(q[:, 4])
        return out


def episode_match(data, pattern):
    """Per row of a state_probes.Data: its episode id starts with pattern/ (None: all rows)."""
    n = data.n
    if not pattern:
        return np.ones(n, bool)
    idx = __import__('json').loads((Path(data.path)/'index.json').read_text())
    out = np.zeros(n, bool)
    for e in idx['episodes']:
        if str(e.get('id', '')).startswith(pattern+'/'):
            out[int(e['start']):int(e['start'])+int(e['length'])] = True
    return out


def _targets(data, rows_mask=None, norm=None):
    """Per probe: (y normalised (N, K), mask (N, K), mu, sd, kind, transform) with the latent probes' normalisation.
    rows_mask: rows whose train part sets mu / sd (default all); norm: stored {name: dict(mu, sd)} to reuse."""
    out = {}
    sel = ~data.val if rows_mask is None else ~data.val & rows_mask
    for name, (key, kind, mode, transform) in sp.PROBES.items():
        y, m = sp.targets(data, key)
        y = sp.forward_t(y, transform) if kind == 'reg' else y
        k = y.shape[1]
        tr = np.flatnonzero(sel & m.any(1))
        if norm is not None:
            mu, sd = np.asarray(norm[name]['mu'], np.float32), np.asarray(norm[name]['sd'], np.float32)
        elif kind == 'reg':
            mu = np.array([y[tr][m[tr][:, j], j].mean() for j in range(k)], np.float32)
            sd = np.array([y[tr][m[tr][:, j], j].std()+1e-6 for j in range(k)], np.float32)
        else:
            mu, sd = np.zeros(k, np.float32), np.ones(k, np.float32)
        out[name] = (np.where(m, (y-mu)/sd, 0).astype(np.float32), m, mu, sd, kind, transform)
    return out


def _loss(kind, pred, y, m):
    if kind == 'reg':
        l = (pred-y)**2
    elif kind == 'bin':
        l = F.binary_cross_entropy_with_logits(pred, y, reduction='none')
    else:
        l = F.cross_entropy(pred.transpose(1, 2), y.long(), reduction='none')
    return (l*m).sum()/m.sum().clamp(min=1)


def _setup(args, device, ck=None):
    """ck: a checkpoint whose stored normalisation (norm, z_norm) is reused; else from --norm-source rows."""
    data = sp.Data(args.data)
    rows = np.load(args.data/sp.FRAME_ROWS)
    frame_of = np.full(data.n, -1, np.int64)
    frame_of[rows] = np.arange(len(rows))
    assert (frame_of[data.first[rows]] >= 0).all(), 'first frames must be rendered'
    src = episode_match(data, getattr(args, 'norm_source', None))
    T = _targets(data, src, ck.get('norm') if ck else None)
    specs = {n: (T[n][4], T[n][0].shape[1], n not in GLOBAL) for n in T}
    zz = np.asarray(data.z, np.float32)
    if ck and 'z_norm' in ck:
        mu, sd = (np.asarray(v, np.float32) for v in ck['z_norm'])
    else:
        mu, sd = zz[~data.val & src].mean(0), zz[~data.val & src].std(0)+1e-6
    data.z_norm = (mu, sd)
    zt = torch.from_numpy(((zz-mu)/sd).astype(np.float16)).to(device)
    prev = torch.from_numpy(np.stack([data.prev1, data.prev2], 1)).to(device)
    Y = {n: (torch.from_numpy(t[0]).to(device), torch.from_numpy(t[1]).to(device)) for n, t in T.items()}
    return data, rows, frame_of, T, specs, zt, prev, Y


def _ctx(zt, prev, r):
    return zt[prev[r]].reshape(len(r), -1).float()


def _batches(loader):
    while True:
        yield from loader


def cmd_train(args):
    from assignment.training.trainlog import TrainLogger
    device = 'cuda'
    torch.manual_seed(0)
    data, rows, frame_of, T, specs, zt, prev, Y = _setup(args, device)
    norm = {n: dict(mu=t[2], sd=t[3]) for n, t in T.items()}
    tr_rows = rows[~data.val[rows]]
    va_rows = rows[data.val[rows]]
    rng = np.random.default_rng(0)
    over = episode_match(data, args.oversample[0]) if args.oversample else None
    if over is None:
        groups = {'val': np.sort(rng.choice(va_rows, min(args.val_rows, len(va_rows)), replace=False))}
    else:
        groups = {}
        for name, m in (('val base', ~over[va_rows]), (f'val {args.oversample[0]}', over[va_rows])):
            g = va_rows[m]
            groups[name] = np.sort(rng.choice(g, min(args.val_rows//2, len(g)), replace=False))
    net = PixelStateNet(specs).to(device)
    if args.init:
        ck0 = torch.load(args.init, map_location=device, weights_only=False)
        net.load_state_dict(ck0['state_dict'])
    backbone = list(net.vit.parameters())
    ids = {id(p) for p in backbone}
    rest = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([dict(params=backbone, lr=args.lr_backbone), dict(params=rest, lr=args.lr)], weight_decay=.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr_backbone, args.lr], total_steps=args.steps, pct_start=.04)
    if over is None:
        sampler = torch.utils.data.RandomSampler(tr_rows, replacement=True, num_samples=args.steps*args.batch)
    else:
        share, a = float(args.oversample[1]), over[tr_rows]
        w = np.where(a, share/max(1, a.sum()), (1-share)/max(1, (~a).sum()))
        sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), args.steps*args.batch, replacement=True)
    loader = torch.utils.data.DataLoader(Frames(args.data, tr_rows, frame_of, data.first), batch_size=args.batch,
                                         sampler=sampler, num_workers=args.workers, pin_memory=True,
                                         persistent_workers=True, prefetch_factor=4)
    vloaders = {k: torch.utils.data.DataLoader(Frames(args.data, g, frame_of, data.first), batch_size=128,
                                               num_workers=args.workers, pin_memory=True) for k, g in groups.items()}
    log = TrainLogger(args.out, args.steps)
    log.info(f'pixel state net: {sum(p.numel() for p in net.parameters())/1e6:.1f} M parameters, '
             f'train frames {len(tr_rows):,} (every rendered train frame) | val eval rows ' +
             ', '.join(f'{k} {len(g):,}' for k, g in groups.items()) + f' | batch {args.batch}, {args.steps} steps' +
             (f' | init {args.init}' if args.init else '') +
             (f' | oversample {args.oversample[0]} to {float(args.oversample[1]):.0%} of {int(over[tr_rows].sum()):,} '
              f'frames' if over is not None else '') +
             (f' | normalisation from {args.norm_source} train rows' if args.norm_source else ''))

    def evaluate(step):
        net.eval()
        per = {}
        with torch.no_grad():
            for g, vl_ in vloaders.items():
                tot, cnt = {n: 0. for n in specs}, 0
                for ft, f0, r in vl_:
                    r = r.to(device)
                    with torch.autocast('cuda', torch.bfloat16):
                        out = net(ft.to(device), f0.to(device), _ctx(zt, prev, r))
                    for n in specs:
                        tot[n] += float(_loss(specs[n][0], out[n].float(), Y[n][0][r], Y[n][1][r]))*len(r)
                    cnt += len(r)
                per[g] = {n: v/max(cnt, 1) for n, v in tot.items()}
        totals = {g: sum(v.values()) for g, v in per.items()}
        net.train()
        return float(np.mean(list(totals.values()))), totals, per

    def show(step, sel, totals, per, mark=''):
        log._record('val', step, dict(loss=sel, **{k.replace(' ', '_'): v for k, v in totals.items()}))
        log.info(f'val  {step}/{args.steps} | selection {sel:.4f} | ' +
                 ' | '.join(f'{g} {v:.4f}' for g, v in totals.items()) + mark)
        if len(per) > 1:
            names = list(per)
            log.info('  per quantity (' + ' / '.join(names) + '): ' +
                     ', '.join(f'{n} ' + '/'.join(f'{per[g][n]:.3f}' for g in names) for n in specs))

    best, it = math.inf, _batches(loader)

    def keep(step, total, per):
        torch.save(dict(specs=specs, state_dict=net.state_dict(), step=step, val=per, norm=norm,
                        z_norm=data.z_norm, init=str(args.init) if args.init else None), args.out/'best.pt')

    if args.init:                  # the init model is the first candidate: a fine-tune must beat it
        total, totals, per = evaluate(0)
        best = total
        keep(0, total, per)
        show(0, total, totals, per, ' | init, before any update (best so far)')
    for step in range(1, args.steps+1):
        net.train()
        ft, f0, r = next(it)
        r = r.to(device)
        with torch.autocast('cuda', torch.bfloat16):
            out = net(ft.to(device, non_blocking=True), f0.to(device, non_blocking=True), _ctx(zt, prev, r))
        losses = {n: _loss(specs[n][0], out[n].float(), Y[n][0][r], Y[n][1][r]) for n in specs}
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if step % 100 == 0:
            log.train(step, loss=float(loss), lr=sched.get_last_lr()[0])
        if step % args.eval_every == 0 or step == args.steps:
            total, totals, per = evaluate(step)
            mark = ''
            if total < best:
                best, mark = total, ' | best'
                keep(step, total, per)
            show(step, total, totals, per, mark)
            for w in log.writers.values():
                w.flush()
            log.plot()
    log.info(f'best val loss (sum over quantities) {best:.4f}')
    log.close()


def cmd_predict(args):
    """Predictions on every rendered val row, in the latent probes' output format (state_probes.predict), saved as
    pred.npz with zeros on other rows; plus per-quantity val loss on all val rows (comparable to the probes)."""
    device = 'cuda'
    ck = torch.load(args.out/'best.pt', map_location=device, weights_only=False)
    data, rows, frame_of, T, specs, zt, prev, Y = _setup(args, device, ck)
    net = PixelStateNet(specs).to(device)
    net.load_state_dict(ck['state_dict'])
    net.eval()
    va_rows = rows[data.val[rows]]
    loader = torch.utils.data.DataLoader(Frames(args.data, va_rows, frame_of, data.first), batch_size=128,
                                         num_workers=args.workers, pin_memory=True)
    raw = {n: np.zeros((data.n, T[n][0].shape[1]*(3 if specs[n][0] == 'cls3' else 1)), np.float32) for n in specs}
    tot, cnt = {n: 0. for n in specs}, 0
    with torch.no_grad():
        for ft, f0, r in loader:
            r = r.to(device)
            with torch.autocast('cuda', torch.bfloat16):
                out = net(ft.to(device), f0.to(device), _ctx(zt, prev, r))
            rn = r.cpu().numpy()
            for n in specs:
                o = out[n].float()
                tot[n] += float(_loss(specs[n][0], o, Y[n][0][r], Y[n][1][r]))*len(r)
                raw[n][rn] = o.reshape(len(o), -1).cpu().numpy()
            cnt += len(r)
    pred = {}
    for n, (y, m, mu, sd, kind, transform) in T.items():
        p = raw[n]
        if kind == 'reg':
            o = sp.inverse_t(p*sd+mu, transform)
        elif kind == 'bin':
            o = 1/(1+np.exp(-np.clip(p, -50, 50)))
        else:
            o = p.reshape(len(p), -1, 3).argmax(-1)
        o = o.reshape(len(o), 4, 3) if n == 'box_pos' else (o[:, 0] if o.shape[1] == 1 else o)
        pred[n] = o
    np.savez(args.out/'pred.npz', **pred)
    vl = {n: v/cnt for n, v in tot.items()}
    (args.out/'val_loss.json').write_text(__import__('json').dumps(vl, indent=1))
    print('val loss per quantity (all val rows):', ', '.join(f'{n} {v:.4f}' for n, v in vl.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for c in ('train', 'predict'):
        a = sub.add_parser(c)
        a.add_argument('--data', type=Path, required=True)
        a.add_argument('--out', type=Path, required=True)
        a.add_argument('--workers', type=int, default=6)
        if c == 'train':
            a.add_argument('--steps', type=int, default=12000)
            a.add_argument('--batch', type=int, default=64)
            a.add_argument('--lr', type=float, default=5e-4)
            a.add_argument('--lr-backbone', type=float, default=1e-4)
            a.add_argument('--eval-every', type=int, default=2000)
            a.add_argument('--val-rows', type=int, default=8192)
            a.add_argument('--init', type=Path, default=None, help='best.pt to start from')
            a.add_argument('--norm-source', default=None,
                           help="normalisation from the train rows of episodes whose id starts with this/ (e.g. c2-a)")
            a.add_argument('--oversample', nargs=2, metavar=('PATTERN', 'SHARE'), default=None,
                           help='episodes whose id starts with PATTERN/ make SHARE of every batch')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dict(train=cmd_train, predict=cmd_predict)[args.cmd](args)


if __name__ == '__main__':
    main()

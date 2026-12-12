"""Offline decision accuracy of the state bundles before and after the DAgger round (report, Experiment B).

  python scripts/dagger_offline.py --lab ../cis6280-final-project      # writes results/dagger_offline.json

On the held-out scenes of the combined data (oracle rollouts C2 + the agent's own rollouts D1, every val frame
rendered), the relative-form rule is replayed sequentially per episode on each bundle's estimates and on the true
state, and the decisions are compared, split by data source and by the first-failure flag. Latent probes use their
own stored normalisation, as at deployment. Inputs in --lab:
  dataset/subgoal/c2d1                                   packed C2 + D1 with state labels and rendered frames
  checkpoints/state/s1.pt, s2.pt                         the bundles before / after the round (state_deploy export)
  checkpoints/probe/state-pix-c2-rel-on-c2d1/pred.npz    s1's pixel model on c2d1 (state_pixels predict, its best.pt
                                                         with the stored normalisation of s1.pt)
  checkpoints/probe/state-pix-c2d1/pred.npz              s2's pixel model on c2d1 (state_pixels predict)
  checkpoints/probe/state-c2d1/<quantity>/probe.pt       the round's large latent probes (variant s2s1map: s2 with
                                                         s1's per-quantity choice of input)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from assignment.training.subgoal import state_deploy as sd  # noqa: E402
from assignment.training.subgoal import state_pixels as px  # noqa: E402
from assignment.training.subgoal import state_probes as sp  # noqa: E402


def latent_pred(data, ck, rows, z, device):
    mode, kind = ck['mode'], ck['kind']
    net = sp.make_mlp({'0': 1, 't3': 3, '0t3': 4}[mode]*192, ck['k']*3 if kind == 'cls3' else ck['k'],
                      ck.get('width', 512), ck.get('depth', 2)).to(device)
    net.load_state_dict(ck['state_dict'])
    net.eval()
    m, s = torch.tensor(ck['z_mean'], device=device), torch.tensor(ck['z_std'], device=device)
    idx = {k: torch.from_numpy(getattr(data, k)).to(device) for k in ('first', 'prev1', 'prev2')}
    outs = []
    with torch.no_grad():
        for a in range(0, len(rows), 16384):
            r = torch.from_numpy(rows[a:a+16384]).to(device)
            parts = {'0': [idx['first'][r]], 't3': [r, idx['prev1'][r], idx['prev2'][r]],
                     '0t3': [idx['first'][r], r, idx['prev1'][r], idx['prev2'][r]]}[mode]
            x = torch.cat([((z[i]-m)/s).half().float() for i in parts], -1)
            outs.append(net(x).float().cpu().numpy())
    o = sd.StateEstimator._finish(ck['name'], kind, np.concatenate(outs), ck['mu'], ck['sd'], ck['transform'])
    full = np.zeros((data.n,)+o.shape[1:], o.dtype)
    full[rows] = o
    return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lab', type=Path, required=True)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    lab = args.lab
    D = lab/'dataset/subgoal/c2d1'
    data = sp.Data(D)
    z = torch.from_numpy(np.asarray(data.z, np.float32)).to(args.device)
    rendered = np.load(D/sp.FRAME_ROWS)
    rows = np.sort(rendered[data.val[rendered]])

    def pixels(folder):
        with np.load(lab/'checkpoints/probe'/folder/'pred.npz') as f:
            return {k: f[k] for k in f.files}

    def source(bundle, pix):
        return {n: (pix[n] if u == 'pixel' else latent_pred(data, bundle['latent'][n], rows, z, args.device))
                for n, u in bundle['use'].items()}

    b1, b2 = (torch.load(lab/f'checkpoints/state/{n}.pt', map_location='cpu', weights_only=False) for n in ('s1', 's2'))
    p2 = pixels('state-pix-c2d1')
    variants = {'s1': source(b1, pixels('state-pix-c2-rel-on-c2d1')), 's2': source(b2, p2)}
    # s2 with s1's choice of input per quantity: the round's probes for the quantities s1 read from latents
    moved = [n for n, u in b1['use'].items() if u == 'latent' and b2['use'][n] == 'pixel']
    alt = dict(b2, use={n: ('latent' if n in moved else u) for n, u in b2['use'].items()},
               latent=dict(b2['latent'], **{n: torch.load(lab/'checkpoints/probe/state-c2d1'/n/'probe.pt',
                                                          map_location='cpu', weights_only=False) for n in moved}))
    variants['s2s1map'] = source(alt, p2)
    scenes = sp._scenes(D, data, rows)
    truth = sp.rel_replay(data, rows, sp.rel_sources(data, None, True), scenes, sequential=True)
    d1 = px.episode_match(data, 'd1-a')[rows]
    post = (np.load(D/'flags.npy')[rows] & 1).astype(bool)
    grasp = np.isin(truth[:, 0], [0, 1, 2])
    out = dict(rows=int(len(rows)), c2_rows=int((~d1).sum()), d1_rows=int(d1.sum()))
    for name, P in variants.items():
        dec = sp.rel_replay(data, rows, sp.rel_sources(data, P, False), scenes, sequential=True)
        ok = (dec == truth).all(1)
        wrong = grasp & (dec[:, 1] != truth[:, 1])
        for src, ms in (('c2', ~d1), ('d1', d1)):
            for ph, mp in (('pre', ~post), ('post', post)):
                m = ms & mp
                out[f'{name}_{src}_{ph}_agree'] = float(ok[m].mean())
                out[f'{name}_{src}_{ph}_wrongbox'] = float(wrong[m].sum()/max(1, (grasp & m).sum()))
    path = ROOT/'results/dagger_offline.json'
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

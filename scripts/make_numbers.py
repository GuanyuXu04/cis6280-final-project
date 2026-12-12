"""Every number and figure in the report, computed from the run JSONs.

  python scripts/make_numbers.py [--lab ../cis6280-final-project] [--report DIR]
--lab: development checkout whose planning_eval/<run>/report.json are slimmed into results/dev/<run>.json first (only
the per-episode fields used here). Then: DIR/numbers.tex (LaTeX macros) and DIR/fig/*.pdf (DIR: the report's LaTeX
folder, default report/, which is not part of this repository).
Official runs: results/val/*.json and results/baseline-planner/*.json (course evaluator, one JSON per seed);
the course's own baseline JSONs (if downloaded) in results/course/. Failure analysis: results/analysis.json
(scripts/analyze_runs.py) and results/dagger_offline.json (scripts/dagger_offline.py)."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT/'results/dev'
FIELDS = ('scene_seed', 'sample_seed', 'max_placed', 'final_count', 'success', 'agent_s', 'event_counts')
DEV_RUNS = {
    # key: (run, what)
    'courseA': ('e9-goal-fwd-c16-300', 'course policy, goal-fwd planner, every-80'),
    'courseB': ('e9-goal-fwd-c16-300-repro', 'replicate'),
    'pgoalA': ('gfwd-pgoal-cond-900', 'p-goal, goal-fwd, every-80'),
    'pgoalB': ('gfwd-pgoal-cond-900-repro', 'replicate'),
    'pgoalCone': ('gfwd-pgoal-cond-c1-100', 'p-goal, every-80, 1 candidate (no ranking), 100 episodes'),
    'pgoalFail': ('gfwd-pgoal-fail-cond-900', 'p-goal-fail'),
    'pgoalFailClean': ('gfwd-pgoal-fail-clean-cond-900', 'p-goal-fail-clean'),
    'kfvtwo': ('kf-v2-min-900', 'course policy, keyframe generator v2'),
    'stateVec': ('state-s2c-900', 'final agent, batched evaluator, rule labels logged'),
    'stateOne': ('state-s1c-900', 'final agent before the DAgger round'),
    'stateCone': ('state-s2c-c1-900', 'final agent, 1 candidate (no ranking)'),
    'oracleVtwo': ('rule2-oracle-900', 'rule oracle v2 (privileged)'),
    'oracle': ('rule-v31-oracle-900', 'rule oracle v3.1 (privileged)'),
    'tEvery': ('gfwd-pgoal-tune-100', 'tuning: every-80'),
    'tGzero': ('subgoal-g0-tune-100', 'tuning: G0'),
    'tGtwoA': ('subgoal-g2a-tune-100', 'tuning: G2-A'),
    'tGtwoB': ('subgoal-g2b-tune-100', 'tuning: G2-B'),
    'tEthree': ('state-s1-tune-100', 'tuning: state route, no guard'),
    'tEthreeB': ('state-s1b-tune-100', 'tuning: + closure 0.95 + confirm 2'),
    'tEthreeC': ('state-s1c-tune-100', 'tuning: + confirm 2'),
    'tEfour': ('state-s2c-tune-100', 'tuning: + DAgger round (final)'),
    'tOracle': ('rule4-tune-100-v31', 'tuning: rule oracle v3.1'),
}


def slim(lab):
    DEV.mkdir(parents=True, exist_ok=True)
    for key, (run, what) in DEV_RUNS.items():
        p = Path(lab)/'planning_eval'/run/'report.json'
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if r.get('status') != 'complete':
            print(f'skip {run}: {r.get("status")}')
            continue
        local = lambda v: str(v).split('cis6280-final-project/')[-1] if isinstance(v, str) else v  # noqa: E731
        r['config'] = {k: local(v) for k, v in (r.get('config') or {}).items()}     # no absolute local paths
        out = dict(run=run, what=what, evaluator='assignment/training/planning/evaluate.py (batched)',
                   commit=r.get('commit') or r.get('code'), kind=r.get('kind'),
                   **{k: local(r.get(k)) for k in ('policy', 'world_model', 'goals', 'generator', 'subgoal_net',
                                                   'state_bundle')},
                   config=r.get('config'), task=r.get('task'), seeds=r.get('seeds'),
                   rule_bands=r.get('rule_bands'), rule_labels=r.get('rule_labels'),
                   episodes=[{k: e.get(k) for k in FIELDS} for e in r['episodes']])
        (DEV/f'{run}.json').write_text(json.dumps(out))


def episodes(key):
    if key in ('official', 'baselinePlanner', 'courseOne', 'coursePlanner'):
        folder = dict(official='val', baselinePlanner='baseline-planner', courseOne='course/one-sample',
                      coursePlanner='course/planner')[key]
        eps = []
        for p in sorted((ROOT/'results'/folder).glob('*.json')):
            r = json.loads(p.read_text())
            eps += [dict(e, sample_seed=r.get('sample_seed', 0)) for e in r['episodes']]
        return eps or None
    p = DEV/f'{DEV_RUNS[key][0]}.json'
    return json.loads(p.read_text())['episodes'] if p.exists() else None


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(.975, len(x)-1)*x.std(ddof=1)/math.sqrt(len(x))
    return x.mean(), h


def paired(a, b, metric='max_placed'):
    """b - a over shared (scene, seed) episodes: mean, half-width, p, n."""
    ka = {(e['scene_seed'], e['sample_seed']): e[metric] for e in a}
    d = np.array([float(e[metric])-float(ka[(e['scene_seed'], e['sample_seed'])]) for e in b
                  if (e['scene_seed'], e['sample_seed']) in ka])
    m, h = ci(d)
    p = stats.ttest_1samp(d, 0).pvalue
    return m, h, p, len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lab', type=Path, default=None)
    ap.add_argument('--report', type=Path, default=ROOT/'report', help='folder of the report LaTeX sources')
    args = ap.parse_args()
    if args.lab:
        slim(args.lab)
    E = {k: episodes(k) for k in list(DEV_RUNS)+['official', 'baselinePlanner', 'courseOne', 'coursePlanner']}
    final_key = 'official' if E['official'] else 'stateVec'
    E['final'] = E[final_key]
    macros = {'finalIsOfficial': 'yes' if final_key == 'official' else 'no'}

    def put(name, v, fmt='{:.2f}'):
        macros[name] = fmt.format(v) if not isinstance(v, str) else v

    for k, eps in E.items():
        if not eps:
            continue
        for metric, tag in (('max_placed', 'Max'), ('final_count', 'Final')):
            m, h = ci([e[metric] for e in eps])
            put(f'{k}{tag}', m, '{:.3f}' if len(eps) >= 300 else '{:.2f}')
            put(f'{k}{tag}Ci', h)
        put(f'{k}Succ', 100*np.mean([e['success'] for e in eps]), '{:.0f}')
        put(f'{k}N', len(eps), '{:d}')
        if all(e.get('agent_s') is not None for e in eps):
            put(f'{k}Agent', np.mean([e['agent_s'] for e in eps]), '{:.2f}')
    pairs = [('pgoalA', 'final'), ('pgoalB', 'final'), ('courseA', 'pgoalA'), ('courseB', 'pgoalB'),
             ('pgoalA', 'pgoalFail'), ('pgoalA', 'pgoalFailClean'), ('final', 'stateCone'), ('final', 'oracle'),
             ('final', 'oracleVtwo'), ('tEvery', 'tGzero'), ('tEvery', 'tGtwoA'), ('tEvery', 'tGtwoB'),
             ('tEvery', 'tEthree'), ('tEvery', 'tEthreeB'), ('tEvery', 'tEthreeC'), ('tEvery', 'tOracle'),
             ('tEthree', 'tEthreeC'), ('coursePlanner', 'final'), ('baselinePlanner', 'final'), ('stateVec', 'official'),
             ('stateOne', 'stateVec'), ('tEthreeC', 'tEfour'), ('tEvery', 'tEfour'), ('pgoalA', 'stateVec'),
             ('pgoalB', 'stateVec'), ('stateVec', 'stateCone'), ('stateVec', 'oracle'), ('pgoalA', 'stateOne'),
             ('pgoalB', 'stateOne')]
    for a, b in pairs:
        if E.get(a) and E.get(b):
            for metric, tag in (('max_placed', ''), ('final_count', 'Final')):
                m, h, p, n = paired(E[a], E[b], metric)
                put(f'd{tag}{a}{b}', m, '{:+.2f}')
                put(f'd{tag}{a}{b}Lo', m-h, '{:+.2f}')
                put(f'd{tag}{a}{b}Hi', m+h, '{:+.2f}')
                put(f'd{tag}{a}{b}P', p, '{:.3f}')
    # pgoal 1-candidate check on its 100 episodes
    if E['pgoalCone'] and E['pgoalA']:
        m, h, p, n = paired(E['pgoalA'], E['pgoalCone'])
        put('dpgoalCone', m, '{:+.2f}')
        put('dpgoalConeLo', m-h, '{:+.2f}')
        put('dpgoalConeHi', m+h, '{:+.2f}')
        put('pgoalAonConeMax', np.mean([e['max_placed'] for e in E['pgoalA']
                                        if (e['scene_seed'], e['sample_seed']) in
                                        {(x['scene_seed'], x['sample_seed']) for x in E['pgoalCone']}]))
    analysis(macros)
    if E['baselinePlanner'] and E['final']:
        put('computeRatio', np.mean([e['agent_s'] for e in E['official'] or []] or [np.nan]) /
            np.mean([e['agent_s'] for e in E['baselinePlanner']]))
    args.report.mkdir(parents=True, exist_ok=True)
    with open(args.report/'numbers.tex', 'w') as f:
        f.write('% generated by scripts/make_numbers.py; do not edit\n')
        for k, v in sorted(macros.items()):
            name = ''.join(c for c in k if c.isalpha())
            if name != k:
                raise SystemExit(f'macro name {k!r} has non-letters')
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    print(f'{len(macros)} macros; final = {final_key}')
    figures(E, args.report/'fig')


def camel(key):
    words = {'0': 'Zero', '1': 'One', '2': 'Two', '3': 'Three', '4': 'Four'}
    return ''.join(words.get(c, c) for w in key.split('_') for c in w[:1].upper()+w[1:])


def analysis(macros):
    """results/analysis.json -> macros an<Section><Run><Metric> (shares in %, rates with 2 decimals);
    results/dagger_offline.json -> dagger<Bundle><Data><Phase><Metric> (in %)."""
    p = ROOT/'results/analysis.json'
    if not p.exists():
        return
    a = json.loads(p.read_text())
    for sec in ('episodes', 'decisions', 'gap'):
        for run, d in a[sec].items():
            for k, v in d.items():
                if isinstance(v, int):
                    val = f'{v:d}'
                elif k in ('fail_eps', 'recovered', 'end_ge3', 'below_peak', 'timeout_eps', 'up_after_fail_at2',
                           'agree_pre', 'agree_post', 'wrongbox_pre', 'wrongbox_post', 'post_block_share', 'close_early_post',
                           'close_late_post',
                           'oracle_higher', 'ours_higher'):
                    val = f'{100*v:.1f}'
                else:
                    val = f'{v:.2f}'
                macros[f'an{camel(sec)}{camel(run)}{camel(k)}'] = val
    p = ROOT/'results/dagger_offline.json'
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            macros[f'dagger{camel(k)}'] = f'{v:,d}' if isinstance(v, int) else f'{100*v:.1f}'


def figures(E, F):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919',
                         'xtick.color': '#666666', 'ytick.color': '#666666', 'font.family': 'serif'})
    BLUE, GRAY, LIGHT = '#257de0', '#9c9c9c', '#cfcfcf'

    def bars(rows, path, xlabel, xmax=4.0, ref=None):
        rows = [r for r in rows if r[1] is not None]
        fig, ax = plt.subplots(figsize=(3.6, .24*len(rows)+.6))
        y = np.arange(len(rows))[::-1]
        for yi, (label, eps, color, fixed) in zip(y, rows):
            m, h = (fixed, 0) if eps == 'fixed' else ci([e['max_placed'] for e in eps])
            ax.barh(yi, m, height=.62, color=color, zorder=2)
            if h:
                ax.errorbar(m, yi, xerr=h, color='#191919', lw=1, capsize=2, zorder=3)
            ax.text(m+h+.08, yi, f'{m:.2f}', va='center', fontsize=6.5, color='#191919')
        ax.set_yticks(y, [r[0] for r in rows])
        ax.set_xlim(0, xmax+.45)
        ax.set_xticks(range(int(xmax)+1))
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', color='#e7e7e7', lw=.6, zorder=0)
        if ref is not None:
            ax.axvline(ref, color=GRAY, lw=.8, ls='-', zorder=1)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        fig.tight_layout()
        fig.savefig(path, bbox_inches='tight', pad_inches=.03)
        plt.close(fig)

    F.mkdir(parents=True, exist_ok=True)
    bars([('Course policy, no planner (published)', 'fixed', LIGHT, 1.27),
          ('Course planner, every-80 (published)', 'fixed', LIGHT, 1.41),
          ('Course policy + our planner', E['courseA'], GRAY, None),
          ('Goal-cond. policy, every-80', E['pgoalA'], GRAY, None),
          ('  replicate', E['pgoalB'], GRAY, None),
          ('Ours before the DAgger round', E['stateOne'], LIGHT, None),
          ('Ours: estimated-state subgoals', E['stateVec'], BLUE, None),
          ('  same, course evaluator', E['official'], BLUE, None),
          ('Privileged oracle (ceiling)', E['oracle'] or E['oracleVtwo'], LIGHT, None)],
         F/'stages.pdf', 'Mean boxes, validation (900 episodes)')
    bars([('Every-80 subgoals', E['tEvery'], GRAY, None),
          ('G0: latent \u2192 goal (L2)', E['tGzero'], LIGHT, None),
          ('G2-A: latent \u2192 goal, clean labels', E['tGtwoA'], LIGHT, None),
          ('G2-B: classify, then regress', E['tGtwoB'], LIGHT, None),
          ('State route, no guard', E['tEthree'], BLUE, None),
          ('  + closure 0.95 + confirm 2', E['tEthreeB'], BLUE, None),
          ('  + confirm 2', E['tEthreeC'], BLUE, None),
          ('  + DAgger round (final)', E['tEfour'], BLUE, None),
          ('Privileged rule oracle', E['tOracle'], LIGHT, None)],
         F/'tuning.pdf', 'Mean boxes, 100 tuning episodes')
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    k = np.arange(5)
    for off, (label, runs, color) in zip((-.2, .2), (('Every-80 (2 runs)', (E['pgoalA'], E['pgoalB']), GRAY),
                                                     ('Ours', (E['stateVec'],), BLUE))):
        eps = [e for r in runs for e in r]
        share = [100*np.mean([e['final_count'] == i for e in eps]) for i in k]
        ax.bar(k+off, share, width=.38, color=color, label=label, zorder=2)
    ax.set_xticks(k, [str(i) for i in k])
    ax.set_xlabel('Boxes stacked at the end of the episode')
    ax.set_ylabel('% of episodes')
    ax.grid(axis='y', color='#e7e7e7', lw=.6, zorder=0)
    ax.legend(frameon=False, fontsize=7)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(F/'final_hist.pdf', bbox_inches='tight', pad_inches=.03)
    plt.close(fig)


if __name__ == '__main__':
    main()

"""Failure analysis numbers of the report, from the batched evaluator's run folders (report.json + per-block logs).

  python scripts/analyze_runs.py --lab ../cis6280-final-project      # writes results/analysis.json

--lab: checkout whose planning_eval/<run>/ holds report.json and blocks/*.jsonl (runs made with --block-log; the
state agent's runs also with --rule-labels, which logs the privileged rule's decision next to the agent's).
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {'final': 'state-s2c-900', 'before': 'state-s1c-900', 'oracle': 'rule-v31-oracle-900',
        'everyA': 'gfwd-pgoal-cond-900', 'everyB': 'gfwd-pgoal-cond-900-repro'}
FAIL = ('drop', 'grasp_failure', 'collapse', 'ground_fall')
GRASP = ('pre_descend', 'pre_close', 'pre_lift')


def load(lab, run):
    rep = json.loads((lab/'planning_eval'/run/'report.json').read_text())
    out = {}
    for e in rep['episodes']:
        rows = [json.loads(line) for line in
                open(lab/'planning_eval'/run/'blocks'/f'scene_{e["scene_seed"]}_seed{e["sample_seed"]}.jsonl')]
        out[(e['scene_seed'], e['sample_seed'])] = (e, rows)
    return out


def first_failure(e):
    return min((ev['step'] for ev in e['events'] if ev['event'] in FAIL), default=None)


def placed_at(rows, step):
    before = [r['placed'] for r in rows if r['step'] <= step]
    return before[-1] if before else 0


def episode_stats(eps):
    s = collections.Counter()
    tall_lift, tall_drop, short_lift, short_drop = 0, 0, 0, 0
    for e, rows in eps.values():
        tall = {b for b, p in enumerate(rows[0]['boxes']) if p[2] > .035}
        ff = first_failure(e)
        s['n'] += 1
        s['fail'] += ff is not None
        s['end3'] += e['final_count'] >= 3
        s['below_peak'] += e['final_count'] < e['max_placed']
        s['timeout'] += ff is None and e['max_placed'] < 4
        if ff is not None:
            p = placed_at(rows, ff)
            s['recovered'] += e['max_placed'] > p
            if p == 2:
                s['fail_at2'] += 1
                s['fail_at2_up'] += e['max_placed'] > 2
        for k in ('grasp_attempt', 'lift', 'grasp_failure', 'drop', 'placement', 'collapse'):
            s[k] += e['event_counts'].get(k, 0)
        for ev in e['events']:
            if ev['event'] == 'lift':
                tall_lift += ev.get('object') in tall
                short_lift += ev.get('object') not in tall
            if ev['event'] == 'drop':
                tall_drop += ev.get('object') in tall
                short_drop += ev.get('object') not in tall
    n = s['n']
    return dict(episodes=n, fail_eps=s['fail']/n, recovered=s['recovered']/max(1, s['fail']),
                end_ge3=s['end3']/n, below_peak=s['below_peak']/n, timeout_eps=s['timeout']/n,
                up_after_fail_at2=s['fail_at2_up']/max(1, s['fail_at2']),
                grasp_fail_per_attempt=s['grasp_failure']/s['grasp_attempt'], drops_per_lift=s['drop']/s['lift'],
                drops_per_lift_tall=tall_drop/max(1, tall_lift), drops_per_lift_short=short_drop/max(1, short_lift),
                attempts_per_ep=s['grasp_attempt']/n, lifts_per_ep=s['lift']/n, placements_per_ep=s['placement']/n,
                collapses_per_ep=s['collapse']/n)


def decision_stats(eps):
    """The agent's emitted decision vs the privileged rule's, before / after the rule's first-failure flag."""
    c = collections.Counter()
    for e, rows in eps.values():
        dec = [tuple(r['state_decision'].split('/')) for r in rows]
        dec = [(t, int(b)) for t, b in dec]
        for i, (r, d) in enumerate(zip(rows, dec)):
            k = 'post' if r['rule']['flags'] & 1 else 'pre'
            c[k] += 1
            c[k+'_ok'] += d == (r['rule']['type1'], r['rule']['box1'])
            if d[0] in GRASP:
                c[k+'_grasp'] += 1
                c[k+'_wrongbox'] += d[1] != r['rule']['box1']
            c[k+'_close_early'] += d[0] == 'pre_close' and r['rule']['type1'] == 'pre_descend' and d[1] == r['rule']['box1']
            c[k+'_close_late'] += d[0] == 'pre_descend' and r['rule']['type1'] == 'pre_close' and d[1] == r['rule']['box1']
            if 0 < i < len(dec)-1 and d[0] == 'pre_return' and dec[i-1][0] == 'pre_descend' and \
                    dec[i+1] == dec[i-1]:
                c['flips'] += 1
    return dict(agree_pre=c['pre_ok']/c['pre'], agree_post=c['post_ok']/c['post'],
                wrongbox_pre=c['pre_wrongbox']/c['pre_grasp'], wrongbox_post=c['post_wrongbox']/c['post_grasp'],
                post_block_share=c['post']/(c['pre']+c['post']), tower_flips_per_ep=c['flips']/len(eps),
                close_early_post=c['post_close_early']/c['post'], close_late_post=c['post_close_late']/c['post'])


def gap_to_oracle(ours, oracle):
    """Paired by (scene, seed): the oracle's max minus ours, split by which of the two had a failure."""
    keys = sorted(set(ours) & set(oracle))
    parts = collections.Counter()
    count = collections.Counter()
    for k in keys:
        eo, er = ours[k][0], oracle[k][0]
        d = er['max_placed']-eo['max_placed']
        group = {(True, False): 'only_ours_failed', (True, True): 'both_failed', (False, False): 'both_clean',
                 (False, True): 'only_oracle_failed'}[(first_failure(eo) is not None, first_failure(er) is not None)]
        parts[group] += d
        count[group] += 1
        count['oracle_higher'] += d > 0
        count['ours_higher'] += d < 0
    n = len(keys)
    return dict(pairs=n, gap=sum(parts.values())/n, oracle_higher=count['oracle_higher']/n,
                ours_higher=count['ours_higher']/n,
                **{f'{g}_eps': count[g] for g in ('only_ours_failed', 'both_failed', 'both_clean', 'only_oracle_failed')},
                **{f'{g}_share': parts[g]/n for g in ('only_ours_failed', 'both_failed', 'both_clean',
                                                      'only_oracle_failed')})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lab', type=Path, required=True)
    args = ap.parse_args()
    data = {k: load(args.lab, run) for k, run in RUNS.items()}
    out = dict(runs=RUNS, episodes={k: episode_stats(v) for k, v in data.items()},
               decisions={k: decision_stats(data[k]) for k in ('final', 'before')},
               gap={k: gap_to_oracle(data[k], data['oracle']) for k in ('final', 'before')})
    path = ROOT/'results/analysis.json'
    path.write_text(json.dumps(out, indent=1))
    for sec, d in out.items():
        if sec != 'runs':
            for k, v in d.items():
                print(sec, k, {a: round(b, 3) for a, b in v.items()})
    print(f'wrote {path}')


if __name__ == '__main__':
    main()

"""Mean boxes (mean_max_placed) and agent time over the per-seed JSON reports in a folder.

  python scripts/summarize_results.py results/val [results/baseline-planner ...]
The course metric is the average over sample seeds of each report's summary['mean_max_placed']."""
import json
import math
from pathlib import Path
import sys


def summarize(folder):
    reports = sorted(Path(folder).glob('*.json'))
    if not reports:
        raise SystemExit(f'no JSON reports in {folder}')
    rows, episodes = [], []
    for p in reports:
        r = json.loads(p.read_text())
        ep = r['episodes']
        episodes += ep
        rows.append((r['sample_seed'], len(ep), r['summary']['mean_max_placed'],
                     sum(e['agent_s'] for e in ep)/len(ep), r.get('code')))
    x = [e['max_placed'] for e in episodes]
    n, mean = len(x), sum(x)/len(x)
    se = math.sqrt(sum((v-mean)**2 for v in x)/(n-1)/n) if n > 1 else float('nan')
    print(f'{folder}')
    for seed, k, m, a, code in sorted(rows):
        print(f'  seed {seed}: {k} episodes, mean_max_placed {m:.3f}, agent_s {a:.1f}, code {code}')
    print(f'  Mean boxes (average over seeds) {sum(r[2] for r in rows)/len(rows):.3f}; pooled {mean:.3f} ± {se:.3f} SE '
          f'over {n} episodes; mean agent_s {sum(e["agent_s"] for e in episodes)/n:.1f}')


if __name__ == '__main__':
    for f in sys.argv[1:] or ['results/val']:
        summarize(f)

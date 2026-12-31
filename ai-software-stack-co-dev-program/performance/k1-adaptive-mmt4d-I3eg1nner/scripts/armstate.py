"""Pooled arm-state analysis of pair logs (read-only, no board access).

The 8 arms of one pair run in one process; a whole arm can sit in a slower state
(see notes/v4-audit.md). This tool keeps the per-arm medians so a single arm-state
flip cannot be read as a code effect, and pools arms of several batches per role.
"""
import sys
from pathlib import Path
from statistics import median

ARM_ROLE = ['ref', 'alt', 'alt', 'ref', 'alt', 'ref', 'ref', 'alt']
GROUPS = {'non': (5, 8), 'tail': (1, 2, 3, 4), 'mixed': (10, 11, 12)}

def arms(path):
    runs = []
    for line in Path(path).read_text().splitlines():
        if line.startswith('arm '):
            runs.append({})
        elif line.startswith('sample '):
            _, m, n, k, i, t = line.split()
            runs[-1].setdefault((int(m), int(n), int(k)), []).append(float(t))
    assert len(runs) == 8
    return {key: [median(r[key]) for r in runs] for key in runs[0]}

def main(paths, group):
    pool = {}
    for path in paths:
        for key, med in arms(path).items():
            if key[0] not in GROUPS[group]:
                continue
            ref = [med[i] for i in range(8) if ARM_ROLE[i] == 'ref']
            alt = [med[i] for i in range(8) if ARM_ROLE[i] == 'alt']
            pool.setdefault(key, {'ref': [], 'alt': [], 'slow_ref': 0, 'slow_alt': 0})
            base = median(med)
            pool[key]['ref'] += ref
            pool[key]['alt'] += alt
            pool[key]['slow_ref'] += sum(v > base * 1.04 for v in ref)
            pool[key]['slow_alt'] += sum(v > base * 1.04 for v in alt)
    print('group', group, 'shapes', len(pool), 'logs', len(paths))
    ratios = []
    for key in sorted(pool):
        p = pool[key]
        r = median(p['ref']) / median(p['alt'])
        ratios.append(r)
        print('  %-14s ref %8.1f alt %8.1f ratio %.3f | arms>4%% over batch median: ref %d/%d alt %d/%d' % (
            key, median(p['ref']), median(p['alt']), r, p['slow_ref'], len(p['ref']), p['slow_alt'], len(p['alt'])))
    print('  median ratio %.4f  min %.3f  max %.3f' % (median(ratios), min(ratios), max(ratios)))

if __name__ == '__main__':
    main(sys.argv[2:], sys.argv[1])

"""Use of the Magerit supercomputer (CeSViMa) by the two projects, from SLURM accounting (CHG-030, DEC-014).

    python scripts/cesvima_usage.py [--since 2026-10-01] [--until now]

Reads `sacct -X` (one line per allocation) of the current user and attributes each job to a project by its working
directory (image-recognition / image-detection; anything else is 'other'). Writes experiments/cesvima/usage.json and
jobs.csv. Light query of the accounting database (no compute): it may run on the login node.
Metrics per project and per partition: jobs, states, GPU hours by GPU type (elapsed x allocated GPUs), CPU core-hours,
queue wait (Start - Submit) median / p90 / max, and the longest job. Jobs that never started (cancelled while
pending) have no Start and count only in the states.
"""
import argparse
import csv
import json
import re
import subprocess
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'experiments' / 'cesvima'
FIELDS = ['JobID', 'JobName', 'Partition', 'State', 'Submit', 'Start', 'End', 'Elapsed', 'AllocTRES', 'WorkDir']


def seconds(elapsed):
    days, _, hms = elapsed.rpartition('-')
    h, m, s = (int(x) for x in hms.split(':'))
    return (int(days) if days else 0) * 86400 + h * 3600 + m * 60 + s


def ts(x):
    try:
        return datetime.fromisoformat(x)
    except ValueError:
        return None


def project(workdir):
    for p in ('image-recognition', 'image-detection'):
        if workdir.rstrip('/').endswith(p) or ('/%s/' % p) in workdir:
            return p
    return 'other'


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--since', default='2026-10-01')
    p.add_argument('--until', default='now')
    a = p.parse_args()
    raw = subprocess.run(['sacct', '-X', '--parsable2', '--noheader', '-S', a.since, '-E', a.until,
                          '--format=' + ','.join(FIELDS)], capture_output=True, text=True, check=True).stdout
    jobs = []
    for line in raw.splitlines():
        r = dict(zip(FIELDS, line.split('|')))
        tres = dict(kv.split('=', 1) for kv in r['AllocTRES'].split(',') if '=' in kv)
        gpu_type = next((k.split(':')[1] for k in tres if k.startswith('gres/gpu:')), None)
        n_gpu = int(tres.get('gres/gpu', 0))
        sub, start = ts(r['Submit']), ts(r['Start'])
        el = seconds(r['Elapsed'])
        jobs.append({'job': r['JobID'], 'name': r['JobName'], 'partition': r['Partition'], 'state': r['State'].split()[0],
                     'project': project(r['WorkDir']), 'gpu_type': gpu_type, 'n_gpu': n_gpu,
                     'cpus': int(tres.get('cpu', 0)), 'elapsed_h': el / 3600,
                     'wait_h': (start - sub).total_seconds() / 3600 if (sub and start and el > 0) else None,
                     'submit': r['Submit'], 'start': r['Start']})
    summary = {'since': a.since, 'until': a.until if a.until != 'now' else datetime.now().isoformat(timespec='minutes'),
               'projects': {}}
    groups = defaultdict(list)
    for j in jobs:
        groups[j['project']].append(j)
        groups['total'].append(j)
    for name, js in groups.items():
        ran = [j for j in js if j['elapsed_h'] > 0]
        gpu_h = Counter()
        for j in ran:
            if j['n_gpu']:
                gpu_h[j['gpu_type'] or 'unspecified'] += j['elapsed_h'] * j['n_gpu']
        by_part = defaultdict(lambda: {'jobs': 0, 'gpu_h': 0.0, 'cpu_h': 0.0, 'waits': []})
        for j in js:
            b = by_part[j['partition']]
            b['jobs'] += 1
            b['gpu_h'] += j['elapsed_h'] * j['n_gpu']
            b['cpu_h'] += j['elapsed_h'] * j['cpus']
            if j['wait_h'] is not None:
                b['waits'].append(j['wait_h'])
        waits_gpu = [j['wait_h'] for j in js if j['wait_h'] is not None and j['n_gpu'] and j['partition'] == 'standard-gpu']
        longest = max(ran, key=lambda j: j['elapsed_h']) if ran else None
        summary['projects'][name] = {
            'jobs': len(js), 'states': dict(Counter(j['state'] for j in js)),
            'gpu_hours': round(sum(gpu_h.values()), 1), 'gpu_hours_by_type': {k: round(v, 1) for k, v in gpu_h.items()},
            'cpu_core_hours': round(sum(j['elapsed_h'] * j['cpus'] for j in ran), 1),
            'gpu_jobs': sum(1 for j in ran if j['n_gpu']),
            'wait_h_standard_gpu': {'n': len(waits_gpu), 'median': pct(waits_gpu, 0.5), 'p90': pct(waits_gpu, 0.9),
                                    'max': max(waits_gpu) if waits_gpu else None},
            'by_partition': {k: {'jobs': v['jobs'], 'gpu_h': round(v['gpu_h'], 1), 'cpu_h': round(v['cpu_h'], 1),
                                 'wait_median_h': pct(v['waits'], 0.5), 'wait_max_h': max(v['waits']) if v['waits'] else None}
                             for k, v in sorted(by_part.items())},
            'longest_job': {k: longest[k] for k in ('job', 'name', 'partition', 'elapsed_h', 'gpu_type')} if longest else None,
            'first_start': min((j['start'] for j in ran), default=None), 'last_start': max((j['start'] for j in ran), default=None),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(OUT / 'usage.json', 'w'), indent=1, default=float)
    with open(OUT / 'jobs.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, fieldnames=list(jobs[0]), lineterminator='\n'); w.writeheader(); w.writerows(jobs)
    for name in ('image-recognition', 'image-detection', 'other', 'total'):
        s = summary['projects'].get(name)
        if not s:
            continue
        wq = s['wait_h_standard_gpu']
        print('%-18s jobs %4d | GPU h %7.1f %s | CPU core-h %8.1f | standard-gpu wait median %s h, p90 %s h, max %s h | %s' % (
            name, s['jobs'], s['gpu_hours'], s['gpu_hours_by_type'], s['cpu_core_hours'],
            *(('%.2f' % v) if v is not None else '-' for v in (wq['median'], wq['p90'], wq['max'])), s['states']))
    print('->', OUT)


if __name__ == '__main__':
    main()

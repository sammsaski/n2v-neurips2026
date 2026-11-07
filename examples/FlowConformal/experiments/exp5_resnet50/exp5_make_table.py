"""Exp 5 — results table generator (rebuttal-facing, CSV-backed).

Produces (stdout, markdown):
  1. Per-eps verdict breakdown for ours vs Clipping-Block(+PCA):
     % SAT (attack found cex) / % certified UNSAT / % UNKNOWN, with
     mean wall-clock.
  2. Per-instance disagreement matrix (ours vs CB) on non-SAT
     instances — the cells where the two reach sets actually differ.
  3. Certificate summary for UNSAT rows (max eps_2_upper, delta_total).

Every number in the rebuttal's ResNet-50 table comes from this script
run against the committed CSVs (hard rule: no number without a
reproduction script).

Usage::

    python -m examples.FlowConformal.experiments.exp5_resnet50.exp5_make_table \
        [--ours-csv PATH] [--cb-csv PATH]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_OUT_DIR = Path(__file__).resolve().parent / 'outputs'


def _eps_sort_key(tag: str) -> float:
    return float(tag.split('_')[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ours-csv', type=Path,
                   default=_OUT_DIR / 'exp5_resnet50_imagenet_ours.csv')
    p.add_argument('--cb-csv', type=Path,
                   default=_OUT_DIR /
                   'exp5_resnet50_imagenet_hashemi_clipping_pca.csv')
    args = p.parse_args()

    ours = pd.read_csv(args.ours_csv)
    cb = pd.read_csv(args.cb_csv) if args.cb_csv.exists() else None

    print('## Per-eps verdict breakdown\n')
    hdr = ('| eps | method | n | SAT (cex found) | certified UNSAT | '
           'UNKNOWN | mean wall (s) |')
    print(hdr)
    print('|' + '---|' * 7)
    for eps in sorted(ours['eps'].unique(), key=_eps_sort_key):
        for label, df in (('ours', ours), ('CB+PCA', cb)):
            if df is None:
                continue
            sub = df[df['eps'] == eps]
            n = len(sub)
            if n == 0:
                continue
            n_sat = (sub['verdict'] == 'SAT').sum()
            n_unsat = (sub['verdict'] == 'UNSAT').sum()
            n_unk = (sub['verdict'] == 'UNKNOWN').sum()
            wall = pd.to_numeric(sub['wall_s'], errors='coerce').mean()
            print(f'| {eps.replace("_", "/")} | {label} | {n} '
                  f'| {n_sat} ({100 * n_sat / n:.0f}%) '
                  f'| {n_unsat} ({100 * n_unsat / n:.0f}%) '
                  f'| {n_unk} ({100 * n_unk / n:.0f}%) '
                  f'| {wall:.0f} |')

    if cb is not None:
        print('\n## Ours vs CB on non-SAT instances (reach-set '
              'comparison cells)\n')
        j = ours.merge(cb, on='instance', suffixes=('_ours', '_cb'))
        j = j[(j['verdict_ours'] != 'SAT') & (j['verdict_cb'] != 'SAT')]
        tab = pd.crosstab(j['verdict_ours'], j['verdict_cb'])
        print(tab.to_string())
        both_certify = ((j['verdict_ours'] == 'UNSAT')
                        & (j['verdict_cb'] == 'UNSAT')).sum()
        only_ours = ((j['verdict_ours'] == 'UNSAT')
                     & (j['verdict_cb'] != 'UNSAT')).sum()
        only_cb = ((j['verdict_ours'] != 'UNSAT')
                   & (j['verdict_cb'] == 'UNSAT')).sum()
        print(f'\nboth certify: {both_certify} | only ours: {only_ours} '
              f'| only CB: {only_cb} | n(non-SAT pairs): {len(j)}')
        if only_cb:
            print('\ninstances only CB certifies:')
            for nm in j[(j['verdict_ours'] != 'UNSAT')
                        & (j['verdict_cb'] == 'UNSAT')]['instance']:
                print(f'  {nm}')

    margin_csv = _OUT_DIR / 'exp5_resnet50_imagenet_margin_probe.csv'
    if margin_csv.exists() and cb is not None:
        mp = pd.read_csv(margin_csv)
        mp = mp[mp['error'].isna() | (mp['error'] == '')]
        jm = mp.merge(cb[['instance', 'cert_margin', 'verdict']],
                      on='instance', how='left')
        jm['cert_margin_ours'] = pd.to_numeric(
            jm['cert_margin_ours'], errors='coerce')
        jm['cert_margin'] = pd.to_numeric(
            jm['cert_margin'], errors='coerce')
        jm['emp_min_margin'] = pd.to_numeric(
            jm['emp_min_margin'], errors='coerce')
        print('\n## Certified margins on UNSAT instances '
              '(ours scan vs CB closed-form)\n')
        print('| eps | n | median m*_ours | median m*_CB | '
              'median ratio ours/CB | ours as % of empirical margin |')
        print('|' + '---|' * 6)
        for eps in sorted(jm['eps'].unique(), key=_eps_sort_key):
            sub = jm[jm['eps'] == eps]
            if not len(sub):
                continue
            # ratio only where CB certifies (positive margin)
            pos = sub[sub['cert_margin'] > 0]
            ratio = ((pos['cert_margin_ours'] / pos['cert_margin'])
                     .median() if len(pos) else float('nan'))
            frac = (sub['cert_margin_ours']
                    / sub['emp_min_margin']).median()
            print(f'| {eps.replace("_", "/")} | {len(sub)} '
                  f'| {sub["cert_margin_ours"].median():.4f} '
                  f'| {sub["cert_margin"].median():.4f} '
                  f'| {ratio:.2f} | {100 * frac:.0f}% |')
        n_cb_neg = (jm['cert_margin'] <= 0).sum()
        print(f'\ninstances where CB fails to certify even at gamma=0 '
              f'(cert_margin <= 0): {n_cb_neg}/{len(jm)}')

    u = ours[ours['verdict'] == 'UNSAT']
    if len(u):
        e2 = pd.to_numeric(u['amls_bounded_eps_2_upper'], errors='coerce')
        cov = pd.to_numeric(u['coverage'], errors='coerce')
        print('\n## Certificate summary (ours, UNSAT rows)\n')
        print(f'- n UNSAT: {len(u)}')
        print(f'- max eps_2_upper: {e2.max():.2e} '
              f'(all survive the eta=1e-4 gate: {(e2 <= 1e-4).all()})')
        print(f'- mean/min held-out coverage: {cov.mean():.4f} / '
              f'{cov.min():.4f} (target 0.999)')
        print(f'- delta_total (joint confidence): '
              f'{pd.to_numeric(u["delta_total"], errors="coerce").min():.3f}')


if __name__ == '__main__':
    main()

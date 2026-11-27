#!/usr/bin/env python3
"""BRIG-style circular comparison from k-mers (Methods section 9).

REWRITTEN from the Methods text; not the original script. Requires numpy and matplotlib.

For each query plasmid: (1) resolve strand and circular start against the reference with unique 25-mer
anchors, (2) for every 500-bp window of the reference count the 15-mers that are also found in the query
close to the position predicted from the anchor chain (collinear blocks), (3) estimate identity as
f ** (1/15), where f is the shared fraction. Identity is therefore an ESTIMATE, and absent-region
boundaries are resolved only to about the window size (+/- 500 bp), as stated in the Methods.

Example
  python scripts/brig_style_rings.py --fasta-dir data/fasta --ref VNSEC001 --exclude CP047882 --out results/brig
"""
import argparse, glob, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))
from plasmidlib import read_single, orient_rotate, kmer_positions

ABSENT = 0.80      # estimated identity below this = unshaded (absent) window


def window_identity(ref, qry, anchor_k=25, k=15, win=500, tol=50):
    q, strand, chain = orient_rotate(ref, qry, anchor_k)
    cr = np.array([c[0] for c in chain], float)
    cq = np.array([c[1] for c in chain], float)
    qd = kmer_positions(q, k)
    n = len(ref) - k + 1
    shared = np.zeros(n, dtype=bool)
    pred = np.interp(np.arange(n), cr, cq)
    for p in range(n):
        hits = qd.get(ref[p:p + k])
        if hits:
            lo = pred[p] - tol
            shared[p] = any(abs(h - pred[p]) <= tol for h in hits)
    starts = list(range(0, len(ref), win))
    ident = []
    for s in starts:
        seg = shared[s:min(s + win, n)]
        f = seg.mean() if len(seg) else 0.0
        ident.append(f ** (1.0 / k) if f > 0 else 0.0)
    return np.array(ident), strand


def classify(cov, ident):
    if cov >= 99.5 and ident >= 0.999:
        return 'full match'
    if cov >= 95 and ident >= 0.997:
        return 'high similarity'
    if cov <= 90:
        return 'divergent'
    return 'intermediate'


def draw(ref_name, ref_len, names, idents, win, out):
    palette = plt.get_cmap('tab20').colors
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_axes([0.02, 0.05, 0.62, 0.9], projection='polar')
    ax.set_theta_zero_location('N'); ax.set_theta_direction(-1)
    ax.set_ylim(0, len(names) + 3); ax.axis('off')
    width = 2 * np.pi * win / ref_len
    ax.bar(np.linspace(0, 2 * np.pi, 360, endpoint=False), 0.8, 2 * np.pi / 360, bottom=1.2, color='black')
    for r, (n, idt) in enumerate(zip(names, idents)):
        col = palette[r % len(palette)]
        for w, v in enumerate(idt):
            if v < ABSENT:
                continue
            alpha = 1.0 if v >= 0.99 else 0.65 if v >= 0.95 else 0.35
            ax.bar(w * width, 0.85, width, bottom=2.2 + r, color=col, alpha=alpha, linewidth=0, align='edge')
    for kb in range(0, int(ref_len / 1000) + 1, 50):
        th = 2 * np.pi * kb * 1000 / ref_len
        ax.text(th, len(names) + 3.2, f'{kb} kb', ha='center', va='center', fontsize=7)
    ax.text(0, 0, 'pESI-like plasmids\nreference ' + ref_name, ha='center', va='center', fontsize=9, fontweight='bold')
    lg = fig.add_axes([0.66, 0.05, 0.33, 0.9]); lg.axis('off')
    lg.text(0, 0.97, 'Rings (inner -> outer)', fontweight='bold', fontsize=9)
    lg.text(0, 0.93, f'0. {ref_name} (reference)', fontsize=7.5)
    for r, n in enumerate(names):
        lg.add_patch(plt.Rectangle((0, 0.885 - r * 0.04), 0.06, 0.025, color=palette[r % len(palette)]))
        lg.text(0.09, 0.887 - r * 0.04, f'{r + 1}. {n}', fontsize=7.5, va='bottom')
    y = 0.885 - len(names) * 0.04 - 0.05
    lg.text(0, y, 'Identity shading (per 500-bp window)', fontweight='bold', fontsize=9)
    for i, (lab, al) in enumerate([('>= 99 %', 1.0), ('95 - 99 %', 0.65), ('80 - 95 %', 0.35), ('absent (< 80 %)', 0.0)]):
        lg.add_patch(plt.Rectangle((0, y - 0.045 - i * 0.04), 0.06, 0.025, facecolor='grey', alpha=al or 1,
                                   edgecolor='k' if al == 0 else 'none', fill=al != 0))
        lg.text(0.09, y - 0.043 - i * 0.04, lab, fontsize=7.5, va='bottom')
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fasta-dir', required=True)
    ap.add_argument('--ref', default='VNSEC001')
    ap.add_argument('--k', type=int, default=15)
    ap.add_argument('--win', type=int, default=500)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--out', default='results/brig')
    a = ap.parse_args()
    seqs = {}
    for p in sorted(glob.glob(os.path.join(a.fasta_dir, '*.fa*'))):
        nm = os.path.splitext(os.path.basename(p))[0]
        if not any(e in nm for e in a.exclude):
            seqs[nm] = read_single(p)[1]
    ref = seqs.pop(a.ref)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    names, idents, rows = [], [], []
    for n, s in seqs.items():
        idt, strand = window_identity(ref, s, k=a.k, win=a.win)
        covered = idt >= ABSENT
        cov = 100 * covered.mean()
        mean_id = float(idt[covered].mean()) if covered.any() else 0.0
        absent_kb = (~covered).sum() * a.win / 1000
        rows.append((n, len(s), strand, cov, 100 * mean_id, absent_kb, classify(cov, mean_id)))
        names.append(n); idents.append(idt)
        print(f'{n}: coverage {cov:.1f}%  est. identity {100 * mean_id:.2f}%  absent ~{absent_kb:.1f} kb')
    with open(a.out + '_summary.tsv', 'w') as f:
        f.write('plasmid\tlength_bp\tstrand\tcoverage_pct\test_identity_pct\tabsent_kb\tclass\n')
        for r in rows:
            f.write('\t'.join(f'{x:.2f}' if isinstance(x, float) else str(x) for x in r) + '\n')
    draw(a.ref, len(ref), names, idents, a.win, a.out + '_rings.png')
    print('wrote', a.out + '_summary.tsv', 'and', a.out + '_rings.png')


if __name__ == '__main__':
    main()

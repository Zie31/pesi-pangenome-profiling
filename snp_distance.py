#!/usr/bin/env python3
"""Pairwise core-SNP distances from a reference-based core alignment (Methods section 8).

REWRITTEN from the Methods text; not the original script. Requires numpy only.

Examples
  # main analysis: VNSEC001 as reference, 25-mer anchors, NJ cross-check with 1,000 bootstraps
  python scripts/snp_distance.py --fasta-dir data/fasta --ref VNSEC001 --k 25 --exclude CP047882 \
         --out results/snp_ref_VNSEC001
  # repeat with other references/k-mer sizes (Methods: SCD6R1a with 31-mers, CUVET23-S48.S with 19-mers)
  python scripts/snp_distance.py --fasta-dir data/fasta --ref SCD6R1a --k 31 --exclude CP047882 --out results/snp_ref_SCD6R1a
  python scripts/snp_distance.py --fasta-dir data/fasta --ref CUVET23-S48.S --k 19 --exclude CP047882 --out results/snp_ref_CUVET
  # direct pairwise alignment of two plasmids (SNPs over aligned bases, % identity)
  python scripts/snp_distance.py --fasta-dir data/fasta --pair SCD6R1a CUVET23-S48.S --k 25
"""
import argparse, glob, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))
from plasmidlib import read_single, align_to_ref, nj_tree, annotate_support

BASES = 'ACGT'


def load(fasta_dir, exclude):
    seqs = {}
    for p in sorted(glob.glob(os.path.join(fasta_dir, '*.fa*'))):
        name = os.path.splitext(os.path.basename(p))[0]
        if any(e in name for e in exclude):
            continue
        seqs[name] = read_single(p)[1]
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fasta-dir', required=True)
    ap.add_argument('--ref')
    ap.add_argument('--k', type=int, default=25)
    ap.add_argument('--max-div', type=float, default=0.10, help='exclude spans with more divergence than this')
    ap.add_argument('--exclude', nargs='*', default=[], help='name fragments to leave out (e.g. the outgroup)')
    ap.add_argument('--nboot', type=int, default=1000)
    ap.add_argument('--out', default='results/snp')
    ap.add_argument('--pair', nargs=2)
    a = ap.parse_args()
    seqs = load(a.fasta_dir, a.exclude)

    if a.pair:                                   # direct pairwise alignment
        r, q = (seqs[n] for n in a.pair)
        aln, strand, chain = align_to_ref(r, q, a.k, a.max_div)
        ok = aln >= 0
        refc = np.array([('ACGT'.find(c)) for c in r], dtype=np.int8)
        valid = ok & (refc >= 0)
        snps = int((aln[valid] != refc[valid]).sum())
        n = int(valid.sum())
        print(f'{a.pair[0]} vs {a.pair[1]}: strand {strand}, aligned bases {n}, SNPs {snps}, '
              f'identity {100 * (1 - snps / n):.2f}%')
        return

    ref = seqs[a.ref]
    names = [a.ref] + [n for n in seqs if n != a.ref]
    M = np.full((len(names), len(ref)), -1, dtype=np.int8)
    M[0] = [BASES.find(c) for c in ref]
    for i, n in enumerate(names[1:], 1):
        aln, strand, chain = align_to_ref(ref, seqs[n], a.k, a.max_div)
        M[i] = aln
        print(f'{n}: strand {strand}, anchors {len(chain)}, aligned {(aln >= 0).sum()} / {len(ref)} ref bases',
              file=sys.stderr)
    # core alignment: reference positions aligned (unambiguous) in ALL plasmids
    core = (M >= 0).all(0)
    sub = M[:, core]
    var = (sub != sub[0]).any(0)
    snp = sub[:, var].astype(int)
    D = (snp[:, None, :] != snp[None, :, :]).sum(2)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out + '_matrix.tsv', 'w') as f:
        f.write('plasmid\t' + '\t'.join(names) + '\n')
        for i, n in enumerate(names):
            f.write(n + '\t' + '\t'.join(map(str, D[i])) + '\n')
    pos = np.flatnonzero(core)[var] + 1
    with open(a.out + '_core_snps.tsv', 'w') as f:
        f.write('ref_position\t' + '\t'.join(names) + '\n')
        for j, p in enumerate(pos):
            f.write(f'{p}\t' + '\t'.join(BASES[snp[i, j]] for i in range(len(names))) + '\n')
    print(f'reference {a.ref} ({len(ref)} bp): core alignment {int(core.sum())} bp, {int(var.sum())} core SNPs')
    if snp.shape[1] > 0 and len(names) >= 4:
        tree = nj_tree(D, names)
        annotate_support(tree, names, snp, nboot=a.nboot)
        open(a.out + '_nj.nwk', 'w').write(tree.newick() + ';\n')
        print(f'NJ tree with {a.nboot} bootstraps written to {a.out}_nj.nwk')


if __name__ == '__main__':
    main()

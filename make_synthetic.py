"""Creates synthetic circular 'plasmids' with KNOWN differences to test the custom scripts."""
import random, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))
from plasmidlib import revcomp
random.seed(7)
out = os.path.join(os.path.dirname(__file__), 'synthetic_fasta'); os.makedirs(out, exist_ok=True)
ref = ''.join(random.choice('ACGT') for _ in range(30000))
def snps(seq, positions):
    s = list(seq)
    for p in positions:
        s[p] = random.choice([c for c in 'ACGT' if c != s[p]])
    return ''.join(s)
def rot(s, n): return s[n:] + s[:n]
def write(name, s):
    open(f'{out}/{name}.fasta', 'w').write(f'>{name}\n' + '\n'.join(s[i:i+70] for i in range(0, len(s), 70)) + '\n')
write('REF', ref)
A = rot(revcomp(snps(ref, [1000, 5000, 9000, 20000, 25000])), 7000)                  # 5 SNPs, revcomp + rotated
B_ = snps(ref, [2000, 3000, 21000, 26000]); B = rot(B_[:10000] + B_[13000:], 12345)   # 4 SNPs + 3 kb deletion
C = snps(ref, [500, 600, 700])                                                          # 3 SNPs
D = snps(ref, [1000, 5000]); D = D[:15000] + 'ACGT' * 250 + D[15000:]                   # 2 SNPs + 1 kb insertion
for n, s in zip('ABCD', [A, B, C, D]): write('P_' + n, s)
print('expected vs REF: A=5 B=4 C=3 D=2 (shared SNP at 1000,5000 between A and D)')
print('deletion in B removes ref 10000-13000 (3 kb) -> ~3.0 kb absent; insertion in D is ignored')

"""Shared helpers: FASTA I/O, k-mer anchoring, circular orientation, reference-based alignment, NJ.

REWRITTEN from the Methods of IMRAD_DRAFT_5952 (sections 8-9). This is NOT the original code.
Only numpy is required.
"""
import bisect
import numpy as np

_COMP = str.maketrans('ACGTacgtN', 'TGCAtgcaN')
CODE = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


def read_fasta(path):
    recs, name, buf = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith('>'):
            if name is not None:
                recs.append((name, ''.join(buf).upper()))
            name, buf = line[1:].split()[0], []
        elif line:
            buf.append(line)
    if name is not None:
        recs.append((name, ''.join(buf).upper()))
    return recs


def read_single(path):
    """Longest record of a FASTA file (the plasmid) as (name, seq)."""
    return max(read_fasta(path), key=lambda r: len(r[1]))


def revcomp(s):
    return s.translate(_COMP)[::-1]


def kmer_positions(seq, k):
    d = {}
    for i in range(len(seq) - k + 1):
        km = seq[i:i + k]
        if 'N' in km:
            continue
        d.setdefault(km, []).append(i)
    return d


def unique_anchors(ref, qry, k):
    """(ref_pos, qry_pos) for k-mers that occur exactly once in both sequences, sorted by ref_pos."""
    rd, qd = kmer_positions(ref, k), kmer_positions(qry, k)
    out = [(p[0], qd[km][0]) for km, p in rd.items()
           if len(p) == 1 and km in qd and len(qd[km]) == 1]
    out.sort()
    return out


def lis_pairs(pairs):
    """Longest strictly increasing subsequence on the 2nd element; pairs sorted by the 1st."""
    tails, idx, prev = [], [], [-1] * len(pairs)
    for i, (_, q) in enumerate(pairs):
        j = bisect.bisect_left(tails, q)
        if j == len(tails):
            tails.append(q)
            idx.append(i)
        else:
            tails[j] = q
            idx[j] = i
        prev[i] = idx[j - 1] if j > 0 else -1
    chain, i = [], (idx[-1] if idx else -1)
    while i != -1:
        chain.append(pairs[i])
        i = prev[i]
    return chain[::-1]


def orient_rotate(ref, qry, k, ncand=60):
    """Resolve the strand and circular start of qry relative to ref.

    Returns (qry_oriented_and_rotated, strand '+'/'-', chain [(ref_pos, qry_pos)] of collinear anchors).
    """
    best = (0, None, None, None)
    for strand, s in (('+', qry), ('-', revcomp(qry))):
        anchors = unique_anchors(ref, s, k)
        if not anchors:
            continue
        L = len(s)
        for _, q0 in anchors[:ncand]:
            shifted = [(r, (q - q0) % L) for r, q in anchors]
            chain = lis_pairs(shifted)
            if len(chain) > best[0]:
                best = (len(chain), strand, q0, chain)
    if best[1] is None:
        raise ValueError('no shared unique k-mers: sequences unrelated or k too large')
    _, strand, q0, chain = best
    s = qry if strand == '+' else revcomp(qry)
    return s[q0:] + s[:q0], strand, chain


def align_to_ref(ref, qry, k=25, max_div=0.10):
    """Reference-based alignment (Methods section 8).

    Anchors are unique k-mers shared by both sequences, chained in order. Spans between consecutive
    anchors are compared base by base only if they have equal length and divergence <= max_div.
    Returns (aln, strand, chain); aln is an int8 array over ref positions:
    0-3 = query base (ACGT) at that reference position, -1 = not aligned.
    """
    q, strand, chain = orient_rotate(ref, qry, k)
    aln = np.full(len(ref), -1, dtype=np.int8)

    def put(rs, qs, n):
        for j in range(n):
            aln[rs + j] = CODE.get(q[qs + j], -1)

    for i, (r, p) in enumerate(chain):
        put(r, p, k)
        if i + 1 < len(chain):
            r2, p2 = chain[i + 1]
            gr, gq = r2 - r, p2 - p
            if gr == gq and gr > k:          # equal-length span between anchors
                rs, qs, n = r + k, p + k, gr - k
                mm = sum(1 for j in range(n) if ref[rs + j] != q[qs + j])
                # divergence is measured over the whole stretch from anchor start to next anchor end
                # (gap + flanking anchors), so a single SNP between two anchors is not scored as 100%
                if mm / (gr + k) <= max_div:
                    put(rs, qs, n)
    return aln, strand, chain


# ---------------------------------------------------------------- neighbor joining
class Node:
    def __init__(self, leaves, name=None):
        self.leaves, self.name, self.kids, self.support = frozenset(leaves), name, [], None

    def newick(self):
        if self.name is not None:
            return self.name
        inner = ','.join(f'{c.newick()}:{l:.6g}' for c, l in self.kids)
        return f'({inner}){"" if self.support is None else int(round(self.support))}'


def nj_tree(D, names):
    """Saitou-Nei neighbor joining; returns an unrooted tree as a trifurcating root Node."""
    D = np.array(D, float)
    nodes = [Node([nm], nm) for nm in names]
    while len(nodes) > 3:
        m = len(nodes)
        r = D.sum(1)
        Q = (m - 2) * D - r[:, None] - r[None, :]
        np.fill_diagonal(Q, np.inf)
        i, j = divmod(int(np.argmin(Q)), m)
        if i > j:
            i, j = j, i
        li = 0.5 * D[i, j] + (r[i] - r[j]) / (2 * (m - 2))
        lj = D[i, j] - li
        u = Node(nodes[i].leaves | nodes[j].leaves)
        u.kids = [(nodes[i], li), (nodes[j], lj)]
        du = 0.5 * (D[i] + D[j] - D[i, j])
        keep = [x for x in range(m) if x not in (i, j)]
        newD = np.zeros((len(keep) + 1, len(keep) + 1))
        newD[:-1, :-1] = D[np.ix_(keep, keep)]
        newD[-1, :-1] = newD[:-1, -1] = du[keep]
        nodes = [nodes[x] for x in keep] + [u]
        D = newD
    a, b, c = nodes
    la = 0.5 * (D[0, 1] + D[0, 2] - D[1, 2])
    lb, lc = D[0, 1] - la, D[0, 2] - la
    root = Node(a.leaves | b.leaves | c.leaves)
    root.kids = [(a, la), (b, lb), (c, lc)]
    return root


def _norm_split(leaves, all_leaves, ref_leaf):
    return leaves if ref_leaf not in leaves else frozenset(all_leaves) - leaves


def tree_splits(root, all_leaves, ref_leaf):
    out, stack, n = set(), [root], len(all_leaves)
    while stack:
        nd = stack.pop()
        stack += [c for c, _ in nd.kids]
        if nd is not root and len(nd.leaves) > 1:
            s = _norm_split(nd.leaves, all_leaves, ref_leaf)
            if 2 <= len(s) <= n - 2:
                out.add(frozenset(s))
    return out


def annotate_support(root, names, snp_matrix, nboot=1000, seed=1):
    """Bootstrap support (%) by resampling variable sites with replacement.
    snp_matrix: (n_taxa, n_sites) integer array in the same order as `names`."""
    rng = np.random.default_rng(seed)
    n, L = snp_matrix.shape
    allset, ref_leaf = set(names), names[0]
    base = tree_splits(root, allset, ref_leaf)
    cnt = {s: 0 for s in base}
    for _ in range(nboot):
        M = snp_matrix[:, rng.integers(0, L, L)]
        D = (M[:, None, :] != M[None, :, :]).sum(2)
        for s in tree_splits(nj_tree(D, names), allset, ref_leaf) & base:
            cnt[s] += 1
    stack = [root]
    while stack:
        nd = stack.pop()
        stack += [c for c, _ in nd.kids]
        if nd is not root and len(nd.leaves) > 1:
            s = frozenset(_norm_split(nd.leaves, allset, ref_leaf))
            if s in cnt:
                nd.support = 100.0 * cnt[s] / nboot
    return cnt

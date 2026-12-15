import itertools
import random
from collections import defaultdict, deque

import numpy as np


# ===================================
# Sampling
# ===================================
def generate_kmers(k):
    """Generate all possible k-mers."""
    return [''.join(p) for p in itertools.product('ACGT', repeat=k)]


def compute_entropy(prob_dist):
    """Compute Shannon entropy of a probability distribution."""
    prob_dist = np.clip(prob_dist, 1e-12, 1)  # Avoid log(0)
    return -np.sum(prob_dist * np.log(prob_dist) / np.log(2))


def sample_simplex_with_entropy(k, target_entropy=None, tol=0.01, max_iter=100):
    """
    Sample from the probability simplex using Dirichlet distribution
    with entropy constraints. Fast but doesn't enforce marginal constraints.
    """
    K = 4 ** k
    if target_entropy is None:
        alpha = np.ones(K)
        return np.random.dirichlet(alpha)

    alpha_low = 0.01
    alpha_high = 100.0
    for _ in range(max_iter):
        alpha = (alpha_low + alpha_high) / 2
        p = np.random.dirichlet(np.full(K, alpha))
        entropy = compute_entropy(p)
        if abs(entropy - target_entropy) < tol:
            return p
        elif entropy > target_entropy:
            alpha_high = alpha
        else:
            alpha_low = alpha
    return p


# ===================================
# Reconstruction
# ===================================
def determine_kmer_counts_balanced(p, kmers, L, k, max_iter=1000, tol=1):
    """
    Convert probabilities to integer k-mer counts while enforcing conservation
    at every (k-1)-mer vertex. More accurate but slightly slower.
    """
    return_dict = {'diff_message': "", 'adjust_message': "", 'counts': {}}
    total_kmers = L - k + 1
    p = np.asarray(p, dtype=float)
    p_dict = dict(zip(kmers, p))
    r = {kmer: total_kmers * p_dict[kmer] for kmer in kmers}

    out_groups = defaultdict(list)
    in_groups = defaultdict(list)
    for kmer in kmers:
        out_groups[kmer[:-1]].append(kmer)
        in_groups[kmer[1:]].append(kmer)

    vertices = set(list(out_groups.keys()) + list(in_groups.keys()))
    for _ in range(max_iter):
        max_diff = 0
        for v in vertices:
            out_sum = sum(r[kmer] for kmer in out_groups.get(v, []))
            in_sum = sum(r[kmer] for kmer in in_groups.get(v, []))
            diff = out_sum - in_sum
            max_diff = max(max_diff, abs(diff))
            if abs(diff) > tol:
                if out_groups.get(v, []):
                    for kmer in out_groups[v]:
                        r[kmer] -= diff / (2 * len(out_groups[v]))
                        if r[kmer] < 0:
                            r[kmer] = 0
                if in_groups.get(v, []):
                    for kmer in in_groups[v]:
                        r[kmer] += diff / (2 * len(in_groups[v]))
        if max_diff < tol:
            break
    else:
        return_dict['adjust_message'] = f"Balance not achieved within max iterations of {max_iter}."

    s = sum(r.values())
    if s > 0:
        for kmer in r:
            r[kmer] *= total_kmers / s

    counts = {}
    for v, group in out_groups.items():
        target = int(round(sum(r[kmer] for kmer in group)))
        for kmer in group:
            counts[kmer] = int(np.floor(r[kmer]))
        current = sum(counts[kmer] for kmer in group)
        rem = target - current
        if rem > 0:
            sorted_group = sorted(group, key=lambda kmer: r[kmer] - np.floor(r[kmer]), reverse=True)
            for kmer in sorted_group[:rem]:
                counts[kmer] += 1

    return_dict['counts'] = counts

    p_final = np.array([counts.get(kmer, 0) / total_kmers for kmer in kmers], dtype=float)
    max_abs_diff = np.max(np.abs(p_final - p))

    # choose one threshold
    final_warning_threshold = 0.01  # 1 percentage point per k-mer

    if max_abs_diff > final_warning_threshold:
        abs_diffs = np.abs(p_final - p)
        mean_abs_diff = np.mean(abs_diffs)
        worst_kmer = kmers[int(np.argmax(abs_diffs))]
        return_dict['diff_message'] = (
            f"The requested k-mer distribution could not be matched exactly, "
            f"so it was adjusted to generate a valid sequence. "
            f"Max deviation: {max_abs_diff:.4f} (at '{worst_kmer}'), "
            f"mean deviation: {mean_abs_diff:.4f}."
        )

    return return_dict


def build_de_bruijn_graph(kmer_counts):
    """
    Build a de Bruijn graph from the k-mer counts.
    """
    graph = defaultdict(list)
    for kmer, count in kmer_counts.items():
        if count > 0:
            prefix = kmer[:-1]
            suffix = kmer[1:]
            graph[prefix].extend([suffix] * count)
    for node in graph:
        random.shuffle(graph[node])
    return graph


# ===================================
# Fix 2 helpers: SCC detection and BFS path
# ===================================
def _find_sccs(graph):
    """
    Find strongly connected components using Kosaraju's algorithm (iterative).
    Only considers non-isolated vertices (those with at least one outgoing edge).
    Returns a list of SCCs, each SCC a set of vertex labels.
    """
    active = set(graph.keys())  # vertices with outgoing edges

    # Build reverse graph
    reverse_graph = defaultdict(list)
    for v in graph:
        for u in graph[v]:
            reverse_graph[u].append(v)
            active.add(u)
    active = {v for v in active if graph.get(v)}  # keep only non-isolated

    # Pass 1: DFS on forward graph, record finish order
    visited = set()
    finish_order = []
    for start in active:
        if start in visited:
            continue
        stack = [(start, iter(graph.get(start, [])))]
        visited.add(start)
        while stack:
            node, children = stack[-1]
            try:
                child = next(children)
                if child not in visited:
                    visited.add(child)
                    stack.append((child, iter(graph.get(child, []))))
            except StopIteration:
                finish_order.append(node)
                stack.pop()

    # Pass 2: DFS on reverse graph in reverse finish order
    visited2 = set()
    sccs = []
    for start in reversed(finish_order):
        if start in visited2 or start not in active:
            continue
        component = set()
        stack = [start]
        visited2.add(start)
        while stack:
            node = stack.pop()
            component.add(node)
            for nb in reverse_graph.get(node, []):
                if nb not in visited2:
                    visited2.add(nb)
                    stack.append(nb)
        sccs.append(component)

    return sccs


def _bfs_path_debruijn(src, dst):
    """
    BFS shortest path from src to dst in the *complete* De Bruijn graph on Σ^{k-1}.
    Returns the ordered list of k-mer strings labelling the path edges.
    The complete De Bruijn graph on Σ^{k-1} is strongly connected for k ≥ 2,
    so this always succeeds.
    """
    if src == dst:
        return []
    queue = deque([(src, [])])
    visited = {src}
    while queue:
        node, path = queue.popleft()
        for a in 'ACGT':
            nxt = node[1:] + a  # successor (k-1)-mer
            edge = node + a  # k-mer labelling this edge
            new_path = path + [edge]
            if nxt == dst:
                return new_path
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, new_path))
    return []  # never reached for k ≥ 2


def _add_path_to_graph(graph, path_kmers):
    """Add the edges of a k-mer path to the multigraph."""
    for kmer in path_kmers:
        prefix, suffix = kmer[:-1], kmer[1:]
        if prefix not in graph:
            graph[prefix] = []
        graph[prefix].append(suffix)


# ===================================
# Fix 1 + Fix 2: balance then connectivity
# ===================================
def fix_balance_and_connectivity(graph):
    """
    Make the De Bruijn multigraph suitable for an Eulerian circuit by:

    Fix 1 — Exact marginal balance (Theorem 4.4 precondition):
        Every vertex must have equal in-degree and out-degree.
        Any post-rounding imbalance δ(v) = out(v) − in(v) is corrected by
        adding a BFS path in the *complete* De Bruijn graph from each deficit
        vertex (δ < 0) to a paired surplus vertex (δ > 0).  Each such path
        adds one out-edge to the deficit vertex and one in-edge to the surplus
        vertex; all internal vertices remain balanced.

    Fix 2 — Strong connectivity (Theorem 4.4 construction):
        After balance is ensured, strongly connected components are detected
        (Kosaraju).  A directed BFS path is added between each consecutive
        pair of SCCs in a cyclic order C_1→C_2→…→C_t→C_1.  The cyclic
        arrangement guarantees that every SCC representative gains exactly one
        extra in-edge and one extra out-edge, preserving balance.
        At most (t−1)·(k−1) ≤ (k−1)·4^{k−1} edges are added (B in the paper).

    Returns (augmented_graph, n_added).
    """
    if not graph:
        return graph, 0

    # Ensure every neighbour vertex exists as a key so degree counts are complete
    for v in list(graph.keys()):
        for u in graph[v]:
            if u not in graph:
                graph[u] = []

    n_added = 0

    # ---- Fix 1: balance ----
    in_deg = defaultdict(int)
    for v in graph:
        for u in graph[v]:
            in_deg[u] += 1

    imbalance = {v: len(graph[v]) - in_deg.get(v, 0) for v in graph}
    surplus = {v: d for v, d in imbalance.items() if d > 0}
    deficit = {v: -d for v, d in imbalance.items() if d < 0}

    surplus_iter = list(surplus.items())
    deficit_iter = list(deficit.items())
    si = di = 0

    while si < len(surplus_iter) and di < len(deficit_iter):
        sv, s_rem = surplus_iter[si]
        dv, d_rem = deficit_iter[di]
        steps = min(s_rem, d_rem)
        for _ in range(steps):
            # Path from deficit → surplus: adds out-edge to dv, in-edge to sv
            path = _bfs_path_debruijn(dv, sv)
            _add_path_to_graph(graph, path)
            n_added += len(path)
        surplus_iter[si] = (sv, s_rem - steps)
        deficit_iter[di] = (dv, d_rem - steps)
        if surplus_iter[si][1] == 0:
            si += 1
        if deficit_iter[di][1] == 0:
            di += 1

    # ---- Fix 2: strong connectivity ----
    sccs = _find_sccs(graph)
    t = len(sccs)
    if t > 1:
        for i in range(t):
            v_src = next(iter(sccs[i]))
            v_dst = next(iter(sccs[(i + 1) % t]))
            if v_src == v_dst:
                continue
            path = _bfs_path_debruijn(v_src, v_dst)
            _add_path_to_graph(graph, path)
            n_added += len(path)

    return graph, n_added


# ===================================
# Fix 4: Eulerian circuit
# ===================================
def find_eulerian_circuit(graph):
    """
    Find an Eulerian circuit in a balanced, strongly connected De Bruijn graph
    using Hierholzer's algorithm.  Starting vertex is arbitrary (any node with
    outgoing edges); the circuit returns to the start.

    Preconditions (guaranteed by fix_balance_and_connectivity):
      • every vertex has in-degree == out-degree
      • the subgraph of non-isolated vertices is strongly connected
    """
    if not graph:
        return []

    start_node = next(iter(graph))
    path = []
    stack = [start_node]
    local_graph = {node: deque(neighbors) for node, neighbors in graph.items()}

    while stack:
        current = stack[-1]
        if local_graph.get(current):
            stack.append(local_graph[current].popleft())
        else:
            path.append(stack.pop())
    return path[::-1]


def reconstruct_sequence(path):
    """Reconstruct a sequence from an Eulerian circuit."""
    if not path:
        return ""
    sequence = path[0]
    for node in path[1:]:
        sequence += node[-1]
    return sequence


# ===================================
# Generate DNA Sequence
# ===================================
def generate_dna_sequence(k, L, p_input=None, target_entropy=None):
    """
    DNA sequence generation grounded in Theorem 4.4
    (He, Kari, Millan Arias — "A Framework Linking CGR and k-mer Frequencies").

    Pipeline
    --------
    1. Sample or accept a k-mer probability distribution p.
    2. Convert p to integer k-mer counts satisfying approximate marginal
       balance (determine_kmer_counts_balanced).
    3. Build the De Bruijn multigraph G(c).
    4. Fix 1 + Fix 2: add BFS paths to restore exact marginal balance and
       strong connectivity (fix_balance_and_connectivity).
    5. Fix 4: find an Eulerian circuit and reconstruct the DNA sequence.

    Error bound (Theorem 4.4)
    -------------------------
    The L1 distance between the empirical k-mer distribution of the output
    and the target θ = c / N satisfies

        ‖θ_s − θ‖₁  ≤  ε_min  =  2B / (N + B)

    where N = L − k + 1 and B ≤ (k − 1)·4^{k−1} is the number of edges
    added for connectivity.  epsilon_min is returned inside kmer_counts.

    Args
    ----
    k             : k-mer length
    L             : desired sequence length
    p_input       : optional input distribution (slider mode)
    target_entropy: optional target entropy for sampling

    Returns
    -------
    sequence   : generated DNA sequence (str)
    kmer_counts: dict with keys 'counts', 'diff_message', 'adjust_message',
                 'epsilon_min'
    p          : k-mer probability distribution used (np.ndarray)
    """
    kmers = generate_kmers(k)

    if p_input is None:
        if target_entropy is None:
            target_entropy = (0.94 * k) * np.log(4) / np.log(2)
        p = sample_simplex_with_entropy(k, target_entropy=target_entropy)
    else:
        p_input = np.array(p_input)
        p = np.exp(p_input) / np.sum(np.exp(p_input))

    # Step 1: approximate balanced integer counts
    kmer_counts = determine_kmer_counts_balanced(p, kmers, L, k)

    # Steps 3–5: build graph, fix balance + connectivity, find Eulerian circuit
    graph = build_de_bruijn_graph(kmer_counts['counts'])
    graph, _ = fix_balance_and_connectivity(graph)
    # Re-shuffle after augmentation so connectivity/balance edges are randomly
    # interleaved with original edges, not always appended at the tail.
    for node in graph:
        random.shuffle(graph[node])
    circuit = find_eulerian_circuit(graph)
    sequence = reconstruct_sequence(circuit)

    # Theorem 4.4 error bound
    n_kmers = L - k + 1
    b_max = (k - 1) * (4 ** (k - 1))
    kmer_counts['epsilon_min'] = 2 * b_max / (n_kmers + b_max)

    return sequence, kmer_counts, p

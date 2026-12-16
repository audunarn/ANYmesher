"""Deterministic perfect matching for the admissible triangle dual graph."""
from collections import deque


def perfect_matching(adjacency, check=None):
    """Find disjoint pairs covering all vertices, or return None.

    Edmonds' alternating tree search contracts odd cycles within each
    augmentation. Start with short greedy pairs, then repair them as needed.
    All search state is private. A failed root rules out a perfect matching:
    the symmetric difference with one would expose an augmenting path there.
    """
    if len(adjacency) % 2:
        return None
    order = sorted(adjacency, key=lambda u: (len(adjacency[u]), u))
    neighbors = {u: sorted(adjacency[u], key=lambda v: (len(adjacency[v]), v)) for u in order}
    mate = {}

    def checkpoint():
        if check is not None:
            check("quad-first:complete-pairing")

    for i, u in enumerate(order):
        if i % 512 == 0:
            checkpoint()
        if u not in mate:
            for v in neighbors[u]:
                if v not in mate:
                    mate[u], mate[v] = v, u
                    break

    def augment(root):
        queue = deque([root])
        outer = {root}
        parent = {}
        base = {}

        def representative(u):
            return base.get(u, u)

        def ancestors(u):
            u = representative(u)
            while True:
                yield u
                if u == root:
                    return
                u = representative(parent[mate[u]])

        def contract(a, b):
            # Two even-depth vertices connect. Reverse predecessor links
            # on the stems so augmentation will lift through the odd cycle.
            path = set(ancestors(a))
            common = next(x for x in ancestors(b) if x in path)
            folded = set()
            for u, child in ((a, b), (b, a)):
                while representative(u) != common:
                    v = mate[u]
                    folded.update((representative(u), representative(v)))
                    parent[u] = child
                    u, child = parent[v], v
            for u in sorted(outer | parent.keys()):
                if representative(u) in folded:
                    base[u] = common
                    if u not in outer:
                        outer.add(u)
                        queue.append(u)

        steps = 0
        while queue:
            if steps % 256 == 0:
                checkpoint()
            steps += 1
            u = queue.popleft()
            for v in neighbors[u]:
                if representative(v) == representative(u) or mate.get(u) == v:
                    continue
                if v in outer:
                    contract(u, v)
                elif v not in parent:
                    parent[v] = u
                    if v not in mate:
                        while v is not None:
                            p = parent[v]
                            prev = mate.get(p)
                            mate[p], mate[v] = v, p
                            v = prev
                        return True
                    outer.add(mate[v])
                    queue.append(mate[v])
        return False

    for u in order:
        if u not in mate and not augment(u):
            return None
    return [(u, mate[u]) for u in sorted(mate) if u < mate[u]]

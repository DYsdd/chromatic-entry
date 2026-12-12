import sys, os
sys.setrecursionlimit(10000)

def greedy_ub(adj, n, order):
    color = [-1]*n; ub = 0
    for v in order:
        used = 0; nb = adj[v]
        while nb:
            b = nb & -nb; c = color[b.bit_length()-1]; nb ^= b
            if c >= 0: used |= 1 << c
        c = (~used & -~used).bit_length()-1 if False else 0
        while used >> c & 1: c += 1
        color[v] = c
        if c >= ub: ub = c+1
    return ub

def dsatur_ub(adj, n):
    color = [-1]*n; sat = [0]*n
    deg = [a.bit_count() for a in adj]; ub = 0
    for _ in range(n):
        best = -1; bestkey = -1
        for v in range(n):
            if color[v] < 0:
                key = sat[v].bit_count()*64 + deg[v]
                if key > bestkey: bestkey = key; best = v
        v = best; used = sat[v]; c = 0
        while used >> c & 1: c += 1
        color[v] = c
        if c >= ub: ub = c+1
        nb = adj[v]; bit = 1 << c
        while nb:
            b = nb & -nb; u = b.bit_length()-1; nb ^= b
            if color[u] < 0: sat[u] |= bit
    return ub

def max_clique(adj, verts):
    best = [0]
    def color_sort(P):
        res = []; uncolored = P[:]; color = 0
        while uncolored:
            color += 1; avail = uncolored[:]
            while avail:
                v = avail.pop(); res.append((v, color)); uncolored.remove(v)
                av = adj[v]
                avail = [u for u in avail if not (av >> u) & 1]
        return res
    def expand(P, depth):
        for i in range(len(P)-1, -1, -1):
            v, c = P[i]
            if depth + c <= best[0]: return
            av = adj[v]
            newP = color_sort([u for u, _ in P[:i] if (av >> u) & 1])
            if newP: expand(newP, depth+1)
            elif depth+1 > best[0]: best[0] = depth+1
    expand(color_sort(verts), 0)
    return best[0]

def colorable(adj, n, k, fail):
    # maximal-independent-set branching
    def rec(V, k):
        while True:
            if not V: return True
            if k <= 0: return False
            if k == 1:
                m = V
                while m:
                    b = m & -m; v = b.bit_length()-1; m ^= b
                    if adj[v] & V: return False
                return True
            if V.bit_count() <= k: return True
            key = (V, k)
            if key in fail: return False
            removed = False; m = V
            while m:
                b = m & -m; v = b.bit_length()-1; m ^= b
                if (adj[v] & V).bit_count() < k:
                    V &= ~b; removed = True
            if not removed: break
        if not V: return True
        key = (V, k)
        if key in fail: return False
        # max-degree vertex
        v = -1; bestd = -1; m = V
        while m:
            b = m & -m; u = b.bit_length()-1; m ^= b
            d = (adj[u] & V).bit_count()
            if d > bestd: bestd = d; v = u
        cand = V & ~adj[v] & ~(1 << v)
        results = []
        # Bron-Kerbosch maximal independent sets containing v
        def bk(R, P, X):
            if not P and not X:
                results.append(R); return
            piv = ((P|X) & -(P|X)).bit_length()-1
            cand_iter = P & adj[piv]
            if P >> piv & 1: cand_iter |= 1 << piv
            m = cand_iter
            while m:
                b = m & -m; u = b.bit_length()-1; m ^= b
                bk(R | b, P & ~adj[u] & ~b, X & ~adj[u] & ~b)
                P &= ~b; X |= b
        bk(1 << v, cand, 0)
        results.sort(key=lambda s: -s.bit_count())
        for S in results:
            if rec(V & ~S, k-1): return True
        fail.add(key)
        return False
    return rec((1 << n) - 1, k)

def chromatic(adj, n):
    if n == 0: return 0
    deg = [a.bit_count() for a in adj]
    if max(deg) == 0: return 1
    order = sorted(range(n), key=lambda v: -deg[v])
    ub = greedy_ub(adj, n, order)
    u2 = dsatur_ub(adj, n)
    if u2 < ub: ub = u2
    lb = max_clique(adj, order)
    if lb >= ub: return ub
    full = (1 << n) - 1
    comp = [full & ~adj[v] & ~(1 << v) for v in range(n)]
    alpha = max_clique(comp, order)
    lb2 = -(-n // alpha)
    if lb2 > lb: lb = lb2
    if lb >= ub: return ub
    fail = set()
    for k in range(lb, ub):
        if colorable(adj, n, k, fail): return k
    return ub

def solve(data):
    nums = list(map(int, data.split()))
    if not nums: return ''
    t = nums[0]; idx = 1; out = []; cache = {}
    for _ in range(t):
        n = nums[idx]; m = nums[idx+1]; idx += 2
        adj = [0]*n
        for _ in range(m):
            u = nums[idx]; v = nums[idx+1]; idx += 2
            adj[u] |= 1 << v; adj[v] |= 1 << u
        key = (n, tuple(adj)); r = cache.get(key)
        if r is None:
            r = chromatic(adj, n); cache[key] = r
        out.append(str(r))
    return '\n'.join(out) + '\n'

def main():
    if os.path.isdir('/input'):
        files = os.listdir('/input')
        if files:
            f = files[0]
            with open('/input/' + f, 'rb') as fh: data = fh.read()
            res = solve(data)
            os.makedirs('/output', exist_ok=True)
            base = f[:-3] if f.endswith('.in') else f
            with open('/output/' + base + '.out', 'w') as fh: fh.write(res)
            return
    sys.stdout.write(solve(sys.stdin.buffer.read()))

if __name__ == '__main__':
    main()

import os
import sys

if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:
    def _popcount(x):
        return bin(x).count("1")


def _extract_subgraph(adj, mask):
    verts = []
    m = mask
    while m:
        lsb = m & -m
        verts.append(lsb.bit_length() - 1)
        m ^= lsb
    k = len(verts)
    sub_adj = [0] * k
    for i in range(k):
        row = adj[verts[i]] & mask
        if row:
            new_row = 0
            for j in range(i + 1, k):
                if (row >> verts[j]) & 1:
                    new_row |= 1 << j
                    sub_adj[j] |= 1 << i
            sub_adj[i] |= new_row
    return k, sub_adj


def _is_bipartite_mask(adj, mask):
    rem = mask
    while rem:
        start = rem & -rem
        rem ^= start
        c0 = start
        c1 = 0
        frontier = start
        side = 0
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                f ^= b
                nxt |= adj[b.bit_length() - 1]
            nxt &= mask
            if side == 0:
                if nxt & c0:
                    return False
                nxt &= ~c1
                c1 |= nxt
            else:
                if nxt & c1:
                    return False
                nxt &= ~c0
                c0 |= nxt
            rem &= ~nxt
            frontier = nxt
            side ^= 1
    return True


def _is_independent_mask(adj, mask):
    m = mask
    while m:
        b = m & -m
        m ^= b
        if adj[b.bit_length() - 1] & m:
            return False
    return True


def _max_matching_blossom(n, adj):
    """Edmonds' Blossom algorithm for exact maximum cardinality matching."""
    match = [-1] * n
    # Greedy initial matching
    for u in range(n):
        if match[u] == -1:
            nb = adj[u]
            while nb:
                b = nb & -nb
                nb ^= b
                v = b.bit_length() - 1
                if match[v] == -1:
                    match[u] = v
                    match[v] = u
                    break

    # Precompute neighbor lists for fast traversal
    nbrs = []
    for u in range(n):
        lst = []
        nb = adj[u]
        while nb:
            b = nb & -nb
            nb ^= b
            lst.append(b.bit_length() - 1)
        nbrs.append(lst)

    def lca(a, b, base, p):
        used = [False] * n
        while True:
            a = base[a]
            used[a] = True
            if match[a] == -1:
                break
            a = p[match[a]]
        while True:
            b = base[b]
            if used[b]:
                return b
            b = p[match[b]]

    def mark_path(v, b, children, base, p, blossom):
        while base[v] != b:
            blossom[base[v]] = blossom[base[match[v]]] = True
            p[v] = children
            children = match[v]
            v = p[match[v]]

    def find_path(root):
        used = [False] * n
        p = [-1] * n
        base = list(range(n))
        used[root] = True
        q = [root]
        qi = 0
        while qi < len(q):
            v = q[qi]
            qi += 1
            for to in nbrs[v]:
                if base[v] == base[to] or match[v] == to:
                    continue
                if to == root or (match[to] != -1 and p[match[to]] != -1):
                    curbase = lca(v, to, base, p)
                    blossom = [False] * n
                    mark_path(v, curbase, to, base, p, blossom)
                    mark_path(to, curbase, v, base, p, blossom)
                    for i in range(n):
                        if blossom[base[i]]:
                            base[i] = curbase
                            if not used[i]:
                                used[i] = True
                                q.append(i)
                elif p[to] == -1:
                    p[to] = v
                    if match[to] == -1:
                        return to, p
                    to2 = match[to]
                    used[to2] = True
                    q.append(to2)
        return -1, p

    for i in range(n):
        if match[i] == -1:
            v, p = find_path(i)
            while v != -1:
                pv = p[v]
                ppv = match[pv]
                match[v] = pv
                match[pv] = v
                v = ppv

    cnt = 0
    for u in range(n):
        if match[u] > u:
            cnt += 1
    return cnt


def _max_clique_bbmc(n, adj):
    """Tomita / BBMC bitmask exact maximum clique."""
    popcount = _popcount
    order_init = sorted(range(n), key=lambda v: popcount(adj[v]), reverse=True)
    init_c = 0
    cand = (1 << n) - 1
    for v in order_init:
        if (cand >> v) & 1:
            init_c |= 1 << v
            cand &= adj[v]
    best_mask = init_c
    best_size = popcount(init_c)

    def expand(p_mask, cur_mask, cur_size):
        nonlocal best_mask, best_size
        verts = []
        bounds = []
        c = 0
        rem = p_mask
        while rem:
            c += 1
            q = rem
            while q:
                lsb = q & -q
                v = lsb.bit_length() - 1
                verts.append(v)
                bounds.append(c)
                rem ^= lsb
                q ^= lsb
                q &= ~adj[v]

        for i in range(len(verts) - 1, -1, -1):
            if cur_size + bounds[i] <= best_size:
                return
            v = verts[i]
            v_bit = 1 << v
            nxt_p = p_mask & adj[v]
            if nxt_p:
                expand(nxt_p, cur_mask | v_bit, cur_size + 1)
            else:
                if cur_size + 1 > best_size:
                    best_size = cur_size + 1
                    best_mask = cur_mask | v_bit
            p_mask ^= v_bit

    expand((1 << n) - 1, 0, 0)
    return best_size, best_mask


def _greedy_dsatur(n, adj, clique_mask):
    popcount = _popcount
    nbr_colors = [0] * n
    uncolored = (1 << n) - 1
    num_colors = 0

    cm = clique_mask
    while cm:
        b = cm & -cm
        cm ^= b
        v = b.bit_length() - 1
        uncolored ^= b
        c_bit = 1 << num_colors
        num_colors += 1
        nb = adj[v] & uncolored
        while nb:
            nb_b = nb & -nb
            nb ^= nb_b
            nbr_colors[nb_b.bit_length() - 1] |= c_bit

    while uncolored:
        best_v = -1
        best_sat = -1
        best_deg = -1
        m = uncolored
        while m:
            b = m & -m
            m ^= b
            v = b.bit_length() - 1
            sat = popcount(nbr_colors[v])
            if sat > best_sat:
                best_sat = sat
                best_deg = popcount(adj[v] & uncolored)
                best_v = v
            elif sat == best_sat:
                deg = popcount(adj[v] & uncolored)
                if deg > best_deg:
                    best_deg = deg
                    best_v = v

        used = nbr_colors[best_v]
        avail_bit = (~used) & (used + 1)
        c = avail_bit.bit_length() - 1
        if c >= num_colors:
            num_colors = c + 1
        uncolored ^= 1 << best_v
        nb = adj[best_v] & uncolored
        while nb:
            nb_b = nb & -nb
            nb ^= nb_b
            nbr_colors[nb_b.bit_length() - 1] |= avail_bit

    return num_colors


def _greedy_smallest_last(n, adj):
    popcount = _popcount
    rem = (1 << n) - 1
    order = [0] * n
    for idx in range(n - 1, -1, -1):
        best_v = -1
        best_deg = n + 1
        m = rem
        while m:
            b = m & -m
            m ^= b
            v = b.bit_length() - 1
            d = popcount(adj[v] & rem)
            if d < best_deg:
                best_deg = d
                best_v = v
        order[idx] = best_v
        rem ^= 1 << best_v

    nbr_colors = [0] * n
    num_colors = 0
    for v in order:
        used = nbr_colors[v]
        avail_bit = (~used) & (used + 1)
        c = avail_bit.bit_length() - 1
        if c >= num_colors:
            num_colors = c + 1
        nb = adj[v]
        while nb:
            nb_b = nb & -nb
            nb ^= nb_b
            nbr_colors[nb_b.bit_length() - 1] |= avail_bit
    return num_colors


def _can_color_dsatur(n, adj, k, clique_mask, node_budget=0):
    """
    Exact bitmask DSATUR decision solver with incremental saturation tracking,
    O(1)-queued forced-color unit propagation, and symmetry breaking.
    Returns:
      > 0 : valid coloring found (exact number of colors used <= k)
        0 : proven impossible (UNSAT)
       -1 : node_budget exceeded (inconclusive)
    """
    popcount = _popcount
    full_k = (1 << k) - 1
    nbr_colors = [0] * n
    sat = [0] * n
    uncolored = (1 << n) - 1
    num_colors = 0

    cm = clique_mask
    while cm:
        b = cm & -cm
        cm ^= b
        v = b.bit_length() - 1
        uncolored ^= b
        c_bit = 1 << num_colors
        num_colors += 1
        nb = adj[v] & uncolored
        while nb:
            nb_b = nb & -nb
            nb ^= nb_b
            w = nb_b.bit_length() - 1
            nbr_colors[w] |= c_bit
            sat[w] += 1

    if num_colors > k:
        return 0

    init_forced = 0
    m = uncolored
    while m:
        b = m & -m
        m ^= b
        s = sat[b.bit_length() - 1]
        if s >= k:
            return 0
        if s == k - 1:
            init_forced |= b

    nodes = 0
    km1 = k - 1

    def dfs(uncol, used_cnt, forced_mask):
        nonlocal nodes
        if uncol == 0:
            return used_cnt
        if node_budget:
            nodes += 1
            if nodes > node_budget:
                return -1

        forced_stack = []
        ok = True

        # Propagate all forced vertices (sat == k - 1) without rescanning uncol
        while forced_mask:
            fb = forced_mask & -forced_mask
            forced_mask ^= fb
            if not (uncol & fb):
                continue
            fv = fb.bit_length() - 1
            if sat[fv] >= k:
                ok = False
                break
            avail = full_k ^ nbr_colors[fv]
            c_idx = avail.bit_length() - 1
            if c_idx >= used_cnt:
                c_idx = used_cnt
                avail = 1 << c_idx
                used_cnt += 1
            uncol ^= fb
            changed = 0
            nb = adj[fv] & uncol
            while nb:
                nb_b = nb & -nb
                nb ^= nb_b
                w = nb_b.bit_length() - 1
                if not (nbr_colors[w] & avail):
                    nbr_colors[w] |= avail
                    ns = sat[w] + 1
                    sat[w] = ns
                    changed |= nb_b
                    if ns == k:
                        ok = False
                        break
                    if ns == km1:
                        forced_mask |= nb_b
            forced_stack.append((avail, changed))
            if not ok:
                break
            if uncol == 0:
                return used_cnt

        if not ok:
            for i in range(len(forced_stack) - 1, -1, -1):
                c_bit, chg = forced_stack[i]
                while chg:
                    nb_b = chg & -chg
                    chg ^= nb_b
                    w = nb_b.bit_length() - 1
                    nbr_colors[w] ^= c_bit
                    sat[w] -= 1
            return 0

        # Pick uncolored vertex with maximum sat, tie-break by max uncolored degree
        best_v = -1
        best_sat = -1
        best_deg = -1
        m = uncol
        while m:
            b = m & -m
            m ^= b
            v = b.bit_length() - 1
            s = sat[v]
            if s > best_sat:
                best_sat = s
                best_deg = popcount(adj[v] & uncol)
                best_v = v
            elif s == best_sat:
                deg = popcount(adj[v] & uncol)
                if deg > best_deg:
                    best_deg = deg
                    best_v = v

        v_bit = 1 << best_v
        next_uncol = uncol ^ v_bit
        used_mask = (1 << used_cnt) - 1
        opts = used_mask & ~nbr_colors[best_v]
        adj_v_next = adj[best_v] & next_uncol

        while opts:
            c_bit = opts & -opts
            opts ^= c_bit
            changed = 0
            nxt_forced = 0
            nb = adj_v_next
            dead = False
            while nb:
                nb_b = nb & -nb
                nb ^= nb_b
                w = nb_b.bit_length() - 1
                if not (nbr_colors[w] & c_bit):
                    nbr_colors[w] |= c_bit
                    ns = sat[w] + 1
                    sat[w] = ns
                    changed |= nb_b
                    if ns == k:
                        dead = True
                        break
                    if ns == km1:
                        nxt_forced |= nb_b
            if not dead:
                res = dfs(next_uncol, used_cnt, nxt_forced)
                if res != 0:
                    return res
            chg = changed
            while chg:
                nb_b = chg & -chg
                chg ^= nb_b
                w = nb_b.bit_length() - 1
                nbr_colors[w] ^= c_bit
                sat[w] -= 1

        if used_cnt < k:
            c_bit = 1 << used_cnt
            changed = 0
            nxt_forced = 0
            nb = adj_v_next
            dead = False
            while nb:
                nb_b = nb & -nb
                nb ^= nb_b
                w = nb_b.bit_length() - 1
                nbr_colors[w] |= c_bit
                ns = sat[w] + 1
                sat[w] = ns
                changed |= nb_b
                if ns == k:
                    dead = True
                    break
                if ns == km1:
                    nxt_forced |= nb_b
            if not dead:
                res = dfs(next_uncol, used_cnt + 1, nxt_forced)
                if res != 0:
                    return res
            chg = changed
            while chg:
                nb_b = chg & -chg
                chg ^= nb_b
                w = nb_b.bit_length() - 1
                nbr_colors[w] ^= c_bit
                sat[w] -= 1

        for i in range(len(forced_stack) - 1, -1, -1):
            c_bit, chg = forced_stack[i]
            while chg:
                nb_b = chg & -chg
                chg ^= nb_b
                w = nb_b.bit_length() - 1
                nbr_colors[w] ^= c_bit
                sat[w] -= 1
        return 0

    return dfs(uncolored, num_colors, init_forced)


def _can_color_mis(n, adj, k, alpha=0, node_budget=0):
    """
    Memoized Maximal Independent Set (Lawler-style) k-colorability check.
    Returns:
      1 : k-colorable (SAT)
      0 : proven not k-colorable (UNSAT)
     -1 : node_budget exceeded (inconclusive)
    """
    popcount = _popcount
    all_mask = (1 << n) - 1
    comp_adj = [all_mask ^ (1 << i) ^ adj[i] for i in range(n)]
    if alpha <= 0:
        alpha = n
    dead_k = {}
    nodes = 0

    def solve(mask, rem_k):
        nonlocal nodes
        if mask == 0:
            return 1
        sz = popcount(mask)
        if sz <= rem_k:
            return 1
        if sz > rem_k * alpha:
            return 0
        if rem_k == 1:
            return 1 if _is_independent_mask(adj, mask) else 0
        if rem_k == 2:
            return 1 if _is_bipartite_mask(adj, mask) else 0

        if node_budget:
            nodes += 1
            if nodes > node_budget:
                return -1

        while True:
            peeled = 0
            m = mask
            while m:
                b = m & -m
                m ^= b
                if popcount(adj[b.bit_length() - 1] & mask) < rem_k:
                    peeled |= b
            if not peeled:
                break
            mask ^= peeled
            sz = popcount(mask)
            if sz <= rem_k:
                return 1

        if sz > rem_k * alpha:
            return 0

        if dead_k.get(mask, 0) >= rem_k:
            return 0

        best_v = -1
        best_nondeg = n + 1
        m = mask
        while m:
            b = m & -m
            m ^= b
            v = b.bit_length() - 1
            nd = popcount(comp_adj[v] & mask)
            if nd < best_nondeg:
                best_nondeg = nd
                best_v = v
                if nd == 0:
                    break

        v_bit = 1 << best_v
        if best_nondeg == 0:
            res = solve(mask ^ v_bit, rem_k - 1)
            if res == 0:
                dead_k[mask] = rem_k
            return res

        mis_list = []

        def bk(r_mask, p_mask, x_mask):
            if p_mask == 0 and x_mask == 0:
                mis_list.append(r_mask)
                return
            px = p_mask | x_mask
            pivot_nb = 0
            best_cnt = -1
            u_iter = px
            while u_iter:
                b = u_iter & -u_iter
                u_iter ^= b
                nb = comp_adj[b.bit_length() - 1] & p_mask
                cnt = popcount(nb)
                if cnt > best_cnt:
                    best_cnt = cnt
                    pivot_nb = nb

            cands = p_mask & ~pivot_nb
            while cands:
                b = cands & -cands
                cands ^= b
                w = b.bit_length() - 1
                cw = comp_adj[w]
                bk(r_mask | b, p_mask & cw, x_mask & cw)
                p_mask ^= b
                x_mask |= b

        bk(v_bit, comp_adj[best_v] & mask, 0)
        mis_list.sort(key=popcount, reverse=True)

        rem_limit = (rem_k - 1) * alpha
        for ind in mis_list:
            nxt = mask ^ ind
            if popcount(nxt) > rem_limit:
                continue
            res = solve(nxt, rem_k - 1)
            if res != 0:
                return res

        dead_k[mask] = rem_k
        return 0

    res = solve(all_mask, k)
    return k if res == 1 else res


def _solve_connected(n, adj, lb):
    popcount = _popcount
    if n <= lb:
        return lb

    if lb < 2:
        lb = 2
    if n <= lb:
        return lb

    all_mask = (1 << n) - 1
    if _is_bipartite_mask(adj, all_mask):
        return lb

    if lb < 3:
        lb = 3
    if n <= lb:
        return lb

    # Iterative exact reductions: degree < lb peeling & dominated vertex deletion
    active = all_mask
    reduced = False
    while True:
        changed = False
        while True:
            peeled = 0
            m = active
            while m:
                b = m & -m
                m ^= b
                if popcount(adj[b.bit_length() - 1] & active) < lb:
                    peeled |= b
            if not peeled:
                break
            active ^= peeled
            changed = True
            reduced = True
            if popcount(active) <= lb:
                return lb

        m = active
        while m:
            b = m & -m
            m ^= b
            if not (active & b):
                continue
            u = b.bit_length() - 1
            nu = adj[u] & active
            non_nbrs = active & ~nu & ~b
            while non_nbrs:
                vb = non_nbrs & -non_nbrs
                non_nbrs ^= vb
                if (nu & adj[vb.bit_length() - 1]) == nu:
                    active ^= b
                    changed = True
                    reduced = True
                    break
            if popcount(active) <= lb:
                return lb

        if not changed:
            break

    if reduced:
        sub_n, sub_adj = _extract_subgraph(adj, active)
        return _solve_graph(sub_n, sub_adj, lb)

    # Co-component decomposition (connected components of complement graph)
    co_comps = []
    rem = all_mask
    while rem:
        start = rem & -rem
        rem ^= start
        comp = start
        frontier = start
        while frontier:
            b = frontier & -frontier
            frontier ^= b
            v = b.bit_length() - 1
            nxt = (~adj[v]) & rem
            if nxt:
                comp |= nxt
                frontier |= nxt
                rem ^= nxt
        co_comps.append(comp)

    if len(co_comps) >= 2:
        singletons = 0
        non_single = []
        for cm in co_comps:
            sz = popcount(cm)
            if sz == 1:
                singletons += 1
            else:
                sub_n, sub_adj = _extract_subgraph(adj, cm)
                ub_i = _greedy_dsatur(sub_n, sub_adj, 0)
                non_single.append((sub_n, sub_adj, ub_i))

        rem_ub = sum(x[2] for x in non_single)
        if singletons + rem_ub <= lb:
            return lb

        total = singletons
        for sub_n, sub_adj, ub_i in non_single:
            rem_ub -= ub_i
            total += _solve_graph(sub_n, sub_adj, 0)
            if total + rem_ub <= lb:
                return lb
        return total if total > lb else lb

    # Exact maximum clique lower bound (BBMC)
    clq_size, clq_mask = _max_clique_bbmc(n, adj)
    if clq_size > lb:
        lb = clq_size
        if n <= lb:
            return lb
        for v in range(n):
            if popcount(adj[v]) < lb:
                return _solve_connected(n, adj, lb)

    # Fast greedy upper bounds
    ub = _greedy_dsatur(n, adj, clq_mask)
    if ub <= lb:
        return lb
    ub2 = _greedy_dsatur(n, adj, 0)
    if ub2 < ub:
        ub = ub2
        if ub <= lb:
            return lb
    ub3 = _greedy_smallest_last(n, adj)
    if ub3 < ub:
        ub = ub3
        if ub <= lb:
            return lb

    # Independence number lower bound (and exact polynomial Blossom when alpha == 2)
    comp_adj = [all_mask ^ (1 << i) ^ adj[i] for i in range(n)]
    alpha_size, _ = _max_clique_bbmc(n, comp_adj)
    if alpha_size <= 2:
        # Every color class has size <= 2 -> chi(G) = n - max_matching(complement(G))
        exact_chi = n - _max_matching_blossom(n, comp_adj)
        return exact_chi if exact_chi > lb else lb

    ind_lb = (n + alpha_size - 1) // alpha_size
    if ind_lb > lb:
        lb = ind_lb
        if ub <= lb:
            return lb
        for v in range(n):
            if popcount(adj[v]) < lb:
                return _solve_connected(n, adj, lb)

    # Budgeted portfolio: DSATUR (fast on almost all graphs) + MIS fallback (fast on small-alpha / high-gap graphs)
    cur_ub = ub
    while cur_ub > lb:
        k = cur_ub - 1
        prefer_mis = (alpha_size <= 3 and (k - clq_size) >= 2)
        budget = 4000 if prefer_mis else 25000
        res = -1
        while res == -1:
            if prefer_mis:
                res = _can_color_mis(n, adj, k, alpha_size, budget)
                if res == -1:
                    res = _can_color_dsatur(n, adj, k, clq_mask, budget * 2)
            else:
                res = _can_color_dsatur(n, adj, k, clq_mask, budget)
                if res == -1:
                    res = _can_color_mis(n, adj, k, alpha_size, budget // 4)
            budget *= 4

        if res > 0:
            cur_ub = res if res >= lb else lb
        else:
            return cur_ub
    return lb


def _solve_graph(n, adj, lb):
    popcount = _popcount
    if n <= lb or n == 0:
        return lb

    rem = (1 << n) - 1
    comps = []
    has_any_edge = False
    while rem:
        start = rem & -rem
        rem ^= start
        v0 = start.bit_length() - 1
        if adj[v0] == 0:
            continue
        has_any_edge = True
        comp = start
        frontier = start
        while frontier:
            b = frontier & -frontier
            frontier ^= b
            nxt = adj[b.bit_length() - 1] & rem
            if nxt:
                comp |= nxt
                frontier |= nxt
                rem ^= nxt
        comps.append(comp)

    if not has_any_edge:
        return lb if lb > 1 else 1

    if lb < 2:
        lb = 2

    if len(comps) == 1 and comps[0] == (1 << n) - 1:
        return _solve_connected(n, adj, lb)

    comps.sort(key=popcount, reverse=True)
    for cm in comps:
        if popcount(cm) <= lb:
            break
        sub_n, sub_adj = _extract_subgraph(adj, cm)
        lb = _solve_connected(sub_n, sub_adj, lb)
    return lb


def solve_text(data):
    tokens = data.split()
    if not tokens:
        return ""
    t = int(tokens[0])
    pos = 1
    out = []
    for _ in range(t):
        n = int(tokens[pos])
        m = int(tokens[pos + 1])
        pos += 2
        if m == 0:
            out.append("0" if n == 0 else "1")
            continue
        raw = [int(x) for x in tokens[pos : pos + 2 * m]]
        pos += 2 * m
        offset = 1 if (max(raw) == n and min(raw) >= 1) else 0
        adj = [0] * n
        for i in range(0, 2 * m, 2):
            u = raw[i] - offset
            v = raw[i + 1] - offset
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(_solve_graph(n, adj, 0)))
    return ("\n".join(out) + "\n") if out else ""


def main(input_dir="/input", output_dir="/output"):
    if os.path.isdir(input_dir):
        os.makedirs(output_dir, exist_ok=True)
        for fname in sorted(os.listdir(input_dir)):
            if not fname.endswith(".in"):
                continue
            in_path = os.path.join(input_dir, fname)
            if not os.path.isfile(in_path):
                continue
            with open(in_path, "r", encoding="utf-8") as f:
                data = f.read()
            res = solve_text(data)
            out_path = os.path.join(output_dir, fname[:-3] + ".out")
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(res)
    else:
        data = sys.stdin.read()
        if data:
            sys.stdout.write(solve_text(data))


if __name__ == "__main__":
    main()

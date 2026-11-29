import sys, json, numpy as np
sys.path.insert(0, '/Users/sumit/Github/BlackHole/primordial_blackhole_search/benchmark')
import coh2t_drive as D
pl = D.load_plan()
twins = [c for c in pl["candidates"] if c["kind"] == "twin" and c["valid"]]
w = int(D.SLOT_S * D.FS)
out = {}
for det, key in (("H1", "i"), ("L1", "iL")):
    by = {}
    for c in twins: by.setdefault(c[key], []).append(c["i_c"])
    mx, sizes, distinct = 0, [], 0
    for g, v in by.items():
        v = np.sort(np.array(v)); distinct += len(np.unique(v))
        # max number of candidates in any window of width w (sliding)
        j = 0
        for i in range(len(v)):
            while v[i] - v[j] >= w: j += 1
            mx = max(mx, i - j + 1)
        # group into clusters: consecutive gaps < w
        gaps = np.diff(v) >= w
        cl = np.diff(np.flatnonzero(np.r_[True, gaps, True]))
        sizes += cl.tolist()
    sizes = np.array(sizes)
    out[det] = dict(n=len(twins), distinct_times=int(distinct), max_in_4s_window=int(mx), n_clusters=int(len(sizes)),
                    cluster_size_p50=float(np.median(sizes)), p99=float(np.quantile(sizes, .99)), max=int(sizes.max()),
                    frac_candidates_in_clusters_ge10=float(sizes[sizes >= 10].sum() / sizes.sum()))
print(json.dumps(out, indent=1))

import sys, json, numpy as np
sys.path.insert(0, '/Users/sumit/Github/BlackHole/primordial_blackhole_search/benchmark')
import coh2t_k1mt as K, coh2t_drive as D
from pycbc.psd.variation import find_trigger_value
from pycbc.types import TimeSeries
pl = D.load_plan(); segs = D.segments()
twins = [c for c in pl["candidates"] if c["kind"] == "twin" and c["valid"]]
vc = {}
def vser(det, gps):
    if (det, gps) not in vc:
        z = np.load(D.STATE / "v" / f"v_{det}_{gps}.npz")
        vc[(det, gps)] = TimeSeries(z["values"], delta_t=float(z["delta_t"]), epoch=float(z["start"]))
    return vc[(det, gps)]
def vvals(cs, det):
    out = np.empty(len(cs)); key = "i" if det == "H1" else "iL"
    by = {}
    for j, c in enumerate(cs): by.setdefault(segs[c[key]], []).append((j, c["i_c"]))
    for g, lst in by.items():
        idx = np.array([x[1] for x in lst], float)
        out[[x[0] for x in lst]] = np.atleast_1d(find_trigger_value(vser(det, g), idx, float(g), D.FS))
    return out
pool_v = {d: vvals(twins, d) for d in ("H1", "L1")}
picks = [c for r in range(10, 42) for c in K.pick(r, 3125, twins)]
pick_v = {d: vvals(picks, d) for d in ("H1", "L1")}
mcs = np.array(pl["mcs"]); t1, t2 = np.quantile(mcs[[c["tid"] for c in twins]], [1/3, 2/3])
def mix(cs):
    m = mcs[[c["tid"] for c in cs]]; terc = np.array([np.mean(m < t1), np.mean((m >= t1) & (m < t2)), np.mean(m >= t2)])
    k = np.bincount([c["k"] for c in cs], minlength=24) / len(cs)
    return terc, k
tp, kp = mix(twins); tk, kk = mix(picks)
res = dict(n_twin_valid=len(twins), n_picks_pooled=len(picks))
for d in ("H1", "L1"):
    res[d] = dict(median_ratio=float(np.median(pick_v[d]) / np.median(pool_v[d])), p99_ratio=float(np.quantile(pick_v[d], .99) / np.quantile(pool_v[d], .99)),
                  pool_median=float(np.median(pool_v[d])), pool_p99=float(np.quantile(pool_v[d], .99)),
                  pick_median=float(np.median(pick_v[d])), pick_p99=float(np.quantile(pick_v[d], .99)))
res["mc_tercile_share"] = dict(pool=tp.round(4).tolist(), picks=tk.round(4).tolist(), max_abs_diff=float(np.abs(tp - tk).max()))
res["slide_k_share_max_abs_diff"] = float(np.abs(kp - kk).max())
res["bar"] = "|median ratio - 1| <= 0.005 and |p99 ratio - 1| <= 0.02, pooled, per detector"
res["passed"] = bool(all(abs(res[d]["median_ratio"] - 1) <= 0.005 and abs(res[d]["p99_ratio"] - 1) <= 0.02 for d in ("H1", "L1")))
print(json.dumps(res, indent=1))
json.dump(res, open('/Users/sumit/Github/BlackHole/primordial_blackhole_search/benchmark/results/coh2t/t2/k1mt_balance.json', 'w'), indent=1)

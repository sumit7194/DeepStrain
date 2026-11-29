import sys, json, numpy as np, collections
sys.path.insert(0, '/Users/sumit/Github/BlackHole/primordial_blackhole_search/benchmark')
import coh2t_drive as D, coh2t_k1mt as K
twins = K.twins_all()
slots = np.arange(D.EDGE_LO + int(D.SLOT_S * D.FS) // 2, D.EDGE_HI - int(D.SLOT_S * D.FS) // 2, int(D.SLOT_S * D.FS))
nH = collections.Counter(t["i"] for t in twins); nL = collections.Counter(t["iL"] for t in twins)
print("slots per segment", len(slots), "| twin share per H1 seg max %.3f min %.3f | L1 max %.3f" % (max(nH.values())/len(twins), min(nH.values())/len(twins), max(nL.values())/len(twins)))
perm = np.random.default_rng([D.SEED, 24]).permutation(len(twins))
out = {}
for R in range(8, 15):
    per = -(-100000 // R); exh = 0
    for k in range(R):
        rng = np.random.default_rng([D.SEED, 25, 10 + k]); uH = np.zeros((24, len(slots)), bool); uL = np.zeros((24, len(slots)), bool)
        for s in range(k * per, min((k + 1) * per, 100000)):
            t = twins[int(perm[s % len(twins)])]
            free = np.where(~uH[t["i"]] & ~uL[t["iL"]])[0]
            if not len(free): exh += 1; continue
            j = int(free[rng.integers(len(free))]); uH[t["i"], j] = uL[t["iL"], j] = True
    out[R] = dict(per_realisation=per, exhaustions=exh)
    print(R, out[R])

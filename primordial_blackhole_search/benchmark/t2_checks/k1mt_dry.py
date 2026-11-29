import sys, json, numpy as np
sys.path.insert(0, '/Users/sumit/Github/BlackHole/primordial_blackhole_search/benchmark')
import coh2t_k1mt as K, coh2t_drive as D
twins = [c for c in D.load_plan()["candidates"] if c["kind"] == "twin" and c["valid"]]
rs = [98] + list(range(10, 42))
cap = {r: len(K.pick(r, None, twins)) for r in rs}
print(json.dumps(dict(n_twin_valid=len(twins), capacity=cap, min=min(cap.values()), median=float(np.median(list(cap.values()))))))

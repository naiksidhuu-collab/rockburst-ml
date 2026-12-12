"""Makes a FAKE random dataset only to check the code runs. Never report these numbers."""
import numpy as np, pandas as pd, pathlib
rng = np.random.default_rng(0); n = 91
y = np.repeat(["None", "Slight", "Moderate", "Intense"], [34, 21, 25, 11])
X = rng.normal(size=(n, 7)) + np.array([{"None":0,"Slight":0.5,"Moderate":1,"Intense":1.5}[c] for c in y])[:, None]
df = pd.DataFrame(X, columns=[f"D{i}" for i in range(1, 8)]); df["Rockburst"] = y
p = pathlib.Path("/tmp/FAKE_smoke_test.csv"); df.to_csv(p, index=False); print(p)

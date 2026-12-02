"""RG-breach exploration / test: coarse-graining ladder of 850 hPa spin per 2.5-deg point and day (ERA5 00 UTC), no labels.
  zeta850 at 0.25 deg, hemisphere-signed (cyclonic positive); M<r> = cos-lat-weighted mean within a disc of radius r km
  (r = 50, 100, 200, 400, 800), i.e. circulation / area, in 1e-5/s. Also A<r> = mean |zeta| in the same disc.
Writes ladder_days/<YYYY-MM-DD>.npz. Resumable.  python ladder_stream.py <daylist.csv> <part> <nparts> [rev]"""
import os, sys, time, numpy as np, pandas as pd
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "feed_stream.py"), encoding="utf8").read(); exec(_s[:_s.find("def one(")])   # get, tidx, IL, lat, lon, gc, deriv
OUT = "ladder_days"; os.makedirs(OUT, exist_ok=True)
RADII = (50, 100, 200, 400, 800)
I0, I1 = int((90 - 44) / 0.25), int((90 + 44) / 0.25) + 1; BL = lat[I0:I1]
PLAT = np.r_[-np.arange(35, 2.4, -2.5), np.arange(2.5, 35.1, 2.5)]; PLON = np.arange(0, 360, 2.5); PL = np.repeat(PLAT, len(PLON)); PO = np.tile(PLON, len(PLAT))
def build(R):
    half = R / 111.2 + 0.3; idx, starts, w = [], [], []; n = 0
    for la0, lo0 in zip(PL, PO):
        i = np.where(np.abs(BL - la0) <= half)[0]; dlo = (lon - lo0 + 180) % 360 - 180; j = np.where(np.abs(dlo) <= half / np.cos(np.deg2rad(min(abs(la0) + half, 80))))[0]
        II, JJ = np.meshgrid(i, j, indexing="ij"); m = gc(la0, lo0, BL[II], lon[JJ]) <= R
        if not m.any(): m = gc(la0, lo0, BL[II], lon[JJ]) <= gc(la0, lo0, BL[II], lon[JJ]).min() + 1e-6
        f = II[m] * 1440 + JJ[m]; starts.append(n); idx.append(f.astype(np.int32)); w.append(np.cos(np.deg2rad(BL[II[m]])).astype(np.float32)); n += len(f)
    return np.concatenate(idx), np.array(starts), np.concatenate(w)
DISCS = {r: build(float(r)) for r in RADII}
def one(day):
    fo = os.path.join(OUT, f"{day:%Y-%m-%d}.npz")
    if os.path.exists(fo): return
    key = f"{tidx(day)}.0.0.0"; sh = (37, 721, 1440)
    U = get("u_component_of_wind", key, sh); u8 = U[IL[850]].astype(np.float64); del U
    V = get("v_component_of_wind", key, sh); v8 = V[IL[850]].astype(np.float64); del V
    zeta, _ = deriv(u8, v8, lat); zs = (zeta * np.sign(lat)[:, None] * 1e5)[I0:I1].ravel(); za = np.abs(zs); out = {}
    for r, (I, S, W) in DISCS.items():
        ws = np.add.reduceat(W, S); out[f"M{r}"] = (np.add.reduceat(zs[I] * W, S) / ws).astype(np.float32); out[f"A{r}"] = (np.add.reduceat(za[I] * W, S) / ws).astype(np.float32)
    tmp = fo + ".tmp.npz"; np.savez(tmp, **out); os.replace(tmp, fo)
if __name__ == "__main__":
    DD = [pd.Timestamp(x) for x in pd.read_csv(sys.argv[1]).day]; part, nparts = int(sys.argv[2]), int(sys.argv[3]); DD = DD[part::nparts]
    if len(sys.argv) > 4 and sys.argv[4] == "rev": DD = DD[::-1]
    t0 = time.time(); bad = []
    for n, d in enumerate(DD):
        try: one(d)
        except Exception as e: bad.append((str(d.date()), type(e).__name__, str(e)[:80]))
        if (n + 1) % 20 == 0: print(part, n + 1, len(DD), round(time.time() - t0), "s", flush=True)
    print("done", part, len(DD), "failed", len(bad), bad[:5], round(time.time() - t0), "s", flush=True)

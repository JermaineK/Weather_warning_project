"""ADVECT_PREREG.md: per 2.5-deg point and day (ERA5 00 UTC), no labels.
  steering = mean(V850, V700, V500), Gaussian sigma 1 deg; disturbance = hemisphere-signed zeta850, sigma 1 deg, max in +-2.5 deg box (1e-5/s)
  back-trajectories 6 h steps for 72 h with the issue-time steering wind -> ZA24, ZA48, ZA72, Z0, D72 (km)
Writes steer_days/<YYYY-MM-DD>.npz. Resumable.  python steer_stream.py <daylist.csv> <part> <nparts> [rev]"""
import os, sys, time, numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter, map_coordinates
_s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "feed_stream.py"), encoding="utf8").read(); exec(_s[:_s.find("def one(")])   # get, tidx, LEV, lat, lon, a, gc, deriv
OUT = "steer_days"; os.makedirs(OUT, exist_ok=True)
IS = {p: list(LEV).index(p) for p in (500, 700, 850)}
PLAT = np.r_[-np.arange(35, 2.4, -2.5), np.arange(2.5, 35.1, 2.5)]; PLON = np.arange(0, 360, 2.5); PL = np.repeat(PLAT, len(PLON)); PO = np.tile(PLON, len(PLAT))
DT = 6 * 3600.0
def samp(F, la, lo): return map_coordinates(F, [(90.0 - la) / 0.25, (lo % 360.0) / 0.25], order=1, mode="grid-wrap")
def one(day):
    fo = os.path.join(OUT, f"{day:%Y-%m-%d}.npz")
    if os.path.exists(fo): return
    key = f"{tidx(day)}.0.0.0"; sh = (37, 721, 1440)
    U = get("u_component_of_wind", key, sh); u5, u7, u8 = (U[IS[p]].astype(np.float64) for p in (500, 700, 850)); del U
    V = get("v_component_of_wind", key, sh); v5, v7, v8 = (V[IS[p]].astype(np.float64) for p in (500, 700, 850)); del V
    us = gaussian_filter((u5 + u7 + u8) / 3, 4.0, mode=("nearest", "wrap")); vs = gaussian_filter((v5 + v7 + v8) / 3, 4.0, mode=("nearest", "wrap"))
    zeta, _ = deriv(u8, v8, lat); zs = gaussian_filter(zeta * np.sign(lat)[:, None], 4.0, mode=("nearest", "wrap")) * 1e5
    zm = maximum_filter(zs, size=(21, 21), mode=("nearest", "wrap"))
    la, lo = PL.astype(float).copy(), PO.astype(float).copy(); dist = np.zeros(len(la)); out = dict(Z0=samp(zm, la, lo))
    for k in range(1, 13):
        u, v = samp(us, la, lo), samp(vs, la, lo)
        la2 = np.clip(la - np.rad2deg(v * DT / a), -80, 80); lo2 = (lo - np.rad2deg(u * DT / (a * np.cos(np.deg2rad(la))))) % 360.0
        dist += gc(la, lo, la2, lo2); la, lo = la2, lo2
        if k % 4 == 0: out[f"ZA{6 * k}"] = samp(zm, la, lo)
    out["D72"] = dist
    tmp = fo + ".tmp.npz"; np.savez(tmp, **{k: v.astype(np.float32) for k, v in out.items()}); os.replace(tmp, fo)
if __name__ == "__main__":
    DD = [pd.Timestamp(x) for x in pd.read_csv(sys.argv[1]).day]; part, nparts = int(sys.argv[2]), int(sys.argv[3]); DD = DD[part::nparts]
    if len(sys.argv) > 4 and sys.argv[4] == "rev": DD = DD[::-1]
    t0 = time.time(); bad = []
    for n, d in enumerate(DD):
        try: one(d)
        except Exception as e: bad.append((str(d.date()), type(e).__name__, str(e)[:80]))
        if (n + 1) % 20 == 0: print(part, n + 1, len(DD), round(time.time() - t0), "s", flush=True)
    print("done", part, len(DD), "failed", len(bad), bad[:5], round(time.time() - t0), "s", flush=True)

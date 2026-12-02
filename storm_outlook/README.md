# Storm formation outlook — BETA channel

> **This is the beta branch (`storm-outlook-beta`, version 0.4.1-beta, 2026-12-02).** The alerts, models and verification are byte-identical to the main app (model 1.0.0, frozen 2026-10-20). The beta changes the map interface and adds one experimental, display-only readout. Run it **alongside** the main app, in its own folder:
>
> ```
> python -m pip install -r requirements.txt          # adds tcpyPI
> python run_local.py --out C:\storm_outlook_beta_data --start 2026-11-01
> python -m http.server 8766 --bind 127.0.0.1 -d C:\storm_outlook_beta_data      # then open http://127.0.0.1:8766
> powershell -ExecutionPolicy Bypass -File install_windows_task.ps1 -Out "C:\storm_outlook_beta_data"   # task "StormOutlookBeta", 07:15 UTC
> ```
> Keep the main app's task and folder as they are: the frozen live tests score the main app.

## Map backgrounds and the CARTO key
CARTO's Light and Dark basemaps need a free key (carto.com/basemaps/apikey); without one they show an "API KEY REQUIRED" watermark, so the beta falls back to OpenStreetMap. Two ways to add yours — **never commit it to the repository**:
1. **Recommended:** save the key as a single line in `carto_key.txt` next to `run_local.py` (git-ignored). Each run copies it into the output folder as `local_settings.json` (also git-ignored), and the page picks it up.
   Alternatively set the environment variable `CARTO_BASEMAPS_KEY`.
2. **Browser only:** open **Layers → CARTO key**, paste it and press Save. It is kept in that browser's local storage.

The key is visible to anyone who can open the map page (tile keys always travel with the tile requests), so serve the folder only on your own computer (`--bind 127.0.0.1`, as above) and don't publish `local_settings.json`. The free tier covers 5 million tiles a month for non-commercial use, far above this app's needs.

## What's new in the beta
- **Formula outlook (experimental, 0.3.0; 10 members at +3 days from 0.3.1; 5-member ensembles at +1 and +2 days from 0.3.2; advection and coarse-graining breach on the 'now' map from 0.4.0; advection on the +1 to +3 day maps from 0.4.1):** a green layer (Layers → Formula outlook, with a lead selector: now, +1, +2, +3 days), from `formula.py`. It runs the storm-formation formula built and tested in the research notes on today's GEFS: moisture, spin, wind shear, warm water and mid-level humidity, plus tropical-wave, trough and season factors, two shape steps, and small-scale spin where the base formula sees little chance.
  - **Now:** the full formula on the GEFS control run. **+1 and +2 days:** the full formula averaged over 5 GEFS members (control + 4 perturbed), 0.81% and 1.53% better than the control alone in testing (ENSEMBLE_SHORT_LEAD_RESULT.md); small-scale spin still helps at these leads. **+3 days:** the formula without small-scale spin, averaged over 10 GEFS members (control + 9 perturbed). In testing, 5 members were 1.8% better than the control alone at that lead and 10 members a further 0.68% better (ENSEMBLE_SIZE_RESULT.md); small-scale spin no longer helps there.
  - **Each square (2.5°)** shows the chance of a storm (≥ 34 kt) forming within 556 km in the 72 h after the map's valid time, as bands: low < 1% (not drawn), raised 1–5%, high 5–20%, very high ≥ 20%. An orange edge marks where small-scale spin at least doubled the chance.
  - **'Now' map, from 0.4.0:** two extra terms are added to the full formula at analysis time only: *advection* (the strongest spin disturbance found 1–3 days upstream along the steering wind) and the *coarse-graining breach* (whether 850 hPa spin becomes more organised from 50 to 800 km than is usual for the latitude and month). Both were pre-registered and passed on unseen days: on GEFS in 2021–25 they improved the fit by 2.2% (AUC 0.956 → 0.959, 10% fewer false alarms; JOINT_PORT_RESULT.md), and on Nov 2025 – Oct 2026 by 2.3% (AUC 0.953 → 0.956; BREACH_GEFS_CONFIRM_RESULT.md). From 0.4.1 advection is also applied to each ensemble member on the +1 to +3 day maps: in a pre-registered test on 967 days (2021–25) it improved those maps by 1.6–2.0% with about 15% fewer false alarms (ENSEMBLE_ADVECT_RESULT.md). The breach stays on the 'now' map only; it was not significant at 3 days.
- **Tested once on 966 unseen days (2021–25, scored blind):** ranking skill (AUC) 0.956 now, 0.955 at +1 day and 0.954 at +2 days with 5 members, and 0.953 at +3 days with 10 members. Over the five test years the predicted number of storms was within 6% of the observed number for the control run (observed ÷ predicted 0.94–1.08 by lead) and 12% for the ensemble (0.88, the same for 5 or 10 members), but it swings by about ±20% from year to year (0.73–1.05 for the +3-day ensemble), and a recalibration did not fix this out-of-sample. Read the chances as bands, not exact numbers.
  - **It never changes alerts.** Points within 556 km of a storm already active at issue time are left out (as in the tests; at longer leads that storm will have moved).
  - **Cost:** about 6–7 extra minutes of GEFS downloads per day (21 forecast files). The term code in `formula_terms/` is a byte-identical copy of the research scripts and reads the public ERA5 bucket's metadata and land mask once at start-up. Before release it was checked against the research code: the same points kept and probabilities within 6 × 10⁻⁷, and term files recomputed from GEFS bit-identical to the research files.
- **Overview tab:** the day at a glance (counts by level, regions new today), clickable lists of alert regions (sorted by level and chance), active storms, and storms that formed in the last 7 days. Clicking zooms to it and opens its details.
- **Room to grow (experimental):** a ring around each active storm and a gauge in its popup showing wind ÷ potential intensity (the most the local sea and air can sustain). In a pre-registered test on unseen years (PI_RATIO, 2015–24) storms far below their ceiling mostly strengthened the next day, and storms near or above it mostly weakened. The app computes it from GEFS (`ceiling.py`), which agreed with the tested ERA5 version (rank correlation 0.97, same band for 25 of 30 storms; CEILING_PORT_CHECK). Least reliable poleward of about 35°. It never changes alerts.
- **Catch-all watch (experimental, 0.2.0):** a purple high-sensitivity layer (Layers → Catch-all watch), from `catchall.py`. Same model and gate as the alerts, but no cluster rule and a level set on 2017–19 to flag every storm. On unseen years 2021–23 (DESTRUCTIVE_CATCHALL test): 269 of 271 storms flagged ≥ 24 h ahead; its points saw a storm or ≥ 100 mm/day rain 1.4× as often as chance (95% level 2.4×), at about 15× the alert regions' false alarms. Darker shades are the stricter 99% and 95% levels. It never changes alerts.
- **Interface:** layer menu (each overlay can be switched off), light / dark theme, Light / Dark / OpenStreetMap basemaps, wind in kt, km/h or m/s, a data-freshness indicator (warns when the daily task has stopped), timeline ticks coloured by each day's highest alert level, a **Share** button that copies a link to the current day and view, collapsible legend and side panel, and a phone layout.
- **Keyboard:** ← → day, Space play/pause, End latest day, L legend, P panel, ? help.
- **Works without the Leaflet CDN:** the map library is bundled in `site/vendor/leaflet` (BSD-2 licence included).
- Fixed: verification badges now size to their text.

---

A free, lightweight daily outlook of **where new tropical cyclones may form in the next 5 days**, over tropical and subtropical oceans worldwide (10–35° latitude). It runs once a day from public NOAA forecast data, needs no server, and can be hosted for free on GitHub.

> **Experimental research product — not an official warning.** Always follow your national meteorological service (e.g. Bureau of Meteorology, NHC, JTWC, JMA, IMD, Météo-France, Fiji Meteorological Service). This outlook does not forecast storm strength, track or impacts.

Free for non-commercial use under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). It must never be sold or charged for.

## What it shows
- **Alert regions** where formation is possible, tracked from day to day. Only regions of at least 6 grid points that persist at least 3 days are shown.

  | level | rule | in the 2017–19 test, regions like this became storms |
  |---|---|---|
  | yellow | passes the cluster rule | about 4 in 10 |
  | orange | ≥ 12 points and ≥ 5 days | about 5 in 10 |
  | red | ≥ 25 points, ≥ 8 days, peak chance ≥ 35% | about 8 in 10 |

- **Chance of formation** within 5° in the next 3 days (shaded dots).
- **Active storms**, from NCEP's TC vitals file (NHC and JTWC).

Overall, in 2017–19 forecasts the outlook alerted **84.9% of storms at least a day ahead** (just short of the 85% target set before the alert level was chosen; no tested level met it), with about 330 false-alarm regions per January–September season worldwide. Official outlooks are considerably more accurate. The first fully independent check is October–December 2026.

## How it works
1. Downloads 35 fields from the **NOAA GEFS v12 control forecast** (00 UTC; 3, 24, 48, 96, 120 h) by HTTP byte range from NOAA's free public bucket: about 6 MB and 25 s per day.
2. Computes 33 features at 2,301 ocean points:
   - low-level spin;
   - deep wind shear;
   - area of strong instability within reach;
   - moisture;
   - latitude and season.
3. **Instability gate:** no alerts unless CAPE > 1000 J/kg lies within 12°.
4. **Model:** boosted decision trees (78 trees for days 0–3, 45 for days 3–5), trained on the 2010–16 GEFS reforecast and calibrated. The trees are stored as plain arrays (`model/trees.npz`, 93 kB) and evaluated with numpy, so no machine-learning library is needed.
5. **Existing-storm corrections:**
   - no new-storm alert within 10° of an active system;
   - probabilities on the map lowered 5–10° from active systems;
   - no alerts 800–2,500 km west-poleward of storms ≥ 50 kt.
6. **Cluster rule and levels** as above.

Every constant is in `config.json`. The method and its tests are documented in the parent project.

## Dashboard: "Why here?"
The map page now has a side panel with four tabs:
- **Why here?** Click anywhere to see which ingredients raise or lower the chance of a storm forming there on the day shown: spin, latitude, humidity, wind shear, nearby instability and ocean heat for tropical storms; spin, temperature contrast, moisture, jet stream, an upper trough upstream and the surface low for explosive lows. Each bar is that ingredient's push on the odds compared with a typical point, as a multiplier. It also shows whether the shear brake is "locked out" by strong spin.
- **Forecast:** a forecast-hour slider (+3 to +120 h). It shows the physical formula re-evaluated with each hour's ingredients, and which points are "locked in" (spin strong enough to switch off the shear brake). Green rings show how many of 10 ensemble members have spin above that threshold; these are computed for the latest day only, about 27 MB of extra download. Use `--members 0` to switch the rings off, or `--members 30` for the full ensemble (about 80 MB).
- **Scorecard:** hits, misses and false alarms so far.
- **Replay:** the animation of every day in the folder.
- **About:** what the layers and terms mean.

The breakdown uses the simpler physical formulas from the pre-registered term tests (`terms.py`, fitted 2010–16 and tested on unseen years). The alerts still come from the tree models, so the formula's chance is shown alongside the forecast model's chance and is less sharp.

## Animation
`run_local.py` also writes `outlook_animation.gif` in the output folder: one frame per day in the folder (alerts, hits and misses, storm tracks, explosive lows). The map page links to it. To make it by hand: `python make_gif.py --out C:/storm_outlook_data` (add `--days 30` for only the last 30 days).

## Explosive mid-latitude cyclones (purple layer)
A second, separate outlook for **explosive deepening** of mid-latitude lows ("bombs": central pressure falling at least 24 hPa in 24 h, scaled by latitude), at 25–70° latitude worldwide, over the next 3 days.
- Blind test on 2000–09 (1,826 events, pre-registered): ranking skill 0.952, against 0.907 for the forecast's own pressure falls; 82% of events had an alert within 5° 1–2 days ahead, against 60% for the pressure falls at the same alert rate.
- Events are detected from the forecast's own short-range pressure maps, and the map marks each with a check (alerted) or a cross. Tropical cyclones that deepen this fast are labelled as such and not scored.
- Code: `bomb.py`; model `model/bomb_trees.npz`. It adds about 15 MB of downloads a day. If it fails, the tropical outlook still runs.

## Does it learn from confirmed storms?
Yes, through checking rather than silently retuning itself.
- **Every day (automatic):** `verify.py` matches past outlooks with storms confirmed in IBTrACS. It scores hits, misses and false alarms, writes `verification.json` and `verification_storms.csv`, and shows a live scorecard on the map.
  - It raises a **drift flag** if performance leaves the range seen in 2017–19, for example if a NOAA data change breaks something.
  - On June–September 2026 it reproduced the research scoring exactly: 48 storms, 85% alerted at least 24 h ahead.
- **Every day (automatic):** the inputs are archived (`archive/features_*.npz`, about 240 kB a day, about 90 MB a year) so the model can be re-examined later.
- **Once a year (human-reviewed):** `refit_review.py` fits a candidate recalibration on the archive and scores it on the most recent months. It writes `refit_proposal.json` and never edits the model. A change should be adopted only by pull request, after a pre-registered blind check.

**Why the model does not retune itself:** I tested monthly self-recalibration from all confirmed outcomes, in a simulated deployment over 2017–19 and live 2026. In both it was slightly *worse* than the frozen model (log-loss +0.1% and +0.6%). The probability errors are S-shaped (too high at both ends, too low in the middle), and a small automatic adjustment can't fix both ends at once. Storms are also rare, about 80–90 a year worldwide, so monthly retraining would mostly chase noise. Learning only from "hits" would be worse still: it would push probabilities up everywhere, because misses and false alarms are what keep them honest.

## Host your own copy (free)
1. **Fork** this repository, or copy the `storm_outlook/` folder and `.github/workflows/storm_outlook.yml` into a new repository.
2. In **Settings → Actions → General**, allow workflows, and give them read and write permission.
3. Run the workflow once from the **Actions** tab ("storm-outlook" → "Run workflow"). Scheduled runs only start once the workflow is on the default branch.
4. In **Settings → Pages**, publish from the branch `outlook-site`, folder `/ (root)`.
5. Your map is at `https://<user>.github.io/<repository>/`. It updates daily at about 06:40 UTC.

The first run processes the 4 previous days, so regions have their history. The page uses OpenStreetMap tiles and Leaflet from a public CDN; for heavy public traffic, use a tile provider that permits it.

## Run it on your own computer (resumes after shutdown)
```
python run_local.py --out C:/storm_outlook_data                 # catch up to the newest forecast, verify, exit
python run_local.py --out C:/storm_outlook_data --loop          # or stay running and update daily
python -m http.server -d C:/storm_outlook_data                  # view the map at http://localhost:8000
```
- **How it resumes:** each day's `state.json` is written last, and its date is the only record of progress. On start the runner processes every day after that date, in order, up to the newest complete forecast. A day interrupted mid-way is simply redone; all files are written atomically. NOAA keeps past GEFS forecasts online, so days missed while the computer was off are filled in.
- **Tested:** a run killed partway through and restarted gave output identical to an uninterrupted run.
- **Windows, fully automatic:** `powershell -ExecutionPolicy Bypass -File install_windows_task.ps1 -Out C:\storm_outlook_data` registers a scheduled task. It runs daily after the forecast arrives and at every log-on, so the outlook catches up after a shutdown. Remove it with `Unregister-ScheduledTask -TaskName StormOutlook`.

## Run a single day
```
conda install -c conda-forge python-eccodes numpy scipy requests      # or: apt install libeccodes-dev && pip install -r requirements.txt
python outlook.py --out site            # today's 00 UTC outlook (after ~06 UTC)
python outlook.py --date 2026-10-15 --out site
```
Then open `site/index.html` through a local web server (`python -m http.server -d site`).

## Data sources and credits
- NOAA Global Ensemble Forecast System (GEFS v12), via the NOAA Open Data Dissemination programme.
- NCEP tropical cyclone vitals (from NHC and JTWC); fallback: IBTrACS v04r01 ACTIVE (NOAA NCEI), which lags 2–3 days.
- Training and verification storms: IBTrACS v04r01.

## Known limits
- **Coverage:** no coverage between 10°S and 10°N, or beyond 35° latitude.
- **Missing storm list:** if TC vitals is missing on a day with active storms, the lagged fallback is used and the masks may be wrong. The page shows which source was used.
- **Probabilities:** the highest probabilities are over-confident (they verify about half the time), so levels are shown rather than raw percentages.
- **Fixed model:** the model is frozen. It should be re-verified each season against the storm record before any change.

import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from skyfield.api import EarthSatellite, load, wgs84

_ts = load.timescale()

TLE_CACHE_DIR = Path.home() / "sat_tracker" / "tle_cache"


# ---------------------------------------------------------------------------
# Single satellite (original code)
# ---------------------------------------------------------------------------
def parse_tle(text, norad_id=None):
    lines = [l.strip() for l in text.splitlines()
             if l.strip() and not l.lstrip().startswith("#")]
    line1 = next((l for l in lines if l.startswith("1 ")), None)
    line2 = next((l for l in lines if l.startswith("2 ")), None)
    if line1 is None or line2 is None:
        raise ValueError("TLE must contain one line 1 and one line 2.")
    id1, id2 = int(line1[2:7]), int(line2[2:7])
    if id1 != id2:
        raise ValueError(f"NORAD ID mismatch inside TLE: {id1} vs {id2}.")
    if norad_id is not None and id1 != norad_id:
        raise ValueError(f"TLE NORAD ID mismatch: expected {norad_id}, got {id1}.")
    return line1, line2


def compute_track(line1, line2, name, lat, lon, alt_m,
                  start_utc, end_utc, step_s=1, min_el=10.0):
    # Same math as tracking_simulation.py, wrapped in a function.
    if end_utc <= start_utc:
        raise ValueError("End time must be later than start time.")
    satellite = EarthSatellite(line1, line2, name, _ts)
    station = wgs84.latlon(lat, lon, elevation_m=alt_m)

    total = int((end_utc - start_utc).total_seconds())
    offsets = np.arange(0, total + 1, step_s, dtype=int)
    datetimes = [start_utc + timedelta(seconds=int(s)) for s in offsets]
    times = _ts.from_datetimes(datetimes)

    subpoint = wgs84.subpoint(satellite.at(times))
    alt, az, dist = (satellite - station).at(times).altaz()

    df = pd.DataFrame({
        "timestamp_utc": [d.isoformat().replace("+00:00", "Z") for d in datetimes],
        "satellite_latitude_deg": np.asarray(subpoint.latitude.degrees),
        "satellite_longitude_deg": np.asarray(subpoint.longitude.degrees),
        "satellite_altitude_km": np.asarray(subpoint.elevation.km),
        "azimuth_deg": np.asarray(az.degrees),
        "elevation_deg": np.asarray(alt.degrees),
        "slant_range_km": np.asarray(dist.km),
    })
    rel = (satellite - station).at(times)
    r, v = rel.position.km, rel.velocity.km_per_s
    f0 = 437.825e6  # ISS downlink, Hz
    df["range_rate_km_s"] = (r * v).sum(axis=0) / np.linalg.norm(r, axis=0)
    df["doppler_hz"] = -df["range_rate_km_s"] / 299792.458 * f0
    df["rx_freq_mhz"] = (f0 + df["doppler_hz"]) / 1e6
    df["above_min_elevation"] = df["elevation_deg"] >= min_el
    return df, satellite.epoch.utc_datetime()


def find_passes(df, min_el=10.0):
    # A pass = consecutive samples at or above min_el.
    # AOS/LOS here mean the min_el crossing, with the sampling step as resolution.
    mask = (df["elevation_deg"] >= min_el).to_numpy()
    d = np.diff(mask.astype(int))
    starts = list(np.where(d == 1)[0] + 1)
    ends = list(np.where(d == -1)[0])
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        ends.append(len(mask) - 1)

    rows = []
    for n, (s, e) in enumerate(zip(starts, ends), start=1):
        seg = df.iloc[s:e + 1]
        peak = seg["elevation_deg"].idxmax()
        t0 = pd.to_datetime(df["timestamp_utc"].iloc[s], utc=True)
        t1 = pd.to_datetime(df["timestamp_utc"].iloc[e], utc=True)
        rows.append({
            "pass_no": n,
            "aos_utc": df["timestamp_utc"].iloc[s],
            "los_utc": df["timestamp_utc"].iloc[e],
            "max_el_deg": round(float(df["elevation_deg"].loc[peak]), 2),
            "max_el_time_utc": df["timestamp_utc"].loc[peak],
            "duration_s": int((t1 - t0).total_seconds()),
            "aos_az_deg": round(float(df["azimuth_deg"].iloc[s]), 1),
            "los_az_deg": round(float(df["azimuth_deg"].iloc[e]), 1),
            "aos_rx_mhz": round(float(df["rx_freq_mhz"].iloc[s]), 4),
            "los_rx_mhz": round(float(df["rx_freq_mhz"].iloc[e]), 4),
            "partial": bool(s == 0 or e == len(mask) - 1),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Satellite groups (new)
# ---------------------------------------------------------------------------
def parse_tle_group(text):
    # Reads a CelesTrak file: name line + line 1 + line 2, repeated.
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    sats = []
    for i in range(1, len(lines) - 1):
        if lines[i].startswith("1 ") and lines[i + 1].startswith("2 "):
            l1, l2 = lines[i], lines[i + 1]
            try:
                if int(l1[2:7]) != int(l2[2:7]):
                    continue
                sats.append({"name": lines[i - 1], "norad_id": int(l1[2:7]),
                             "line1": l1, "line2": l2})
            except ValueError:
                continue
    return sats


def fetch_group(group, max_age_hours=6):
    # Downloads a CelesTrak group (weather, stations, amateur, ...) and caches it
    # on disk so we do not hit the server on every run.
    TLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = TLE_CACHE_DIR / f"{group}.tle"
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600
    if not fresh:
        url = f"https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            path.write_text(r.text)
        except Exception as e:
            backup = Path(__file__).parent / f"{group}_backup.tle"
            if not path.exists() and backup.exists():
                return parse_tle_group(backup.read_text())
            if not path.exists():
                raise RuntimeError(f"Could not download group '{group}': {e}")
            # offline but we have an older cached copy: use it
    return parse_tle_group(path.read_text())


def find_group_passes(sats, lat, lon, alt_m, start_utc, end_utc, min_el=10.0):
    # Passes of many satellites over the station, using Skyfield find_events
    # (much faster than sampling every second for each satellite).
    # Only complete passes (AOS, max, LOS all inside the window) are returned.
    if end_utc <= start_utc:
        raise ValueError("End time must be later than start time.")
    station = wgs84.latlon(lat, lon, elevation_m=alt_m)
    t0 = _ts.from_datetime(start_utc)
    t1 = _ts.from_datetime(end_utc)

    rows = []
    for s in sats:
        try:
            sat = EarthSatellite(s["line1"], s["line2"], s["name"], _ts)
            times, events = sat.find_events(station, t0, t1, altitude_degrees=min_el)
        except Exception:
            continue  # skip a bad TLE instead of crashing the whole table

        cur = {}
        for ti, ev in zip(times, events):
            dt = ti.utc_datetime()
            alt, az, _ = (sat - station).at(ti).altaz()
            if ev == 0:  # rise above min_el
                cur = {"aos": dt, "aos_az": float(az.degrees)}
            elif ev == 1:  # culminate
                cur["max_time"] = dt
                cur["max_el"] = float(alt.degrees)
            elif ev == 2:  # set below min_el
                if "aos" in cur and "max_time" in cur:
                    rows.append({
                        "satellite": s["name"],
                        "norad_id": s["norad_id"],
                        "aos_utc": cur["aos"].isoformat().replace("+00:00", "Z"),
                        "los_utc": dt.isoformat().replace("+00:00", "Z"),
                        "max_el_deg": round(cur["max_el"], 2),
                        "max_el_time_utc": cur["max_time"].isoformat().replace("+00:00", "Z"),
                        "duration_s": int((dt - cur["aos"]).total_seconds()),
                        "aos_az_deg": round(cur["aos_az"], 1),
                        "los_az_deg": round(float(az.degrees), 1),
            "aos_rx_mhz": round(float(df["rx_freq_mhz"].iloc[s]), 4),
            "los_rx_mhz": round(float(df["rx_freq_mhz"].iloc[e]), 4),
                        "tle_epoch_utc": sat.epoch.utc_datetime().strftime("%Y-%m-%d"),
                    })
                cur = {}

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("aos_utc").reset_index(drop=True)
    return df
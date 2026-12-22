import pandas as pd

def decide(df, passes, now, min_el=10.0):
    cur = df[df["timestamp_utc"] == now.strftime("%Y-%m-%dT%H:%M:%SZ")]
    if len(cur) and cur.iloc[0]["above_min_elevation"]:
        return "TRACK", float(cur.iloc[0]["azimuth_deg"]), float(cur.iloc[0]["elevation_deg"])
    nxt = passes[pd.to_datetime(passes["aos_utc"], utc=True) > now] if len(passes) else passes
    if len(nxt):
        return "WAIT", float(nxt.iloc[0]["aos_az_deg"]), min_el
    return "PARK", 0.0, 0.0

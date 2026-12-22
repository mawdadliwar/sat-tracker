import time


def _checksum_ok(line):
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, chk = line[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(chk[:2], 16)
    except ValueError:
        return False


def _to_deg(value, hemi):
    # NMEA gives ddmm.mmmm (lat) or dddmm.mmmm (lon)
    dot = value.index(".")
    deg = int(value[:dot - 2])
    minutes = float(value[dot - 2:])
    d = deg + minutes / 60.0
    return -d if hemi in ("S", "W") else d


def parse_gga(line):
    f = line.split("*")[0].split(",")
    if len(f) < 10 or not f[0].endswith("GGA"):
        return None
    fix = int(f[6]) if f[6] else 0
    out = {"fix_quality": fix,
           "satellites": int(f[7]) if f[7] else 0,
           "hdop": float(f[8]) if f[8] else None,
           "utc_time": f[1]}
    if fix >= 1 and f[2] and f[4]:
        out["lat"] = _to_deg(f[2], f[3])
        out["lon"] = _to_deg(f[4], f[5])
        out["alt_m"] = float(f[9]) if f[9] else None
    return out


def read_position(port="/dev/ttyACM0", timeout_s=60, min_sats=4):
    # Returns a dict with lat/lon/alt_m when there is a fix with enough
    # satellites. Without a fix the dict has no "lat" key (only status info).
    import serial  # pyserial, imported here so the parser can be tested without it

    last = {"fix_quality": 0, "satellites": 0}
    t_end = time.time() + timeout_s
    with serial.Serial(port, 9600, timeout=1) as ser:
        while time.time() < t_end:
            line = ser.readline().decode("ascii", errors="ignore").strip()
            if not _checksum_ok(line) or line[3:6] != "GGA":
                continue
            g = parse_gga(line)
            if g:
                last = g
                if "lat" in g and g["satellites"] >= min_sats:
                    return g
    return last


if __name__ == "__main__":
    print(read_position(timeout_s=60))

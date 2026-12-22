from datetime import datetime, timezone, timedelta
from tracker_engine import fetch_group, find_group_passes

sats = fetch_group('weather')
print('عدد الأقمار:', len(sats))
now = datetime.now(timezone.utc)
df = find_group_passes(sats, 30.143333, 31.718333, 208, now, now + timedelta(hours=24))
print(df.head(10))

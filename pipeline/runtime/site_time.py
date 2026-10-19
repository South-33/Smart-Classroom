"""Campus clock shared by recording dates and device schedules."""
from datetime import timedelta, timezone


SITE_TIME_ZONE_NAME = "Asia/Phnom_Penh"
SITE_UTC_OFFSET_HOURS = 7
SITE_TIME_ZONE = timezone(timedelta(hours=SITE_UTC_OFFSET_HOURS), name=SITE_TIME_ZONE_NAME)

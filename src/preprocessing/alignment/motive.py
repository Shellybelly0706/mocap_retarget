"""Motive global Capture Start Time parsing for timestamp preprocessing."""
import datetime as dt
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
NS_PER_SECOND=1_000_000_000

def datetime_to_unix_ns(value: dt.datetime) -> int:
    if value.tzinfo is None:
        raise ValueError("datetime 必须带时区")
    utc = value.astimezone(dt.timezone.utc)
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
    delta = utc - epoch
    return (
        delta.days * 86400 + delta.seconds
    ) * NS_PER_SECOND + delta.microseconds * 1000


def parse_motive_start_time(text: str, timezone_name: str) -> int:
    formats = (
        "%Y-%m-%d %I.%M.%S.%f %p",
        "%Y-%m-%d %I:%M:%S.%f %p",
        "%Y-%m-%d %H.%M.%S.%f",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %I.%M.%S %p",
        "%Y-%m-%d %H:%M:%S",
    )
    parsed: dt.datetime | None = None
    for date_format in formats:
        try:
            parsed = dt.datetime.strptime(text.strip(), date_format)
            break
        except ValueError:
            continue
    if parsed is None:
        raise ValueError(
            f"无法解析 Motive Capture Start Time {text!r}；"
            "支持 Motive 常见的带毫秒 AM/PM 格式"
        )
    try:
        timezone = ZoneInfo(timezone_name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"系统中不存在时区 {timezone_name!r}") from exc
    return datetime_to_unix_ns(parsed.replace(tzinfo=timezone))

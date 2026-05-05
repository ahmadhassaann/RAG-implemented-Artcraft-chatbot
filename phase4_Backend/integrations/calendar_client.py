import os
import datetime
import requests
from .db_helper import save_events

CALENDARIFIC_KEY = os.getenv("CALENDARIFIC_API_KEY")
CALENDARIFIC_COUNTRY = os.getenv("CALENDARIFIC_COUNTRY", "PK")


def get_today_events():
    """Fetch calendar events/holidays for today using Calendarific if configured.

    Falls back to returning just today's date when external API not configured.
    Also persists any returned events to the CRM DB via db_helper.save_events.
    """
    today = datetime.date.today()
    iso = today.isoformat()

    if CALENDARIFIC_KEY:
        try:
            url = "https://calendarific.com/api/v2/holidays"
            params = {
                "api_key": CALENDARIFIC_KEY,
                "country": CALENDARIFIC_COUNTRY,
                "year": today.year,
                "month": today.month,
                "day": today.day,
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            payload = resp.json()
            holidays = payload.get("response", {}).get("holidays", [])
            events = [
                {
                    "name": h.get("name"),
                    "description": h.get("description"),
                    "type": h.get("type"),
                }
                for h in holidays
            ]
            if events:
                try:
                    save_events(iso, events)
                except Exception:
                    pass
            return {"date": iso, "events": events}
        except Exception as exc:
            return {"date": iso, "events": [], "error": str(exc)}

    # No external calendar API configured — return date-only
    return {"date": iso, "events": []}

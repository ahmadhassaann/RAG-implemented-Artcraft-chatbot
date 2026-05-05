import os
import urllib.parse
import requests

MATHJS_URL = os.getenv("MATHJS_URL", "http://api.mathjs.org/v4/")


def evaluate(expr: str) -> dict:
    """Evaluate arithmetic expression using mathjs.org API.

    Returns dict: {ok: bool, result: str} or {ok: False, error: str}
    """
    if not expr:
        return {"ok": False, "error": "empty expression"}
    try:
        encoded = urllib.parse.quote(expr, safe='')
        resp = requests.get(f"{MATHJS_URL}?expr={encoded}", timeout=10)
        resp.raise_for_status()
        return {"ok": True, "result": resp.text}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

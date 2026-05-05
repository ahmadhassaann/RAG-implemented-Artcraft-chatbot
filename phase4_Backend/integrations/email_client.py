import os
import requests
import smtplib
from email.message import EmailMessage

SENDGRID_KEY = os.getenv("SENDGRID_API_KEY")
DEFAULT_FROM = os.getenv("ARTCRAFT_SMTP_FROM") or os.getenv("ARTCRAFT_SMTP_USERNAME") or "fahidimrandesigner0088@gmail.com"


def send_email(subject: str, body: str, recipient: str, from_addr: str | None = None) -> dict:
    from_address = from_addr or DEFAULT_FROM or "no-reply@artcraft.local"

    if SENDGRID_KEY:
        url = "https://api.sendgrid.com/v3/mail/send"
        payload = {
            "personalizations": [{"to": [{"email": recipient}], "subject": subject}],
            "from": {"email": from_address},
            "content": [{"type": "text/plain", "value": body}],
        }
        headers = {"Authorization": f"Bearer {SENDGRID_KEY}", "Content-Type": "application/json"}
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            return {"ok": resp.status_code in (200, 202), "status_code": resp.status_code, "text": resp.text}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # Fallback to SMTP if configured
    smtp_host = os.getenv("ARTCRAFT_SMTP_HOST")
    if not smtp_host:
        return {"ok": False, "error": "no email backend configured"}

    smtp_port = int(os.getenv("ARTCRAFT_SMTP_PORT", "587"))
    smtp_user = os.getenv("ARTCRAFT_SMTP_USERNAME")
    smtp_pass = os.getenv("ARTCRAFT_SMTP_PASSWORD")
    use_tls = os.getenv("ARTCRAFT_SMTP_USE_TLS", "1") in ("1", "true", "True")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_address
    msg["To"] = recipient
    msg.set_content(body)

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as s:
            if use_tls:
                s.starttls()
            if smtp_user and smtp_pass:
                s.login(smtp_user, smtp_pass)
            s.send_message(msg)
        return {"ok": True}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}

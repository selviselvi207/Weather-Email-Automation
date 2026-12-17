"""
Weather Agent: Open-Meteo -> Groq LLM -> Gmail SMTP, on a precise daily schedule.

Setup:   pip install requests tzdata
Secrets: set GROQ_API_KEY, GMAIL_ADDRESS, GMAIL_APP_PASSWORD, MAIL_TO as
         environment variables, or type them when the app asks.
Run:     python app.py              (menu)
         python app.py --schedule   (start the scheduler directly)
"""
import getpass
import html
import json
import os
import smtplib
import ssl
import sys
import time
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

# ---------------- EDIT THESE ----------------
PLACE_NAME = "Coimbatore (city centre)"
LATITUDE = 11.0168          # replace with your exact coordinate
LONGITUDE = 76.9558
TIMEZONE = "Asia/Kolkata"
DEFAULT_TIMES = ["07:00:00"]  # 24-hour HH:MM:SS
PREPARE_SECONDS = 60          # fetch and write this long before the send time
MISSED_LIMIT = 300            # skip a run if more than this many seconds late
# --------------------------------------------

GROQ_URL = "https://api.groq.com/openai/v1"
# In order of preference (checked against Groq docs, December 2026)
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
SCHEDULE_FILE = Path(__file__).with_name("schedule.json")
TZ = ZoneInfo(TIMEZONE)
SECRETS = {}

WMO = {0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
       45: "Fog", 48: "Rime fog", 51: "Light drizzle", 53: "Drizzle",
       55: "Heavy drizzle", 56: "Freezing drizzle", 57: "Freezing drizzle",
       61: "Light rain", 63: "Rain", 65: "Heavy rain", 66: "Freezing rain",
       67: "Freezing rain", 71: "Light snow", 73: "Snow", 75: "Heavy snow",
       77: "Snow grains", 80: "Light showers", 81: "Showers",
       82: "Violent showers", 85: "Snow showers", 86: "Snow showers",
       95: "Thunderstorm", 96: "Thunderstorm with hail",
       99: "Thunderstorm with heavy hail"}

ADVICE_FIELDS = [("umbrella", "Umbrella"), ("vehicle", "Car or bike"),
                 ("clothing", "Clothing"), ("best_time", "Best time to go out"),
                 ("health", "Health and comfort"), ("cautions", "Cautions")]


def log(message):
    print(f"[{datetime.now(TZ):%H:%M:%S}] {message}", flush=True)


def secret(name, prompt, hidden=False):
    if name not in SECRETS:
        value = os.getenv(name) or (getpass.getpass if hidden else input)(f"{prompt}: ")
        value = value.strip()
        if name == "GMAIL_APP_PASSWORD":
            value = value.replace(" ", "")
        if not value:
            raise ValueError(f"{name} is required")
        SECRETS[name] = value
    return SECRETS[name]


def request(method, url, attempts=3, **kwargs):
    for attempt in range(1, attempts + 1):
        try:
            response = requests.request(method, url, timeout=20, **kwargs)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            status = getattr(error.response, "status_code", None)
            if attempt == attempts or (status and 400 <= status < 500 and status != 429):
                raise
            time.sleep(2 * attempt)


# ---------- Weather ----------
def fetch_weather():
    data = request("GET", "https://api.open-meteo.com/v1/forecast", params={
        "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": TIMEZONE,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                   "precipitation,weather_code,wind_speed_10m,wind_gusts_10m",
        "hourly": "temperature_2m,precipitation_probability,precipitation,"
                  "weather_code,wind_gusts_10m,visibility,uv_index",
        "daily": "temperature_2m_max,temperature_2m_min,sunrise,sunset,"
                 "precipitation_probability_max,uv_index_max",
        "forecast_hours": 12, "forecast_days": 1,
    })
    now, day, hourly = data["current"], data["daily"], data["hourly"]
    current = [
        ("Condition", WMO.get(now["weather_code"], "Unknown")),
        ("Temperature", f"{now['temperature_2m']} °C (feels like {now['apparent_temperature']} °C)"),
        ("Humidity", f"{now['relative_humidity_2m']} %"),
        ("Precipitation now", f"{now['precipitation']} mm"),
        ("Wind / gusts", f"{now['wind_speed_10m']} / {now['wind_gusts_10m']} km/h"),
        ("Today low / high", f"{day['temperature_2m_min'][0]} / {day['temperature_2m_max'][0]} °C"),
        ("Rain chance today", f"{day['precipitation_probability_max'][0]} %"),
        ("Maximum UV index", str(day["uv_index_max"][0])),
        ("Sunrise / sunset", f"{day['sunrise'][0][-5:]} / {day['sunset'][0][-5:]}"),
    ]
    hours = [{
        "time": hourly["time"][i][-5:],
        "condition": WMO.get(hourly["weather_code"][i], "Unknown"),
        "temp_c": hourly["temperature_2m"][i],
        "rain_chance": hourly["precipitation_probability"][i] or 0,
        "rain_mm": hourly["precipitation"][i] or 0,
        "gust_kmh": hourly["wind_gusts_10m"][i] or 0,
        "visibility_m": hourly["visibility"][i],
        "uv": hourly["uv_index"][i],
    } for i in range(len(hourly["time"]))]
    return {"current": current, "hours": hours, "observed": now["time"].replace("T", " "),
            "grid": f"{data['latitude']:.4f}, {data['longitude']:.4f}"}


# ---------- Groq ----------
def groq_headers():
    return {"Authorization": f"Bearer {secret('GROQ_API_KEY', 'Groq API key', True)}"}


def groq_chat(model, messages, **extra):
    body = {"model": model, "messages": messages, "max_completion_tokens": 2000, **extra}
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"
    data = request("POST", f"{GROQ_URL}/chat/completions",
                   headers=groq_headers(), json=body, attempts=2)
    return data["choices"][0]["message"]["content"]


def check_models():
    """Live check: the model must be listed by Groq and answer a test prompt."""
    listed = {m["id"] for m in request("GET", f"{GROQ_URL}/models", headers=groq_headers())["data"]}
    working = []
    for model in MODELS:
        status = "not available to this account"
        if model in listed:
            try:
                groq_chat(model, [{"role": "user", "content": "Reply with OK"}])
                working.append(model)
                status = "working"
            except Exception as error:
                status = f"failed ({error})"
        print(f"  {model:<24} {status}")
    if working:
        MODELS.sort(key=lambda m: m not in working)  # working models first
    else:
        log("No preferred model works. Active IDs on your account:")
        print("  " + "\n  ".join(sorted(listed)))
    return working


def rule_based_advice(weather):
    chance = max(h["rain_chance"] for h in weather["hours"])
    wet = chance >= 40 or any(h["rain_mm"] >= 0.5 for h in weather["hours"])
    gust = max(h["gust_kmh"] for h in weather["hours"])
    driest = min(weather["hours"], key=lambda h: h["rain_chance"])
    return {
        "summary": f"Highest rain chance in the next 12 hours is {chance} %.",
        "umbrella": "Carry an umbrella." if wet else "An umbrella is not likely to be needed.",
        "vehicle": "Prefer the car." if wet or gust >= 40 else "A bike is reasonable.",
        "clothing": "Dress for the temperatures shown below.",
        "best_time": f"Around {driest['time']}, the lowest rain chance.",
        "health": "Stay hydrated and use sun protection when the UV index is high.",
        "cautions": f"Wind gusts up to {gust} km/h.",
    }


def clean(text):
    """Keep generated text short and free of emojis."""
    allowed = "°–—’‘“”…"
    return "".join(c for c in str(text) if ord(c) < 0x250 or c in allowed).strip()[:300]


def get_advice(weather):
    keys = ["summary"] + [key for key, _ in ADVICE_FIELDS]
    messages = [
        {"role": "system", "content":
            "You are a travel-out advisor. Use only the supplied data. Reply with one JSON "
            f"object with exactly these string keys: {', '.join(keys)}. Each value is one "
            "or two plain sentences. No emojis, no markdown. For vehicle, choose car or "
            "bike and give the reason."},
        {"role": "user", "content": json.dumps(
            {"place": PLACE_NAME, "current": dict(weather["current"]),
             "next_12_hours": weather["hours"]})},
    ]
    for model in MODELS:
        try:
            reply = json.loads(groq_chat(model, messages,
                                         response_format={"type": "json_object"}))
            return {key: clean(reply[key]) for key in keys}, model
        except Exception as error:
            log(f"{model} failed: {error}")
    log("All models failed, using built-in rules.")
    return rule_based_advice(weather), "built-in rules (LLM unavailable)"


# ---------- Mail ----------
def table(title, rows, header=None):
    cell = "border:1px solid #d6dae0;padding:8px 10px;text-align:left;vertical-align:top;"

    def row(values, style=""):
        return "<tr>" + "".join(
            f'<td style="{cell}{style}">{html.escape(str(v))}</td>' for v in values) + "</tr>"

    head = row(header, "background:#eef0f3;font-weight:bold;") if header else ""
    return (f'<h3 style="font-size:15px;margin:22px 0 8px;color:#3d4a5c;">{title}</h3>'
            '<table width="100%" cellspacing="0" style="border-collapse:collapse;font-size:13px;">'
            f'{head}{"".join(row(r) for r in rows)}</table>')


def build_report():
    log("Fetching weather from Open-Meteo...")
    weather = fetch_weather()
    log("Asking Groq for travel advice...")
    advice, model = get_advice(weather)
    advice_rows = [(label, advice[key]) for key, label in ADVICE_FIELDS]
    hour_rows = [(h["time"], h["condition"], f"{h['temp_c']} °C",
                  f"{h['rain_chance']} %", f"{h['gust_kmh']} km/h") for h in weather["hours"]]
    note = (f"Observed {weather['observed']} ({TIMEZONE}). Your point {LATITUDE}, {LONGITUDE}; "
            f"forecast grid point {weather['grid']}. Weather data by Open-Meteo.com. "
            f"Advice by {model}.")

    page = ('<html><body style="font-family:Arial,sans-serif;color:#333333;background:#ffffff;">'
            '<div style="max-width:640px;margin:auto;">'
            f'<h2 style="font-size:19px;color:#3d4a5c;">Travel weather brief: {html.escape(PLACE_NAME)}</h2>'
            f'<p style="font-size:14px;">{html.escape(advice["summary"])}</p>'
            + table("Travel guidance", advice_rows)
            + table("Current conditions", weather["current"])
            + table("Next 12 hours", hour_rows, ["Time", "Condition", "Temp", "Rain", "Gusts"])
            + f'<p style="font-size:11px;color:#6b7280;">{html.escape(note)}</p></div></body></html>')

    text = "\n".join(
        [f"Travel weather brief: {PLACE_NAME}", advice["summary"], ""]
        + [f"{k:<22}{v}" for k, v in advice_rows] + [""]
        + [f"{k:<22}{v}" for k, v in weather["current"]] + ["", note])
    subject = f"Travel weather brief | {PLACE_NAME} | {datetime.now(TZ):%d %b %Y}"
    return subject, text, page


def smtp_login():
    sender = secret("GMAIL_ADDRESS", "Your Gmail address")
    password = secret("GMAIL_APP_PASSWORD", "Gmail app password", True)
    server = smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30,
                              context=ssl.create_default_context())
    try:
        server.login(sender, password)
    except Exception:
        server.close()
        raise
    return server


def send_mail(report):
    subject, text, page = report
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = secret("GMAIL_ADDRESS", "Your Gmail address")
    message["To"] = secret("MAIL_TO", "Receiver address")
    message.set_content(text)
    message.add_alternative(page, subtype="html")
    with smtp_login() as server:
        server.send_message(message)
    log(f"Mail sent to {message['To']}")


# ---------- Schedule ----------
def normalise(value):
    parts = value.strip().split(":")
    fmt = "%H:%M:%S" if len(parts) == 3 else "%H:%M"
    return datetime.strptime(value.strip(), fmt).strftime("%H:%M:%S")


def load_times():
    try:
        return sorted({normalise(t) for t in json.loads(SCHEDULE_FILE.read_text())})
    except FileNotFoundError:
        return sorted(normalise(t) for t in DEFAULT_TIMES)


def next_run(times, after):
    candidates = []
    for value in times:
        h, m, s = map(int, value.split(":"))
        target = after.replace(hour=h, minute=m, second=s, microsecond=0)
        candidates.append(target if target > after else target + timedelta(days=1))
    return min(candidates)


def wait_until(moment, label):
    shown = None
    while (left := (moment - datetime.now(TZ)).total_seconds()) > 0:
        if int(left) != shown:
            shown = int(left)
            print(f"\r  {label} in {timedelta(seconds=shown)}   ", end="", flush=True)
        time.sleep(min(left, 0.2))  # re-reads the clock, so no drift
    print("\r" + " " * 50 + "\r", end="")


def run_scheduler():
    times = load_times()
    if not times:
        return log("No times scheduled. Add one first.")
    # Ask for everything now, so an unattended run never stops at a prompt
    groq_headers()
    secret("MAIL_TO", "Receiver address")
    smtp_login().quit()
    log("Gmail login OK. Checking models...")
    check_models()
    log(f"Scheduler running for {', '.join(times)} ({TIMEZONE}). Ctrl+C to stop.")
    last = datetime.now(TZ)
    while True:
        target = next_run(times, last)
        log(f"Next mail: {target:%d %b %Y %H:%M:%S}")
        wait_until(target - timedelta(seconds=PREPARE_SECONDS), "Preparing")
        last = target
        if (datetime.now(TZ) - target).total_seconds() > MISSED_LIMIT:
            log("Run missed (computer asleep?). Skipping.")
            last = datetime.now(TZ)
            continue
        try:
            report = build_report()
            wait_until(target, "Sending")
            send_mail(report)
            log(f"Delay from scheduled time: {(datetime.now(TZ) - target).total_seconds():.1f} s")
        except Exception as error:
            log(f"Run failed: {error}")


def edit_times():
    times = load_times()
    print("Scheduled:", ", ".join(times) or "none")
    value = input("Time to add, or -time to remove (e.g. 18:30 or -07:00): ").strip()
    if not value:
        return
    entry = normalise(value.lstrip("-"))
    updated = set(times)
    updated.discard(entry) if value.startswith("-") else updated.add(entry)
    SCHEDULE_FILE.write_text(json.dumps(sorted(updated)))
    print("Saved:", ", ".join(sorted(updated)) or "none")


# ---------- Menu ----------
def preview():
    subject, text, page = build_report()
    path = Path(__file__).with_name("preview.html")
    path.write_text(page, encoding="utf-8")
    print(f"\n{subject}\n\n{text}\n\nMail layout saved to {path}")


def test_mail_login():
    smtp_login().quit()
    log("Gmail login OK")


ACTIONS = {
    "1": ("Preview weather and advice (no mail)", preview),
    "2": ("Send mail now", lambda: send_mail(build_report())),
    "3": ("Start scheduler", run_scheduler),
    "4": ("Add or remove scheduled times", edit_times),
    "5": ("Check Groq models", check_models),
    "6": ("Test Gmail login", test_mail_login),
}


def run(action):
    try:
        action()
    except KeyboardInterrupt:
        print("\nStopped.")
    except smtplib.SMTPAuthenticationError:
        SECRETS.pop("GMAIL_APP_PASSWORD", None)
        log("Gmail rejected the login. Use a 16-character app password.")
    except Exception as error:
        if getattr(getattr(error, "response", None), "status_code", None) == 401:
            SECRETS.pop("GROQ_API_KEY", None)
        log(f"Error: {error}")


def main():
    if "--schedule" in sys.argv:
        return run(run_scheduler)
    while True:
        print(f"\nWEATHER AGENT | {PLACE_NAME} | schedule: {', '.join(load_times()) or 'none'}")
        for key, (label, _) in ACTIONS.items():
            print(f"  {key}. {label}")
        print("  0. Exit")
        try:
            choice = input("Choose: ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if choice == "0":
            break
        if choice in ACTIONS:
            run(ACTIONS[choice][1])
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
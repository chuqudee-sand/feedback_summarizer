import os
import json
import hashlib
import hmac
import random
import httpx
from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import FastAPI, BackgroundTasks, Request, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://alx-feedback-engine.vercel.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Clients ────────────────────────────────────────────────────────────────────
supabase: Client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_ROLE_KEY"))

# ── LLM provider keys ─────────────────────────────────────────────────────────
# Primary:  Hugging Face Serverless Inference API (free, no model download,
#           runs entirely on HF's servers — safe on Render's memory limits)
# Fallback: Groq (ultra-fast, free tier, Llama 3 70B) — used automatically if
#           Hugging Face errors out or is slow to respond
HF_API_KEY   = os.getenv("HF_API_KEY")    # huggingface.co → Settings → Access Tokens
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # console.groq.com → API Keys

# Model IDs are overridable from Render env vars, so when a provider retires a
# model (as Groq did with llama3-70b-8192) you change a variable instead of code.
HF_MODEL   = os.getenv("HF_MODEL",   "meta-llama/Llama-3.1-8B-Instruct")
# Groq models are tried in order until one works. Comma-separated, so when Groq retires a
# model you can fix it from the Render dashboard without touching code. The old
# single-value GROQ_MODEL variable is still honoured if you set it.
GROQ_MODELS = [
    m.strip()
    for m in os.getenv("GROQ_MODELS", os.getenv("GROQ_MODEL", "openai/gpt-oss-120b,openai/gpt-oss-20b")).split(",")
    if m.strip()
]

ZOOM_ACCOUNT_ID    = os.getenv("ZOOM_ACCOUNT_ID")
ZOOM_CLIENT_ID     = os.getenv("ZOOM_CLIENT_ID")
ZOOM_CLIENT_SECRET = os.getenv("ZOOM_CLIENT_SECRET")

PROGRAM_EMAIL_MAP = {
    "aice@alxafrica.com":           "AiCE",
    "vaprogram@alxafrica.com":      "Virtual Assistant",
    "alxfoundations@alxafrica.com": "Professional Foundations",
}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — ZOOM HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_zoom_access_token() -> str:
    url = f"https://zoom.us/oauth/token?grant_type=account_credentials&account_id={ZOOM_ACCOUNT_ID}"
    r = httpx.post(url, auth=(ZOOM_CLIENT_ID, ZOOM_CLIENT_SECRET),
                   headers={"Content-Type": "application/x-www-form-urlencoded"})
    r.raise_for_status()
    return r.json()["access_token"]


def zoom_get(path: str, token: str, params: dict = None) -> dict:
    r = httpx.get(f"https://api.zoom.us/v2{path}",
                  headers={"Authorization": f"Bearer {token}"},
                  params=params or {}, timeout=30)
    r.raise_for_status()
    return r.json()


# Fallback used only if the zoom_host_accounts table cannot be read.
_STATIC_HOSTS = dict(PROGRAM_EMAIL_MAP)
_HOST_CACHE = {"at": 0.0, "map": None}

OTHER_EVENTS = "Other Community Events"   # events that belong to no single program

# Explicit program names in an event title. Only used for hosts we do not know.
TITLE_PROGRAM_KEYWORDS = [
    ("Virtual Assistant",        ["virtual assistant"]),
    ("Professional Foundations", ["professional foundations", "professional skills"]),
    ("Data Analytics",           ["data analytics"]),
    ("Data Science",             ["data science"]),
    ("Data Engineering",         ["data engineering"]),
    ("Content Creation",         ["content creation"]),
    ("Graphic Design",           ["graphic design"]),
    ("Freelancer Academy",       ["freelancer academy"]),
    ("Founder Academy",          ["founder academy"]),
    ("Cyber Security",           ["cyber security", "cybersecurity"]),
    ("Software Engineering",     ["software engineering"]),
    ("AiCE",                     ["aice", "ai career essentials"]),
]

# The shared data-programs account (alxdataprograms@) serves three programs.
DATA_SCIENCE_HINTS = ["data science", "machine learning", "supervised", "python"]   # "supervised" also matches "unsupervised"


def load_host_map() -> dict:
    """{host email: program or None}. Read from the zoom_host_accounts table (cached 5 minutes).
    A None program means the shared data-programs account."""
    import time
    if _HOST_CACHE["map"] is not None and time.time() - _HOST_CACHE["at"] < 300:
        return _HOST_CACHE["map"]
    try:
        rows = supabase.table("zoom_host_accounts").select("host_email, program").execute().data or []
        hosts = {(r["host_email"] or "").strip().lower(): r["program"] for r in rows}
        if not hosts:
            raise ValueError("zoom_host_accounts is empty")
    except Exception as e:
        print(f"[Zoom] WARNING: could not read zoom_host_accounts ({e}); using the built-in list")
        return dict(_STATIC_HOSTS)
    _HOST_CACHE.update({"at": time.time(), "map": hosts})
    return hosts


def program_from_title(topic: str) -> Optional[str]:
    t = (topic or "").lower()
    for program, words in TITLE_PROGRAM_KEYWORDS:
        if any(w in t for w in words):
            return program
    return None


def data_program_from_title(topic: str) -> str:
    """Shared data account: Data Analytics by default."""
    t = (topic or "").lower()
    if "data engineering" in t:
        return "Data Engineering"
    if "data analytics" in t:
        return "Data Analytics"
    if any(w in t for w in DATA_SCIENCE_HINTS):
        return "Data Science"
    return "Data Analytics"


def resolve_program(host_email: str, topic: str, cohost_emails: list = None) -> tuple:
    """Always places a session: host account first, then co-hosts, then an explicit program name in
    the title, otherwise 'Other Community Events'. -> (program, note)."""
    hosts = load_host_map()
    host = (host_email or "").strip().lower()
    for raw in [host] + [(c or "").strip().lower() for c in (cohost_emails or [])]:
        if not raw or raw not in hosts:
            continue
        program = hosts[raw] or data_program_from_title(topic)
        if raw != host:
            print(f"[Zoom] Program from co-host: {raw} -> {program}")
        return program, None
    guess = program_from_title(topic)
    if guess:
        return guess, None
    return OTHER_EVENTS, None


def process_pending_job(job: dict):
    """
    Processes one pending Zoom job from zoom_pending_jobs.
    Fetches full participant report + polls + survey from Zoom API
    (called ~1 hour after meeting ends so all data is finalised),
    then upserts rows into survey_events.
    """
    meeting_id   = job["meeting_id"]
    meeting_type = job["meeting_type"]   # 'meetings' or 'webinars'
    topic        = job["topic"]
    host_email   = job["host_email"] or ""
    event_name_date = job["event_name_date"]
    event_type   = job["event_type"]
    job_id       = job["id"]

    print(f"[Collector] Processing job {job_id}: {event_name_date}")

    # Mark as processing to prevent double-runs
    supabase.table("zoom_pending_jobs").update({
        "status": "processing"
    }).eq("id", job_id).execute()

    try:
        token = get_zoom_access_token()

        # ── 1. Participants (attendance duration + co-host detection) ─────────
        participant_map: dict[str, int] = {}  # email → total minutes
        cohost_emails:   list[str]      = []

        try:
            resp = zoom_get(f"/report/{meeting_type}/{meeting_id}/participants", token)
            # Handle paginated responses
            participants = resp.get("participants", [])
            next_token = resp.get("next_page_token", "")
            while next_token:
                resp = zoom_get(f"/report/{meeting_type}/{meeting_id}/participants",
                                token, params={"next_page_token": next_token})
                participants += resp.get("participants", [])
                next_token = resp.get("next_page_token", "")

            for p in participants:
                email    = (p.get("user_email") or "").strip().lower()
                duration = p.get("duration", 0)   # seconds
                role     = p.get("role", 0)
                if email:
                    participant_map[email] = participant_map.get(email, 0) + round(duration / 60)
                    if role == 2:
                        cohost_emails.append(email)
        except Exception as e:
            print(f"[Collector] Warning — participants fetch failed: {e}")

        # ── 2. Work out the program (host, then co-hosts, then title; otherwise 'Other Community Events') ──
        program = job.get("program") or resolve_program(host_email, topic, cohost_emails)[0]

        print(f"[Collector] Program: {program} | Participants: {len(participant_map)}")

        # ── 3. Polls ──────────────────────────────────────────────────────────
        poll_map: dict[str, dict] = {}   # email → {question: answer}
        try:
            polls_resp = zoom_get(f"/report/{meeting_type}/{meeting_id}/polls", token)
            for block in polls_resp.get("questions", []):
                email = (block.get("email") or "").strip().lower()
                if not email:
                    continue
                poll_map.setdefault(email, {})
                for qa in block.get("question_details", []):
                    poll_map[email][qa.get("question", "")] = qa.get("answer", "")
        except Exception as e:
            print(f"[Collector] Warning — polls fetch failed: {e}")

        # ── 4. Survey ─────────────────────────────────────────────────────────
        # Zoom post-webinar surveys can be anonymous OR identified.
        # If anonymous, email will be empty — we store with placeholder email.
        survey_map:       dict[str, dict] = {}   # email → {question: answer}
        anonymous_surveys: list[dict]     = []   # for anonymous responses

        try:
            survey_resp = zoom_get(f"/report/{meeting_type}/{meeting_id}/survey", token)
            for block in survey_resp.get("questions", []):
                email = (block.get("email") or "").strip().lower()
                answers = {}
                for qa in block.get("question_details", []):
                    answers[qa.get("question", "")] = qa.get("answer", "")

                if email:
                    survey_map.setdefault(email, {}).update(answers)
                else:
                    # Anonymous response — store separately
                    anonymous_surveys.append(answers)
        except Exception as e:
            print(f"[Collector] Warning — survey fetch failed: {e}")

        # ── 5. Build rows ─────────────────────────────────────────────────────
        all_emails = set(participant_map.keys()) | set(poll_map.keys()) | set(survey_map.keys())

        rows_to_upsert = []

        for email in all_emails:
            combined = {}
            combined.update(poll_map.get(email, {}))
            combined.update(survey_map.get(email, {}))  # survey overrides poll if duplicate Q

            row = {
                "learner_email":               email,
                "program":                     program,
                "event_type":                  event_type,
                "event_name_date":             event_name_date,
                "attendance_duration_mins":    participant_map.get(email),
                "session_quality_csat":        None,
                "understood_outcomes":         None,
                "improvement_suggestion_text": None,
                "challenging_topic_text":      None,
            }
            for question, answer in combined.items():
                row.update(map_answer(question, answer))
            rows_to_upsert.append(row)

        # Anonymous survey responses — placeholder email per response
        for i, answers in enumerate(anonymous_surveys, 1):
            row = {
                "learner_email":               f"anon.survey.{meeting_id}.{i}@zoom.placeholder",
                "program":                     program,
                "event_type":                  event_type,
                "event_name_date":             event_name_date,
                "attendance_duration_mins":    None,
                "session_quality_csat":        None,
                "understood_outcomes":         None,
                "improvement_suggestion_text": None,
                "challenging_topic_text":      None,
            }
            for question, answer in answers.items():
                row.update(map_answer(question, answer))
            rows_to_upsert.append(row)

        if not rows_to_upsert:
            print(f"[Collector] No data found for job {job_id}. Marking done anyway.")
            supabase.table("zoom_pending_jobs").update({
                "status": "done",
                "error_message": "No participant or survey data found",
                "processed_at": datetime.utcnow().isoformat(),
            }).eq("id", job_id).execute()
            return

        # ── 6. Upsert into survey_events ──────────────────────────────────────
        supabase.table("survey_events").upsert(
            rows_to_upsert, on_conflict="learner_email,event_name_date"
        ).execute()

        # ── 7. Mark job done ──────────────────────────────────────────────────
        supabase.table("zoom_pending_jobs").update({
            "status": "done",
            "processed_at": datetime.utcnow().isoformat(),
        }).eq("id", job_id).execute()

        print(f"[Collector] ✅ Job {job_id} done — {len(rows_to_upsert)} rows for: {event_name_date}")

    except Exception as e:
        print(f"[Collector] ❌ Job {job_id} failed: {e}")
        supabase.table("zoom_pending_jobs").update({
            "status": "failed",
            "error_message": str(e),
            "processed_at": datetime.utcnow().isoformat(),
        }).eq("id", job_id).execute()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — HOURLY COLLECTOR ENDPOINT
#  Render Cron Job calls GET /collect-zoom-data every hour.
#  It picks up all jobs that have been pending for at least 60 minutes,
#  giving Zoom's report API plenty of time to fully populate.
# ══════════════════════════════════════════════════════════════════════════════

# ── Shared-secret guard ────────────────────────────────────────────────────────
# The dashboard (Vercel) sends this secret with every request to this backend.
# Anyone who finds the Render URL but doesn't know the secret is turned away.
# CORS alone can't do this: it only restricts browsers, not curl or scripts.
INTERNAL_API_SECRET = os.getenv("INTERNAL_API_SECRET")


def require_internal_secret(x_api_secret: Optional[str] = Header(default=None)):
    # Fail closed: if the secret isn't configured on Render, nothing gets through.
    if not INTERNAL_API_SECRET or not x_api_secret:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not hmac.compare_digest(x_api_secret.encode(), INTERNAL_API_SECRET.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/collect-zoom-data", dependencies=[Depends(require_internal_secret)])
async def collect_zoom_data(background_tasks: BackgroundTasks):
    """
    Called by Render's cron job every hour.
    Picks up all pending jobs older than 60 minutes and processes them.
    Returns immediately — processing runs in background.
    """
    # Fetch pending jobs that were created at least 60 minutes ago
    result = supabase.table("zoom_pending_jobs") \
        .select("*") \
        .eq("status", "pending") \
        .lt("created_at", (datetime.utcnow().replace(microsecond=0).isoformat() + "Z")) \
        .execute()

    jobs = result.data or []

    # Filter to only jobs older than 60 minutes in Python
    # (Supabase free tier doesn't support interval arithmetic easily)
    from datetime import timezone, timedelta
    cutoff = datetime.now(timezone.utc) - timedelta(minutes=60)
    eligible = []
    for job in jobs:
        try:
            created = datetime.fromisoformat(job["created_at"].replace("Z", "+00:00"))
            if created <= cutoff:
                eligible.append(job)
        except Exception:
            pass

    if not eligible:
        print("[Collector] No eligible pending jobs found.")
        return {"status": "ok", "jobs_queued": 0}

    print(f"[Collector] Found {len(eligible)} job(s) to process")
    for job in eligible:
        background_tasks.add_task(process_pending_job, job)

    return {"status": "ok", "jobs_queued": len(eligible),
            "meetings": [j["event_name_date"] for j in eligible]}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — AI SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

class SummaryRequest(BaseModel):
    program: str
    activeTab: str
    startDate: str
    endDate: str
    activeEvent: str
    reportPeriod: str


def get_job_key(req: SummaryRequest) -> str:
    if req.activeTab in ['community', 'support']:
        return f"{req.program}|{req.activeTab}|{req.activeEvent}"
    return f"{req.program}|{req.activeTab}|{req.reportPeriod}"


PROMPT_TEMPLATE = """You are an expert Data Analyst for a professional skills training program.
Analyze the following session data and learner feedback.
Identify the 3 to 4 most important insights or themes.

Return the result STRICTLY as a valid JSON array of objects with NO markdown, NO backticks, NO extra text.

Each object must have exactly these keys:
- "theme_title": A short 2-4 word title for the insight
- "summary_text": A single sentence summarising the insight, referencing specific numbers where available
- "response_count": An integer — number of responses this insight is based on
- "question_short": A short category label (e.g. "CSAT", "Learning Outcomes", "Improvement", "Positive Feedback")

Each feedback line starts with a label in [brackets] telling you which survey question it answers.
Base every insight ONLY on the text below; never invent numbers or quotes.
"response_count" must be the number of the responses shown below that support the insight.

Data to analyze:
{analysis_input}
"""


def _post_chat(url: str, api_key: str, model: str, prompt: str, timeout: int,
               token_param: str = "max_tokens", extra: Optional[dict] = None) -> str:
    """POST an OpenAI-style chat completion and return the text.
    Errors carry the provider's own message (status + body), and an empty reply
    reports WHY it was empty, so failures are diagnosable from the dashboard."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        token_param: 4096,
        "temperature": 0.3,
        "stream": False,
    }
    payload.update(extra or {})
    response = httpx.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code} (model={model}): {response.text[:300]}")

    data = response.json()
    choice = data["choices"][0]
    message = choice.get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        usage = data.get("usage") or {}
        raise RuntimeError(
            f"empty reply from model={model} (finish_reason={choice.get('finish_reason')}, "
            f"completion_tokens={usage.get('completion_tokens')}, "
            f"has_reasoning={bool(message.get('reasoning') or message.get('reasoning_content'))})"
        )
    return content


def call_groq(prompt: str, model: str) -> str:
    """Groq (OpenAI-compatible) — free tier, no payment method needed."""
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY not set")
    extra = {}
    if model.startswith("openai/gpt-oss"):
        # gpt-oss are reasoning models; at the default effort they can spend their whole
        # token budget "thinking" and return an empty answer. Low effort avoids that.
        extra["reasoning_effort"] = "low"
    return _post_chat("https://api.groq.com/openai/v1/chat/completions", GROQ_API_KEY, model, prompt,
                      timeout=45, token_param="max_completion_tokens", extra=extra)


def call_huggingface(prompt: str) -> str:
    """Hugging Face Inference Providers router. Its free monthly credit is tiny, so this is
    only a last resort; remove HF_API_KEY from Render to skip it entirely."""
    if not HF_API_KEY:
        raise ValueError("HF_API_KEY not set")
    return _post_chat("https://router.huggingface.co/v1/chat/completions", HF_API_KEY, HF_MODEL, prompt, timeout=60)


def generate_summary(prompt: str) -> str:
    """Try each Groq model in order (free), then Hugging Face as a last resort.
    If everything fails, the raised error lists every attempt and its reason."""
    errors = []

    if GROQ_API_KEY:
        for model in GROQ_MODELS:
            try:
                print(f"[LLM] Trying Groq ({model})...")
                result = call_groq(prompt, model)
                print(f"[LLM] Groq ({model}) responded successfully")
                return result
            except Exception as e:
                print(f"[LLM] Groq ({model}) failed: {e}")
                errors.append(f"Groq {model}: {e}")

    if HF_API_KEY:
        try:
            print(f"[LLM] Trying Hugging Face ({HF_MODEL})...")
            result = call_huggingface(prompt)
            print("[LLM] Hugging Face responded successfully")
            return result
        except Exception as e:
            print(f"[LLM] Hugging Face failed: {e}")
            errors.append(f"Hugging Face: {e}")

    if not errors:
        raise ValueError("No LLM provider configured: set GROQ_API_KEY (free) on Render")
    raise RuntimeError(" | ".join(errors))


# Which open-text survey columns feed the summary, with a short label the AI sees.
# Add a column here (and it is read automatically) when a new open-text question is added.
OPEN_TEXT_COLUMNS = {
    "onboarding": {
        "unclear_aspects_text":     "Unclear at onboarding",
        "additional_feedback_text": "Additional feedback",
    },
    "eop": {
        "additional_feedback_text":         "Additional feedback",
        "missing_info_text":                "Missing information",
        "additional_support_resources_text": "Extra support or resources wanted",
        "progress_barriers_text":           "What got in the way of progress",
        "comm_recommendations_text":        "Communication recommendations",
    },
}

MAX_PROMPT_CHARS   = 20000   # unchanged budget: keeps token use (and free-tier limits) predictable
MAX_ONE_RESPONSE   = 600     # a single very long answer cannot crowd out the others
STALE_BUSY_MINUTES = 5       # a "busy" job older than this is treated as dead and may be restarted


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def fetch_all(table: str, columns: str, filters: dict, gte: Optional[str] = None, lte: Optional[str] = None) -> list:
    """Read EVERY matching row. The database returns at most 1,000 rows per request,
    so a plain .execute() silently drops the rest on a big period."""
    page, start, rows = 1000, 0, []
    while True:
        q = supabase.table(table).select(columns).order("created_at")
        for k, v in filters.items():
            q = q.eq(k, v)
        if gte:
            q = q.gte("created_at", gte)
        if lte:
            q = q.lte("created_at", lte)
        batch = q.range(start, start + page - 1).execute().data or []
        rows.extend(batch)
        if len(batch) < page:
            return rows
        start += page


def collect_open_text(rows: list, columns: dict) -> list:
    """-> [(month 'YYYY-MM', 'Label: text'), …] for every non-empty open-text answer."""
    items = []
    for row in rows:
        month = str(row.get("created_at") or "")[:7] or "unknown"
        for col, label in columns.items():
            text = (row.get(col) or "").strip()
            if len(text) >= 3:
                items.append((month, f"[{label}] {text[:MAX_ONE_RESPONSE]}"))
    return items


def sample_evenly(items: list, budget: int, seed: str) -> tuple:
    """Fit the answers into the character budget WITHOUT favouring the start of the period:
    every month gets an equal share, and inside a month answers are picked at random
    (the same pick every time for the same view). Returns (chosen lines, was_sampled)."""
    total_chars = sum(len(t) + 1 for _, t in items)
    if total_chars <= budget:
        return [t for _, t in items], False

    by_month: dict = {}
    for month, text in items:
        by_month.setdefault(month, []).append(text)
    rng = random.Random(seed)
    per_month = budget // max(1, len(by_month))
    chosen = []
    for month in sorted(by_month):
        pool = by_month[month][:]
        rng.shuffle(pool)
        used = 0
        for text in pool:
            if used + len(text) + 1 > per_month:
                continue
            chosen.append(text)
            used += len(text) + 1
    return chosen, True


def set_job(job_key: str, status: str, error: Optional[str] = None):
    try:
        supabase.table("ai_summary_jobs").update({
            "status": status, "error_message": error, "updated_at": now_iso(),
        }).eq("job_key", job_key).execute()
    except Exception as e:
        print(f"[{job_key}] could not update job row: {e}")


def process_ai_summary(req: SummaryRequest):
    job_key = get_job_key(req)
    try:
        structured_context = ""
        raw_lines: list = []
        total_answers = 0
        sampled = False
        enough = True
        is_event_tab = req.activeTab in ["community", "support"]

        if req.activeTab in ["onboarding", "eop"]:
            table = "survey_onboarding" if req.activeTab == "onboarding" else "survey_eop"
            columns = OPEN_TEXT_COLUMNS[req.activeTab]
            rows = fetch_all(table, "created_at, " + ", ".join(columns), {"program": req.program},
                             gte=req.startDate, lte=req.endDate)
            items = collect_open_text(rows, columns)
            total_answers = len(items)
            raw_lines, sampled = sample_evenly(items, MAX_PROMPT_CHARS, job_key)
            enough = total_answers >= 3

        elif is_event_tab:
            rows = fetch_all("survey_events", "*", {"program": req.program, "event_name_date": req.activeEvent})
            total_rows     = len(rows)
            csat_responses = [r["session_quality_csat"] for r in rows if r.get("session_quality_csat") is not None]
            csat_total     = len(csat_responses)
            csat_high      = sum(1 for v in csat_responses if v >= 4)
            csat_low       = sum(1 for v in csat_responses if v <= 2)
            csat_pct       = round((csat_high / csat_total * 100), 1) if csat_total else 0
            avg_csat       = round(sum(csat_responses) / csat_total, 2) if csat_total else 0

            outcomes_responses = [r["understood_outcomes"] for r in rows if r.get("understood_outcomes") is not None]
            outcomes_total = len(outcomes_responses)
            outcomes_yes   = sum(1 for v in outcomes_responses if v is True)
            outcomes_pct   = round((outcomes_yes / outcomes_total * 100), 1) if outcomes_total else None

            labels = {"improvement_suggestion_text": "Improvement suggestion", "challenging_topic_text": "Challenging topic"}
            items = collect_open_text(rows, labels)
            total_answers = len(items)
            raw_lines, sampled = sample_evenly(items, 15000, job_key)
            enough = total_rows > 0   # an event with ratings but no comments still gets a numbers-based summary

            structured_context = f"""
SESSION METRICS SUMMARY ({req.activeEvent}):
- Total attendees: {total_rows}
- CSAT responses: {csat_total} out of {total_rows} attendees
- High satisfaction (4-5 rating): {csat_high} responses ({csat_pct}%)
- Low satisfaction (1-2 rating): {csat_low} responses
- Average CSAT score: {avg_csat} / 5.0
"""
            if outcomes_pct is not None:
                structured_context += f"- Understood learning outcomes: {outcomes_yes}/{outcomes_total} ({outcomes_pct}%)\n"

        # Not enough to summarise -> friendly message (the dashboard shows this one calmly, not as an error)
        if not enough:
            print(f"[{job_key}] Not enough data found ({total_answers} written answers).")
            set_job(job_key, "failed", "Not enough written learner feedback found for this period.")
            return

        note = ""
        if sampled:
            note = (f"NOTE: {total_answers} written answers exist for this period. The {len(raw_lines)} below are a "
                    f"representative sample, spread evenly across the months.\n\n")
        body = note + "\n".join(raw_lines)
        analysis_input = (structured_context + ("\nOPEN-ENDED FEEDBACK RESPONSES:\n" + body if raw_lines else "")) if is_event_tab else body

        response_text = generate_summary(PROMPT_TEMPLATE.format(analysis_input=analysis_input))
        if "```" in response_text:
            response_text = response_text.replace("```json", "").replace("```", "").strip()
        json_start    = response_text.find("[")
        json_end      = response_text.rfind("]") + 1
        parsed_themes = json.loads(response_text[json_start:json_end])

        # When we only showed the AI a sample, scale its counts back up to the whole period.
        scale = (total_answers / len(raw_lines)) if (sampled and raw_lines) else 1.0

        insert_rows = []
        for theme in parsed_themes:
            try:
                count = int(theme.get("response_count", 1))
            except (TypeError, ValueError):
                count = 1
            insert_rows.append({
                "program":         req.program,
                "tab_name":        req.activeTab,
                "question_short":  theme.get("question_short", "General Feedback"),
                "theme_title":     theme.get("theme_title"),
                "response_count":  min(total_answers, max(1, round(count * scale))) if total_answers else max(1, count),
                "summary_text":    theme.get("summary_text"),
                "report_period":   req.reportPeriod,
                "event_name_date": req.activeEvent if is_event_tab else None,
            })
        if not insert_rows:
            raise ValueError("The AI returned no themes.")

        # Replace the previous summary for THIS view (re-running used to pile up duplicates).
        old = supabase.table("ai_thematic_summaries").delete() \
            .eq("program", req.program).eq("tab_name", req.activeTab)
        old = old.eq("event_name_date", req.activeEvent) if is_event_tab else old.eq("report_period", req.reportPeriod)
        old.execute()
        supabase.table("ai_thematic_summaries").insert(insert_rows).execute()
        set_job(job_key, "done", None)
        print(f"[{job_key}] ✅ Summary saved ({len(raw_lines)} of {total_answers} answers read).")

    except Exception as e:
        print(f"[{job_key}] ❌ Error: {e}")
        set_job(job_key, "failed", str(e)[:900])


@app.post("/summarize", dependencies=[Depends(require_internal_secret)])
async def trigger_summary(req: SummaryRequest, background_tasks: BackgroundTasks):
    job_key = get_job_key(req)

    # Double-click / two people at once: don't start a second copy of a job that is already running.
    existing = supabase.table("ai_summary_jobs").select("status, updated_at").eq("job_key", job_key).limit(1).execute().data
    if existing and existing[0].get("status") == "busy":
        try:
            updated = datetime.fromisoformat(str(existing[0]["updated_at"]).replace("Z", "+00:00"))
            if datetime.now(timezone.utc) - updated < timedelta(minutes=STALE_BUSY_MINUTES):
                return {"status": "already_running", "message": "A summary for this view is already being written."}
        except Exception:
            pass  # unreadable timestamp -> treat as stale and restart

    supabase.table("ai_summary_jobs").upsert({
        "job_key":         job_key,
        "program":         req.program,
        "tab_name":        req.activeTab,
        "report_period":   req.reportPeriod,
        "event_name_date": req.activeEvent if req.activeTab in ["community", "support"] else None,
        "status":          "busy",
        "error_message":   None,
        "updated_at":      now_iso(),
    }, on_conflict="job_key").execute()
    background_tasks.add_task(process_ai_summary, req)
    return {"status": "processing", "message": "AI is reading and summarising feedback in the background."}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3b — WEEKLY "LEARNER FEEDBACK HEADLINES" (the news ticker)
# ══════════════════════════════════════════════════════════════════════════════
# Once a week (GitHub Actions calls /generate-headlines) we read a SMALL random sample of
# recent written answers per program and ask the AI for 2 short headlines. That is about
# 12 answers x 12 programs, so the cost stays tiny. Teams still get their own full,
# monthly summaries from the dashboard's Summarize button.

HEADLINE_PROGRAMS = [
    "AiCE", "Virtual Assistant", "Professional Foundations", "Data Analytics", "Content Creation",
    "Graphic Design", "Freelancer Academy", "Founder Academy", "Data Science", "Data Engineering",
    "Cyber Security", "Software Engineering",
]
HEADLINE_SAMPLE_SIZE = 12      # answers shown to the AI per program
HEADLINE_MIN_ANSWERS = 3       # fewer usable answers than this -> that program is skipped this week
HEADLINE_MAX_CHARS   = 150     # a headline longer than this is rejected (it would not fit the ticker)
HEADLINE_ANSWER_CHARS = 300

HEADLINE_PROMPT = """You write the "Learner Feedback headlines" for a news ticker that staff see on the
ALX Africa feedback dashboard. Below are {n} recent written answers from learners of the {program} program.

Write exactly 2 headlines describing what learners are experiencing or saying right now.

Rules:
- Each headline is ONE short sentence, at most 110 characters, in plain professional English.
- Base them ONLY on the answers below. Never invent numbers, quotes or facts.
- Describe a pattern that appears in more than one answer where possible; do not single out one learner.
- Never include names, emails, phone numbers or links.
- Balanced tone: report praise and problems honestly, with no exaggeration.

Return STRICTLY a JSON array of 2 strings. No markdown, no backticks, no other text.

Learner answers:
{answers}
"""

def scrub_personal(text: str) -> str:
    """Remove emails, links and phone-like numbers before anything is sent to the AI."""
    import re
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[email]", text)
    text = re.sub(r"https?://\S+|www\.\S+", "[link]", text)
    text = re.sub(r"\+?\d[\d\s().-]{7,}\d", "[number]", text)
    return re.sub(r"\s+", " ", text).strip()


def week_start_utc(now: Optional[datetime] = None) -> str:
    """Monday of the current week (UTC) as YYYY-MM-DD."""
    now = now or datetime.now(timezone.utc)
    return (now - timedelta(days=now.weekday())).date().isoformat()


def recent_answers_for_program(program: str, days: int) -> dict:
    """-> {"onboarding": [text, ...], "eop": [text, ...]} of usable written answers from the last `days`."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    out = {}
    for tab, table in (("onboarding", "survey_onboarding"), ("eop", "survey_eop")):
        columns = OPEN_TEXT_COLUMNS[tab]
        rows = fetch_all(table, "created_at, " + ", ".join(columns), {"program": program}, gte=since)
        texts = []
        for _month, line in collect_open_text(rows, columns):
            clean = scrub_personal(line)[:HEADLINE_ANSWER_CHARS]
            if len(clean) >= 25:   # "ok", "none", "good" say nothing
                texts.append(clean)
        out[tab] = texts
    return out


def pick_headline_sample(answers: dict, seed: str) -> list:
    """Up to HEADLINE_SAMPLE_SIZE answers, half from each survey where possible, picked at random
    (the same pick if the job is re-run the same week)."""
    rng = random.Random(seed)
    half = HEADLINE_SAMPLE_SIZE // 2
    pools = {k: rng.sample(v, len(v)) for k, v in answers.items()}
    chosen = []
    for k in pools:
        chosen += pools[k][:half]
    leftovers = [t for k in pools for t in pools[k][half:]]
    rng.shuffle(leftovers)
    chosen += leftovers[: HEADLINE_SAMPLE_SIZE - len(chosen)]
    rng.shuffle(chosen)
    return chosen


def parse_headlines(reply: str) -> list:
    text = reply.replace("```json", "").replace("```", "").strip()
    start, end = text.find("["), text.rfind("]") + 1
    items = json.loads(text[start:end])
    out = []
    for h in items:
        if isinstance(h, str):
            h = h.strip().strip('"').strip()
            if 15 <= len(h) <= HEADLINE_MAX_CHARS:
                out.append(h)
    return out[:3]


def generate_headlines_for_program(program: str, week_start: str, force: bool = False) -> str:
    """Returns 'done', 'skipped-exists', 'skipped-no-data' or 'failed: ...'."""
    try:
        if not force:
            have = supabase.table("weekly_headlines").select("id").eq("week_start", week_start).eq("program", program).limit(1).execute().data
            if have:
                return "skipped-exists"

        answers = recent_answers_for_program(program, 30)
        if sum(len(v) for v in answers.values()) < HEADLINE_SAMPLE_SIZE // 2:
            answers = recent_answers_for_program(program, 90)   # quiet month: look a little further back
        usable = sum(len(v) for v in answers.values())
        if usable < HEADLINE_MIN_ANSWERS:
            print(f"[Headlines] {program}: only {usable} usable answers - skipped")
            return "skipped-no-data"

        sample = pick_headline_sample(answers, f"{program}|{week_start}")
        prompt = HEADLINE_PROMPT.format(
            n=len(sample), program=program, answers="\n".join(f"- {t}" for t in sample))
        headlines = parse_headlines(generate_summary(prompt))
        if not headlines:
            return "failed: the AI returned no usable headline"

        supabase.table("weekly_headlines").delete().eq("week_start", week_start).eq("program", program).execute()
        supabase.table("weekly_headlines").insert([
            {"week_start": week_start, "program": program, "headline": h, "sample_size": len(sample)}
            for h in headlines
        ]).execute()
        print(f"[Headlines] {program}: {len(headlines)} headline(s) saved from {len(sample)} answers")
        return "done"
    except Exception as e:
        print(f"[Headlines] {program} failed: {e}")
        return f"failed: {str(e)[:200]}"


def run_headline_job(programs: list, week_start: str, force: bool):
    import time
    results = {}
    for i, program in enumerate(programs):
        results[program] = generate_headlines_for_program(program, week_start, force)
        if results[program] == "done" and i < len(programs) - 1:
            time.sleep(3)   # be gentle with the free AI tier's per-minute limits
    print(f"[Headlines] week {week_start} finished: {results}")


@app.post("/generate-headlines", dependencies=[Depends(require_internal_secret)])
async def generate_headlines(background_tasks: BackgroundTasks, force: bool = False, program: Optional[str] = None):
    """Called once a week by GitHub Actions. Returns at once; the work runs in the background.
    ?force=true rewrites this week's headlines; ?program=AiCE does a single program (for testing)."""
    programs = [program] if program else HEADLINE_PROGRAMS
    if program and program not in HEADLINE_PROGRAMS:
        raise HTTPException(status_code=400, detail="Unknown program")
    week_start = week_start_utc()
    background_tasks.add_task(run_headline_job, programs, week_start, force)
    return {"status": "processing", "week_start": week_start, "programs": len(programs)}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — HEALTH
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/")
async def root():
    return {"status": "ok", "service": "ALX Feedback Engine"}

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.head("/")
async def root_head():
    return {}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))

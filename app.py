"""Key Note AI v3 — prompt-engineering academy (Streamlit + Groq + Supabase).

Single-file app. Configure via Streamlit Secrets or environment variables:
  GROQ_API_KEY, GROQ_MODEL (optional), SUPABASE_URL, SUPABASE_ANON_KEY
"""
import difflib
import json
import os
import re
import tempfile
import time
import uuid
from datetime import date, datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

load_dotenv()
try:
    from groq import Groq
except ImportError:  # keeps the app usable (offline coach) if the SDK is missing
    Groq = None
try:
    from supabase import create_client
except ImportError:
    create_client = None

APP = "Key Note AI"
st.set_page_config(page_title=APP, page_icon="🗝️", layout="wide", initial_sidebar_state="expanded")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
# Groq retires models regularly (llama-3.3-70b-versatile was shut down on
# 2026-08-16 for free/developer tiers). The app therefore asks Groq which models
# your key can use and picks the first match from this list. GROQ_MODEL, if set
# and still available, always wins.
PREFERRED_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
NON_CHAT_HINTS = ("whisper", "orpheus", "tts", "guard", "safeguard", "compound", "embed", "playai")
MAX_AI_CALLS = 80          # per browser session, protects your Groq quota
MAX_INPUT_CHARS = 2000
LEVELS = ["Beginner", "Intermediate", "Advanced"]
GATE_STREAK = 3
XP_PER_LEVEL = 250

CSS = """
<style>
.block-container{max-width:1500px;padding-top:1.4rem}
h1,h2,h3{letter-spacing:-.01em}
[data-testid=stMetric]{background:linear-gradient(145deg,rgba(99,102,241,.10),rgba(20,184,166,.07));
  border:1px solid rgba(120,130,160,.22);padding:14px 16px;border-radius:16px;
  box-shadow:0 6px 18px rgba(15,23,42,.07);transition:transform .15s ease,box-shadow .15s ease}
[data-testid=stMetric]:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(15,23,42,.14)}
.hero{padding:1.5rem 1.6rem;border-radius:22px;margin-bottom:1.1rem;border:1px solid rgba(120,130,160,.25);
  background:radial-gradient(1200px 300px at 0% 0%,rgba(99,102,241,.30),transparent 60%),
             radial-gradient(900px 300px at 100% 100%,rgba(20,184,166,.24),transparent 60%);}
.hero h1{margin:.2rem 0 .3rem 0;font-size:2rem}
.hero .eyebrow{font-size:.75rem;letter-spacing:.14em;text-transform:uppercase;opacity:.75;font-weight:700}
.hero p{margin:0;opacity:.85}
.pill{display:inline-block;padding:.15rem .65rem;border-radius:99px;font-size:.78rem;font-weight:700;
  background:rgba(99,102,241,.16);border:1px solid rgba(99,102,241,.35);margin-right:.35rem}
.pill.green{background:rgba(16,185,129,.16);border-color:rgba(16,185,129,.4)}
.pill.amber{background:rgba(245,158,11,.16);border-color:rgba(245,158,11,.4)}
.pill.red{background:rgba(239,68,68,.14);border-color:rgba(239,68,68,.4)}
.card{padding:1rem 1.1rem;border-radius:16px;border:1px solid rgba(120,130,160,.22);background:rgba(120,130,160,.06)}
.block-container{max-width:1540px;padding-top:.65rem;padding-bottom:3rem}
.knai-topbar{display:flex;align-items:center;gap:.55rem;padding:.65rem .85rem;margin:0 0 1.1rem 0;
  border:1px solid rgba(120,130,160,.24);border-radius:18px;background:var(--secondary-background-color);
  box-shadow:0 8px 28px rgba(15,23,42,.055)}
.knai-brand{font-size:1.12rem;font-weight:850;letter-spacing:-.04em;white-space:nowrap;margin-right:.45rem}
.knai-brand span{color:#818cf8}
.knai-eyebrow{font-size:.72rem;letter-spacing:.13em;text-transform:uppercase;font-weight:750;opacity:.68}
.knai-section-title{font-size:1.55rem;font-weight:800;letter-spacing:-.045em;margin:.15rem 0 .25rem}
.knai-subtitle{opacity:.72;margin-bottom:1rem}
.knai-card{height:100%;padding:1rem 1.05rem;border:1px solid rgba(120,130,160,.22);border-radius:17px;
 background:var(--secondary-background-color)}
.knai-card-label{font-size:.76rem;opacity:.7;font-weight:650}
.knai-card-value{font-size:1.65rem;font-weight:820;letter-spacing:-.04em;margin:.25rem 0}
.knai-card-note{font-size:.78rem;opacity:.68}
[data-testid=stPopover] button{border-radius:11px}
[data-testid=stButton] button{border-radius:11px}
@media(max-width:900px){.knai-brand{font-size:1rem}.knai-topbar{gap:.25rem;padding:.45rem}}
@media(max-width:700px){.block-container{padding-left:.8rem;padding-right:.8rem}.hero h1{font-size:1.45rem}.knai-section-title{font-size:1.3rem}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DRILLS = [
    {"id": "d1", "title": "Friendly rewrite", "category": "Syntax & Delimiters", "level": "Beginner",
     "prompt": "Act as a writing assistant. Rewrite the text inside <text></text> for a general audience. Keep every key fact, use a friendly tone, and return exactly three bullet points."},
    {"id": "d2", "title": "Comparison table", "category": "Output Formatting", "level": "Beginner",
     "prompt": "Compare the two options in a table with columns: cost, benefits, risks, best-fit user. End with one recommendation and explain the deciding factor in two sentences or fewer."},
    {"id": "d3", "title": "Executive digest", "category": "Compression & Token Trimming", "level": "Beginner",
     "prompt": "Summarize the article below in exactly three bullet points for busy executives. Include one risk. Skip background and repetition."},
    {"id": "d4", "title": "Strict JSON", "category": "Syntax & Delimiters", "level": "Intermediate",
     "prompt": 'Return valid JSON only: {"title": string, "tags": [string], "priority": "low" | "medium" | "high"}. Do not add comments, markdown fences, or extra keys.'},
    {"id": "d5", "title": "Findings brief", "category": "Compression & Token Trimming", "level": "Intermediate",
     "prompt": "Summarize the supplied report for a busy executive. Keep the five most important findings, include material risks, avoid repetition, and use concise bullet points."},
    {"id": "d6", "title": "Founder launch plan", "category": "Context Engineering", "level": "Intermediate",
     "prompt": "You are helping a first-time founder prepare a launch plan. Assume a limited budget and a four-week timeline. Ask for missing critical information before making assumptions. Return a prioritized action plan with owners, deadlines, and success measures."},
    {"id": "d7", "title": "Support reply", "category": "Production Prompting", "level": "Intermediate",
     "prompt": "You are a customer-support lead. Draft a reply to the complaint below. Apologize once, state the fix in the first sentence, offer one concrete next step, and keep it under 90 words."},
    {"id": "d8", "title": "Ticket classifier", "category": "Syntax & Delimiters", "level": "Advanced",
     "prompt": 'Classify each ticket inside [tickets]...[/tickets] as bug, feature, or question. Output one line per ticket: id | label | confidence (0-1). If unsure, use the label "question".'},
    {"id": "d9", "title": "Code review bot", "category": "Compression & Token Trimming", "level": "Advanced",
     "prompt": "Role: code reviewer. Input: diff in <diff>. Task: list at most five defects, ordered by severity. Format: severity | file:line | fix. No praise, no preamble."},
    {"id": "d10", "title": "Data analyst brief", "category": "Production Prompting", "level": "Advanced",
     "prompt": "You are a senior data analyst. Analyze the provided dataset, identify three evidence-backed trends, explain relevant limitations, and return an executive summary followed by a table with columns for finding, evidence, and implication. Do not invent missing data."},
]
BRANCHES = {
    "A · Syntax & Delimiter Precision": ["Syntax & Delimiters", "Output Formatting"],
    "B · Compression & Token Optimization": ["Compression & Token Trimming"],
    "C · Cadence & Production Prompting": ["Production Prompting", "Context Engineering"],
}
PAGES = ["Dashboard", "Learn", "Practice Arena", "Games", "AI Coach", "Skill Assessment", "Analytics", "History", "Settings"]
PAGE_ICONS = {"Dashboard": "📊", "Learn": "🎓", "Practice Arena": "⌨️", "Games": "🎮", "AI Coach": "🤖",
              "Skill Assessment": "🧠", "Analytics": "📈", "History": "🗂️", "Settings": "⚙️"}



# Phase 2 lesson catalogue. Video URLs are intentionally supplied by the owner
# rather than fabricated; add a real, licensed YouTube/Vimeo URL per lesson below.
LESSONS = [
    {"id":"typing-foundations","path":"Typing Foundations","order":1,"title":"Build a reliable home row",
     "level":"Beginner","duration":"6–8 min","video_url":"",
     "objective":"Learn home-row position and return to the anchor keys without looking down.",
     "guide":["Rest the left fingers on A–S–D–F and right fingers on J–K–L–;.","Keep wrists relaxed and fingers curved.","Return to the home row after reaching for another key."],
     "practice":"Home-row accuracy drill","drill_id":"d1","takeaway":"Accuracy and relaxed movement come before speed."},
    {"id":"typing-rhythm","path":"Typing Foundations","order":2,"title":"Develop a steady typing rhythm",
     "level":"Beginner","duration":"5–7 min","video_url":"",
     "objective":"Build even keystroke timing and reduce avoidable pauses.",
     "guide":["Type in short, relaxed bursts.","Avoid racing through familiar words and stopping at difficult ones.","Prioritize consistent accuracy over a temporary WPM spike."],
     "practice":"Short controlled typing drill","drill_id":"d2","takeaway":"A steady rhythm produces more dependable speed."},
    {"id":"accuracy-first","path":"Accuracy & Control","order":1,"title":"Improve accuracy before speed",
     "level":"Beginner","duration":"7–9 min","video_url":"",
     "objective":"Recognize common error patterns and use deliberate correction.",
     "guide":["Look for repeated substitutions and missed characters.","Slow down slightly when accuracy falls.","Repeat a short passage until errors become less frequent."],
     "practice":"Precision and formatting drill","drill_id":"d4","takeaway":"High accuracy makes speed sustainable."},
    {"id":"symbols-combinations","path":"Accuracy & Control","order":2,"title":"Practice symbols and key combinations",
     "level":"Intermediate","duration":"8–10 min","video_url":"",
     "objective":"Improve control of punctuation, delimiters and modifier-key combinations.",
     "guide":["Practice Shift with punctuation and uppercase letters.","Keep fingers near their home positions when using symbols.","Repeat the combinations that appear most often in your error report."],
     "practice":"Syntax and delimiter precision","drill_id":"d8","takeaway":"Targeted repetition improves difficult key combinations."},
    {"id":"production-flow","path":"Advanced Workflow","order":1,"title":"Type structured prompts efficiently",
     "level":"Advanced","duration":"8–12 min","video_url":"",
     "objective":"Type longer structured instructions with consistent accuracy.",
     "guide":["Break the prompt into clear sections.","Use punctuation and delimiters deliberately.","Review accuracy before increasing the pace."],
     "practice":"Production prompt challenge","drill_id":"d10","takeaway":"Structure and accuracy matter more than raw speed."},
]


def phase2_user_id():
    return uid() if uid() and not st.session_state.guest else None


def load_learning_progress() -> dict:
    """Read durable lesson progress; guests use session state only."""
    if "learning_progress" not in st.session_state:
        st.session_state.learning_progress = {}
    client, user_id = sb(), phase2_user_id()
    if client and user_id and not st.session_state.get("learning_loaded"):
        try:
            rows = client.table("learning_progress").select("lesson_id,completed,completed_at").eq("user_id", user_id).execute().data or []
            st.session_state.learning_progress = {r["lesson_id"]: r for r in rows}
            st.session_state.learning_loaded = True
        except Exception:
            st.session_state.learning_loaded = True
    return st.session_state.learning_progress


def save_lesson_progress(lesson_id: str, completed: bool = True) -> tuple[bool, str]:
    progress = load_learning_progress()
    item = {"lesson_id": lesson_id, "completed": completed, "completed_at": datetime.now().isoformat(timespec="seconds") if completed else None}
    progress[lesson_id] = item
    client, user_id = sb(), phase2_user_id()
    if client and user_id:
        try:
            client.table("learning_progress").upsert({"user_id": user_id, **item}, on_conflict="user_id,lesson_id").execute()
            return True, "Lesson progress saved to your account."
        except Exception as e:
            return False, f"Saved for this session; database update failed: {str(e)[:120]}"
    return True, "Progress saved for this session. Sign in to keep it across devices."


def log_attempt_telemetry(result: dict) -> None:
    """Persist aggregate error telemetry without storing the full typed text."""
    client, user_id = sb(), phase2_user_id()
    if not client or not user_id:
        return
    diff = result.get("diff", {})
    try:
        client.table("typing_telemetry").insert({
            "user_id": user_id, "run_id": result.get("run_id"), "drill_title": result.get("title"),
            "wpm": result.get("wpm", 0), "accuracy": result.get("accuracy", 0),
            "missing_chars": diff.get("missing", "")[:120], "extra_chars": diff.get("extra", "")[:120],
            "substitutions": diff.get("subs", [])[:10], "created_at": result.get("timestamp")
        }).execute()
    except Exception:
        pass


def weakness_report(d: pd.DataFrame) -> list:
    """Estimate weak characters from recent attempts, including saved telemetry."""
    counts = {}
    records = st.session_state.history[-30:]
    client, user_id = sb(), phase2_user_id()
    if client and user_id:
        try:
            saved = (client.table("typing_telemetry").select("missing_chars,extra_chars,substitutions")
                     .eq("user_id", user_id).order("created_at", desc=True).limit(30).execute().data or [])
            records = records + [{"diff": {"missing": x.get("missing_chars", ""),
                                             "extra": x.get("extra_chars", ""),
                                             "subs": x.get("substitutions", []) or []}} for x in saved]
        except Exception:
            pass
    for result in records:
        diff = result.get("diff", {})
        for ch in diff.get("missing", ""):
            if not ch.isspace(): counts[ch] = counts.get(ch, 0) + 2
        for ch in diff.get("extra", ""):
            if not ch.isspace(): counts[ch] = counts.get(ch, 0) + 1
        for sub in diff.get("subs", []):
            for ch in str(sub.get("Expected", "")):
                if not ch.isspace(): counts[ch] = counts.get(ch, 0) + 2
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:12]


def weakness_combinations() -> list:
    """Find repeated multi-character misses/substitutions as rough key-combo targets."""
    counts = {}
    records = st.session_state.history[-30:]
    client, user_id = sb(), phase2_user_id()
    if client and user_id:
        try:
            saved = (client.table("typing_telemetry").select("missing_chars,substitutions")
                     .eq("user_id", user_id).order("created_at", desc=True).limit(30).execute().data or [])
            records = records + [{"diff": {"missing": x.get("missing_chars", ""),
                                             "subs": x.get("substitutions", []) or []}} for x in saved]
        except Exception:
            pass
    for result in records:
        diff = result.get("diff", {})
        candidates = [str(diff.get("missing", ""))] + [str(x.get("Expected", "")) for x in diff.get("subs", [])]
        for value in candidates:
            compact = re.sub(r"\s+", "", value)
            for size in (2, 3):
                for i in range(max(0, len(compact) - size + 1)):
                    combo = compact[i:i + size]
                    if combo: counts[combo] = counts.get(combo, 0) + 1
    return sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:6]


def learn() -> None:
    st.title("🎓 Learning Studio")
    st.caption("Learn a technique, mark the lesson complete, then apply it in a focused practice drill.")
    progress = load_learning_progress()
    completed = sum(1 for x in progress.values() if x.get("completed"))
    st.progress(completed / len(LESSONS), text=f"{completed} of {len(LESSONS)} lessons completed")

    weak = weakness_report(frame())
    combos = weakness_combinations()
    if weak or combos:
        with st.container(border=True):
            st.markdown("**Your current practice focus**")
            if weak:
                st.write("Weak characters: " + " · ".join(f"`{ch}` ({n})" for ch, n in weak[:6]))
            if combos:
                st.write("Repeated character combinations: " + " · ".join(f"`{seq}` ({n})" for seq, n in combos[:4]))
            st.caption("Based on recent typing mismatches. Counts are signals, not a diagnosis of keyboard ability.")

    paths = {}
    for lesson in LESSONS:
        paths.setdefault(lesson["path"], []).append(lesson)
    selected_path = st.selectbox("Learning path", list(paths))

    # Render the selected lesson BEFORE the catalogue so it is immediately visible
    # after clicking Open lesson, rather than appearing below every lesson card.
    active = next((x for x in LESSONS if x["id"] == st.session_state.get("active_lesson")), None)
    if active:
        with st.container(border=True):
            st.subheader(f"📖 {active['title']}")
            st.caption(f"{active['level']} · {active['duration']} · {active['path']}")
            if active.get("video_url"):
                st.video(active["video_url"])
            else:
                st.info("Video not configured yet. The written lesson below is available; add an approved video URL to this lesson's video_url field to enable playback.")
            st.markdown("**Lesson objective**")
            st.write(active["objective"])
            st.markdown("**Visual guidance / steps**")
            for i, tip in enumerate(active["guide"], 1):
                st.write(f"{i}. {tip}")
            st.markdown("**Key takeaway**")
            st.success(active["takeaway"])
            a, b = st.columns(2)
            if a.button("Mark lesson complete", type="primary", key=f"complete_{active['id']}"):
                ok, msg = save_lesson_progress(active["id"], True)
                st.success(msg) if ok else st.warning(msg)
                st.rerun()
            if b.button("Start recommended practice", key=f"lesson_drill_{active['id']}"):
                drill = next((x for x in DRILLS if x["id"] == active["drill_id"]), DRILLS[0])
                st.session_state.drill = drill
                st.session_state.run_id = uuid.uuid4().hex[:8]
                st.session_state.last = None
                # Queue navigation before the sidebar radio is instantiated on rerun.
                # Directly assigning session_state.page here causes
                # StreamlitWidgetAlreadyInstantiatedError because the radio owns that key.
                go_to("Practice Arena")
            if st.button("Close lesson", key=f"close_lesson_{active['id']}"):
                st.session_state.pop("active_lesson", None)
                st.rerun()

    st.markdown("### Lessons")
    lessons = sorted(paths[selected_path], key=lambda x: x["order"])
    for lesson in lessons:
        done = bool(progress.get(lesson["id"], {}).get("completed"))
        with st.container(border=True):
            left, right = st.columns([4, 1])
            with left:
                st.markdown(f"#### {'✅ ' if done else ''}{lesson['order']}. {lesson['title']}")
                st.caption(f"{lesson['level']} · {lesson['duration']} · {lesson['path']}")
                st.write(lesson["objective"])
            with right:
                st.metric("Status", "Done" if done else "To do")
            if st.button("Open lesson", key=f"open_lesson_{lesson['id']}", width="stretch"):
                st.session_state.active_lesson = lesson["id"]
                st.rerun()

    if st.session_state.guest:
        st.caption("Guest progress is temporary. Sign in with Supabase to sync completed lessons across sessions.")


def init_state() -> None:
    defaults = {
        "history": [], "chat": [], "user": None, "guest": False, "page": "Dashboard", "nav_to": None,
        "drill": None, "run_id": None, "last": None, "done_nonce": None, "publish_msg": ("", ""),
        "daily_date": "", "bonus_xp": 0, "hud_on": True, "gate_wpm": 55, "gate_acc": 96,
        "ai_calls": 0, "active_model": None, "model_cache": None, "pending_prompt": None, "board_cache": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


def secret(name: str):
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets.get(name)
    except Exception:
        return None


def go_to(page: str) -> None:
    st.session_state.nav_to = page
    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Supabase (one client PER browser session — never shared between users)
# ─────────────────────────────────────────────────────────────────────────────
def sb():
    if "sb_client" not in st.session_state:
        client = None
        url, key = secret("SUPABASE_URL"), secret("SUPABASE_ANON_KEY")
        if url and key and create_client is not None:
            try:
                client = create_client(url, key)
            except Exception:
                client = None
        st.session_state.sb_client = client
    return st.session_state.sb_client


def username() -> str:
    u = st.session_state.user
    if not u:
        return "Guest learner"
    return u.get("username") or f"Learner-{str(u.get('id', ''))[:4]}"


def uid():
    return st.session_state.user.get("id") if st.session_state.user else None


# ─────────────────────────────────────────────────────────────────────────────
# Groq: model discovery, streaming, graceful failure
# ─────────────────────────────────────────────────────────────────────────────
def groq_client():
    if "groq_client" not in st.session_state:
        key, client = secret("GROQ_API_KEY"), None
        if key and Groq is not None:
            try:
                client = Groq(api_key=key, timeout=45, max_retries=1)
            except Exception:
                client = None
        st.session_state.groq_client = client
    return st.session_state.groq_client


def available_models(client, force: bool = False) -> list:
    cache = st.session_state.model_cache
    if cache and not force and time.time() - cache[0] < 600:
        return cache[1]
    try:
        ids = [m.id for m in client.models.list().data if not any(h in m.id.lower() for h in NON_CHAT_HINTS)]
    except Exception:
        ids = []
    st.session_state.model_cache = (time.time(), ids)
    return ids


def model_candidates(client) -> list:
    configured = secret("GROQ_MODEL")
    ids = available_models(client)
    if ids:
        ordered = [configured] if configured in ids else []
        ordered += [m for m in PREFERRED_MODELS if m in ids and m not in ordered]
        ordered += [m for m in ids if m not in ordered][:3]
    else:  # model list unavailable: try configured + known models blindly
        ordered = ([configured] if configured else []) + PREFERRED_MODELS
    return ordered[:5]


def friendly_error(e: Exception) -> str:
    code = getattr(e, "status_code", None)
    msg = str(e).lower()
    if code == 401 or "invalid api key" in msg:
        return "⚠️ Groq rejected the API key. Check GROQ_API_KEY in your Streamlit Secrets."
    if code == 429 or "rate limit" in msg:
        return "⏳ Groq is rate-limiting this key right now. Wait a few seconds and try again."
    if code in (400, 404) or "model" in msg:
        return ("⚠️ None of the configured Groq models are available to your key. "
                "Open Settings → *Test Groq connection* to see which models your key can use.")
    if "timeout" in msg or "connection" in msg:
        return "🌐 Could not reach Groq (network or timeout). Please try again."
    return "⚠️ The AI service is temporarily unavailable. Please try again shortly."


def learner_context() -> str:
    d = frame()
    if d.empty:
        return ""
    weakest = d.groupby("category")["score"].mean().idxmin()
    return (f"Learner stats: {len(d)} drills, average score {d['score'].mean():.0f}, "
            f"average WPM {d['wpm'].mean():.0f}, average accuracy {d['accuracy'].mean():.0f}%, "
            f"weakest category: {weakest}.")


COACH_SYSTEM = (
    "You are Key Note AI, a friendly expert prompt-engineering coach. Teach clarity, precision and token economy. "
    "When the user submits a prompt to review, answer with: **Assessment**, **What works**, **What to improve**, "
    "**Improved prompt** (in a code block), **Why it is better**, **Next exercise**. Otherwise answer conversationally "
    "and briefly. Preserve the user's essential intent when rewriting. Never invent facts about the user."
)


def stream_reply(messages: list, system: str = COACH_SYSTEM, max_tokens: int = 1400):
    """Yield text chunks. Falls back across models; never raises into Streamlit."""
    client = groq_client()
    if client is None:
        yield ("Groq is not configured, so I'm answering offline. Add `GROQ_API_KEY` in Streamlit Secrets for the live "
               "coach.\n\n**Quick framework:** define the *role*, the *objective*, the *context*, the *constraints* and "
               "the *output format*. Then delete every word that does not change the result.")
        return
    if st.session_state.ai_calls >= MAX_AI_CALLS:
        yield "You've reached this session's AI usage limit. Refresh the page to start a new session."
        return
    st.session_state.ai_calls += 1
    ctx = learner_context()
    payload = [{"role": "system", "content": system + ((" " + ctx) if ctx else "")}] + [
        {"role": m["role"], "content": m["content"][:MAX_INPUT_CHARS]} for m in messages[-12:]
    ]
    last_error = None
    for model in model_candidates(client):
        kwargs = dict(model=model, messages=payload, temperature=0.35, max_tokens=max_tokens, stream=True)
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = "low"
        got_text = False
        try:
            stream = client.chat.completions.create(**kwargs)
            for chunk in stream:
                if not chunk.choices:
                    continue
                piece = chunk.choices[0].delta.content
                if piece:
                    got_text = True
                    yield piece
            if got_text:
                st.session_state.active_model = model
                return
        except Exception as e:  # noqa: BLE001 - we surface a friendly message instead
            last_error = e
            if got_text:  # failed mid-stream: do not restart on another model
                yield "\n\n*(connection interrupted — please ask again)*"
                return
            code = getattr(e, "status_code", None)
            if code in (400, 404, 429, 413) or "model" in str(e).lower():
                st.session_state.model_cache = None  # re-discover models next time
                continue
            break
    yield friendly_error(last_error) if last_error else "⚠️ The AI returned an empty response. Please try again."


# ─────────────────────────────────────────────────────────────────────────────
# Scoring engine
# ─────────────────────────────────────────────────────────────────────────────
def words(t: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", t))


def tokens_est(t: str) -> int:
    return max(1, round(len(t) / 4)) if t.strip() else 0


def assess(t: str):
    """Heuristic prompt-quality review (estimates, not a model-based grade)."""
    low, n = t.lower(), words(t)
    clarity = economy = 100
    issues = []
    if n < 8:
        clarity -= 20
        issues.append("Add context so the prompt is self-contained.")
    if len(re.split(r"[.!?]+", t.strip())) < 2 and n > 35:
        clarity -= 10
        issues.append("Split complex instructions into shorter sentences.")
    if re.search(r"\b(thing|stuff|something|etc)\b", low):
        clarity -= 8
        issues.append("Replace vague words with specific requirements.")
    if re.search(r"\b(please kindly|in order to|due to the fact that|basically|really|very)\b", low):
        economy -= 10
        issues.append("Replace wordy phrases and filler with concise alternatives.")
    if re.search(r"\b(\w+)(?:\s+\1\b)+", low):
        economy -= 12
        issues.append("Remove repeated words.")
    if n > 120:
        economy -= 10
        issues.append("Review the prompt for unnecessary detail.")
    dims = {
        "Objective clarity": 20 if re.search(r"\b(create|write|analyze|summarize|explain|compare|generate|design|build|review|classify|draft|return|list)\b", low) else 7,
        "Context completeness": 15 if re.search(r"\b(for|audience|context|assume|background|provided|given|role|you are|act as)\b", low) else 5,
        "Instruction precision": 20 if re.search(r"\b(must|exactly|include|exclude|preserve|avoid|ensure|only|at most|keep)\b", low) else 8,
        "Structure": 15 if (":" in t or "\n" in t or re.search(r"[<\[{]", t)) else 6,
        "Output specification": 10 if re.search(r"\b(table|bullet|json|format|paragraph|columns|sections|list|words)\b", low) else 3,
        "Constraints": 10 if re.search(r"\b(no more than|at least|limit|maximum|minimum|must not|do not|under|fewer|at most)\b", low) else 3,
        "Economy": 10 if 8 <= n <= 100 else 5,
    }
    maturity = min(100, sum(dims.values()))
    level = ("Expert" if maturity >= 90 else "Advanced" if maturity >= 75 else "Competent" if maturity >= 60
             else "Developing" if maturity >= 40 else "Novice")
    return max(0, clarity), max(0, economy), dims, maturity, level, issues


def compare(expected: str, actual: str) -> dict:
    sm = difflib.SequenceMatcher(a=expected, b=actual, autojunk=False)
    correct = sum(b.size for b in sm.get_matching_blocks())
    accuracy = (correct / len(expected) * 100) if expected else 0.0
    # penalise extra characters too so spamming keys cannot score 100%
    accuracy *= min(1.0, len(expected) / max(len(actual), 1)) if actual else 0
    missing, extra, subs = [], [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "delete":
            missing.append(expected[i1:i2])
        elif tag == "insert":
            extra.append(actual[j1:j2])
        elif tag == "replace":
            subs.append({"Expected": expected[i1:i2], "Entered": actual[j1:j2]})
    return {"correct": correct, "accuracy": round(max(0.0, min(100.0, accuracy)), 2),
            "missing": "".join(missing)[:120], "extra": "".join(extra)[:120], "subs": subs[:10]}


def evaluate(drill: dict, typed: str, elapsed: float, inserted: int) -> dict:
    typed = typed[:MAX_INPUT_CHARS]
    diff = compare(drill["prompt"], typed)
    elapsed = max(1.0, float(elapsed))
    wpm = round(diff["correct"] / 5 / (elapsed / 60), 1)
    speed = min(100.0, wpm / max(1, st.session_state.gate_wpm) * 100)
    score = round(0.6 * diff["accuracy"] + 0.4 * speed)
    verified = bool(typed) and wpm <= 250 and inserted >= 0.8 * len(typed)
    passed = verified and wpm >= st.session_state.gate_wpm and diff["accuracy"] >= st.session_state.gate_acc
    xp = 0
    if verified and diff["accuracy"] >= 50:
        xp = max(5, round(score * 0.4)) + (20 if passed else 0)
    clarity, economy, _d, maturity, mlevel, issues = assess(drill["prompt"])
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "run_id": st.session_state.run_id,
        "user_id": uid(), "username": username(), "title": drill["title"], "category": drill["category"],
        "difficulty": drill["level"], "wpm": wpm, "accuracy": diff["accuracy"], "score": score,
        "clarity": clarity, "economy": economy, "maturity": maturity, "maturity_level": mlevel,
        "elapsed": round(elapsed, 1), "xp": xp, "passed": passed, "verified": verified,
        "diff": diff, "issues": issues,
    }


# ─────────────────────────────────────────────────────────────────────────────
# History helpers, adaptive curriculum (3-branch scoring + pruning)
# ─────────────────────────────────────────────────────────────────────────────
HIST_COLS = ["timestamp", "title", "category", "difficulty", "wpm", "accuracy", "score", "clarity", "economy",
             "maturity", "xp", "passed", "verified", "elapsed"]


def frame() -> pd.DataFrame:
    if not st.session_state.history:
        return pd.DataFrame(columns=HIST_COLS)
    d = pd.DataFrame(st.session_state.history)
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    d = d.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for c in ("wpm", "accuracy", "score", "xp"):
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    return d


def maturity_streak(d: pd.DataFrame) -> int:
    streak = 0
    for passed in reversed(d["passed"].tolist() if not d.empty else []):
        if not passed:
            break
        streak += 1
    return streak


def total_xp(d: pd.DataFrame) -> int:
    return int((d["xp"].sum() if not d.empty else 0) + st.session_state.bonus_xp)


def suggest_drill(d: pd.DataFrame) -> dict:
    """Evaluate three candidate branches, score them, keep the best, record the pruned ones."""
    target = "Beginner"
    if not d.empty:
        last_level = d.iloc[-1]["difficulty"] if "difficulty" in d.columns else "Beginner"
        i = LEVELS.index(last_level) if last_level in LEVELS else 0
        recent = d.tail(5)["score"].mean()
        i = min(2, i + 1) if recent >= 85 else max(0, i - 1) if recent < 60 else i
        target = LEVELS[i]
    recent_cats = set(d.tail(3)["category"]) if not d.empty else set()
    cat_avg = d.groupby("category")["score"].mean().to_dict() if not d.empty else {}
    candidates = []
    for name, cats in BRANCHES.items():
        pool = [x for x in DRILLS if x["category"] in cats]
        pool.sort(key=lambda x: abs(LEVELS.index(x["level"]) - LEVELS.index(target)))
        current_id = (st.session_state.drill or {}).get("id")
        pick = next((x for x in pool if x["id"] != current_id), pool[0])
        weakness = (100 - min(cat_avg.get(c, 40) for c in cats)) / 100
        novelty = 0.0 if pick["category"] in recent_cats else 1.0
        fit = 1.0 if pick["level"] == target else 0.5
        points = round(50 * weakness + 30 * novelty + 20 * fit, 1)
        candidates.append({"branch": name, "drill": pick, "score": points,
                           "why": f"weakness {weakness:.2f} · novelty {novelty:.0f} · level fit {fit:.1f}"})
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return {"target_level": target, "selected": candidates[0], "pruned": candidates[1:]}


# ─────────────────────────────────────────────────────────────────────────────
# Leaderboard (Supabase)
# ─────────────────────────────────────────────────────────────────────────────
def publish_score(r: dict):
    client = sb()
    if not client or not uid():
        return False, "Sign in to publish scores to the global leaderboard."
    if not r["verified"] or r["xp"] <= 0:
        return False, "This attempt was not verified (or scored 0 XP), so it was not published."
    try:
        old = client.table("leaderboard").select("*").eq("user_id", uid()).limit(1).execute().data
        prev = old[0] if old else {}
        count, avg = int(prev.get("drills_completed", 0)), float(prev.get("average_score", 0))
        payload = {
            "user_id": uid(), "username": username(),
            "total_xp": int(prev.get("total_xp", 0)) + r["xp"],
            "best_score": max(float(prev.get("best_score", 0)), r["score"]),
            "average_score": round((avg * count + r["score"]) / (count + 1), 2),
            "drills_completed": count + 1, "updated_at": datetime.now().isoformat(),
        }
        client.table("leaderboard").upsert(payload, on_conflict="user_id").execute()
        return True, "Score published to the global leaderboard."
    except Exception as e:  # noqa: BLE001
        return False, f"Could not update leaderboard: {str(e)[:140]}"


def leaderboard(limit: int = 50) -> list:
    cached = st.session_state.get("board_cache")
    if cached and time.time() - cached[0] < 45:
        return cached[1]
    client = sb()
    data: list = []
    if client:
        try:
            data = (client.table("leaderboard")
                    .select("user_id,username,total_xp,best_score,average_score,drills_completed")
                    .order("best_score", desc=True).limit(limit).execute().data or [])
        except Exception:
            data = []
    st.session_state.board_cache = (time.time(), data)
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Embedded front-end components
# ─────────────────────────────────────────────────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════
# FRONT-END ASSETS (plain HTML/JS, no external requests)
# ═════════════════════════════════════════════════════════════════════════════
ARENA_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:transparent;font-family:Inter,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:#e5e7eb}
.wrap{background:linear-gradient(160deg,#0b1020,#111a33);border:1px solid rgba(148,163,184,.25);border-radius:18px;padding:16px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:12px}
.stat{background:rgba(148,163,184,.1);border:1px solid rgba(148,163,184,.18);border-radius:14px;padding:10px 12px;text-align:center}
.stat b{display:block;font-size:26px;line-height:1.1;font-variant-numeric:tabular-nums}
.stat span{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#94a3b8}
.bar{height:6px;background:rgba(148,163,184,.2);border-radius:99px;overflow:hidden;margin-bottom:12px}
.bar i{display:block;height:100%;width:0;background:linear-gradient(90deg,#6366f1,#14b8a6);transition:width .12s}
.target{font:500 20px/1.75 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;padding:14px 16px;border-radius:14px;background:rgba(2,6,23,.55);border:1px solid rgba(148,163,184,.18);white-space:pre-wrap;word-break:break-word;min-height:90px;user-select:none;cursor:text}
.target span{border-radius:3px}
.ok{color:#34d399}.bad{color:#fff;background:#ef4444}.pend{color:#94a3b8}
.cur{background:rgba(99,102,241,.6);color:#fff;animation:blink 1s steps(1) infinite}
@keyframes blink{50%{background:rgba(99,102,241,.15)}}
textarea{width:100%;margin-top:12px;min-height:84px;resize:vertical;border-radius:14px;border:1px solid rgba(148,163,184,.3);background:rgba(2,6,23,.6);color:#f1f5f9;padding:12px 14px;font:16px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
textarea:focus{outline:2px solid #6366f1}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:12px}
button{border:0;border-radius:12px;padding:10px 18px;font-weight:700;cursor:pointer;color:#fff;background:linear-gradient(135deg,#6366f1,#14b8a6)}
button.ghost{background:rgba(148,163,184,.2)}
button:disabled{opacity:.45;cursor:not-allowed}
.hint{font-size:13px;color:#94a3b8}
.kb{margin-top:14px;display:flex;flex-direction:column;gap:5px}
.kr{display:flex;gap:5px}
.k{flex:1 1 0;min-width:0;height:38px;display:flex;align-items:center;justify-content:center;font:600 13px ui-monospace,monospace;color:#cbd5e1;background:rgba(148,163,184,.12);border:1px solid rgba(148,163,184,.22);border-bottom-width:3px;border-radius:8px;transition:transform .06s,background .1s}
.k.w15{flex:1.5}.k.w2{flex:2}.k.w6{flex:6}
.k.down{background:linear-gradient(135deg,#6366f1,#14b8a6);color:#fff;transform:translateY(2px) scale(.96);border-color:transparent}
.k.next{box-shadow:0 0 0 2px #fbbf24 inset;color:#fbbf24;animation:pulse 1s ease-in-out infinite}
@keyframes pulse{50%{box-shadow:0 0 0 2px #fbbf24 inset,0 0 14px rgba(251,191,36,.6)}}
@media(max-width:640px){.stats{grid-template-columns:repeat(2,1fr)}.target{font-size:16px}.kb{display:none}}
</style></head><body>
<div class="wrap" id="root">
  <div class="stats">
    <div class="stat"><b id="wpm">0</b><span>WPM</span></div>
    <div class="stat"><b id="acc">100%</b><span>Accuracy</span></div>
    <div class="stat"><b id="time">0.0s</b><span>Time</span></div>
    <div class="stat"><b id="prog">0%</b><span>Progress</span></div>
  </div>
  <div class="bar"><i id="barfill"></i></div>
  <div class="target" id="target"></div>
  <textarea id="inp" placeholder="Click here and start typing. The timer starts on your first key. Pasting is disabled." autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false"></textarea>
  <div class="row">
    <button id="submit" disabled>Submit &amp; score</button>
    <button id="reset" class="ghost">Reset</button>
    <span class="hint" id="hint">Live numbers are estimates. The final score is recalculated on submit.</span>
  </div>
  <div class="kb" id="kb"></div>
</div>
<script>
(function(){
var $=function(i){return document.getElementById(i)};
var ROWS=[["`","1","2","3","4","5","6","7","8","9","0","-","=","backspace"],["tab","q","w","e","r","t","y","u","i","o","p","[","]","\\"],["caps","a","s","d","f","g","h","j","k","l",";","'","enter"],["shift","z","x","c","v","b","n","m",",",".","/","shift"],["ctrl","alt","space","alt","ctrl"]];
var WID={backspace:"w2",tab:"w15",caps:"w15",enter:"w2",shift:"w2",space:"w6",ctrl:"w15",alt:"w15"};
var LBL={backspace:"\u232B",tab:"Tab",caps:"Caps",enter:"Enter",shift:"Shift",space:"",ctrl:"Ctrl",alt:"Alt"};
var SH={"!":"1","@":"2","#":"3","$":"4","%":"5","^":"6","&":"7","*":"8","(":"9",")":"0","_":"-","+":"=","{":"[","}":"]","|":"\\",":":";",'"':"'","<":",",">":".","?":"/","~":"`"};
var CODEMAP={Minus:"-",Equal:"=",BracketLeft:"[",BracketRight:"]",Backslash:"\\",Semicolon:";",Quote:"'",Comma:",",Period:".",Slash:"/",Backquote:"`",Space:"space",Enter:"enter",Backspace:"backspace",Tab:"tab",CapsLock:"caps",ShiftLeft:"shift",ShiftRight:"shift",ControlLeft:"ctrl",ControlRight:"ctrl",AltLeft:"alt",AltRight:"alt"};
var target="",started=0,endAt=0,finished=false,sent=false,inserted=0,keyEls={};
var inp=$("inp"),kb=$("kb");
function post(m){m.isStreamlitMessage=true;window.parent.postMessage(m,"*");}
function fit(){post({type:"streamlit:setFrameHeight",height:Math.ceil($("root").getBoundingClientRect().height)+6});}
function esc(c){return c==="&"?"&amp;":(c==="<"?"&lt;":(c===">"?"&gt;":c));}
function buildKb(){
  ROWS.forEach(function(r){
    var row=document.createElement("div");row.className="kr";
    r.forEach(function(k){
      var el=document.createElement("div");
      el.className="k "+(WID[k]||"");
      el.textContent=(k in LBL)?LBL[k]:k.toUpperCase();
      (keyEls[k]=keyEls[k]||[]).push(el);
      row.appendChild(el);
    });
    kb.appendChild(row);
  });
}
function keyId(e){
  var c=e.code||"";
  if(/^Key[A-Z]$/.test(c))return c.slice(3).toLowerCase();
  if(/^Digit[0-9]$/.test(c))return c.slice(5);
  return CODEMAP[c]||String(e.key||"").toLowerCase();
}
function light(id,on){(keyEls[id]||[]).forEach(function(el){el.classList.toggle("down",on);});}
function nextIds(ch){
  if(!ch)return [];
  if(ch===" ")return ["space"];
  if(/[A-Z]/.test(ch))return [ch.toLowerCase(),"shift"];
  if(SH[ch])return [SH[ch],"shift"];
  return [ch.toLowerCase()];
}
function setNext(){
  Object.keys(keyEls).forEach(function(k){keyEls[k].forEach(function(el){el.classList.remove("next");});});
  if(finished||!target)return;
  nextIds(target.charAt(inp.value.length)).forEach(function(id){(keyEls[id]||[]).forEach(function(el){el.classList.add("next");});});
}
function counts(){
  var v=inp.value,ok=0;
  for(var i=0;i<v.length&&i<target.length;i++){if(v.charAt(i)===target.charAt(i))ok++;}
  return {ok:ok,len:v.length};
}
function paint(){
  var v=inp.value,h="";
  for(var i=0;i<target.length;i++){
    var ch=target.charAt(i);
    var cls=i<v.length?(v.charAt(i)===ch?"ok":"bad"):(i===v.length&&!finished?"cur":"pend");
    h+='<span class="'+cls+'">'+esc(ch)+'</span>';
  }
  $("target").innerHTML=h;
  stats();setNext();
}
function stats(){
  var c=counts(),now=finished?endAt:performance.now();
  var el=started?(now-started)/1000:0;
  $("wpm").textContent=el>0.5?Math.round(c.ok/5/(el/60)):0;
  $("acc").textContent=(c.len?Math.round(c.ok/c.len*1000)/10:100)+"%";
  $("time").textContent=el.toFixed(1)+"s";
  var p=target.length?Math.min(100,Math.round(c.len/target.length*100)):0;
  $("prog").textContent=p+"%";$("barfill").style.width=p+"%";
}
function submit(){
  if(sent||!started)return;
  var t=finished?endAt:performance.now();
  sent=true;
  if(!finished){finished=true;endAt=t;}
  inp.disabled=true;$("submit").disabled=true;
  $("hint").textContent="Scored. Your detailed result is shown below.";
  paint();
  post({type:"streamlit:setComponentValue",value:{typed:inp.value,elapsed:(t-started)/1000,inserted:inserted,nonce:Math.random()},dataType:"json"});
}
function reset(){
  inp.value="";inp.disabled=false;started=0;endAt=0;finished=false;sent=false;inserted=0;
  $("submit").disabled=true;
  $("hint").textContent="Live numbers are estimates. The final score is recalculated on submit.";
  paint();
}
inp.addEventListener("input",function(e){
  if(finished)return;
  if(!started&&inp.value.length)started=performance.now();
  if(e&&e.inputType&&/^insert/.test(e.inputType)&&!/Paste|Drop/.test(e.inputType)){inserted+=(e.data?e.data.length:1);}
  $("submit").disabled=!started;
  if(inp.value.length>=target.length&&target.length){finished=true;endAt=performance.now();paint();submit();return;}
  paint();
});
["paste","drop"].forEach(function(t){inp.addEventListener(t,function(e){e.preventDefault();$("hint").textContent="Pasting is disabled in the arena. Type it out to train.";});});
document.addEventListener("keydown",function(e){
  light(keyId(e),true);
  try{if(window.parent.__knaiFlash){window.parent.__knaiFlash(e.key,e);}}catch(_){}
});
document.addEventListener("keyup",function(e){light(keyId(e),false);});
$("target").addEventListener("click",function(){inp.focus();});
$("submit").addEventListener("click",submit);
$("reset").addEventListener("click",reset);
window.addEventListener("resize",fit);
setInterval(function(){if(started&&!finished){stats();}},100);
window.addEventListener("message",function(e){
  var d=e.data;if(!d||d.type!=="streamlit:render")return;
  var a=d.args||{};
  if(typeof a.target==="string"&&a.target!==target){target=a.target;reset();}
  fit();
});
// Streamlit has page-level shortcuts (C = clear caches, R = rerun). If the text box is not focused,
// capture printable keys, stop the shortcut, and type them into the arena instead.
function grab(e){
  try{
    var fe=window.frameElement;
    if(fe&&!fe.isConnected){window.parent.removeEventListener("keydown",grab,true);return;}
    if(finished||sent||e.ctrlKey||e.metaKey||e.altKey||!e.key||e.key.length!==1)return;
    var a=window.parent.document.activeElement,tag=a?String(a.tagName).toLowerCase():"";
    if(tag==="input"||tag==="textarea"||tag==="select"||tag==="iframe"||(a&&a.isContentEditable))return;
    e.preventDefault();e.stopImmediatePropagation();
    inp.focus();
    inp.value+=e.key;
    inp.dispatchEvent(new InputEvent("input",{data:e.key,inputType:"insertText"}));
    var id=keyId(e);light(id,true);setTimeout(function(){light(id,false);},120);
    try{if(window.parent.__knaiFlash){window.parent.__knaiFlash(e.key,e);}}catch(_){}
  }catch(_){}
}
try{
  if(window.parent.__knaiGrab){window.parent.removeEventListener("keydown",window.parent.__knaiGrab,true);}
  window.parent.__knaiGrab=grab;window.parent.addEventListener("keydown",grab,true);
}catch(_){}
setTimeout(function(){try{window.focus();inp.focus({preventScroll:true});}catch(_){}},200);
buildKb();paint();
post({type:"streamlit:componentReady",apiVersion:1});
fit();
})();
</script></body></html>"""


RAIN_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;background:transparent;color:#e5e7eb}
.g{background:#0b1020;border:1px solid rgba(148,163,184,.25);border-radius:18px;padding:12px}
canvas{width:100%;height:auto;display:block;border-radius:12px;background:#0b1020}
.row{display:flex;gap:10px;margin-top:10px}
input{flex:1;min-width:0;font:600 18px ui-monospace,SFMono-Regular,Menlo,monospace;padding:12px 14px;border-radius:12px;border:1px solid rgba(148,163,184,.35);background:rgba(2,6,23,.7);color:#f8fafc}
input:focus{outline:2px solid #6366f1}
button{border:0;border-radius:12px;padding:0 20px;font-weight:700;color:#fff;cursor:pointer;background:linear-gradient(135deg,#6366f1,#14b8a6)}
.note{font-size:12px;color:#94a3b8;margin-top:8px}
</style></head><body><div class="g">
<canvas id="c" width="900" height="440"></canvas>
<div class="row"><input id="t" placeholder="Type the falling word. It clears on an exact match." autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false"><button id="go">&#9654; Start</button></div>
<div class="note">Words are prompt-engineering vocabulary. Symbol words such as &lt;role&gt; appear from level 3. Game scores stay in this game and are not sent to the leaderboard.</div>
</div>
<script>
(function(){
var cv=document.getElementById("c"),cx=cv.getContext("2d"),inp=document.getElementById("t"),btn=document.getElementById("go");
var W=cv.width,H=cv.height;
var BASE=["role","goal","context","audience","tone","format","schema","json","table","bullets","steps","limit","concise","precise","examples","criteria","persona","markdown","delimiter","constraint","objective","summary","token","output","verify","clarity","avoid","exactly","include","tradeoffs"];
var HARD=["<role>","[context]","{format}","(steps)","###","<task>","key:value",'"json"',"#goal","</task>"];
var words=[],parts=[],stars=[],score=0,lives=5,combo=0,level=1,cleared=0,spawn=0,shake=0,running=false,last=0,cur="",best=0,over=false;
try{best=+localStorage.getItem("knai_rain_best")||0;}catch(e){}
for(var i=0;i<60;i++){stars.push({x:Math.random()*W,y:Math.random()*H,s:Math.random()*1.6+.4});}
function reset(){words=[];parts=[];score=0;lives=5;combo=0;level=1;cleared=0;spawn=0;shake=0;cur="";over=false;}
function spawnWord(){
  var pool=BASE.slice();if(level>=3){pool=pool.concat(HARD);}
  var t=pool[Math.floor(Math.random()*pool.length)];
  cx.font="700 22px ui-monospace,monospace";
  var w=cx.measureText(t).width+28;
  words.push({t:t,x:20+Math.random()*Math.max(10,W-w-40),y:-20,w:w,v:34+level*8+Math.random()*14});
}
function burst(x,y,color,n){
  for(var i=0;i<n;i++){var a=Math.random()*6.283,s=60+Math.random()*180;parts.push({x:x,y:y,vx:Math.cos(a)*s,vy:Math.sin(a)*s,life:.7+Math.random()*.4,c:color});}
}
function endGame(){
  running=false;over=true;
  if(score>best){best=score;try{localStorage.setItem("knai_rain_best",String(best));}catch(e){}}
  draw("Game over");
}
function update(dt){
  spawn-=dt;
  if(spawn<=0){spawnWord();spawn=Math.max(.55,1.8-level*.13);}
  for(var i=words.length-1;i>=0;i--){
    var w=words[i];w.y+=w.v*dt;
    if(w.y>H-34){
      words.splice(i,1);lives--;combo=0;shake=1;burst(w.x+w.w/2,H-34,"#ef4444",18);
      if(lives<=0){endGame();return;}
    }
  }
  for(var j=parts.length-1;j>=0;j--){
    var p=parts[j];p.x+=p.vx*dt;p.y+=p.vy*dt;p.vy+=240*dt;p.life-=dt;
    if(p.life<=0){parts.splice(j,1);}
  }
  for(var k=0;k<stars.length;k++){var s=stars[k];s.y+=s.s*8*dt;if(s.y>H){s.y=0;s.x=Math.random()*W;}}
  if(shake>0){shake=Math.max(0,shake-dt*2.5);}
}
function rr(x,y,w,h,r){cx.beginPath();cx.moveTo(x+r,y);cx.arcTo(x+w,y,x+w,y+h,r);cx.arcTo(x+w,y+h,x,y+h,r);cx.arcTo(x,y+h,x,y,r);cx.arcTo(x,y,x+w,y,r);cx.closePath();}
function draw(msg){
  cx.save();
  if(shake>0){cx.translate((Math.random()-.5)*8*shake,(Math.random()-.5)*8*shake);}
  var g=cx.createLinearGradient(0,0,0,H);g.addColorStop(0,"#0b1020");g.addColorStop(1,"#1e1b4b");
  cx.fillStyle=g;cx.fillRect(0,0,W,H);
  cx.fillStyle="rgba(255,255,255,.7)";
  for(var i=0;i<stars.length;i++){cx.fillRect(stars[i].x,stars[i].y,stars[i].s,stars[i].s);}
  cx.strokeStyle="rgba(239,68,68,.55)";cx.setLineDash([8,8]);cx.beginPath();cx.moveTo(0,H-34);cx.lineTo(W,H-34);cx.stroke();cx.setLineDash([]);
  cx.font="700 22px ui-monospace,monospace";cx.textBaseline="middle";cx.textAlign="left";
  for(var j=0;j<words.length;j++){
    var w=words[j],hot=cur&&w.t.toLowerCase().indexOf(cur)===0;
    rr(w.x,w.y-18,w.w,36,12);
    cx.fillStyle=hot?"rgba(99,102,241,.95)":"rgba(30,41,59,.92)";cx.fill();
    cx.strokeStyle=hot?"#a5b4fc":"rgba(148,163,184,.4)";cx.lineWidth=hot?2:1;cx.stroke();
    var pre=hot?w.t.substr(0,cur.length):"";
    var pw=pre?cx.measureText(pre).width:0;
    if(pre){cx.fillStyle="#34d399";cx.fillText(pre,w.x+14,w.y);}
    cx.fillStyle="#e2e8f0";cx.fillText(w.t.substr(pre.length),w.x+14+pw,w.y);
  }
  for(var k=0;k<parts.length;k++){var p=parts[k];cx.globalAlpha=Math.max(0,p.life);cx.fillStyle=p.c;cx.fillRect(p.x,p.y,4,4);}
  cx.globalAlpha=1;
  cx.font="700 18px system-ui,sans-serif";cx.fillStyle="#e2e8f0";cx.textAlign="left";
  var hearts="";for(var h=0;h<lives;h++){hearts+="\u2665 ";}
  cx.fillText("Score "+score+"   Level "+level+"   Combo x"+(1+Math.floor(combo/5)),14,20);
  cx.textAlign="right";cx.fillStyle="#fb7185";cx.fillText(hearts,W-14,20);
  if(msg){
    cx.fillStyle="rgba(2,6,23,.72)";cx.fillRect(0,0,W,H);
    cx.textAlign="center";cx.fillStyle="#fff";cx.font="800 40px system-ui,sans-serif";cx.fillText(msg,W/2,H/2-30);
    cx.font="600 20px system-ui,sans-serif";cx.fillStyle="#cbd5e1";
    if(over){cx.fillText("Final score "+score+"   Best "+best,W/2,H/2+14);cx.fillText("Press Start to play again",W/2,H/2+48);}
    else{cx.fillText("Type each word before it lands. Best "+best,W/2,H/2+14);cx.fillText("Press Start",W/2,H/2+48);}
  }
  cx.restore();
}
function loop(t){
  if(!running)return;
  var dt=Math.min(.05,(t-last)/1000);last=t;
  update(dt);if(!running)return;
  draw();requestAnimationFrame(loop);
}
function start(){
  reset();running=true;inp.value="";inp.focus();last=performance.now();requestAnimationFrame(loop);
}
inp.addEventListener("input",function(){
  cur=inp.value.trim().toLowerCase();
  if(!running||!cur)return;
  var hit=null;
  for(var i=0;i<words.length;i++){if(words[i].t.toLowerCase()===cur&&(!hit||words[i].y>hit.y)){hit=words[i];}}
  if(hit){
    words.splice(words.indexOf(hit),1);
    score+=hit.t.length*10*(1+Math.floor(combo/5));combo++;cleared++;
    if(cleared%8===0){level++;}
    burst(hit.x+hit.w/2,hit.y,"#34d399",22);
    inp.value="";cur="";
  }
});
inp.addEventListener("keydown",function(e){
  try{if(window.parent.__knaiFlash){window.parent.__knaiFlash(e.key,e);}}catch(_){}
});
btn.addEventListener("click",start);
draw("Prompt Rain");
})();
</script></body></html>"""


SQUEEZE_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;background:transparent;color:#e5e7eb}
.g{background:linear-gradient(160deg,#0b1020,#111a33);border:1px solid rgba(148,163,184,.25);border-radius:18px;padding:16px;position:relative}
.top{display:flex;justify-content:space-between;gap:12px;font-size:15px;color:#cbd5e1;margin-bottom:8px;flex-wrap:wrap}
.top b{color:#fff}
.bar{height:8px;background:rgba(148,163,184,.2);border-radius:99px;overflow:hidden;margin-bottom:12px}
.bar i{display:block;height:100%;width:100%;background:linear-gradient(90deg,#14b8a6,#6366f1);transition:width .1s linear}
.hint{font-size:14px;color:#94a3b8;margin:0 0 10px}
.chips{position:relative;line-height:1.1;min-height:120px}
.chip{display:inline-block;margin:4px;padding:9px 13px;border-radius:10px;background:rgba(148,163,184,.14);border:1px solid rgba(148,163,184,.25);color:#e2e8f0;font:600 17px Inter,system-ui,sans-serif;cursor:pointer;transition:all .28s ease;max-width:220px;overflow:hidden;white-space:nowrap}
.chip:hover{background:rgba(99,102,241,.3);transform:translateY(-2px)}
.chip.gone{opacity:0;transform:scale(.4) rotate(-8deg);max-width:0;padding-left:0;padding-right:0;margin-left:0;margin-right:0;border-width:0;pointer-events:none}
.chip.shake{animation:shake .38s;border-color:#ef4444;background:rgba(239,68,68,.3)}
@keyframes shake{20%{transform:translateX(-6px)}40%{transform:translateX(6px)}60%{transform:translateX(-4px)}80%{transform:translateX(4px)}}
.pop{position:absolute;font-weight:800;pointer-events:none;animation:rise .9s ease-out forwards}
@keyframes rise{from{opacity:1;transform:translateY(0)}to{opacity:0;transform:translateY(-34px)}}
.row{display:flex;gap:10px;align-items:center;margin-top:12px;flex-wrap:wrap}
button.b{border:0;border-radius:12px;padding:11px 20px;font-weight:700;color:#fff;cursor:pointer;background:linear-gradient(135deg,#6366f1,#14b8a6)}
button.b:disabled{opacity:.45;cursor:not-allowed}
.out{margin-top:14px;padding:14px;border-radius:14px;background:rgba(2,6,23,.55);border:1px solid rgba(148,163,184,.2);display:none;animation:fade .4s}
@keyframes fade{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.out q{display:block;margin-top:8px;color:#a7f3d0;font-size:16px;quotes:none}
.big{font-size:22px;font-weight:800}
</style></head><body><div class="g">
<div class="top"><span id="rnd"><b>Round 1/4</b></span><span>Score <b id="sc">0</b></span><span>&#9201; <b id="tm">25</b>s</span></div>
<div class="bar"><i id="fill"></i></div>
<p class="hint">Click the <b>filler</b> words to cut them. Cutting a word the prompt needs costs 15 points. Cut everything unnecessary before time runs out.</p>
<div class="chips" id="chips"></div>
<div class="row"><button class="b" id="done">&#9986; Submit round</button></div>
<div class="out" id="out"></div>
</div>
<script>
(function(){
var ROUNDS=[
"Could you ~please~ ~kindly~ write a ~really~ ~very~ short summary of the ~following~ article for busy executives in exactly three bullet points ~if~ ~possible~ ~thank~ ~you~",
"~I~ ~would~ ~like~ ~you~ ~to~ act as a senior Python reviewer and review the code below for security bugs ~and~ ~basically~ list the fixes in a table",
"~Basically~ ~I~ ~need~ ~you~ ~to~ create a launch checklist for a mobile app with owners and deadlines ~and~ ~so~ ~on~ ~and~ ~so~ ~forth~",
"You are an SQL tutor. Explain queries in simple terms to beginners with one example ~so~ ~that~ ~it~ ~is~ ~easy~ ~to~ ~follow~"
];
var LIMIT=25;
var $=function(i){return document.getElementById(i)};
var r=0,total=0,tokens=[],removed=0,fillers=0,wrong=0,left=LIMIT,timer=null,active=false,best=0;
try{best=+localStorage.getItem("knai_squeeze_best")||0;}catch(e){}
function parse(s){return s.split(" ").map(function(w){var f=w.charAt(0)==="~"&&w.charAt(w.length-1)==="~"&&w.length>2;return {t:f?w.slice(1,-1):w,f:f,gone:false};});}
function load(){
  tokens=parse(ROUNDS[r]);removed=0;wrong=0;left=LIMIT;active=true;
  fillers=tokens.filter(function(t){return t.f;}).length;
  $("rnd").innerHTML="<b>Round "+(r+1)+"/"+ROUNDS.length+"</b>";
  $("out").style.display="none";$("done").disabled=false;$("done").textContent="\u2702 Submit round";$("done").onclick=function(){finish(false);};
  var c=$("chips");c.innerHTML="";
  tokens.forEach(function(tk,i){
    var b=document.createElement("button");b.type="button";b.className="chip";b.textContent=tk.t;
    b.onclick=function(){click(i,b);};c.appendChild(b);
  });
  clearInterval(timer);tick();timer=setInterval(tick,100);
}
function tick(){
  if(!active)return;
  left=Math.max(0,left-(timer?0.1:0));
  $("tm").textContent=Math.ceil(left);$("fill").style.width=(left/LIMIT*100)+"%";
  if(left<=0){finish(true);}
}
function pop(el,txt,color){
  var p=document.createElement("span");p.className="pop";p.textContent=txt;p.style.color=color;
  p.style.left=(el.offsetLeft+4)+"px";p.style.top=(el.offsetTop-6)+"px";$("chips").appendChild(p);
  setTimeout(function(){if(p.parentNode){p.parentNode.removeChild(p);}},950);
}
function click(i,el){
  if(!active||tokens[i].gone)return;
  if(tokens[i].f){tokens[i].gone=true;removed++;total+=10;el.classList.add("gone");pop(el,"+10","#34d399");}
  else{wrong++;total-=15;el.classList.remove("shake");void el.offsetWidth;el.classList.add("shake");pop(el,"-15","#f87171");}
  $("sc").textContent=total;
  if(removed===fillers){finish(false);}
}
function finish(timeout){
  if(!active)return;active=false;clearInterval(timer);
  var bonus=(removed===fillers&&!timeout)?Math.ceil(left)*2:0;total+=bonus;$("sc").textContent=total;
  var kept=tokens.filter(function(t){return !t.gone;}).map(function(t){return t.t;}).join(" ");
  var saved=Math.round(removed/tokens.length*100);
  var perfect=removed===fillers&&wrong===0;
  var last=(r===ROUNDS.length-1);
  var h='<div class="big">'+(perfect?"\u2728 Perfect trim!":(timeout?"\u23F1 Time is up":"Round complete"))+'</div>';
  h+='<div>Cut '+removed+' of '+fillers+' fillers, '+wrong+' mistakes, '+saved+'% of words saved'+(bonus?', +'+bonus+' speed bonus':'')+'.</div><q>'+kept.replace(/&/g,"&amp;").replace(/</g,"&lt;")+'</q>';
  if(last){
    if(total>best){best=total;try{localStorage.setItem("knai_squeeze_best",String(best));}catch(e){}}
    var title=total>=420?"Prompt Surgeon":(total>=300?"Token Trimmer":(total>=150?"Getting sharper":"Keep practicing"));
    h+='<div class="big" style="margin-top:12px">Final score '+total+' &middot; '+title+'</div><div>Best on this device: '+best+'</div>';
  }
  var o=$("out");o.innerHTML=h;o.style.display="block";
  $("done").textContent=last?"\u21BB Play again":"Next round \u2192";
  $("done").onclick=function(){if(last){r=0;total=0;$("sc").textContent=0;}else{r++;}load();};
}
load();
})();
</script></body></html>"""


HUD_JS = r"""
(function(){
if(window.__knai){return;}
var enabled=true;
var css=document.createElement('style');
css.textContent=[
'#knai-pop{position:fixed;left:50%;top:42%;transform:translate(-50%,-50%) scale(.6);min-width:96px;padding:18px 30px;border-radius:22px;',
'font:800 56px/1 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:#fff;text-align:center;white-space:nowrap;',
'background:linear-gradient(135deg,rgba(99,102,241,.94),rgba(20,184,166,.94));',
'box-shadow:0 20px 60px rgba(0,0,0,.35),inset 0 0 0 2px rgba(255,255,255,.25);opacity:0;pointer-events:none;z-index:2147483000}',
'#knai-pop.go{animation:knaiPop .75s ease-out forwards}',
'@keyframes knaiPop{0%{opacity:0;transform:translate(-50%,-50%) scale(.5)}15%{opacity:1;transform:translate(-50%,-50%) scale(1.12)}30%{transform:translate(-50%,-50%) scale(1)}70%{opacity:1}100%{opacity:0;transform:translate(-50%,-64%) scale(.96)}}',
'@media(max-width:640px){#knai-pop{font-size:38px;padding:12px 20px;top:30%}}'
].join(' ');
document.head.appendChild(css);
var pop=document.createElement('div');pop.id='knai-pop';document.body.appendChild(pop);
var NAMES={' ':'Space','Enter':'\u21B5 Enter','Backspace':'\u232B Backspace','Tab':'\u21E5 Tab','Shift':'\u21E7 Shift','Control':'Ctrl','Alt':'Alt','Meta':'\u2318','CapsLock':'\u21EA Caps','Escape':'Esc','ArrowUp':'\u2191','ArrowDown':'\u2193','ArrowLeft':'\u2190','ArrowRight':'\u2192','Delete':'\u2326 Del'};
function label(k,e){
  if(!k||k==='Dead'||k==='Unidentified'||k==='Process'){return null;}
  if(NAMES.hasOwnProperty(k)){return NAMES[k];}
  if(k.length===1){
    var pre='';
    if(e&&e.metaKey){pre='\u2318 ';}else if(e&&e.ctrlKey){pre='Ctrl + ';}
    return pre?pre+k.toUpperCase():k;
  }
  return k.length<=10?k:null;
}
function flash(key,e){
  if(!enabled){return;}
  var a=document.activeElement;
  if(a&&a.type==='password'){return;}
  var t=label(key,e);
  if(!t){return;}
  pop.textContent=t;pop.classList.remove('go');void pop.offsetWidth;pop.classList.add('go');
}
var lastKey=0;
document.addEventListener('keydown',function(e){
  if(e.key!=='Unidentified'){lastKey=Date.now();}
  flash(e.key,e);
},true);
document.addEventListener('input',function(e){
  if(e&&e.data&&e.data.length===1&&Date.now()-lastKey>120){flash(e.data,null);}
},true);
window.__knaiFlash=flash;
window.__knai={set:function(v){enabled=!!v;if(!enabled){pop.classList.remove('go');}}};
})();
"""


def html_frame(html: str, height: int) -> None:
    """Render an HTML string in an iframe on any Streamlit version."""
    if hasattr(st, "iframe"):
        try:
            st.iframe(html, height=height)
            return
        except Exception:
            pass
    components.html(html, height=height)


@st.cache_resource
def arena_component():
    """Bidirectional typing-arena component served from a temp folder (no extra repo files needed)."""
    try:
        folder = os.path.join(tempfile.gettempdir(), "keynote_ai_arena_v3")
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "index.html"), "w", encoding="utf-8") as fh:
            fh.write(ARENA_HTML)
        return components.declare_component("keynote_arena_v3", path=folder)
    except Exception:
        return None


def key_hud() -> None:
    """Injects the 'show every key I press' overlay into the main page (same-origin iframe bridge)."""
    flag = "true" if st.session_state.hud_on else "false"
    script = (
        "<script>(function(){try{var w=window.parent,d=w.document;"
        "if(!w.__knai){var s=d.createElement('script');s.id='knai-hud-js';"
        "s.textContent=" + json.dumps(HUD_JS) + ";d.head.appendChild(s);}"
        "if(w.__knai){w.__knai.set(" + flag + ");}}catch(e){}})();</script>"
    )
    try:
        html_frame(script, 1)
    except Exception:
        pass


def style(fig, height: int = 360):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=52, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.22))
    return fig


def chart(fig, key: str, height: int = 360) -> None:
    st.plotly_chart(style(fig, height), width="stretch", key=key)


# ─────────────────────────────────────────────────────────────────────────────
# Auth
# ─────────────────────────────────────────────────────────────────────────────
def clean_name(raw: str) -> str:
    return re.sub(r"[^\w \-]", "", raw or "").strip()[:24]


def auth_screen() -> None:
    """Premium, high-contrast landing and authentication screen."""
    st.markdown("""
    <style>
    /* Landing-only visual system */
    .stApp:has(.knai-auth-shell) {
        background:
          radial-gradient(ellipse at 12% 8%, rgba(91, 82, 230, .24), transparent 34%),
          radial-gradient(ellipse at 88% 18%, rgba(12, 181, 170, .18), transparent 32%),
          linear-gradient(135deg, #080d1c 0%, #101a31 48%, #0b1426 100%);
        color: #f8fafc;
    }
    .stApp:has(.knai-auth-shell) [data-testid="stHeader"] {
        background: rgba(8, 13, 28, .72);
    }
    .stApp:has(.knai-auth-shell) .block-container {
        max-width: 1240px;
        padding-top: 2.1rem;
        padding-bottom: 3rem;
    }
    .knai-auth-shell {
        position: relative;
        isolation: isolate;
        overflow: hidden;
        padding: 2rem 2.1rem 1.8rem;
        margin: .2rem 0 1.25rem;
        border-radius: 28px;
        border: 1px solid rgba(184, 198, 255, .2);
        background: linear-gradient(115deg, rgba(23, 35, 65, .94), rgba(16, 39, 58, .88));
        box-shadow: 0 24px 70px rgba(0,0,0,.25);
    }
    .knai-auth-shell:before, .knai-auth-shell:after {
        content: "";
        position: absolute;
        z-index: -1;
        width: 330px; height: 330px;
        border-radius: 50%;
        filter: blur(3px);
        opacity: .42;
        pointer-events: none;
        animation: knai-drift 13s ease-in-out infinite alternate;
    }
    .knai-auth-shell:before {
        right: -95px; top: -190px;
        background: radial-gradient(circle, #21c6b7 0%, rgba(33,198,183,0) 68%);
    }
    .knai-auth-shell:after {
        left: 34%; bottom: -260px;
        background: radial-gradient(circle, #7868ff 0%, rgba(120,104,255,0) 68%);
        animation-delay: -5s;
    }
    @keyframes knai-drift {
        from { transform: translate3d(-12px, 0, 0) scale(.92); }
        to { transform: translate3d(22px, 18px, 0) scale(1.12); }
    }
    .knai-auth-brand {display:flex;align-items:center;gap:15px;margin-bottom:1.35rem}
    .knai-auth-mark {
        width:54px;height:54px;display:grid;place-items:center;flex:0 0 54px;
        border-radius:16px;color:#fff;font-size:19px;font-weight:900;letter-spacing:-2px;
        background:linear-gradient(140deg,#766cff,#18b7ad);
        border:1px solid rgba(255,255,255,.35);
        box-shadow:0 10px 28px rgba(70,100,230,.32), inset 0 1px 0 rgba(255,255,255,.3);
    }
    .knai-auth-name {font-size:1.03rem;font-weight:850;letter-spacing:.015em;color:#f8fafc}
    .knai-auth-tag {font-size:.72rem;letter-spacing:.17em;text-transform:uppercase;color:#aab8d4;font-weight:750;margin-top:3px}
    .knai-auth-title {font-size:clamp(2rem,4vw,3.15rem);line-height:1.08;letter-spacing:-.055em;
        font-weight:850;color:#fff;margin:.3rem 0 .75rem}
    .knai-auth-title span {background:linear-gradient(90deg,#a8a2ff,#69e5d6);
        -webkit-background-clip:text;background-clip:text;color:transparent}
    .knai-auth-lead {font-size:1.06rem;line-height:1.7;color:#d5deef;max-width:760px;margin:0}
    .knai-auth-chiprow {display:flex;flex-wrap:wrap;gap:9px;margin-top:1.35rem}
    .knai-auth-chip {border:1px solid rgba(194,208,255,.2);background:rgba(255,255,255,.065);
        border-radius:999px;padding:7px 12px;color:#e4ebfa;font-size:.8rem;font-weight:650}
    .knai-auth-feature {
        border:1px solid rgba(180,196,230,.18);border-radius:18px;padding:16px 17px;
        background:rgba(18,30,54,.72);margin:0 0 11px;transition:transform .2s ease,border-color .2s ease,background .2s ease;
    }
    .knai-auth-feature:hover {transform:translateY(-3px);border-color:rgba(112,224,216,.55);background:rgba(24,43,68,.92)}
    .knai-auth-feature-title {font-weight:760;color:#f7f9ff;font-size:1rem;margin-bottom:4px}
    .knai-auth-feature-copy {color:#b9c7df;font-size:.88rem;line-height:1.55}
    .knai-auth-feature-icon {font-size:1.15rem;margin-right:8px}
    .knai-auth-form {
        padding:1.3rem 1.35rem 1.1rem;border:1px solid rgba(180,196,230,.22);
        border-radius:22px;background:rgba(15,26,47,.88);
        box-shadow:0 20px 55px rgba(0,0,0,.22);
    }
    .stApp:has(.knai-auth-shell) [data-testid="column"]:has(.knai-auth-form) {
        padding:1.15rem 1.25rem 1rem;border:1px solid rgba(180,196,230,.22);
        border-radius:22px;background:rgba(15,26,47,.88);
        box-shadow:0 20px 55px rgba(0,0,0,.22);
    }
    .stApp:has(.knai-auth-shell) [data-testid="stWidgetLabel"] p,
    .stApp:has(.knai-auth-shell) label,
    .stApp:has(.knai-auth-shell) .stMarkdown p {color:#e3eaf7}
    .stApp:has(.knai-auth-shell) input {
        background:#101d34 !important;color:#fff !important;
        border:1px solid #40516f !important;border-radius:11px !important;
        min-height:46px;
    }
    .stApp:has(.knai-auth-shell) input:focus {
        border-color:#6cdbd0 !important;box-shadow:0 0 0 2px rgba(108,219,208,.16) !important;
    }
    .stApp:has(.knai-auth-shell) [data-testid="stButton"] button {
        min-height:45px;border-radius:11px;font-weight:700;
        transition:transform .16s ease,filter .16s ease,box-shadow .16s ease;
    }
    .stApp:has(.knai-auth-shell) [data-testid="stButton"] button:hover {
        transform:translateY(-2px);filter:brightness(1.08);
        box-shadow:0 9px 24px rgba(25,190,177,.18);
    }
    .stApp:has(.knai-auth-shell) [data-testid="stRadio"] label {color:#e3eaf7 !important}
    .stApp:has(.knai-auth-shell) [data-testid="stAlert"] {border-radius:13px}
    .knai-auth-form-heading {font-size:1.45rem;font-weight:820;letter-spacing:-.035em;color:#fff;margin-bottom:3px}
    .knai-auth-form-copy {font-size:.88rem;color:#b9c7df;margin-bottom:1rem}
    .knai-auth-foot {text-align:center;color:#9eacc5;font-size:.77rem;margin-top:1rem}
    @media (prefers-reduced-motion: reduce) {
      .knai-auth-shell:before,.knai-auth-shell:after {animation:none}
      .knai-auth-feature,.stApp:has(.knai-auth-shell) [data-testid="stButton"] button {transition:none}
    }
    @media(max-width:700px) {
      .knai-auth-shell {padding:1.35rem 1.2rem;border-radius:20px}
      .knai-auth-title {font-size:2.05rem}
      .knai-auth-brand {margin-bottom:1rem}
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <section class="knai-auth-shell">
      <div class="knai-auth-brand">
        <div class="knai-auth-mark">KN</div>
        <div>
          <div class="knai-auth-name">KEY NOTE AI</div>
          <div class="knai-auth-tag">Prompt engineering academy</div>
        </div>
      </div>
      <div class="knai-auth-title">Think clearly.<br><span>Prompt brilliantly.</span></div>
      <p class="knai-auth-lead">Build practical AI skills through focused lessons, hands-on challenges,
      real-time coaching and measurable progress. Your next level starts here.</p>
      <div class="knai-auth-chiprow">
        <span class="knai-auth-chip">Structured learning</span>
        <span class="knai-auth-chip">Live practice</span>
        <span class="knai-auth-chip">AI coaching</span>
        <span class="knai-auth-chip">Progress insights</span>
      </div>
    </section>
    """, unsafe_allow_html=True)

    if not sb():
        st.warning("Sign-in and global rankings need Supabase (SUPABASE_URL and SUPABASE_ANON_KEY in Secrets). You can still explore as a guest.")

    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown("""
        <div class="knai-auth-feature">
          <div class="knai-auth-feature-title"><span class="knai-auth-feature-icon">⌨</span>Practice with purpose</div>
          <div class="knai-auth-feature-copy">Train typing accuracy, rhythm and speed with focused drills and instant feedback.</div>
        </div>
        <div class="knai-auth-feature">
          <div class="knai-auth-feature-title"><span class="knai-auth-feature-icon">◈</span>Learn a better way to prompt</div>
          <div class="knai-auth-feature-copy">Follow guided lessons and turn each concept into a practical exercise.</div>
        </div>
        <div class="knai-auth-feature">
          <div class="knai-auth-feature-title"><span class="knai-auth-feature-icon">✳</span>Get an AI coach</div>
          <div class="knai-auth-feature-copy">Improve your instructions, structure and clarity with coaching powered by Groq.</div>
        </div>
        <div class="knai-auth-feature">
          <div class="knai-auth-feature-title"><span class="knai-auth-feature-icon">↗</span>See measurable progress</div>
          <div class="knai-auth-feature-copy">Track practice results, learning milestones and your developing skills.</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('<div class="knai-auth-foot">A focused workspace for better thinking and better prompting.</div>',
                    unsafe_allow_html=True)

    with right:
        st.markdown('<div class="knai-auth-form"><div class="knai-auth-form-heading">Welcome back</div>'
                    '<div class="knai-auth-form-copy">Sign in to continue your learning journey, or create a free account.</div>',
                    unsafe_allow_html=True)
        with st.container():
            mode = st.radio("Account", ["Sign in", "Create account"], horizontal=True)
            email = st.text_input("Email", placeholder="you@example.com")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            display = clean_name(st.text_input("Display name", placeholder="How should we call you?")) if mode == "Create account" else ""
            if st.button(mode, type="primary", width="stretch"):
                client = sb()
                if not client:
                    st.error("Add SUPABASE_URL and SUPABASE_ANON_KEY to Streamlit Secrets.")
                elif not email.strip() or len(password) < 6:
                    st.error("Enter a valid email and a password of at least 6 characters.")
                elif mode == "Create account" and len(display) < 2:
                    st.error("Choose a display name of at least 2 characters (letters, numbers, spaces).")
                else:
                    try:
                        creds = {"email": email.strip(), "password": password}
                        if mode == "Create account":
                            res = client.auth.sign_up({**creds, "options": {"data": {"username": display}}})
                        else:
                            res = client.auth.sign_in_with_password(creds)
                        user = res.user
                        if mode == "Create account" and getattr(res, "session", None) is None:
                            st.success("Account created. Check your email to confirm it, then sign in.")
                        elif user:
                            meta = getattr(user, "user_metadata", None) or {}
                            st.session_state.user = {"id": user.id, "email": user.email,
                                                     "username": clean_name(meta.get("username", "")) or display}
                            st.rerun()
                        else:
                            st.success("Check your email to confirm your account, then sign in.")
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Authentication error: {str(e)[:200]}")
            if st.button("Continue as guest", width="stretch"):
                st.session_state.guest = True
                st.rerun()
        st.markdown('<div class="knai-auth-foot">Your progress is private to your account.</div></div>',
                    unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Coach plumbing + sidebar
# ─────────────────────────────────────────────────────────────────────────────
def ask_coach(text: str) -> None:
    text = text.strip()[:MAX_INPUT_CHARS]
    st.session_state.chat.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant", avatar="🗝️"):
        answer = st.write_stream(stream_reply(st.session_state.chat))
    st.session_state.chat.append({"role": "assistant", "content": answer if isinstance(answer, str) else "".join(map(str, answer))})


def sidebar() -> None:
    """Left-side navigation and learner controls."""
    if st.session_state.nav_to:
        st.session_state.page = st.session_state.nav_to
        st.session_state.nav_to = None

    d = frame()
    xp = total_xp(d)
    with st.sidebar:
        st.markdown("## 🗝️ Key Note AI")
        st.caption(f"👋 {username()}" + (" · guest (progress is not saved)" if st.session_state.guest else ""))
        a, b = st.columns(2)
        a.metric("Level", 1 + xp // XP_PER_LEVEL)
        b.metric("XP", xp)
        st.progress((xp % XP_PER_LEVEL) / XP_PER_LEVEL)

        st.markdown("#### Navigation")
        st.radio(
            "Navigate", PAGES, key="page",
            format_func=lambda p: f"{PAGE_ICONS[p]}  {p}",
            label_visibility="collapsed",
        )
        st.toggle(
            "⌨️ Show each key I press", key="hud_on",
            help="Displays every key you press in large type in front of the screen.",
        )

        if st.session_state.page != "AI Coach":
            st.divider()
            st.markdown("##### 💬 Quick coach")
            if st.session_state.chat:
                last = st.session_state.chat[-1]
                st.caption(("You: " if last["role"] == "user" else "Coach: ") + last["content"][:260])
            with st.form("quick_form", clear_on_submit=True):
                q = st.text_input("Ask the coach", placeholder="Make this prompt shorter…", label_visibility="collapsed")
                sent = st.form_submit_button("Send", width="stretch")
            if sent and q.strip():
                ask_coach(q)
            if st.session_state.chat and st.button("Open full chat", width="stretch"):
                go_to("AI Coach")

        st.divider()
        if st.button("Sign out" if st.session_state.user else "Exit guest session", width="stretch"):
            client = sb()
            if st.session_state.user and client:
                try:
                    client.auth.sign_out()
                except Exception:
                    pass
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()
        st.caption(f"AI model: {st.session_state.active_model or 'auto-select'}")

    key_hud()


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard (BI-style)
# ─────────────────────────────────────────────────────────────────────────────
def claim_daily(d: pd.DataFrame):
    today = date.today().isoformat()
    if st.session_state.daily_date == today:
        return False, "Already claimed today. Come back tomorrow."
    if d.empty or not (d[d["timestamp"].dt.date == date.today()]["score"] >= 90).any():
        return False, "Score 90 or more on a drill today to unlock the reward."
    st.session_state.bonus_xp += 30
    st.session_state.daily_date = today
    return True, "+30 XP claimed!"


def day_streak(d: pd.DataFrame) -> int:
    if d.empty:
        return 0
    days = sorted(set(d["timestamp"].dt.date), reverse=True)
    if days[0] not in (date.today(), date.today() - timedelta(days=1)):
        return 0
    streak, expect = 0, days[0]
    for day in days:
        if day == expect:
            streak += 1
            expect -= timedelta(days=1)
        else:
            break
    return streak


def filter_bar(all_df: pd.DataFrame) -> pd.DataFrame:
    if all_df.empty:
        return all_df
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.1, 1.5, 1.2])
        period = c1.selectbox("📅 Period", ["All time", "Today", "Last 7 days", "Last 30 days", "Custom range"])
        cats = c2.multiselect("🎯 Skill categories", sorted(all_df["category"].unique()), default=[], placeholder="All categories")
        lvls = c3.multiselect("🧗 Difficulty", LEVELS, default=[], placeholder="All levels")
        df = all_df
        now = pd.Timestamp.now()
        if period == "Today":
            df = df[df["timestamp"].dt.date == date.today()]
        elif period == "Last 7 days":
            df = df[df["timestamp"] >= now - pd.Timedelta(days=7)]
        elif period == "Last 30 days":
            df = df[df["timestamp"] >= now - pd.Timedelta(days=30)]
        elif period == "Custom range":
            lo, hi = all_df["timestamp"].min().date(), all_df["timestamp"].max().date()
            rng = c1.date_input("Range", (lo, hi), min_value=lo, max_value=max(hi, date.today()))
            if isinstance(rng, (tuple, list)) and len(rng) == 2:
                df = df[(df["timestamp"].dt.date >= rng[0]) & (df["timestamp"].dt.date <= rng[1])]
        if cats:
            df = df[df["category"].isin(cats)]
        if lvls:
            df = df[df["difficulty"].isin(lvls)]
        st.caption(f"Showing **{len(df)}** of {len(all_df)} attempts")
    return df


def dashboard() -> None:
    all_df = frame()
    st.markdown(f'<div class="hero"><div class="eyebrow">YOUR PERSONAL LEARNING SPACE</div><h1>Welcome back, {username()} 👋</h1>'
                '<p>See your progress, understand your performance and take the next step towards stronger prompting.</p></div>', unsafe_allow_html=True)
    # Recommendations are generated from real attempt history; no sample metrics are displayed.
    if all_df.empty:
        st.markdown('<div class="knai-eyebrow">YOUR NEXT STEP</div><div class="knai-section-title">Start with one focused practice</div>'
                    '<div class="knai-subtitle">Complete your first drill to unlock personal insights and recommendations.</div>', unsafe_allow_html=True)
    else:
        suggestion = suggest_drill(all_df)["selected"]
        with st.container(border=True):
            left, right = st.columns([3, 1], vertical_alignment="center")
            with left:
                st.markdown('<div class="knai-eyebrow">RECOMMENDED NEXT STEP</div>', unsafe_allow_html=True)
                st.markdown(f"### ✨ {suggestion['drill']['title']}")
                st.caption(f"{suggestion['drill']['category']} · {suggestion['drill']['level']} · Selected using your practice history")
            with right:
                if st.button("Continue learning →", type="primary", width="stretch", key="dashboard_continue"):
                    start_drill(suggestion["drill"])
                    go_to("Practice Arena")
    if all_df.empty:
        c1, c2 = st.columns([2, 1])
        c1.info("No attempts yet. Complete a drill in the Practice Arena and this dashboard comes alive with your real data. "
                "Nothing here is simulated.")
        if c2.button("⌨️ Start my first drill", type="primary", width="stretch"):
            go_to("Practice Arena")
    df = filter_bar(all_df)
    board = leaderboard()

    # ── KPI row
    avg = df["score"].mean() if not df.empty else 0
    delta = None
    if len(df) >= 4:
        half = len(df) // 2
        delta = round(df["score"].iloc[half:].mean() - df["score"].iloc[:half].mean(), 1)
    streak = maturity_streak(all_df)
    xp = total_xp(all_df)
    k = st.columns(6)
    k[0].metric("Average score", f"{avg:.1f}", delta=delta, help="Delta compares the newer half of the filtered attempts with the older half.")
    k[1].metric("Top personal score", f"{(df['score'].max() if not df.empty else 0):.0f}")
    k[2].metric("Average WPM", f"{(df['wpm'].mean() if not df.empty else 0):.1f}")
    k[3].metric("Accuracy", f"{(df['accuracy'].mean() if not df.empty else 0):.1f}%")
    k[4].metric("Maturity gate", f"{min(streak, GATE_STREAK)}/{GATE_STREAK}", "cleared ✅" if streak >= GATE_STREAK else f"{GATE_STREAK - streak} to go")
    k[5].metric("Day streak", f"🔥 {day_streak(all_df)}")

    # ── world comparison
    world_avg = float(pd.Series([b["average_score"] for b in board]).mean()) if board else None
    world_top = max((float(b["best_score"]) for b in board), default=None)
    rank = next((i + 1 for i, b in enumerate(board) if b["user_id"] == uid()), None)
    w = st.columns(4)
    w[0].metric("🌍 World average", f"{world_avg:.1f}" if world_avg is not None else "—",
                f"{avg - world_avg:+.1f} vs you" if (world_avg is not None and not df.empty) else None)
    w[1].metric("🏆 World top score", f"{world_top:.0f}" if world_top is not None else "—")
    w[2].metric("Your global rank", f"#{rank}" if rank else "—")
    w[3].metric("Players ranked", len(board) if board else "—")
    if not board:
        st.caption("World figures appear once Supabase is connected, you are signed in, and learners have published scores. No sample data is shown.")

    t1, t2, t3, t4 = st.tabs(["📈 Overview", "🎯 Skills", "🗓️ Activity", "🌍 Leaderboard"])
    with t1:
        if df.empty:
            st.info("Charts appear after your first completed drill.")
        else:
            a, b = st.columns([2.2, 1])
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["score"], mode="lines+markers", name="Score",
                                     line=dict(width=2), marker=dict(size=9), text=df["title"],
                                     hovertemplate="%{text}<br>Score %{y}<extra></extra>"))
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["score"].rolling(3, min_periods=1).mean(), mode="lines",
                                     name="3-drill average", line=dict(dash="dash", width=3)))
            fig.add_hline(y=85, line_dash="dot", annotation_text="Mastery 85")
            fig.update_yaxes(range=[0, 105]).update_xaxes(rangeslider_visible=True)
            fig.update_layout(title="Score progression (drag the slider to zoom)")
            with a:
                chart(fig, "ov_line", 420)
            g = go.Figure(go.Indicator(mode="gauge+number", value=float(avg), title={"text": "Average score"},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#6366f1"},
                                              "steps": [{"range": [0, 40], "color": "rgba(239,68,68,.25)"},
                                                        {"range": [40, 75], "color": "rgba(245,158,11,.25)"},
                                                        {"range": [75, 100], "color": "rgba(16,185,129,.25)"}]}))
            with b:
                chart(g, "ov_gauge", 420)
            c, e = st.columns(2)
            xf = go.Figure(go.Scatter(x=df["timestamp"], y=df["xp"].cumsum(), fill="tozeroy", mode="lines", name="XP"))
            xf.update_layout(title="Cumulative XP from drills")
            with c:
                chart(xf, "ov_xp")
            sp = px.line(df, x="timestamp", y=["wpm", "accuracy"], markers=True, title="WPM and accuracy trend")
            with e:
                chart(sp, "ov_speed")
    with t2:
        if df.empty:
            st.info("Skill charts appear after your first completed drill.")
        else:
            a, b = st.columns(2)
            g = df.groupby("category", as_index=False).agg(score=("score", "mean"), attempts=("score", "size")).sort_values("score")
            bar = px.bar(g, x="score", y="category", orientation="h", text=g["score"].round(1), color="score",
                         range_color=[0, 100], title="Average score by skill", hover_data=["attempts"])
            bar.update_layout(coloraxis_showscale=False).update_xaxes(range=[0, 100])
            with a:
                chart(bar, "sk_bar")
            n = len(df)
            consistency = max(0.0, 100 - float(df["score"].std() or 0) * 2) if n >= 3 else 0.0
            vals = [df["accuracy"].mean(), min(100.0, df["wpm"].mean() / max(1, st.session_state.gate_wpm) * 100),
                    consistency, min(100.0, n * 10.0), float(df["passed"].mean() * 100)]
            names = ["Accuracy", "Speed vs gate", "Consistency", "Volume", "Gate pass rate"]
            rd = go.Figure(go.Scatterpolar(r=vals + vals[:1], theta=names + names[:1], fill="toself", name="You"))
            rd.update_layout(title="Skill profile", polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False)
            with b:
                chart(rd, "sk_radar")
            if n < 3:
                st.caption("Consistency needs at least 3 attempts.")
            c, e = st.columns(2)
            plot = df.assign(size=df["xp"] + 8)
            sc = px.scatter(plot, x="wpm", y="accuracy", size="size", color="category", hover_data=["title", "score"],
                            title="Speed vs accuracy (bubble = XP)")
            sc.add_vline(x=st.session_state.gate_wpm, line_dash="dot").add_hline(y=st.session_state.gate_acc, line_dash="dot")
            with c:
                chart(sc, "sk_scatter")
            bx = px.box(df, x="category", y="score", points="all", title="Score distribution by skill")
            with e:
                chart(bx, "sk_box")
    with t3:
        if df.empty:
            st.info("Activity charts appear after your first completed drill.")
        else:
            order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            heat = (df.assign(dow=df["timestamp"].dt.day_name(), hour=df["timestamp"].dt.hour)
                    .groupby(["dow", "hour"]).size().unstack(fill_value=0)
                    .reindex(index=order, columns=list(range(24)), fill_value=0))
            hm = go.Figure(go.Heatmap(z=heat.values, x=list(range(24)), y=order, colorscale="Viridis",
                                      hovertemplate="%{y} %{x}:00 · %{z} drills<extra></extra>"))
            hm.update_layout(title="When you practice (weekday × hour)").update_xaxes(title="Hour of day")
            a, b = st.columns([1.6, 1])
            with a:
                chart(hm, "ac_heat")
            dn = px.pie(df, names="difficulty", hole=0.6, title="Difficulty mix")
            with b:
                chart(dn, "ac_donut")
            per_day = df.groupby(df["timestamp"].dt.date).agg(drills=("score", "size"), avg=("score", "mean")).reset_index()
            per_day.columns = ["day", "drills", "avg"]
            pb = px.bar(per_day, x="day", y="drills", color="avg", range_color=[0, 100], title="Drills per day (colour = average score)")
            chart(pb, "ac_days")
    with t4:
        if not board:
            st.info("The leaderboard is empty or Supabase is not connected. Sign in, finish a verified drill, and your score is published.")
        else:
            bdf = pd.DataFrame(board)
            bdf["You"] = bdf["user_id"] == uid()
            a, b = st.columns([1.5, 1])
            top = bdf.head(10)
            lb = px.bar(top, x="username", y="best_score", color="You", text="best_score",
                        color_discrete_map={True: "#14b8a6", False: "#6366f1"}, title="Top 10 by best score")
            lb.update_layout(showlegend=False).update_yaxes(range=[0, 105])
            with a:
                chart(lb, "lb_top")
            cmp_vals = [avg, world_avg or 0, world_top or 0]
            cf = go.Figure(go.Bar(x=["You (filtered avg)", "World average", "World top"], y=cmp_vals,
                                  text=[round(v, 1) for v in cmp_vals], marker_color=["#14b8a6", "#6366f1", "#f59e0b"]))
            cf.update_layout(title="You vs the world").update_yaxes(range=[0, 105])
            with b:
                chart(cf, "lb_cmp")
            show = bdf.rename(columns={"username": "Learner", "total_xp": "XP", "best_score": "Best", "average_score": "Average", "drills_completed": "Drills"})
            show.index = show.index + 1
            show.index.name = "Rank"
            st.dataframe(show[["Learner", "XP", "Best", "Average", "Drills"]], width="stretch")
            if st.button("🔄 Refresh leaderboard"):
                st.session_state.board_cache = None
                st.rerun()

    st.subheader("🎯 Daily mission")
    m1, m2 = st.columns([2, 1])
    m1.write("Score **90+** on any drill today to claim **30 bonus XP**.")
    if m2.button("Claim daily reward", disabled=st.session_state.daily_date == date.today().isoformat(), width="stretch"):
        ok, msg = claim_daily(all_df)
        (st.success if ok else st.warning)(msg)
        if ok:
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Practice Arena
# ─────────────────────────────────────────────────────────────────────────────
def start_drill(drill: dict) -> None:
    st.session_state.drill = drill
    st.session_state.run_id = uuid.uuid4().hex[:8]
    st.session_state.last = None
    st.session_state.done_nonce = None
    st.rerun()


def result_card(r: dict) -> None:
    st.subheader("Latest result")
    cs = st.columns(5)
    for c, label, val in zip(cs, ["WPM", "Accuracy", "Score", "XP earned", "Time"],
                             [r["wpm"], f"{r['accuracy']}%", r["score"], f"+{r['xp']}", f"{r['elapsed']}s"]):
        c.metric(label, val)
    if not r["verified"]:
        st.warning("This attempt could not be verified (empty, implausibly fast, or not typed). It earns no XP and is not published.")
    elif r["passed"]:
        st.success(f"Maturity gate passed ✅ ({st.session_state.gate_wpm}+ WPM and {st.session_state.gate_acc}%+ accuracy)")
    else:
        st.info(f"Gate target: {st.session_state.gate_wpm} WPM and {st.session_state.gate_acc}% accuracy. A miss resets your streak.")
    d = frame()
    st.progress(min(maturity_streak(d), GATE_STREAK) / GATE_STREAK, text=f"Maturity streak {min(maturity_streak(d), GATE_STREAK)}/{GATE_STREAK}")
    ok, msg = st.session_state.publish_msg
    if msg:
        st.caption(("🌍 " if ok else "ℹ️ ") + msg)
    with st.expander("Typing diagnostics"):
        diff = r["diff"]
        st.write("Missing characters:", repr(diff["missing"]) if diff["missing"] else "None")
        st.write("Extra characters:", repr(diff["extra"]) if diff["extra"] else "None")
        if diff["subs"]:
            st.dataframe(pd.DataFrame(diff["subs"]), width="stretch", hide_index=True)
        st.caption(f"Prompt quality of this drill: clarity {r['clarity']}, economy {r['economy']}, maturity {r['maturity']} ({r['maturity_level']}).")
        for issue in r["issues"]:
            st.write("• " + issue)
        weak = weakness_report(frame())
        if weak:
            st.markdown("**Characters to revisit**")
            st.write(" · ".join(f"`{ch}` ({n})" for ch, n in weak[:8]))
            st.caption("Counts are estimated from recent missing, extra and substituted characters.")


def practice() -> None:
    st.title("⌨️ Practice Arena")
    d_all = frame()
    drill = st.session_state.drill
    if not drill:
        sug = suggest_drill(d_all)
        pick = sug["selected"]
        with st.container(border=True):
            st.markdown(f"#### ✨ Suggested for you: {pick['drill']['title']}")
            st.markdown(f'<span class="pill">{pick["drill"]["category"]}</span><span class="pill amber">{pick["drill"]["level"]}</span>'
                        f'<span class="pill green">fit score {pick["score"]}</span>', unsafe_allow_html=True)
            if st.button("▶ Load suggested drill", type="primary"):
                start_drill(pick["drill"])
            with st.expander("How was this chosen? (3 candidate branches)"):
                rows = [{"Branch": c["branch"], "Drill": c["drill"]["title"], "Score": c["score"], "Basis": c["why"],
                         "Status": "✅ selected" if i == 0 else "✂ pruned"} for i, c in enumerate([pick] + sug["pruned"])]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                st.caption(f"Target level: {sug['target_level']}. Score = 50×weakness + 30×novelty + 20×level fit.")
        level = st.selectbox("Browse by difficulty", ["All"] + LEVELS)
        cols = st.columns(2)
        for i, dr in enumerate([x for x in DRILLS if level in ("All", x["level"])]):
            with cols[i % 2]:
                with st.container(border=True):
                    st.markdown(f"**{dr['title']}**")
                    st.caption(f"{dr['category']} · {dr['level']} · {len(dr['prompt'])} characters")
                    if st.button("Play drill", key=f"play_{dr['id']}", width="stretch"):
                        start_drill(dr)
        if st.session_state.last:
            st.divider()
            result_card(st.session_state.last)
        return

    st.subheader(f"{drill['title']}")
    st.markdown(f'<span class="pill">{drill["category"]}</span><span class="pill amber">{drill["level"]}</span>'
                f'<span class="pill green">Gate: {st.session_state.gate_wpm} WPM · {st.session_state.gate_acc}%</span>', unsafe_allow_html=True)
    arena = arena_component()
    res = None
    if arena is not None:
        res = arena(target=drill["prompt"], key=f"arena_{st.session_state.run_id}", default=None)
    else:  # fallback if the custom component cannot be served
        st.code(drill["prompt"])
        with st.form(f"fb_{st.session_state.run_id}"):
            txt = st.text_area("Type the prompt", height=160)
            if st.form_submit_button("Submit & score"):
                res = {"typed": txt, "elapsed": 60.0, "inserted": len(txt), "nonce": uuid.uuid4().hex}
    if isinstance(res, dict) and res.get("nonce") and res["nonce"] != st.session_state.done_nonce:
        st.session_state.done_nonce = res["nonce"]
        try:
            r = evaluate(drill, str(res.get("typed", "")), float(res.get("elapsed", 1)), int(res.get("inserted", 0)))
            st.session_state.history.append(r)
            log_attempt_telemetry(r)
            st.session_state.last = r
            st.session_state.publish_msg = publish_score(r)
            st.session_state.board_cache = None
            if r["passed"]:
                st.balloons()
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not score this attempt: {str(e)[:120]}")
    last = st.session_state.last
    if last and last.get("run_id") == st.session_state.run_id:
        result_card(last)
    b1, b2, b3 = st.columns(3)
    if b1.button("🔁 Retry this drill", width="stretch"):
        start_drill(drill)
    if b2.button("✨ Next suggested drill", width="stretch"):
        start_drill(suggest_drill(frame())["selected"]["drill"])
    if b3.button("📚 Choose another", width="stretch"):
        st.session_state.drill = None
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# Games
# ─────────────────────────────────────────────────────────────────────────────
def games() -> None:
    st.title("🎮 Games & Challenges")
    st.caption("Games run live in your browser. Their scores are for fun and practice and are not sent to the leaderboard.")
    t1, t2, t3, t4, t5 = st.tabs(["🌧️ Prompt Rain", "✂️ Token Squeeze", "🎯 Daily mission", "✨ Prompt makeover", "🏅 Achievements"])
    with t1:
        st.markdown("**Prompt Rain**: type each falling word before it lands. Speed and difficulty rise every 8 words. Press **Start**, then type.")
        html_frame(RAIN_HTML, 590)
    with t2:
        st.markdown("**Token Squeeze**: cut the filler words, keep what the prompt needs. Every cut saves tokens; every wrong cut costs points.")
        html_frame(SQUEEZE_HTML, 560)
    with t3:
        d = frame()
        st.subheader("Daily precision mission")
        st.write("Score **90+** on a drill today to earn **30 bonus XP**.")
        st.metric("Bonus XP earned this session", st.session_state.bonus_xp)
        if st.session_state.daily_date == date.today().isoformat():
            st.success("Today's reward is claimed.")
        elif st.button("Claim reward"):
            ok, msg = claim_daily(d)
            (st.success if ok else st.warning)(msg)
            if ok:
                st.rerun()
    with t4:
        text = st.text_area("Paste a prompt to improve", key="makeover", max_chars=MAX_INPUT_CHARS, height=150)
        if st.button("Improve with Groq", type="primary"):
            if not text.strip():
                st.warning("Enter a prompt first.")
            else:
                st.write_stream(stream_reply([{"role": "user", "content": text}], system=(
                    "Rewrite the user's prompt to be clear, concise, complete and actionable. Preserve every essential requirement. "
                    "Return the improved prompt in a code block, then a short list of what changed and an estimate of words saved."), max_tokens=900))
    with t5:
        d = frame()
        n = len(d)
        best = d["score"].max() if n else 0
        badges = [
            ("🏁 First drill", n >= 1, "Complete one drill"), ("🧗 Five-drill focus", n >= 5, "Complete five drills"),
            ("🎯 Quality seeker", best >= 90, "Score 90+"), ("🔬 Accuracy ace", bool(n) and d["accuracy"].max() >= 99, "99%+ accuracy"),
            ("⚡ Speed builder", bool(n) and d["wpm"].max() >= st.session_state.gate_wpm, "Reach the WPM gate"),
            ("🛡️ Maturity gate", maturity_streak(d) >= GATE_STREAK, f"{GATE_STREAK} gate passes in a row"),
            ("🔥 Three-day streak", day_streak(d) >= 3, "Practice three days in a row"),
        ]
        cols = st.columns(4)
        for i, (name, won, how) in enumerate(badges):
            with cols[i % 4]:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    st.caption("Unlocked ✅" if won else f"🔒 {how}")


# ─────────────────────────────────────────────────────────────────────────────
# AI Coach (streaming chat)
# ─────────────────────────────────────────────────────────────────────────────
def coach() -> None:
    st.title("🤖 AI Coach")
    top = st.columns([3, 1])
    top[0].caption(f"Live streaming · model: {st.session_state.active_model or 'auto-select'} · answers appear word by word")
    if top[1].button("🧹 Clear chat", width="stretch"):
        st.session_state.chat = []
        st.rerun()
    if not st.session_state.chat:
        with st.chat_message("assistant", avatar="🗝️"):
            st.markdown("Hi! I'm your prompt coach. Paste a prompt and I'll tighten it, or pick a quick start below.")
        chips = ["Make this prompt shorter: 'Could you please write me a really good summary of this article if possible'",
                 "Explain role, context, constraints and format with one example",
                 "Give me a 5-minute exercise to practice token trimming"]
        cols = st.columns(3)
        for c, text in zip(cols, chips):
            if c.button(text[:60] + ("…" if len(text) > 60 else ""), width="stretch"):
                st.session_state.pending_prompt = text
                st.rerun()
    for m in st.session_state.chat:
        with st.chat_message(m["role"], avatar="🗝️" if m["role"] == "assistant" else None):
            st.markdown(m["content"])
    prompt = st.chat_input("Ask your prompt engineering coach…", max_chars=MAX_INPUT_CHARS)
    if not prompt and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    if prompt:
        ask_coach(prompt)


# ─────────────────────────────────────────────────────────────────────────────
# Skill assessment, analytics explorer, history, settings
# ─────────────────────────────────────────────────────────────────────────────
def assessment() -> None:
    st.title("🧠 Skill Assessment")
    st.caption("Fast local heuristics: they estimate prompt quality and are not a model-based grade.")
    p = st.text_area("Paste your prompt", height=180, max_chars=MAX_INPUT_CHARS)
    if p.strip():
        st.caption(f"{words(p)} words · about {tokens_est(p)} estimated tokens (an estimate, not API-reported usage)")
    c1, c2 = st.columns(2)
    if c1.button("Assess prompt", type="primary", width="stretch"):
        if not p.strip():
            st.warning("Enter a prompt first.")
        else:
            clarity, economy, dims, maturity, level, issues = assess(p)
            a, b, x = st.columns(3)
            a.metric("Clarity", clarity)
            b.metric("Economy", economy)
            x.metric("Maturity", f"{maturity}/100", level)
            df = pd.DataFrame({"Dimension": list(dims.keys()), "Points": list(dims.values())})
            fig = px.bar(df, x="Points", y="Dimension", orientation="h", title="Maturity dimensions", text="Points")
            chart(fig, "as_dims", 320)
            for issue in issues or ["No heuristic issues found. Try the AI review for a deeper critique."]:
                st.write("• " + issue)
    if c2.button("🤖 Get an AI review", width="stretch"):
        if not p.strip():
            st.warning("Enter a prompt first.")
        else:
            st.write_stream(stream_reply([{"role": "user", "content": "Review and improve this prompt:\n\n" + p}]))


def analytics() -> None:
    st.title("📈 Analytics Explorer")
    d = frame()
    if d.empty:
        st.info("Complete drills to unlock the explorer.")
        return
    d = d.assign(day=d["timestamp"].dt.date.astype(str), weekday=d["timestamp"].dt.day_name(), attempt=range(1, len(d) + 1))
    c1, c2, c3, c4 = st.columns(4)
    metric = c1.selectbox("Metric", ["score", "wpm", "accuracy", "xp"])
    group = c2.selectbox("Group by", ["attempt", "day", "weekday", "category", "difficulty"])
    kind = c3.selectbox("Chart", ["Line", "Bar", "Box"])
    agg = c4.selectbox("Aggregate", ["mean", "max", "min", "sum"])
    if kind == "Box":
        fig = px.box(d, x=group, y=metric, points="all", title=f"{metric} by {group}")
    else:
        g = d.groupby(group, as_index=False, sort=False)[metric].agg(agg)
        fig = (px.line(g, x=group, y=metric, markers=True) if kind == "Line" else px.bar(g, x=group, y=metric, text=metric))
        fig.update_layout(title=f"{agg.title()} {metric} by {group}")
    chart(fig, "an_main", 420)
    st.dataframe(d.groupby("category")[["score", "wpm", "accuracy", "xp"]].mean().round(1), width="stretch")


def history() -> None:
    st.title("🗂️ Progress History")
    d = frame()
    if d.empty:
        st.info("No practice history yet.")
        return
    cols = ["timestamp", "title", "category", "difficulty", "wpm", "accuracy", "score", "xp", "passed", "verified"]
    st.dataframe(d[cols].sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
    a, b = st.columns(2)
    a.download_button("⬇ Download CSV", d[cols].to_csv(index=False).encode(), "key_note_ai_history.csv", "text/csv")
    safe = [{k: v for k, v in r.items() if k not in ("user_id",)} for r in st.session_state.history]
    b.download_button("⬇ Download JSON", json.dumps(safe, indent=2, default=str).encode(), "key_note_ai_history.json", "application/json")
    st.caption("History lives in this browser session only. Download it if you want to keep it.")


def settings() -> None:
    st.title("⚙️ Settings")
    with st.container(border=True):
        st.subheader("Maturity gate thresholds")
        c1, c2 = st.columns(2)
        st.session_state.gate_wpm = c1.slider("Required WPM", 20, 120, int(st.session_state.gate_wpm))
        st.session_state.gate_acc = c2.slider("Required accuracy %", 80, 100, int(st.session_state.gate_acc))
    with st.container(border=True):
        st.subheader("Profile")
        if st.session_state.user:
            name = st.text_input("Display name", value=username(), max_chars=24)
            if st.button("Save display name"):
                new = clean_name(name)
                client = sb()
                if len(new) < 2:
                    st.error("Use at least 2 characters.")
                else:
                    try:
                        if client:
                            client.auth.update_user({"data": {"username": new}})
                        st.session_state.user["username"] = new
                        st.success("Saved. It will show on the leaderboard with your next published score.")
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Could not update: {str(e)[:120]}")
        else:
            st.caption("Guest mode. Sign in to get a profile and appear on the leaderboard.")
    with st.container(border=True):
        st.subheader("Groq connection")
        if st.button("🔌 Test Groq connection"):
            client = groq_client()
            if not client:
                st.error("GROQ_API_KEY is missing. Add it under Streamlit app Settings → Secrets.")
            else:
                ids = available_models(client, force=True)
                if ids:
                    st.success(f"Your key can use {len(ids)} chat models.")
                    st.code("\n".join(ids))
                else:
                    st.warning("Could not list models (network or permissions). The app will try known models directly.")
                st.write("Order the app will try:", " → ".join(model_candidates(client)))
                out = "".join(stream_reply([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=40))
                st.write("Test reply:", out[:200])
        st.caption("If a model is retired or blocked for your project, the app automatically falls back to the next available one. "
                   "You can force a model with `GROQ_MODEL` in Secrets.")
    with st.container(border=True):
        st.subheader("Data")
        if st.button("Clear my session history"):
            st.session_state.history, st.session_state.last, st.session_state.bonus_xp = [], None, 0
            st.success("Session history cleared.")


PAGE_FUNCS = {"Dashboard": dashboard, "Learn": learn, "Practice Arena": practice, "Games": games, "AI Coach": coach,
              "Skill Assessment": assessment, "Analytics": analytics, "History": history, "Settings": settings}


def main() -> None:
    if not st.session_state.user and not st.session_state.guest:
        auth_screen()
        return
    sidebar()
    PAGE_FUNCS.get(st.session_state.page, dashboard)()


main()

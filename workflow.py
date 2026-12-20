"""Key Note AI — workflow engine (no Streamlit dependency).

This module is the framework-agnostic core of Key Note AI v3:

  1. Groq configuration + automatic model discovery and fallback
  2. Streaming coach with graceful error handling and an offline fallback
  3. Deterministic scoring: typing accuracy (alignment based), WPM, heuristic prompt quality
  4. Maturity gate (rolling consecutive-pass streak), XP and levels
  5. Adaptive curriculum: three candidate branches are scored, the best is selected, the rest pruned

It mirrors the logic inside app.py so it can be unit-tested, reused from scripts,
or later imported by app.py / a FastAPI backend without touching the UI.

Run the built-in self-test (no API key or network needed):

    python workflow.py --selftest

Environment variables:
    GROQ_API_KEY   required for the live coach (offline fallback is used when absent)
    GROQ_MODEL     optional preferred model; ignored automatically if Groq has retired it
"""
from __future__ import annotations

import difflib
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, Iterable, Iterator, List, Optional

try:  # optional: only needed for the live coach
    from groq import Groq
except ImportError:  # pragma: no cover
    Groq = None

# ─────────────────────────────────────────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────────────────────────────────────────
# Groq retires models regularly (llama-3.3-70b-versatile was shut down on
# 2026-08-16 for free/developer tiers). We therefore ask Groq which models the
# key can use and pick the first match from this ordered list.
PREFERRED_MODELS: List[str] = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]
NON_CHAT_HINTS = ("whisper", "orpheus", "tts", "guard", "safeguard", "compound", "embed", "playai")
LEVELS = ["Beginner", "Intermediate", "Advanced"]
GATE_STREAK = 3
XP_PER_LEVEL = 250
MAX_INPUT_CHARS = 2000


@dataclass
class Settings:
    """Configurable thresholds for the maturity gate and AI usage."""
    gate_wpm: int = 55
    gate_accuracy: float = 96.0
    gate_streak: int = GATE_STREAK
    max_ai_calls: int = 80
    max_wpm_plausible: int = 250


@dataclass
class Session:
    """All mutable state for one learner, kept outside any UI framework."""
    history: List[dict] = field(default_factory=list)
    bonus_xp: int = 0
    ai_calls: int = 0
    active_model: Optional[str] = None
    settings: Settings = field(default_factory=Settings)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Groq: model discovery, streaming, graceful failure
# ─────────────────────────────────────────────────────────────────────────────
COACH_SYSTEM = (
    "You are Key Note AI, a friendly expert prompt-engineering coach. Teach clarity, precision and token economy. "
    "When the user submits a prompt to review, answer with: Assessment, What works, What to improve, "
    "Improved prompt (in a code block), Why it is better, Next exercise. Otherwise answer conversationally "
    "and briefly. Preserve the user's essential intent when rewriting. Never invent facts about the user."
)


def make_client(api_key: Optional[str] = None):
    """Return a Groq client, or None when no key / SDK is available."""
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key or Groq is None:
        return None
    return Groq(api_key=key, timeout=45, max_retries=1)


def list_chat_models(client) -> List[str]:
    try:
        return [m.id for m in client.models.list().data if not any(h in m.id.lower() for h in NON_CHAT_HINTS)]
    except Exception:  # network / permission problems: caller falls back to known models
        return []


def model_candidates(client, configured: Optional[str] = None) -> List[str]:
    """Ordered list of models to try. A configured-but-retired model is skipped."""
    configured = configured or os.getenv("GROQ_MODEL")
    ids = list_chat_models(client)
    if ids:
        ordered = [configured] if configured in ids else []
        ordered += [m for m in PREFERRED_MODELS if m in ids and m not in ordered]
        ordered += [m for m in ids if m not in ordered][:3]
    else:
        ordered = ([configured] if configured else []) + PREFERRED_MODELS
    return ordered[:5]


def friendly_error(err: Exception) -> str:
    code = getattr(err, "status_code", None)
    msg = str(err).lower()
    if code == 401 or "invalid api key" in msg:
        return "Groq rejected the API key. Check GROQ_API_KEY."
    if code == 429 or "rate limit" in msg:
        return "Groq is rate-limiting this key right now. Wait a few seconds and try again."
    if code in (400, 404) or "model" in msg:
        return "None of the configured Groq models are available to this key."
    if "timeout" in msg or "connection" in msg:
        return "Could not reach Groq (network or timeout). Please try again."
    return "The AI service is temporarily unavailable. Please try again shortly."


OFFLINE_REPLY = (
    "Groq is not configured, so this is an offline answer. Framework: define the role, the objective, the context, "
    "the constraints and the output format. Then delete every word that does not change the result."
)


def stream_reply(session: Session, client, messages: List[dict], system: str = COACH_SYSTEM,
                 max_tokens: int = 1400, configured_model: Optional[str] = None) -> Iterator[str]:
    """Yield text chunks. Falls back across models and never raises to the caller."""
    if client is None:
        yield OFFLINE_REPLY
        return
    if session.ai_calls >= session.settings.max_ai_calls:
        yield "Session AI usage limit reached."
        return
    session.ai_calls += 1
    payload = [{"role": "system", "content": system}] + [
        {"role": m["role"], "content": m["content"][:MAX_INPUT_CHARS]} for m in messages[-12:]
    ]
    last_error: Optional[Exception] = None
    for model in model_candidates(client, configured_model):
        kwargs = dict(model=model, messages=payload, temperature=0.35, max_tokens=max_tokens, stream=True)
        if "gpt-oss" in model:
            kwargs["reasoning_effort"] = "low"
        got_text = False
        try:
            for chunk in client.chat.completions.create(**kwargs):
                if not chunk.choices:
                    continue
                piece = chunk.choices[0].delta.content
                if piece:
                    got_text = True
                    yield piece
            if got_text:
                session.active_model = model
                return
        except Exception as err:  # noqa: BLE001
            last_error = err
            if got_text:
                yield "\n\n(connection interrupted - please ask again)"
                return
            code = getattr(err, "status_code", None)
            if code in (400, 404, 413, 429) or "model" in str(err).lower():
                continue  # try the next model
            break
    yield friendly_error(last_error) if last_error else "The AI returned an empty response."


# ─────────────────────────────────────────────────────────────────────────────
# 3. Scoring engine (deterministic)
# ─────────────────────────────────────────────────────────────────────────────
def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def estimate_tokens(text: str) -> int:
    """Rough estimate (about 4 characters per token). Never present as API-reported usage."""
    return max(1, round(len(text) / 4)) if text.strip() else 0


def compare_text(expected: str, actual: str) -> dict:
    """Alignment-based accuracy that handles insertions, deletions and substitutions."""
    sm = difflib.SequenceMatcher(a=expected, b=actual, autojunk=False)
    correct = sum(b.size for b in sm.get_matching_blocks())
    accuracy = (correct / len(expected) * 100) if expected else 0.0
    if actual:
        accuracy *= min(1.0, len(expected) / len(actual))  # extra characters are penalised
    else:
        accuracy = 0.0
    missing, extra, subs = [], [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "delete":
            missing.append(expected[i1:i2])
        elif tag == "insert":
            extra.append(actual[j1:j2])
        elif tag == "replace":
            subs.append({"expected": expected[i1:i2], "entered": actual[j1:j2]})
    return {"correct": correct, "accuracy": round(max(0.0, min(100.0, accuracy)), 2),
            "missing": "".join(missing)[:120], "extra": "".join(extra)[:120], "substitutions": subs[:10]}


def assess_prompt(text: str):
    """Heuristic prompt-quality review. Returns (clarity, economy, dimensions, maturity, label, issues)."""
    low, n = text.lower(), count_words(text)
    clarity = economy = 100
    issues: List[str] = []
    if n < 8:
        clarity -= 20
        issues.append("Add context so the prompt is self-contained.")
    if len(re.split(r"[.!?]+", text.strip())) < 2 and n > 35:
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
        "Structure": 15 if (":" in text or "\n" in text or re.search(r"[<\[{]", text)) else 6,
        "Output specification": 10 if re.search(r"\b(table|bullet|json|format|paragraph|columns|sections|list|words)\b", low) else 3,
        "Constraints": 10 if re.search(r"\b(no more than|at least|limit|maximum|minimum|must not|do not|under|fewer|at most)\b", low) else 3,
        "Economy": 10 if 8 <= n <= 100 else 5,
    }
    maturity = min(100, sum(dims.values()))
    label = ("Expert" if maturity >= 90 else "Advanced" if maturity >= 75 else "Competent" if maturity >= 60
             else "Developing" if maturity >= 40 else "Novice")
    return max(0, clarity), max(0, economy), dims, maturity, label, issues


def evaluate_attempt(session: Session, drill: dict, typed: str, elapsed: float, inserted: int) -> dict:
    """Score one typing attempt. `inserted` is the count of characters typed (not pasted)."""
    cfg = session.settings
    typed = typed[:MAX_INPUT_CHARS]
    diff = compare_text(drill["prompt"], typed)
    elapsed = max(1.0, float(elapsed))
    wpm = round(diff["correct"] / 5 / (elapsed / 60), 1)
    speed = min(100.0, wpm / max(1, cfg.gate_wpm) * 100)
    score = round(0.6 * diff["accuracy"] + 0.4 * speed)
    verified = bool(typed) and wpm <= cfg.max_wpm_plausible and inserted >= 0.8 * len(typed)
    passed = verified and wpm >= cfg.gate_wpm and diff["accuracy"] >= cfg.gate_accuracy
    xp = 0
    if verified and diff["accuracy"] >= 50:
        xp = max(5, round(score * 0.4)) + (20 if passed else 0)
    clarity, economy, _dims, maturity, label, issues = assess_prompt(drill["prompt"])
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"), "title": drill["title"],
        "category": drill["category"], "difficulty": drill["level"], "wpm": wpm, "accuracy": diff["accuracy"],
        "score": score, "clarity": clarity, "economy": economy, "maturity": maturity, "maturity_level": label,
        "elapsed": round(elapsed, 1), "xp": xp, "passed": passed, "verified": verified, "diff": diff, "issues": issues,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Maturity gate, XP and levels
# ─────────────────────────────────────────────────────────────────────────────
def maturity_streak(history: Iterable[dict]) -> int:
    """Consecutive qualifying attempts counted back from the latest. One failure resets it to zero."""
    streak = 0
    for item in reversed(list(history)):
        if not item.get("passed"):
            break
        streak += 1
    return streak


def total_xp(session: Session) -> int:
    return int(sum(h.get("xp", 0) for h in session.history) + session.bonus_xp)


def level_for(xp: int) -> int:
    return 1 + xp // XP_PER_LEVEL


def gate_cleared(session: Session) -> bool:
    return maturity_streak(session.history) >= session.settings.gate_streak


# ─────────────────────────────────────────────────────────────────────────────
# 5. Adaptive curriculum: three candidate branches, scored and pruned
# ─────────────────────────────────────────────────────────────────────────────
DRILLS: List[dict] = [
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
BRANCHES: Dict[str, List[str]] = {
    "A - Syntax & Delimiter Precision": ["Syntax & Delimiters", "Output Formatting"],
    "B - Compression & Token Optimization": ["Compression & Token Trimming"],
    "C - Cadence & Production Prompting": ["Production Prompting", "Context Engineering"],
}


def suggest_drill(history: List[dict], current_id: Optional[str] = None) -> dict:
    """Score three candidate branches, select the best, and record the pruned ones.

    score = 50 x weakness + 30 x novelty + 20 x level-fit
      weakness  : (100 - average score in the branch's categories) / 100; unpracticed categories count as 40
      novelty   : 1 if the category was not among the last three attempts, else 0
      level-fit : 1 if the drill matches the target level, else 0.5
    Target level steps up after an average of 85+ over the last five attempts and down below 60.
    """
    target = "Beginner"
    if history:
        last_level = history[-1].get("difficulty", "Beginner")
        i = LEVELS.index(last_level) if last_level in LEVELS else 0
        recent = history[-5:]
        avg = sum(h["score"] for h in recent) / len(recent)
        i = min(2, i + 1) if avg >= 85 else max(0, i - 1) if avg < 60 else i
        target = LEVELS[i]
    recent_cats = {h["category"] for h in history[-3:]}
    cat_scores: Dict[str, List[float]] = {}
    for h in history:
        cat_scores.setdefault(h["category"], []).append(h["score"])
    cat_avg = {c: sum(v) / len(v) for c, v in cat_scores.items()}
    candidates = []
    for name, cats in BRANCHES.items():
        pool = [d for d in DRILLS if d["category"] in cats]
        pool.sort(key=lambda d: abs(LEVELS.index(d["level"]) - LEVELS.index(target)))
        pick = next((d for d in pool if d["id"] != current_id), pool[0])
        weakness = (100 - min(cat_avg.get(c, 40) for c in cats)) / 100
        novelty = 0.0 if pick["category"] in recent_cats else 1.0
        fit = 1.0 if pick["level"] == target else 0.5
        points = round(50 * weakness + 30 * novelty + 20 * fit, 1)
        candidates.append({"branch": name, "drill": pick, "score": points,
                           "rationale": f"weakness {weakness:.2f}, novelty {novelty:.0f}, level fit {fit:.1f}"})
    candidates.sort(key=lambda c: c["score"], reverse=True)
    return {"target_level": target, "selected": candidates[0], "pruned": candidates[1:]}


# ─────────────────────────────────────────────────────────────────────────────
# 6. End-to-end workflow: attempt -> score -> gate -> XP -> next drill
# ─────────────────────────────────────────────────────────────────────────────
def run_attempt(session: Session, drill: dict, typed: str, elapsed: float, inserted: int) -> dict:
    """The full learning loop for one attempt. Returns a summary the UI can render."""
    result = evaluate_attempt(session, drill, typed, elapsed, inserted)
    session.history.append(result)
    streak = maturity_streak(session.history)
    nxt = suggest_drill(session.history, current_id=drill["id"])
    return {
        "result": result,
        "streak": min(streak, session.settings.gate_streak),
        "gate_cleared": gate_cleared(session),
        "total_xp": total_xp(session),
        "level": level_for(total_xp(session)),
        "next_drill": nxt["selected"]["drill"],
        "next_reason": nxt["selected"]["rationale"],
        "pruned": [(p["branch"], p["score"]) for p in nxt["pruned"]],
    }


def coach_feedback_prompt(result: dict) -> List[dict]:
    """Build a coaching request from a scored attempt (send through stream_reply)."""
    text = (f"I just finished the drill '{result['title']}' ({result['category']}, {result['difficulty']}). "
            f"WPM {result['wpm']}, accuracy {result['accuracy']}%, score {result['score']}. "
            f"Missing characters: {result['diff']['missing'] or 'none'}. Extra: {result['diff']['extra'] or 'none'}. "
            "Give me three concrete tips to improve before my next attempt.")
    return [{"role": "user", "content": text}]


# ─────────────────────────────────────────────────────────────────────────────
# Self-test (no network, no API key)
# ─────────────────────────────────────────────────────────────────────────────
def _selftest() -> int:
    import types

    class Err(Exception):
        def __init__(self, code: int, msg: str):
            super().__init__(msg)
            self.status_code = code

    def chunk(text):
        return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=types.SimpleNamespace(content=text))])

    def fake(ids: List[str], behaviour: Callable[[str], object]):
        c = types.SimpleNamespace(tried=[])

        def create(**kw):
            c.tried.append(kw["model"])
            b = behaviour(kw["model"])
            if isinstance(b, Exception):
                raise b
            return iter([chunk(x) for x in b])

        c.models = types.SimpleNamespace(list=lambda: types.SimpleNamespace(data=[types.SimpleNamespace(id=i) for i in ids]))
        c.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
        return c

    failures: List[str] = []

    def check(cond: bool, label: str) -> None:
        print(("PASS " if cond else "FAIL ") + label)
        if not cond:
            failures.append(label)

    # model fallback: retired configured model is skipped
    s = Session()
    c = fake(["openai/gpt-oss-120b", "openai/gpt-oss-20b", "whisper-large-v3"], lambda m: ["Hi ", "there"])
    out = "".join(stream_reply(s, c, [{"role": "user", "content": "hi"}], configured_model="llama-3.3-70b-versatile"))
    check(out == "Hi there" and c.tried == ["openai/gpt-oss-120b"], "retired configured model is skipped")
    # 404 on first model -> next model
    s = Session()
    c = fake(["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
             lambda m: Err(404, "model does not exist") if m == "openai/gpt-oss-120b" else ["ok"])
    out = "".join(stream_reply(s, c, [{"role": "user", "content": "hi"}]))
    check(out == "ok" and s.active_model == "openai/gpt-oss-20b", "404 falls back to the next model")
    # rate limit / bad key / offline / cap
    s = Session()
    c = fake(["openai/gpt-oss-120b"], lambda m: Err(429, "rate limit"))
    check("rate-limiting" in "".join(stream_reply(s, c, [{"role": "user", "content": "x"}])), "rate limit gives a friendly message")
    c = fake(["openai/gpt-oss-120b"], lambda m: Err(401, "Invalid API Key"))
    check("rejected the API key" in "".join(stream_reply(Session(), c, [{"role": "user", "content": "x"}])), "bad key gives a friendly message")
    check("not configured" in "".join(stream_reply(Session(), None, [{"role": "user", "content": "x"}])), "offline fallback works")
    capped = Session()
    capped.ai_calls = capped.settings.max_ai_calls
    check("limit" in "".join(stream_reply(capped, c, [{"role": "user", "content": "x"}])), "usage cap enforced")

    # scoring
    s = Session()
    d = DRILLS[0]
    perfect = evaluate_attempt(s, d, d["prompt"], 20, len(d["prompt"]))
    check(perfect["accuracy"] == 100.0 and perfect["passed"] and perfect["xp"] > 0, "perfect typing passes the gate and earns XP")
    check(not evaluate_attempt(s, d, d["prompt"], 3, 0)["verified"], "pasted text is unverified")
    check(evaluate_attempt(s, d, "", 5, 0)["xp"] == 0, "empty submission earns no XP")
    check(evaluate_attempt(s, d, d["prompt"] + "x" * 300, 20, 475)["accuracy"] < 50, "key spamming is penalised")
    check(not evaluate_attempt(s, d, d["prompt"], 120, len(d["prompt"]))["passed"], "slow typing does not pass")

    # maturity streak resets on a failure
    hist = [{"passed": p} for p in (True, True, False, True, True)]
    check(maturity_streak(hist) == 2, "streak counts back from latest and resets on failure")

    # adaptive curriculum
    check(suggest_drill([])["selected"]["drill"]["level"] == "Beginner", "new learners start at Beginner")
    check(len(suggest_drill([])["pruned"]) == 2, "three branches evaluated, two pruned")

    # full loop
    s = Session()
    summary = None
    for _ in range(3):
        summary = run_attempt(s, d, d["prompt"], 20, len(d["prompt"]))
    check(summary and summary["gate_cleared"] and summary["streak"] == 3, "three qualifying drills clear the maturity gate")
    print("\nALL TESTS PASSED" if not failures else f"\n{len(failures)} FAILED")
    return 1 if failures else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print(__doc__)

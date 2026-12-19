from __future__ import annotations

import csv
import io
import json
import os
import re
import time
import difflib
from datetime import datetime, date, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

try:
    from groq import Groq
except ImportError:
    Groq = None

load_dotenv()

APP_TITLE = "Key Note AI"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🗝️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1450px; }
    [data-testid="stMetric"] {
        background: rgba(120, 130, 150, 0.08);
        border: 1px solid rgba(120, 130, 150, 0.18);
        padding: 14px 16px; border-radius: 14px;
    }
    .hero {
        padding: 1.35rem 1.5rem; border-radius: 18px;
        background: linear-gradient(115deg, rgba(75, 91, 220, .16), rgba(0, 180, 160, .10));
        border: 1px solid rgba(120, 130, 150, .22); margin-bottom: 1rem;
    }
    .muted { color: #8a91a1; font-size: .92rem; }
    .pill {
        display: inline-block; border-radius: 999px; padding: .22rem .65rem;
        background: rgba(75, 91, 220, .13); font-size: .82rem; margin-right: .3rem;
    }
    div.stButton > button { border-radius: 10px; }
    @media (max-width: 700px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        h1 { font-size: 1.8rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults = {
        "history": [],
        "coach_messages": [],
        "active_drill": None,
        "started_at": None,
        "timer_running": False,
        "last_result": None,
        "practice_period": "Daily",
        "username": "Learner",
        "selected_page": "Dashboard",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


DRILLS = [
    {
        "category": "Syntax & Delimiters",
        "level": "Beginner",
        "title": "Structured instruction",
        "prompt": 'Act as a writing assistant. Rewrite the paragraph for a general audience. Preserve all key facts, use a friendly tone, and return exactly three bullet points.',
        "goal": "Reproduce the prompt accurately, preserving delimiters, punctuation, and output constraints.",
    },
    {
        "category": "Compression & Token Trimming",
        "level": "Intermediate",
        "title": "Remove unnecessary wording",
        "prompt": "Summarize the supplied report for a busy executive. Keep the five most important findings, include material risks, avoid repetition, and use concise bullet points.",
        "goal": "Preserve every essential requirement while removing redundant language.",
    },
    {
        "category": "Production Prompting",
        "level": "Advanced",
        "title": "Build a production-ready request",
        "prompt": "You are a senior data analyst. Analyze the provided dataset, identify three evidence-backed trends, explain relevant limitations, and return an executive summary followed by a table with columns for finding, evidence, and implication. Do not invent missing data.",
        "goal": "Maintain role, context, task, constraints, and an explicit output schema.",
    },
    {
        "category": "Context Engineering",
        "level": "Intermediate",
        "title": "Define useful context",
        "prompt": "You are helping a first-time founder prepare a launch plan. Assume a limited budget and a four-week timeline. Ask for missing critical information before making assumptions. Return a prioritized action plan with owners, deadlines, and success measures.",
        "goal": "Preserve context, assumptions, missing-information handling, and measurable outputs.",
    },
    {
        "category": "Output Formatting",
        "level": "Beginner",
        "title": "Specify the output",
        "prompt": "Compare the two options using a table with columns for cost, benefits, risks, and best-fit user. End with one recommendation and explain the deciding factor in no more than two sentences.",
        "goal": "Reproduce the exact output requirements and constraints.",
    },
]


def groq_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except Exception:
        return None


def get_groq_client():
    key = groq_api_key()
    if not key or Groq is None:
        return None
    try:
        return Groq(api_key=key, timeout=30.0, max_retries=1)
    except Exception:
        return None


def estimate_tokens(text: str) -> int:
    # A rough estimate only; this is not provider-reported token usage.
    return max(1, round(len(text) / 4)) if text.strip() else 0


def count_words(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def sentence_count(text: str) -> int:
    return len([s for s in re.split(r"[.!?]+", text) if s.strip()])


def alignment_diagnostics(expected: str, actual: str) -> dict[str, Any]:
    matcher = difflib.SequenceMatcher(a=expected, b=actual, autojunk=False)
    correct = sum(block.size for block in matcher.get_matching_blocks())
    expected_len = len(expected)
    actual_len = len(actual)
    accuracy = (correct / expected_len * 100) if expected_len else (100.0 if not actual else 0.0)

    missing, extra, substitutions = [], [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "delete":
            missing.append(expected[i1:i2])
        elif tag == "insert":
            extra.append(actual[j1:j2])
        elif tag == "replace":
            substitutions.append({"expected": expected[i1:i2], "entered": actual[j1:j2]})

    return {
        "accuracy": round(min(100.0, accuracy), 2),
        "correct_characters": correct,
        "expected_characters": expected_len,
        "entered_characters": actual_len,
        "missing": "".join(missing)[:160],
        "extra": "".join(extra)[:160],
        "substitutions": substitutions[:12],
    }


def calculate_clarity_economy(text: str) -> tuple[int, int, list[str]]:
    words = count_words(text)
    sentences = sentence_count(text)
    lower = text.lower()
    issues: list[str] = []
    clarity = 100
    economy = 100

    if words < 8:
        clarity -= 20
        issues.append("The prompt may need more context or specific instructions.")
    if sentences == 0:
        clarity -= 25
        issues.append("Add a clear, complete instruction.")
    if words > 0 and sentences > 0 and words / sentences > 35:
        clarity -= 12
        issues.append("Some sentences may be too long; split complex instructions.")
    if re.search(r"\b(thing|stuff|something|etc)\b", lower):
        clarity -= 8
        issues.append("Replace vague wording with specific requirements.")
    if re.search(r"\b(please kindly|in order to|due to the fact that)\b", lower):
        economy -= 10
        issues.append("Remove wordy phrases where a shorter equivalent works.")
    repeated = re.findall(r"\b(\w+)(?:\s+\1\b)+", lower)
    if repeated:
        economy -= 12
        issues.append("Remove repeated words.")
    if words > 120:
        economy -= 10
        issues.append("Check whether every sentence contributes a necessary requirement.")
    if not re.search(r"\b(return|provide|create|write|summarize|analyze|generate|explain|compare|list|produce)\b", lower):
        clarity -= 10
        issues.append("Use a clear action verb to define the task.")
    if not re.search(r"\b(format|table|bullet|json|paragraph|list|columns|sections)\b", lower):
        issues.append("Consider specifying the desired output format when relevant.")

    return max(0, min(100, clarity)), max(0, min(100, economy)), issues


def prompt_maturity(text: str) -> dict[str, Any]:
    lower = text.lower()
    dimensions = {
        "Objective clarity": 20 if re.search(r"\b(create|write|analyze|summarize|explain|compare|generate|design|build|review)\b", lower) else 7,
        "Context completeness": 15 if re.search(r"\b(for|audience|context|assume|background|given|provided)\b", lower) else 5,
        "Instruction precision": 20 if re.search(r"\b(must|exactly|include|exclude|preserve|avoid|ensure|only)\b", lower) else 8,
        "Structural organization": 15 if (":" in text or "\n" in text or re.search(r"\b(first|then|finally|steps)\b", lower)) else 6,
        "Output specification": 10 if re.search(r"\b(table|bullet|json|format|paragraph|columns|sections)\b", lower) else 3,
        "Constraint definition": 10 if re.search(r"\b(no more than|at least|limit|maximum|minimum|must not|do not)\b", lower) else 3,
        "Economy": 10 if 8 <= count_words(text) <= 100 else (6 if count_words(text) <= 150 else 2),
    }
    score = round(sum(dimensions.values()))
    if score >= 90:
        level = "Expert"
    elif score >= 75:
        level = "Advanced"
    elif score >= 60:
        level = "Competent"
    elif score >= 40:
        level = "Developing"
    else:
        level = "Novice"
    return {"score": min(100, score), "level": level, "dimensions": dimensions}


def score_drill_candidates() -> dict[str, Any]:
    # Transparent, deterministic candidate scoring; no hidden reasoning is exposed.
    weak_categories = []
    recent = st.session_state.history[-5:]
    if recent:
        avg_accuracy = sum(x["accuracy"] for x in recent) / len(recent)
        avg_clarity = sum(x["clarity"] for x in recent) / len(recent)
        if avg_accuracy < 96:
            weak_categories.append("Syntax & Delimiters")
        if avg_clarity < 85:
            weak_categories.append("Production Prompting")
    candidates = []
    for index, drill in enumerate(DRILLS[:3]):
        score = 70 + (10 if drill["category"] in weak_categories else 0)
        score += (5 if not recent else 0)
        score += (index * 2)
        candidates.append({"drill": drill, "score": score})
    ranked = sorted(candidates, key=lambda x: x["score"], reverse=True)
    return {
        "selected_drill": ranked[0]["drill"],
        "pruned_branches": [
            {"category": item["drill"]["category"], "score": item["score"]}
            for item in ranked[1:]
        ],
        "candidate_scores": [
            {"category": item["drill"]["category"], "score": item["score"]}
            for item in ranked
        ],
    }


def evaluate_attempt(expected: str, actual: str, elapsed_seconds: float) -> dict[str, Any]:
    diagnostics = alignment_diagnostics(expected, actual)
    minutes = max(elapsed_seconds / 60, 1 / 60)
    wpm = round(diagnostics["correct_characters"] / 5 / minutes, 1)
    clarity, economy, issues = calculate_clarity_economy(actual)
    maturity = prompt_maturity(actual)
    combined_quality = round((clarity * 0.45) + (economy * 0.35) + (maturity["score"] * 0.20))
    passed = (
        wpm >= 55
        and diagnostics["accuracy"] >= 96
        and combined_quality >= 85
    )
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "category": st.session_state.active_drill["category"] if st.session_state.active_drill else "Practice",
        "title": st.session_state.active_drill["title"] if st.session_state.active_drill else "Practice",
        "wpm": wpm,
        "accuracy": diagnostics["accuracy"],
        "clarity": clarity,
        "economy": economy,
        "quality": combined_quality,
        "maturity": maturity["score"],
        "maturity_level": maturity["level"],
        "tokens_estimated": estimate_tokens(actual),
        "elapsed_seconds": round(elapsed_seconds, 1),
        "passed_gate": passed,
        "diagnostics": diagnostics,
        "issues": issues,
    }


def ask_groq(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    client = get_groq_client()
    if client is None:
        raise RuntimeError("Groq is not configured. Add GROQ_API_KEY in Streamlit Secrets or your environment.")
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=1400,
    )
    return response.choices[0].message.content or "The AI returned an empty response."


def coach_reply(user_message: str, prompt_context: str = "") -> tuple[str, bool]:
    system = (
        "You are Key Note AI Coach, an expert prompt-engineering instructor. "
        "Give specific, constructive, concise feedback. Distinguish necessary context from verbosity. "
        "Never claim exact token savings unless measured. When improving a prompt, preserve its intent. "
        "Use headings: Assessment, Improvements, Better prompt, Why it is better, Next exercise."
    )
    user = f"Prompt being discussed:\n{prompt_context or '(none supplied)'}\n\nLearner request:\n{user_message}"
    try:
        return ask_groq(system, user), True
    except Exception as exc:
        fallback = (
            "### Offline coach feedback\n"
            "Groq is currently unavailable, so here is a basic local review.\n\n"
            "1. State the exact task with an action verb.\n"
            "2. Add the audience and relevant context.\n"
            "3. Specify constraints and the required output format.\n"
            "4. Remove repeated or vague wording.\n\n"
            f"Your message contains approximately **{count_words(user_message)} words** "
            f"and **{estimate_tokens(user_message)} estimated tokens**. "
            "These token figures are estimates, not API usage.\n\n"
            f"Connection detail: {str(exc)[:220]}"
        )
        return fallback, False


def save_result(result: dict[str, Any]) -> None:
    st.session_state.history.append(result)
    st.session_state.last_result = result
    # Keep the in-session history bounded.
    st.session_state.history = st.session_state.history[-500:]


def load_drill(drill: dict[str, Any]) -> None:
    st.session_state.active_drill = drill
    st.session_state.started_at = None
    st.session_state.timer_running = False
    st.session_state.practice_text = ""


def render_header():
    st.markdown(
        f"""
        <div class="hero">
          <div class="pill">AI-powered learning studio</div>
          <h1 style="margin:.55rem 0 .25rem 0;">🗝️ {APP_TITLE}</h1>
          <div class="muted">Master the craft of clear, concise, high-performance prompts.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard():
    render_header()
    history = st.session_state.history
    if history:
        df = pd.DataFrame(history)
        avg_wpm = round(df["wpm"].mean(), 1)
        avg_accuracy = round(df["accuracy"].mean(), 1)
        avg_quality = round(df["quality"].mean(), 1)
        completed = len(df)
    else:
        avg_wpm = avg_accuracy = avg_quality = 0
        completed = 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average WPM", avg_wpm)
    c2.metric("Accuracy", f"{avg_accuracy}%")
    c3.metric("Prompt quality", f"{avg_quality}/100")
    c4.metric("Drills completed", completed)

    st.subheader("Your learning workspace")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("#### Recommended next step")
        recommendation = score_drill_candidates()
        selected = recommendation["selected_drill"]
        st.info(f"**{selected['title']}** · {selected['category']} · {selected['level']}\n\n{selected['goal']}")
        if st.button("Load suggested drill", type="primary", use_container_width=True):
            load_drill(selected)
            st.session_state.selected_page = "Practice Arena"
            st.rerun()
        with st.expander("How the recommendation was selected"):
            st.write("Candidate scores")
            st.dataframe(pd.DataFrame(recommendation["candidate_scores"]), hide_index=True, use_container_width=True)
            st.write("Pruned alternatives")
            st.dataframe(pd.DataFrame(recommendation["pruned_branches"]), hide_index=True, use_container_width=True)
    with right:
        st.markdown("#### Practice schedule")
        st.session_state.practice_period = st.selectbox(
            "Choose your learning rhythm",
            ["Daily", "Weekly", "Monthly"],
            index=["Daily", "Weekly", "Monthly"].index(st.session_state.practice_period),
        )
        targets = {"Daily": "10–15 minutes", "Weekly": "5 focused sessions", "Monthly": "Track your skill progression"}
        st.success(f"**{st.session_state.practice_period} focus:** {targets[st.session_state.practice_period]}")
        st.caption("Build consistency with short, deliberate practice sessions.")

    if history:
        st.markdown("#### Recent performance")
        recent_df = pd.DataFrame(history[-10:])
        st.dataframe(
            recent_df[["timestamp", "category", "wpm", "accuracy", "quality", "passed_gate"]].iloc[::-1],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Your dashboard will populate after your first completed practice drill.")


def render_practice():
    st.title("⌨️ Practice Arena")
    st.caption("Reproduce the target prompt accurately. Start the timer, type, and submit for feedback.")
    if not st.session_state.active_drill:
        st.info("Choose a drill below or load the recommended drill from your dashboard.")
        cols = st.columns(2)
        for i, drill in enumerate(DRILLS):
            with cols[i % 2]:
                with st.container(border=True):
                    st.markdown(f"**{drill['title']}**")
                    st.caption(f"{drill['category']} · {drill['level']}")
                    st.write(drill["goal"])
                    if st.button("Load drill", key=f"load_{i}", use_container_width=True):
                        load_drill(drill)
                        st.rerun()
        return

    drill = st.session_state.active_drill
    st.markdown(f"### {drill['title']}")
    st.caption(f"{drill['category']} · {drill['level']}")
    st.markdown("**Target prompt**")
    st.code(drill["prompt"], language="text")
    st.caption(drill["goal"])

    timer_col, status_col, reset_col = st.columns([1, 1, 1])
    if st.session_state.started_at is None:
        if timer_col.button("▶ Start timer", type="primary", use_container_width=True):
            st.session_state.started_at = time.time()
            st.session_state.timer_running = True
            st.rerun()
    else:
        elapsed = time.time() - st.session_state.started_at
        timer_col.metric("Elapsed time", f"{int(elapsed // 60):02d}:{int(elapsed % 60):02d}")
        status_col.caption("Timer started. Submit when ready.")
    if reset_col.button("Reset drill", use_container_width=True):
        load_drill(drill)
        st.rerun()

    user_text = st.text_area(
        "Your prompt",
        key="practice_text",
        height=190,
        placeholder="Type the target prompt here...",
        disabled=st.session_state.started_at is None,
    )
    if st.button("Submit & evaluate", type="primary", disabled=st.session_state.started_at is None):
        elapsed = max(1.0, time.time() - st.session_state.started_at)
        result = evaluate_attempt(drill["prompt"], user_text, elapsed)
        save_result(result)
        st.session_state.started_at = None
        st.session_state.timer_running = False
        st.rerun()

    if st.session_state.last_result:
        result = st.session_state.last_result
        st.divider()
        st.subheader("Latest attempt results")
        a, b, c, d = st.columns(4)
        a.metric("WPM", result["wpm"])
        b.metric("Accuracy", f"{result['accuracy']}%")
        c.metric("Clarity", f"{result['clarity']}/100")
        d.metric("Economy", f"{result['economy']}/100")
        st.metric("Prompt quality", f"{result['quality']}/100", result["maturity_level"])
        diag = result["diagnostics"]
        with st.expander("See struggle diagnostics", expanded=True):
            st.write(f"Correct characters: {diag['correct_characters']} / {diag['expected_characters']}")
            if diag["missing"]:
                st.write("**Missing characters:**", repr(diag["missing"]))
            if diag["extra"]:
                st.write("**Extra characters:**", repr(diag["extra"]))
            if diag["substitutions"]:
                st.write("**Substitutions:**")
                st.dataframe(pd.DataFrame(diag["substitutions"]), hide_index=True, use_container_width=True)
            if result["issues"]:
                st.write("**Improvement suggestions:**")
                for issue in result["issues"]:
                    st.write(f"- {issue}")
            else:
                st.success("No major heuristic clarity/economy issues detected.")
        if result["passed_gate"]:
            st.success("Maturity gate passed for this drill (all default thresholds met).")
        else:
            st.warning("Maturity gate not passed. Target: 55 WPM, 96% accuracy, and 85+ combined quality.")
        st.caption("WPM and accuracy measure reproduction speed and fidelity. Prompt quality uses local heuristics, not an expert semantic judgment.")


def render_coach():
    st.title("🤖 AI Coach")
    st.caption("Get personalized prompt feedback powered by Groq. Without an API key, a basic offline coach remains available.")
    prompt_context = st.text_area("Prompt to review (optional)", height=130, key="coach_prompt_context")
    for message in st.session_state.coach_messages[-12:]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    user_message = st.chat_input("Ask your prompt engineering coach...")
    if user_message:
        st.session_state.coach_messages.append({"role": "user", "content": user_message})
        with st.chat_message("user"):
            st.markdown(user_message)
        with st.chat_message("assistant"):
            with st.spinner("Coach is thinking..."):
                answer, online = coach_reply(user_message, prompt_context)
            st.markdown(answer)
            st.caption("Groq-powered response" if online else "Local fallback response")
        st.session_state.coach_messages.append({"role": "assistant", "content": answer})


def render_assessment():
    st.title("🧠 Prompt Skill Assessment")
    st.write("Paste a prompt to receive a quick local structural assessment. Use the AI Coach for deeper semantic feedback.")
    text = st.text_area("Your prompt", height=200, key="assessment_text", placeholder="Paste your prompt here...")
    if st.button("Assess prompt", type="primary"):
        if not text.strip():
            st.warning("Enter a prompt before assessing it.")
        else:
            clarity, economy, issues = calculate_clarity_economy(text)
            maturity = prompt_maturity(text)
            c1, c2, c3 = st.columns(3)
            c1.metric("Clarity heuristic", f"{clarity}/100")
            c2.metric("Economy heuristic", f"{economy}/100")
            c3.metric("Maturity index", f"{maturity['score']}/100", maturity["level"])
            st.markdown("#### Dimension breakdown")
            dim_df = pd.DataFrame(
                [{"Dimension": k, "Score": v, "Maximum": 20 if k in ("Objective clarity", "Instruction precision") else 15 if k in ("Context completeness", "Structural organization") else 10} for k, v in maturity["dimensions"].items()]
            )
            st.dataframe(dim_df, hide_index=True, use_container_width=True)
            if issues:
                st.markdown("#### Suggested improvements")
                for issue in issues:
                    st.write(f"- {issue}")
            else:
                st.success("No obvious heuristic issues found.")


def render_analytics():
    st.title("📈 Performance Analytics")
    history = st.session_state.history
    if not history:
        st.info("Complete a drill to unlock your analytics.")
        return
    df = pd.DataFrame(history)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    period = st.selectbox("Time period", ["All time", "Last 7 days", "Last 30 days"], key="analytics_period")
    if period == "Last 7 days":
        df = df[df["timestamp"] >= pd.Timestamp.now() - pd.Timedelta(days=7)]
    elif period == "Last 30 days":
        df = df[df["timestamp"] >= pd.Timestamp.now() - pd.Timedelta(days=30)]
    if df.empty:
        st.info("No completed drills in this time period.")
        return
    metric = st.selectbox("Metric", ["wpm", "accuracy", "clarity", "economy", "quality"], format_func=lambda x: x.replace("_", " ").title())
    fig = px.line(df, x="timestamp", y=metric, color="category", markers=True, title=f"{metric.title()} over time")
    st.plotly_chart(fig, use_container_width=True)
    category_df = df.groupby("category", as_index=False)[["wpm", "accuracy", "clarity", "economy", "quality"]].mean()
    st.markdown("#### Performance by skill category")
    st.dataframe(category_df.round(1), hide_index=True, use_container_width=True)


def render_history():
    st.title("🗂️ Progress History")
    history = st.session_state.history
    if not history:
        st.info("No history yet. Complete your first drill in the Practice Arena.")
        return
    df = pd.DataFrame(history)
    display_cols = ["timestamp", "title", "category", "wpm", "accuracy", "clarity", "economy", "quality", "passed_gate"]
    st.dataframe(df[display_cols].iloc[::-1], use_container_width=True, hide_index=True)
    csv_data = df[display_cols].to_csv(index=False).encode("utf-8")
    json_data = json.dumps(history, indent=2, default=str).encode("utf-8")
    c1, c2 = st.columns(2)
    c1.download_button("Download CSV history", csv_data, "key_note_ai_history.csv", "text/csv", use_container_width=True)
    c2.download_button("Download JSON history", json_data, "key_note_ai_history.json", "application/json", use_container_width=True)


def render_settings():
    st.title("⚙️ Settings")
    st.session_state.username = st.text_input("Display name", value=st.session_state.username)
    st.write("**AI configuration**")
    st.code(f"Configured model: {DEFAULT_MODEL}")
    if groq_api_key():
        st.success("Groq API key detected.")
    else:
        st.warning("Groq API key not detected. The app still works with local heuristic features.")
    st.markdown(
        """
        Add your key to Streamlit Community Cloud under **App → Settings → Secrets**:

        ```toml
        GROQ_API_KEY = "your_groq_api_key"
        GROQ_MODEL = "llama-3.3-70b-versatile"
        ```

        Never commit your API key to GitHub.
        """
    )
    st.caption("This starter version stores practice history in the current Streamlit session. It can be exported from Progress History. For durable multi-user history, add a hosted database and authentication.")


def main():
    with st.sidebar:
        st.markdown("## 🗝️ Key Note AI")
        st.caption("Prompt engineering academy")
        pages = [
            "Dashboard",
            "Practice Arena",
            "AI Coach",
            "Skill Assessment",
            "Performance Analytics",
            "Progress History",
            "Settings",
        ]
        page = st.radio("Navigation", pages, label_visibility="collapsed")
        st.divider()
        st.caption(f"Welcome, {st.session_state.username}")
        st.caption(f"Model: {DEFAULT_MODEL}")

    if page == "Dashboard":
        render_dashboard()
    elif page == "Practice Arena":
        render_practice()
    elif page == "AI Coach":
        render_coach()
    elif page == "Skill Assessment":
        render_assessment()
    elif page == "Performance Analytics":
        render_analytics()
    elif page == "Progress History":
        render_history()
    elif page == "Settings":
        render_settings()


if __name__ == "__main__":
    main()

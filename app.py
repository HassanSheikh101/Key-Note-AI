import os, re, time, json, difflib
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
try:
    from groq import Groq
except ImportError:
    Groq = None
try:
    from supabase import create_client
except ImportError:
    create_client = None

APP = "Key Note AI"
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
st.set_page_config(page_title=APP, page_icon="🗝️", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1500px;padding-top:1.2rem}
[data-testid=stMetric]{background:rgba(120,130,150,.08);border:1px solid rgba(120,130,150,.18);padding:14px;border-radius:14px}
.hero{padding:1.4rem;border-radius:18px;background:linear-gradient(115deg,rgba(80,90,220,.2),rgba(0,180,160,.12));border:1px solid rgba(120,130,150,.2);margin-bottom:1rem}
@media(max-width:700px){.block-container{padding-left:.8rem;padding-right:.8rem}}
</style>""", unsafe_allow_html=True)

def init():
    defaults={"history":[],"chat":[],"user":None,"guest":False,"page":"Dashboard","drill":None,"started":None,"last":None,"daily_bonus":False,"bonus_xp":0}
    for k,v in defaults.items():
        if k not in st.session_state: st.session_state[k]=v
init()

DRILLS=[
{"title":"Precision punctuation","category":"Syntax & Delimiters","level":"Beginner","prompt":'Act as a writing assistant. Rewrite the paragraph for a general audience. Preserve all key facts, use a friendly tone, and return exactly three bullet points.'},
{"title":"Executive compression","category":"Compression & Token Trimming","level":"Intermediate","prompt":"Summarize the supplied report for a busy executive. Keep the five most important findings, include material risks, avoid repetition, and use concise bullet points."},
{"title":"Production prompt","category":"Production Prompting","level":"Advanced","prompt":"You are a senior data analyst. Analyze the provided dataset, identify three evidence-backed trends, explain relevant limitations, and return an executive summary followed by a table with columns for finding, evidence, and implication. Do not invent missing data."},
{"title":"Context engineering","category":"Context Engineering","level":"Intermediate","prompt":"You are helping a first-time founder prepare a launch plan. Assume a limited budget and a four-week timeline. Ask for missing critical information before making assumptions. Return a prioritized action plan with owners, deadlines, and success measures."},
{"title":"Output specification","category":"Output Formatting","level":"Beginner","prompt":"Compare the two options using a table with columns for cost, benefits, risks, and best-fit user. End with one recommendation and explain the deciding factor in no more than two sentences."}
]

def secret(k):
    v=os.getenv(k)
    if v:return v
    try:return st.secrets.get(k)
    except Exception:return None

@st.cache_resource
def supabase_client():
    url,key=secret("SUPABASE_URL"),secret("SUPABASE_ANON_KEY")
    if not url or not key or create_client is None:return None
    try:return create_client(url,key)
    except Exception:return None

def groq_client():
    key=secret("GROQ_API_KEY")
    if not key or Groq is None:return None
    try:return Groq(api_key=key,timeout=30,max_retries=1)
    except Exception:return None

def username():
    u=st.session_state.user
    return (u.get("username") or u.get("email","Learner").split("@")[0]) if u else "Guest learner"

def uid():
    return st.session_state.user.get("id") if st.session_state.user else None

def words(t):return len(re.findall(r"\b[\w'-]+\b",t))
def tokens(t):return max(1,round(len(t)/4)) if t.strip() else 0

def assess(t):
    low=t.lower(); n=words(t); clarity=100; economy=100; issues=[]
    if n<8: clarity-=20;issues.append("Add context so the prompt is self-contained.")
    if len(re.split(r"[.!?]+",t.strip()))<2 and n>35: clarity-=10;issues.append("Split complex instructions into shorter sentences.")
    if re.search(r"\b(thing|stuff|something|etc)\b",low):clarity-=8;issues.append("Replace vague words with specific requirements.")
    if re.search(r"\b(please kindly|in order to|due to the fact that)\b",low):economy-=10;issues.append("Replace wordy phrases with concise alternatives.")
    if re.search(r"\b(\w+)(?:\s+\1\b)+",low):economy-=12;issues.append("Remove repeated words.")
    if n>120:economy-=10;issues.append("Review the prompt for unnecessary detail.")
    dims={
    "Objective clarity":20 if re.search(r"\b(create|write|analyze|summarize|explain|compare|generate|design|build|review)\b",low) else 7,
    "Context completeness":15 if re.search(r"\b(for|audience|context|assume|background|provided|given)\b",low) else 5,
    "Instruction precision":20 if re.search(r"\b(must|exactly|include|exclude|preserve|avoid|ensure|only)\b",low) else 8,
    "Structure":15 if ":" in t or "\n" in t else 6,
    "Output specification":10 if re.search(r"\b(table|bullet|json|format|paragraph|columns|sections|list)\b",low) else 3,
    "Constraints":10 if re.search(r"\b(no more than|at least|limit|maximum|minimum|must not|do not)\b",low) else 3,
    "Economy":10 if 8<=n<=100 else 5}
    maturity=min(100,sum(dims.values()))
    level="Expert" if maturity>=90 else "Advanced" if maturity>=75 else "Competent" if maturity>=60 else "Developing" if maturity>=40 else "Novice"
    return max(0,clarity),max(0,economy),dims,maturity,level,issues

def compare(expected,actual):
    sm=difflib.SequenceMatcher(a=expected,b=actual,autojunk=False)
    correct=sum(x.size for x in sm.get_matching_blocks())
    accuracy=correct/len(expected)*100 if expected else (100 if not actual else 0)
    missing=[];extra=[];subs=[]
    for tag,a,b,c,d in sm.get_opcodes():
        if tag=="delete":missing.append(expected[a:b])
        elif tag=="insert":extra.append(actual[c:d])
        elif tag=="replace":subs.append({"Expected":expected[a:b],"Entered":actual[c:d]})
    return {"correct":correct,"accuracy":round(min(100,accuracy),2),"missing":"".join(missing)[:120],"extra":"".join(extra)[:120],"subs":subs[:10]}

def evaluate(drill,typed,elapsed):
    diff=compare(drill["prompt"],typed)
    wpm=round(diff["correct"]/5/max(elapsed/60,1/60),1)
    clarity,economy,dims,maturity,level,issues=assess(typed)
    quality=round(clarity*.45+economy*.35+maturity*.2)
    passed=wpm>=55 and diff["accuracy"]>=96 and quality>=85
    return {"timestamp":datetime.now().isoformat(timespec="seconds"),"user_id":uid(),"username":username(),"title":drill["title"],"category":drill["category"],"wpm":wpm,"accuracy":diff["accuracy"],"clarity":clarity,"economy":economy,"maturity":maturity,"quality":quality,"level":level,"xp":max(5,round(quality*.4)+(20 if passed else 0)),"passed":passed,"diff":diff,"issues":issues}

def publish_score(r):
    sb=supabase_client()
    if not sb or not uid():return False,"Sign in with Supabase to publish scores to the global leaderboard."
    try:
        old=sb.table("leaderboard").select("*").eq("user_id",uid()).limit(1).execute().data
        prev=old[0] if old else {}; count=int(prev.get("drills_completed",0)); avg=float(prev.get("average_score",0))
        payload={"user_id":uid(),"username":username(),"total_xp":int(prev.get("total_xp",0))+r["xp"],"best_score":max(float(prev.get("best_score",0)),r["quality"]),"average_score":round((avg*count+r["quality"])/(count+1),2),"drills_completed":count+1,"updated_at":datetime.now().isoformat()}
        sb.table("leaderboard").upsert(payload,on_conflict="user_id").execute()
        return True,"Score published to the global leaderboard."
    except Exception as e:return False,f"Could not update leaderboard: {str(e)[:140]}"

def leaderboard():
    sb=supabase_client()
    if not sb:return []
    try:return sb.table("leaderboard").select("user_id,username,total_xp,best_score,average_score,drills_completed").order("best_score",desc=True).limit(20).execute().data or []
    except Exception:return []

def auth_screen():
    st.markdown('<div class="hero"><h1>🗝️ Welcome to Key Note AI</h1><p>Practice smarter. Write sharper prompts. Level up your AI skills.</p></div>',unsafe_allow_html=True)
    if not supabase_client():st.warning("Sign-in and global rankings require Supabase configuration. You can continue as a guest.")
    a,b=st.columns(2)
    with a:
        st.subheader("Your prompt engineering academy")
        st.write("Earn XP, complete daily challenges, track your skills, and compete with learners around the world.")
        st.markdown("🎯 Personal analytics  \n🏆 Global leaderboard  \n⚡ Daily missions  \n🤖 Groq AI coach")
    with b:
        mode=st.radio("Account",["Sign in","Create account"],horizontal=True)
        email=st.text_input("Email")
        password=st.text_input("Password",type="password")
        display=st.text_input("Display name") if mode=="Create account" else ""
        if st.button(mode,type="primary",use_container_width=True):
            sb=supabase_client()
            if not sb:st.error("Add SUPABASE_URL and SUPABASE_ANON_KEY to Streamlit Secrets.")
            elif not email.strip() or len(password)<6:st.error("Enter a valid email and password (at least 6 characters).")
            else:
                try:
                    res=sb.auth.sign_up({"email":email.strip(),"password":password}) if mode=="Create account" else sb.auth.sign_in_with_password({"email":email.strip(),"password":password})
                    u=res.user
                    if mode == "Create account" and getattr(res, "session", None) is None:
                        st.success("Account created. Check your email to confirm it, then sign in.")
                    elif u:
                        st.session_state.user={"id":u.id,"email":u.email,"username":display.strip() or email.split("@")[0]}
                        st.rerun()
                    else:st.success("Check your email to confirm your account, then sign in.")
                except Exception as e:st.error(f"Authentication error: {str(e)[:220]}")
        if st.button("Continue as guest",use_container_width=True):
            st.session_state.guest=True;st.rerun()

def chat_call(messages):
    client=groq_client()
    if not client:return "Groq is not configured. Add GROQ_API_KEY in Streamlit Secrets. I can still suggest a framework: define role, objective, context, constraints, and output format."
    try:
        res=client.chat.completions.create(model=MODEL,messages=[{"role":"system","content":"You are Key Note AI, a friendly expert prompt engineering coach. Give clear, specific and actionable help. Preserve essential intent when rewriting prompts."}]+messages[-10:],temperature=.35,max_tokens=1000)
        return res.choices[0].message.content or "No response received."
    except Exception as e:return f"AI service temporarily unavailable: {str(e)[:160]}"

def sidebar():
    with st.sidebar:
        st.markdown("## 🗝️ Key Note AI")
        st.caption(f"Welcome, {username()}")
        pages=["Dashboard","Practice Arena","Games & Challenges","AI Coach","Skill Assessment","Analytics","History"]
        current=st.radio("Navigation",pages,index=pages.index(st.session_state.page) if st.session_state.page in pages else 0)
        st.session_state.page=current
        if st.button("Sign out" if st.session_state.user else "Exit guest session",use_container_width=True):
            if st.session_state.user:
                try:supabase_client().auth.sign_out()
                except Exception:pass
            for k in ["user","guest","history","chat","page"]:st.session_state[k]=None if k=="user" else [] if k in ("history","chat") else "Dashboard" if k=="page" else False
            st.rerun()
        st.divider()
        st.markdown("### 🤖 Chat with your coach")
        for m in st.session_state.chat[-4:]:
            st.caption(("You: " if m["role"]=="user" else "Coach: ")+m["content"][:180])
        q=st.text_area("Ask Key Note AI",key="side_question",height=75,placeholder="How can I improve this prompt?")
        if st.button("Send",key="side_send",use_container_width=True) and q.strip():
            st.session_state.chat.append({"role":"user","content":q.strip()})
            st.session_state.chat.append({"role":"assistant","content":chat_call(st.session_state.chat)})
            st.rerun()
        st.caption(f"AI model: {MODEL}")

def frame():
    if not st.session_state.history:return pd.DataFrame()
    d=pd.DataFrame(st.session_state.history);d["timestamp"]=pd.to_datetime(d["timestamp"],errors="coerce")
    return d.dropna(subset=["timestamp"])

def dashboard():
    st.markdown(f'<div class="hero"><div>WELCOME BACK, {username().upper()}</div><h1>Performance Command Center 🚀</h1><p>Track your progress, discover strengths, and beat your personal best.</p></div>',unsafe_allow_html=True)
    all_df=frame()
    if not all_df.empty:
        x,y=st.columns(2)
        period=x.selectbox("Date range",["All time","Today","Last 7 days","Last 30 days"])
        cats=["All categories"]+sorted(all_df.category.unique().tolist())
        cat=y.selectbox("Skill filter",cats)
        df=all_df.copy()
        if period=="Today":df=df[df.timestamp.dt.date==datetime.now().date()]
        elif period=="Last 7 days":df=df[df.timestamp>=pd.Timestamp.now()-pd.Timedelta(days=7)]
        elif period=="Last 30 days":df=df[df.timestamp>=pd.Timestamp.now()-pd.Timedelta(days=30)]
        if cat!="All categories":df=df[df.category==cat]
    else:df=pd.DataFrame()
    if not df.empty:
        avg=df.quality.mean();best=df.quality.max();wpm=df.wpm.mean();acc=df.accuracy.mean();xp=df.xp.sum()
    else:avg=best=wpm=acc=xp=0
    cols=st.columns(5)
    for col,label,val in zip(cols,["Average score","Top personal score","Average WPM","Accuracy","XP earned"],[f"{avg:.1f}/100",f"{best:.0f}/100",f"{wpm:.1f}",f"{acc:.1f}%",f"⚡ {xp:.0f}"]):col.metric(label,val)
    st.subheader("Your learning analytics")
    if not df.empty:
        a,b=st.columns([1.35,1])
        with a:
            st.plotly_chart(px.area(df.sort_values("timestamp"),x="timestamp",y="quality",color="category",markers=True,title="Score progression"),use_container_width=True)
        with b:
            vals=[min(100,wpm),acc,df.clarity.mean(),df.economy.mean(),df.maturity.mean()]
            fig=go.Figure(go.Scatterpolar(r=vals,theta=["WPM (scaled)","Accuracy","Clarity","Economy","Maturity"],fill="toself"))
            fig.update_layout(title="Skill profile",polar=dict(radialaxis=dict(visible=True,range=[0,100])),showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
        st.plotly_chart(px.bar(df.groupby("category",as_index=False).quality.mean(),x="category",y="quality",color="quality",title="Average quality by skill"),use_container_width=True)
    else:st.info("Complete a practice drill to unlock your personal charts.")
    st.subheader("🌍 Worldwide leaderboard")
    board=leaderboard()
    if board:
        bdf=pd.DataFrame(board);bdf.index=bdf.index+1;bdf.index.name="Rank"
        st.dataframe(bdf.rename(columns={"username":"Learner","total_xp":"XP","best_score":"Best score","average_score":"Average score","drills_completed":"Drills"})[["Learner","XP","Best score","Average score","Drills"]],use_container_width=True)
        rank=next((i+1 for i,r in enumerate(board) if r["user_id"]==uid()),None)
        if rank:st.success(f"Your global rank: #{rank}")
    else:st.info("Global rankings appear after Supabase is connected and users publish scores. No sample or invented rankings are shown.")
    a,b=st.columns(2)
    with a:
        st.markdown("### 🎯 Daily mission")
        st.write("Complete a drill with 90+ quality to unlock a 30 XP bonus.")
        if st.button("Claim daily reward",disabled=st.session_state.daily_bonus):
            if not all_df.empty and all_df.iloc[-1].quality>=90:
                st.session_state.bonus_xp+=30;st.session_state.daily_bonus=True;st.success("+30 XP earned!")
            else:st.warning("Complete a 90+ quality drill first.")
    with b:
        level=1+int((xp+st.session_state.bonus_xp)//250)
        st.metric("Learner level",level,f"{int((xp+st.session_state.bonus_xp)%250)}/250 XP to next level")
        st.progress(((xp+st.session_state.bonus_xp)%250)/250)

def practice():
    st.title("⌨️ Practice Arena")
    if not st.session_state.drill:
        st.write("Choose a challenge to begin.")
        cols=st.columns(2)
        for i,d in enumerate(DRILLS):
            with cols[i%2]:
                with st.container(border=True):
                    st.markdown(f"**{d['title']}**")
                    st.caption(f"{d['category']} · {d['level']}")
                    if st.button("Play drill",key=f"play{i}",use_container_width=True):
                        st.session_state.drill=d;st.session_state.started=None;st.session_state.practice_text="";st.rerun()
        return
    d=st.session_state.drill
    st.subheader(f"{d['title']} · {d['level']}")
    st.code(d["prompt"])
    a,b=st.columns(2)
    if st.session_state.started is None:
        if a.button("▶ Start timer",type="primary"):st.session_state.started=time.time();st.rerun()
    else:a.metric("Elapsed",f"{int(time.time()-st.session_state.started)} sec")
    if b.button("Change drill"):st.session_state.drill=None;st.session_state.started=None;st.rerun()
    typed=st.text_area("Type the target prompt",key="practice_text",height=180,disabled=st.session_state.started is None)
    if st.button("Submit & score",type="primary",disabled=st.session_state.started is None):
        result=evaluate(d,typed,max(1,time.time()-st.session_state.started))
        st.session_state.history.append(result);st.session_state.last=result
        ok,msg=publish_score(result);st.session_state.publish_msg=(ok,msg)
        st.session_state.drill=None;st.session_state.started=None;st.rerun()
    if st.session_state.last:
        r=st.session_state.last
        st.divider();st.subheader("Latest result")
        cs=st.columns(5)
        for c,l,v in zip(cs,["WPM","Accuracy","Quality","XP","Maturity"],[r["wpm"],f'{r["accuracy"]}%',r["quality"],f'+{r["xp"]}',r["level"]]):c.metric(l,v)
        if r["passed"]:st.balloons();st.success("Maturity gate passed!")
        else:st.info("Maturity target: 55 WPM, 96% accuracy, and 85+ quality.")
        with st.expander("Typing diagnostics"):
            st.write("Missing characters:",repr(r["diff"]["missing"]) if r["diff"]["missing"] else "None")
            st.write("Extra characters:",repr(r["diff"]["extra"]) if r["diff"]["extra"] else "None")
            if r["diff"]["subs"]:st.dataframe(pd.DataFrame(r["diff"]["subs"]),use_container_width=True)
            for issue in r["issues"]:st.write("• "+issue)
        ok,msg=st.session_state.get("publish_msg",(False,""))
        st.caption(msg)

def games():
    st.title("🎮 Games & Challenges")
    t1,t2,t3,t4=st.tabs(["Daily mission","Prompt makeover","60-second sprint","Achievements"])
    with t1:
        st.subheader("Daily precision mission")
        st.write("Earn 30 bonus XP by completing a drill with a quality score of 90 or higher.")
        st.metric("Bonus XP this session",st.session_state.bonus_xp)
        if st.session_state.daily_bonus:st.success("Mission reward claimed.")
        else:st.info("Complete a qualifying drill in Practice Arena.")
    with t2:
        text=st.text_area("Paste a prompt to improve",key="makeover")
        if st.button("Improve with Groq"):
            if not text.strip():st.warning("Enter a prompt.")
            else:
                c=groq_client()
                if not c:st.warning("Configure GROQ_API_KEY in Secrets.")
                else:
                    try:
                        res=c.chat.completions.create(model=MODEL,messages=[{"role":"system","content":"Rewrite the user's prompt to be clear, concise, complete, and actionable. Preserve all essential requirements. Explain key improvements."},{"role":"user","content":text}],temperature=.2,max_tokens=900)
                        st.markdown(res.choices[0].message.content)
                    except Exception as e:st.error(str(e)[:200])
    with t3:
        st.write("Start a one-minute writing sprint. This is a practice timer, not a verified score.")
        if st.button("Start / restart sprint"):st.session_state.sprint_start=time.time()
        if "sprint_start" in st.session_state:
            remain=max(0,60-int(time.time()-st.session_state.sprint_start));st.metric("Seconds remaining",remain)
            if remain==0:st.success("Time is up! Review your prompt below.")
            elif st.button("Refresh timer"):st.rerun()
        p=st.text_area("Sprint prompt",key="sprint_text")
        st.caption(f"{words(p)} words · about {tokens(p)} estimated tokens")
    with t4:
        d=frame();n=len(d);best=d.quality.max() if not d.empty else 0
        badges=[("First drill",n>=1),("Five-drill focus",n>=5),("Quality seeker",best>=90),("Accuracy ace",not d.empty and d.accuracy.max()>=99),("Speed builder",not d.empty and d.wpm.max()>=55)]
        for name,won in badges:st.write(("🏅" if won else "🔒")+f" **{name}**")

def coach():
    st.title("🤖 AI Coach")
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):st.markdown(m["content"])
    q=st.chat_input("Ask your prompt engineering coach...")
    if q:
        st.session_state.chat.append({"role":"user","content":q})
        st.session_state.chat.append({"role":"assistant","content":chat_call(st.session_state.chat)})
        st.rerun()

def assessment():
    st.title("🧠 Skill Assessment")
    p=st.text_area("Paste your prompt",height=180)
    if st.button("Assess prompt"):
        if not p.strip():st.warning("Enter a prompt.")
        else:
            c,e,d,m,l,issues=assess(p)
            a,b,x=st.columns(3);a.metric("Clarity",c);b.metric("Economy",e);x.metric("Maturity",f"{m}/100",l)
            st.bar_chart(pd.DataFrame({"Score":d}))
            for issue in issues:st.write("• "+issue)

def analytics():
    st.title("📊 Analytics")
    d=frame()
    if d.empty:st.info("Complete drills to see analytics.");return
    metric=st.selectbox("Metric",["quality","wpm","accuracy","clarity","economy","maturity"])
    period=st.selectbox("Range",["All time","7 days","30 days"])
    if period=="7 days":d=d[d.timestamp>=pd.Timestamp.now()-pd.Timedelta(days=7)]
    if period=="30 days":d=d[d.timestamp>=pd.Timestamp.now()-pd.Timedelta(days=30)]
    if d.empty:st.info("No attempts in this range.");return
    st.plotly_chart(px.line(d,x="timestamp",y=metric,color="category",markers=True,title=f"{metric.title()} over time"),use_container_width=True)
    st.dataframe(d.groupby("category")[["quality","wpm","accuracy","clarity","economy"]].mean().round(1),use_container_width=True)

def history():
    st.title("🗂️ Progress History")
    d=frame()
    if d.empty:st.info("No practice history yet.");return
    cols=["timestamp","title","category","wpm","accuracy","quality","xp","passed"]
    st.dataframe(d[cols].sort_values("timestamp",ascending=False),use_container_width=True,hide_index=True)
    st.download_button("Download CSV",d[cols].to_csv(index=False).encode(),"key_note_ai_history.csv","text/csv")
    st.download_button("Download JSON",json.dumps(st.session_state.history,indent=2).encode(),"key_note_ai_history.json","application/json")

def main():
    if not st.session_state.user and not st.session_state.guest:
        auth_screen();return
    sidebar()
    page=st.session_state.page
    {"Dashboard":dashboard,"Practice Arena":practice,"Games & Challenges":games,"AI Coach":coach,"Skill Assessment":assessment,"Analytics":analytics,"History":history}[page]()

if __name__=="__main__":main()

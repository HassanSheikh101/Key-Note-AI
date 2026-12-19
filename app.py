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

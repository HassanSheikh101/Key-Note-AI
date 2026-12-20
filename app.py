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

# app.py
import os
import json
import streamlit as st
import google.generativeai as genai
from PyPDF2 import PdfReader
from dotenv import load_dotenv

# ---------- Setup ----------
load_dotenv()  # loads GOOGLE_API_KEY from .env
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Pick the model here (use "gemini-1.5-flash" if you want faster/cheaper)
MODEL_NAME = "gemini-2.5-pro"


# ---------- Helpers ----------
def extract_text_from_pdf(uploaded_file) -> str:
    """Return all text from a PDF uploaded via Streamlit."""
    reader = PdfReader(uploaded_file)
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return "\n".join(parts).strip()


def get_gemini_response(job_desc: str, resume_text: str) -> str:
    """Call Gemini and return plain text."""
    prompt = f"""
You are an expert ATS (Applicant Tracking System).
Evaluate the resume against the job description and return JSON with this schema:
{{
  "match": "<0-100 number as a string with %>",
  "missingKeywords": ["<keyword>", "..."],
  "profileSummary": "<3-6 bullet concise summary>",
  "notes": "<short guidance to improve resume>"
}}

Only use information present in the resume. Be accurate and concise.

JOB DESCRIPTION:
{job_desc}

RESUME:
{resume_text}
"""

    model = genai.GenerativeModel(MODEL_NAME)
    response = model.generate_content(prompt)
    # response.text is already a string; return it directly
    return response.text


# ---------- UI ----------
st.set_page_config(page_title="Smart ATS", page_icon="🧠")
st.title("🧠 Smart ATS — Improve Your Resume")

jd = st.text_area("Paste the Job Description", height=220, placeholder="Paste JD here…")
uploaded_file = st.file_uploader("Upload Your Resume (PDF)", type=["pdf"])

if st.button("Submit"):
    if not jd:
        st.error("Please paste the job description.")
    elif not uploaded_file:
        st.error("Please upload your resume (PDF).")
    else:
        with st.spinner("Analyzing resume…"):
            try:
                resume_text = extract_text_from_pdf(uploaded_file)
                result = get_gemini_response(jd, resume_text)
                # Try to pretty print JSON if the model returned valid JSON,
                # otherwise just show the raw text.
                try:
                    parsed = json.loads(result)
                    st.json(parsed)
                except Exception:
                    st.write(result)
            except Exception as e:
                st.error(f"Something went wrong: {e}")

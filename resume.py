import streamlit as st
import uuid
import re

from resume_ai import ask_llm, search_context, extract_job_description
from resume_db import process_pdf, save_resume

# ---------------- SESSION ----------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# ---------------- UI ----------------
st.title("Resume AI Career Advisor")

# -------- INPUT --------
file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
job_url = st.text_input("Job URL (optional)")

job_text = ""

if st.button("Load Job"):
    if job_url and re.match(r'https?://', job_url):
        job_text = extract_job_description(job_url)
        st.success("Job loaded")
    elif job_url:
        st.error("Please enter a valid URL starting with http:// or https://")
    else:
        st.error("Please enter a Job URL")

# -------- PROCESS --------
if st.button("Process Resume") and file:
    chunks = process_pdf(file)
    save_resume(st.session_state.session_id, file.name, chunks)
    st.success("Resume saved")

# -------- CHAT --------
prompt = st.text_input("Ask something about your resume")

if st.button("Analyze") and prompt:
    context = search_context(
        prompt,
        st.session_state.session_id,
        job_text
    )

    if not context:
        st.warning("No resume data found")
    else:
        result = ask_llm(context, prompt, job_text)
        st.markdown(result)
import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="QuickBite Support Assistant", layout="centered")

st.title("QuickBite Support Ticket Assistant")
st.write("Submit a support ticket to get a suggested category and a one-sentence factual summary for human review.")

with st.sidebar:
    with st.expander("Demo & Connection Options", expanded=False):
        api_url = st.text_input("API Endpoint Base", value="http://127.0.0.1:8000")
        prompt_version = st.selectbox("Prompt Version", options=["v2", "v1"], index=0)
        simulate_bad_output = st.checkbox(
            "Trigger simulated invalid model output (502)",
            value=False,
        )

    sample_text = ""
    if os.path.exists("data/tickets.csv"):
        df = pd.read_csv("data/tickets.csv")
        sample_choice = st.selectbox(
            "Try an Example Ticket",
            options=["-- Write your own --"] + df["ticket"].tolist()[:20],
        )
        if sample_choice != "-- Write your own --":
            sample_text = sample_choice

ticket_input = st.text_area(
    "Describe the issue",
    value=sample_text,
    height=130,
    placeholder="Example: My order arrived 40 minutes late and the drinks were missing...",
)

submit = st.button("Submit Ticket", type="primary")

if submit:
    endpoint = f"{api_url.rstrip('/')}/analyze"
    payload = {
        "ticket": ticket_input,
        "prompt_version": prompt_version,
        "simulate_bad_output": simulate_bad_output,
    }

    try:
        resp = requests.post(endpoint, json=payload, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            st.divider()
            st.subheader("Triage Result")
            st.markdown(f"**Suggested Category:** `{data['category']}`")
            st.markdown(f"**Summary:** {data['summary']}")
            st.caption("Suggestion only — no automatic refund or account action taken; requires human review.")
        elif resp.status_code == 422:
            st.warning("Please enter valid ticket text before submitting (blank or whitespace-only tickets are not accepted).")
            with st.expander("Validation Details"):
                st.json(resp.json())
        else:
            st.error(f"Could not complete ticket analysis (HTTP {resp.status_code}). Please try again or review backend logs.")
            with st.expander("Error Details"):
                st.json(resp.json())
    except requests.exceptions.RequestException:
        st.error("The support analysis service is currently unavailable. Please make sure the backend API is running and try again.")
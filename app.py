"""streamlit run app.py"""
import uuid

import streamlit as st
from langgraph.types import Command

from cardiosure.agent import build
from cardiosure.predict import LABELS, OPTIONS, RANGES, REQUIRED, SCANS
from cardiosure.report import file_text, has_key

SAMPLE = """Patient: 56-year-old male, referred after a routine check-up.
Chest pain: none.
Resting BP 134/82 mmHg. Total cholesterol 240 mg/dL.
Fasting glucose 98 mg/dL. Resting ECG: normal.
Exercise test: peak heart rate 142 bpm, exercise-induced angina: no."""

st.set_page_config(page_title="CardioSure")
st.title("CardioSure")
st.caption("Research demo for coronary artery disease. Not a medical device. Don't enter real patients' reports.")


def field(k, value=None, key=""):
    if k in OPTIONS:
        opts = ([] if k in REQUIRED else [None]) + list(OPTIONS[k])
        return st.selectbox(LABELS[k], opts, index=opts.index(value) if value in opts else None if k in REQUIRED else 0,
                            format_func=lambda v: "Not known" if v is None else OPTIONS[k][v], key=key + k)
    lo, hi = RANGES[k]
    if k == "oldpeak":
        return st.number_input(LABELS[k] + " (mm)", float(lo), float(hi), value, 0.1, key=key + k)
    return st.number_input(LABELS[k], lo, hi, None if value is None else round(value), key=key + k)


@st.cache_resource
def graph():
    return build()


def run(payload):
    st.session_state.out = graph().invoke(payload, {"configurable": {"thread_id": st.session_state.thread}})


def start(payload):
    st.session_state.thread = str(uuid.uuid4())
    run(payload)


out = st.session_state.get("out")
if not out:
    how = st.radio("Start from", ["A report", "A form"], horizontal=True)
    if how == "A report":
        way = st.segmented_control("Report", ["Take a photo", "Upload a file", "Paste text"], default="Upload a file",
                                   label_visibility="collapsed")
        up, text = None, ""
        if way == "Take a photo":
            up = st.camera_input("Photo of the report")
        elif way == "Upload a file":
            up = st.file_uploader("PDF or photo of the report", ["pdf", "jpg", "jpeg", "png", "webp"])
        else:
            text = st.text_area("Report text (made-up example)", SAMPLE, height=190)
        st.caption("Files are read on this computer. Printed English only, not handwriting.")
        ai = st.toggle("Read with a language model", False, disabled=not has_key(),
                       help="Set ANTHROPIC_API_KEY first. The report text is then sent to the model's provider.")
        if st.button("Read report", type="primary"):
            try:
                unsure = []
                if up:
                    with st.spinner("Reading the report"):
                        text, unsure = file_text(up.name, up.getvalue())
                start({"report_text": text or " ", "use_llm": ai})
                st.session_state.unsure = " ".join(unsure).lower()
                st.session_state.photo = up.getvalue() if up and not up.name.lower().endswith(".pdf") else None
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't read the report: {e}")
    else:
        with st.form("manual"):
            patient = {k: field(k, key="m_") for k in LABELS}
            if st.form_submit_button("Score", type="primary"):
                start({"patient": patient})
                st.rerun()
else:
    pause = out["__interrupt__"][0].value if out.get("__interrupt__") else None
    if pause and pause["type"] == "confirm":
        st.subheader("Check these values before scoring")
        st.caption(f"Found by the {pause['reader']}. Fix anything wrong and add what's missing.")
        if st.session_state.get("photo"):
            with st.expander("Your photo, to compare", expanded=True):
                st.image(st.session_state.photo)
        with st.form("confirm"):
            patient = {}
            for k in LABELS:
                got = pause["values"].get(k)
                patient[k] = field(k, got and got["value"], "c_")
                if got:
                    hard = any(w in st.session_state.get("unsure", "").split() for w in got["quote"].lower().split())
                    st.caption(("⚠️ Hard to read, please check: " if hard else "From the report: ") + f"“{got['quote']}”")
            for d in pause["dropped"]:
                st.warning(f"Ignored {LABELS.get(d['field'], d['field'])} = {d['value']}: {d['why']}")
            if st.form_submit_button("These are correct", type="primary"):
                run(Command(resume=patient))
                st.rerun()
    elif pause:
        st.metric("Probability so far", f"{pause['probability']:.0%}")
        st.subheader("Not sure yet. Which test would help most?")
        for k, chance in pause["tests"][:3]:
            st.write(f"**{LABELS[k]}**: about {chance:.0%} chance of settling it"
                     + (", counting the second scan if needed" if k in SCANS else ""))
        k = pause["tests"][0][0]
        with st.form(f"ask_{k}"):
            v = field(k, key="a_")
            a, b, c = st.columns(3)
            use, skip, stop = (a.form_submit_button("Use this result", type="primary"),
                               b.form_submit_button("Don't have it"), c.form_submit_button("Stop here"))
        if use and v is None:
            st.error("Enter the result, or choose “Don't have it”.")
        elif use or skip or stop:
            run(Command(resume={"stop": True} if stop else {k: None if skip else v}))
            st.rerun()
    else:
        if "result" in out and not out["errors"]:
            st.metric("Probability of disease", f"{out['result']['probability']:.0%}")
        st.markdown(out["summary"])
    if st.button("Start again"):
        st.session_state.clear()
        st.rerun()

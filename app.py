
import os
from datetime import datetime
from pathlib import Path
from io import BytesIO

import pandas as pd
import streamlit as st
from fpdf import FPDF
from google import genai
from google.genai import types
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ultralytics import YOLO

from guidelines import GUIDELINES


# ---------------- CONFIGURATION ----------------

GEMINI_MODEL = "gemini-3.5-flash-lite"
MODEL_PATH = Path(__file__).parent / "models" / "road_crack_yolo11n_best.pt"

st.set_page_config(
    page_title="Road Damage AI Dashboard",
    page_icon="🛣️",
    layout="wide"
)

# ---------------- PROFESSIONAL CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

[data-testid="stSidebar"] {
    background-color: #EAF0F8;
}

.hero {
    background: linear-gradient(110deg, #10243A, #245B91);
    padding: 30px;
    border-radius: 16px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 8px;
}

.hero p {
    color: #E1ECF8;
    font-size: 16px;
}

.section-title {
    color: #16324F;
    font-size: 22px;
    font-weight: 700;
    margin-top: 18px;
    margin-bottom: 12px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E0E7F0;
    min-height: 115px;
}

.metric-label {
    color: #64748B;
    font-size: 14px;
}

.metric-value {
    color: #16324F;
    font-size: 26px;
    font-weight: 700;
    margin-top: 8px;
}

.info-card {
    background: white;
    border: 1px solid #E0E7F0;
    border-radius: 12px;
    padding: 18px;
    margin-bottom: 12px;
}

.footer {
    text-align: center;
    color: #64748B;
    font-size: 13px;
    padding: 20px;
    margin-top: 35px;
    border-top: 1px solid #DCE4EF;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    min-height: 42px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model = load_model()


# ---------------- CLASS RECOMMENDATIONS ----------------

recommendations = {
    "Alligator": "Assess the underlying pavement. Consider patching or structural rehabilitation.",
    "Edge Cracking": "Inspect pavement edges and drainage. Repair damaged edges and provide support.",
    "Longitudinal": "Seal the crack where appropriate. Check for water infiltration or pavement movement.",
    "PotHole": "Remove loose material, prepare the damaged area and apply a suitable patch.",
    "Ravelling": "Consider a suitable surface treatment or resurfacing.",
    "Rutting": "Check pavement stability and assess whether resurfacing or deeper repair is needed.",
    "Striping": "Inspect pavement markings and determine whether marking renewal or surface repair is required."
}


# ---------------- GUIDELINE SEARCH ----------------

def search_guidelines(query: str) -> list[dict]:
    texts = [g["text"] for g in GUIDELINES]

    if not texts:
        return []

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts)

    scores = cosine_similarity(
        vectorizer.transform([query]), matrix
    )[0]

    return [
        GUIDELINES[i]
        for i in scores.argsort()[::-1][:3]
        if scores[i] > 0
    ]


# ---------------- GEMINI AI ASSISTANT ----------------

def ask_agent(api_key, summary, priority):
    client = genai.Client(api_key=api_key)

    prompt = (
        "You are a road maintenance assistant. "
        "Use the search_guidelines function for each detected damage type. "
        "Base repair advice on retrieved guideline results and cite source links. "
        "If no relevant guideline is found, clearly say so. "
        "Do not invent sources. The detector can be wrong, and a photo cannot "
        "confirm pavement severity. Keep the response under 200 words.\n"
        f"Detections: {summary}\n"
        f"Preliminary priority: {priority}"
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[search_guidelines]
        )
    )

    return response.text or "No AI advice was returned."


# ---------------- PDF REPORT ----------------

def make_pdf(plotted, rows, priority, advice):
    pdf = FPDF()
    pdf.add_page()

    def line(text, size=11, style=""):
        pdf.set_font("Helvetica", style, size)
        safe = str(text).encode("latin-1", "replace").decode("latin-1")
        pdf.multi_cell(0, 6, safe, new_x="LMARGIN", new_y="NEXT")

    line("ROAD DAMAGE INSPECTION REPORT", 16, "B")
    line(f"Generated: {datetime.now():%Y-%m-%d %H:%M}")
    line(f"Preliminary maintenance priority: {priority}", style="B")

    image_buffer = BytesIO()
    plotted.save(image_buffer, format="JPEG")
    image_buffer.seek(0)

    pdf.image(image_buffer, w=150)
    pdf.ln(5)

    line("DETECTION RESULTS", 13, "B")

    for r in rows:
        line(
            f"{r['Damage Type']} - Confidence: "
            f"{r['Confidence']:.0%}"
        )

    line("MAINTENANCE RECOMMENDATIONS", 13, "B")

    for name in dict.fromkeys(r["Damage Type"] for r in rows):
        line(name, 11, "B")
        line(recommendations.get(name, "Further inspection is recommended."))

    if advice:
        line("GEMINI AI ADVICE", 13, "B")
        line(advice.replace("**", ""))

    line(
        "Preliminary estimate only. Professional inspection is required.",
        9,
        "I"
    )

    return bytes(pdf.output())


# ---------------- SIDEBAR ----------------

st.sidebar.title("🛣️ Road Inspection")
st.sidebar.caption("AI-Powered Damage Analysis")

st.sidebar.divider()

st.sidebar.subheader("Detection Settings")

confidence = st.sidebar.slider(
    "Confidence threshold",
    0.05,
    0.90,
    0.25,
    0.05
)

st.sidebar.caption(
    "Higher confidence values show fewer, more confident detections."
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")
st.sidebar.write("**Model:** YOLO11n")
st.sidebar.write("**Classes:** 7 road damage types")
st.sidebar.write("**AI Assistant:** Gemini")
st.sidebar.write("**Guidance:** RAG-based search")

st.sidebar.divider()

api_key = st.sidebar.text_input(
    "Gemini API key",
    type="password",
    value=os.getenv("GEMINI_API_KEY", "")
)

st.sidebar.caption("Your API key is used to request Gemini AI advice.")


# ---------------- MAIN HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🛣️ Road Damage Inspection Dashboard</h1>
    <p>Detect road damage, review maintenance recommendations
    and generate AI-assisted inspection reports.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">Upload Road Image</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose a road image for analysis",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear road image in JPG or PNG format."
)


# ---------------- IMAGE ANALYSIS ----------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    result = model.predict(
        source=image,
        conf=confidence,
        imgsz=640,
        verbose=False
    )[0]

    plotted = Image.fromarray(
        result.plot()[:, :, ::-1].copy()
    )

    rows = [
        {
            "Damage Type": model.names[int(b.cls[0])],
            "Confidence": float(b.conf[0])
        }
        for b in result.boxes
    ]

    current = (
        uploaded_file.name,
        uploaded_file.size,
        confidence
    )

    if st.session_state.get("current") != current:
        st.session_state.current = current
        st.session_state.advice = ""

    st.divider()

    # ---------------- METRICS ----------------

    st.markdown(
        '<div class="section-title">Inspection Overview</div>',
        unsafe_allow_html=True
    )

    if rows:
        priority_names = {r["Damage Type"].lower() for r in rows}

        if priority_names & {"pothole", "alligator"} or len(rows) >= 3:
            priority = "HIGH"
        elif priority_names - {"striping"}:
            priority = "MEDIUM"
        else:
            priority = "LOW"

        average_confidence = sum(
            r["Confidence"] for r in rows
        ) / len(rows)

        unique_classes = len(set(
            r["Damage Type"] for r in rows
        ))

    else:
        priority = "NOT ASSESSED"
        average_confidence = 0
        unique_classes = 0

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Detected Instances</div>
            <div class="metric-value">{len(rows)}</div>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Damage Types</div>
            <div class="metric-value">{unique_classes}</div>
        </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Average Confidence</div>
            <div class="metric-value">{average_confidence:.0%}</div>
        </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Preliminary Priority</div>
            <div class="metric-value">{priority}</div>
        </div>
        """, unsafe_allow_html=True)

    # ---------------- IMAGE COMPARISON ----------------

    st.markdown(
        '<div class="section-title">Image Analysis</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(image, width="stretch")

    with col2:
        st.subheader("YOLO Prediction")
        st.image(plotted, width="stretch")

    # ---------------- RESULTS ----------------

    if not rows:
        st.warning(
            "No damage detected. The model may miss some damage. "
            "Please inspect the image manually."
        )

    else:
        st.markdown(
            '<div class="section-title">Detection Results</div>',
            unsafe_allow_html=True
        )

        display_df = pd.DataFrame(rows)
        display_df["Confidence"] = display_df["Confidence"].map(
            lambda x: f"{x:.1%}"
        )

        st.dataframe(
            display_df,
            width="stretch",
            hide_index=True
        )

        # ---------------- MAINTENANCE ----------------

        st.markdown(
            '<div class="section-title">Maintenance Recommendations</div>',
            unsafe_allow_html=True
        )

        for name in dict.fromkeys(r["Damage Type"] for r in rows):

            st.markdown(f"""
            <div class="info-card">
                <strong>🔧 {name}</strong>
                <p>{recommendations.get(name, "Further inspection is recommended.")}</p>
            </div>
            """, unsafe_allow_html=True)

            first = name.split()[0].lower()

            for g in GUIDELINES:
                if g["text"].lower().startswith(first):
                    st.caption(
                        f"Guideline: {g['text']} ({g['source']})"
                    )

        # ---------------- GEMINI AI ADVICE ----------------

        st.markdown(
            '<div class="section-title">AI Maintenance Assistant</div>',
            unsafe_allow_html=True
        )

        st.write(
            "Generate additional maintenance guidance using Gemini "
            "and the available road maintenance guidelines."
        )

        if st.button("🤖 Generate AI Advice", type="primary"):

            if not api_key:
                st.warning("Enter your Gemini API key in the sidebar.")

            else:
                try:
                    with st.spinner("Generating maintenance advice..."):

                        summary = ", ".join(
                            dict.fromkeys(
                                r["Damage Type"] for r in rows
                            )
                        )

                        st.session_state.advice = ask_agent(
                            api_key,
                            summary,
                            priority
                        )

                except Exception as e:
                    st.error(f"Gemini request failed: {e}")

        if st.session_state.get("advice"):

            st.markdown("""
            <div class="info-card">
                <strong>✨ AI-Generated Maintenance Advice</strong>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(st.session_state.advice)

        # ---------------- PDF DOWNLOAD ----------------

    st.divider()

    st.markdown(
        '<div class="section-title">Inspection Report</div>',
        unsafe_allow_html=True
    )

    if st.button("📄 Prepare PDF Report"):

        try:
            pdf_data = make_pdf(
                plotted,
                rows,
                priority,
                st.session_state.get("advice", "")
            )

            st.download_button(
                "⬇️ Download Inspection Report",
                data=pdf_data,
                file_name="road_damage_inspection_report.pdf",
                mime="application/pdf"
            )

        except Exception as e:
            st.error(f"PDF generation failed: {e}")


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    AI-Powered Road Damage Detection System<br>
    YOLO11n • Seven Damage Classes • Gemini AI • RAG Guidelines<br>
    Academic Machine Learning Project
</div>
""", unsafe_allow_html=True)

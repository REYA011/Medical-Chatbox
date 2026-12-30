# -*- coding: utf-8 -*-
"""MediCare AI - run with: streamlit run app.py"""

# -*- coding: utf-8 -*-

import html
import os
import re
import unicodedata
import smtplib
import sqlite3
from datetime import date

from io import BytesIO
from datetime import datetime
from email.message import EmailMessage

import streamlit as st

from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError
)

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.enums import TA_CENTER

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
DEFAULT_MODEL = "openai/gpt-oss-120b"

MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b"
]

MAX_INPUT_CHARS = 2000
HISTORY_LIMIT = 12

EMERGENCY_NUMBERS = "112 or 108 in India"
MENTAL_HEALTH_LINE = "Tele-MANAS 14416"

GENDERS = [
    "Female",
    "Male",
    "Non-binary",
    "Prefer not to say"
]

THYROID_STATUS = [
    "Yes",
    "No",
    "Not Sure"
]

THYROID_TYPES = [
    "Not Applicable",
    "Hypothyroidism",
    "Hyperthyroidism",
    "Other"
]

EMERGENCY_PATTERNS = [
    r"chest (pain|pressure|tightness)",
    r"heart attack",
    r"short(ness)? of breath",
    r"slurred speech",
    r"seizure|convulsion",
    r"unconscious|faint(ed|ing)",
    r"(can'?t|cannot|unable to|difficulty|trouble) breath",
    r"severe bleeding",
    r"thyroid storm",
    r"anaphyla",
    r"overdose"
]

CRISIS_PATTERNS = [
    r"suicid",
    r"kill(ing)? myself",
    r"want to die",
    r"end(ing)? my (own )?life",
    r"self[- ]?harm"
]


def detect_urgency(text):

    cleaned = text.lower().replace("\u2019", "'")

    if any(re.search(p, cleaned) for p in CRISIS_PATTERNS):
        return "crisis"

    if any(re.search(p, cleaned) for p in EMERGENCY_PATTERNS):
        return "emergency"

    return None


def show_alert(level):

    if level == "crisis":

        st.error(
            "Please seek immediate support. "
            "Call Tele-MANAS 14416 or emergency services 112."
        )

    elif level == "emergency":

        st.error(
            "Possible medical emergency. "
            "Call 112 or 108 immediately."
        )

def valid_name(name):

    if not 2 <= len(name) <= 60:
        return False

    if not any(c.isalpha() for c in name):
        return False

    return all(
        c.isalpha()
        or unicodedata.category(c).startswith("M")
        or c in " .'-"
        for c in name
    )


def valid_email(email):

    pattern = (
        r"[A-Za-z0-9._%+\-]+@"
        r"[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*"
        r"\.[A-Za-z]{2,}"
    )

    return (
        len(email) <= 254
        and re.fullmatch(pattern, email) is not None
    )


def validate_profile(p):

    errors = []

    if not valid_name(p["name"]):
        errors.append("Enter a valid full name.")

    if p["age"] is None:
        errors.append("Enter your age.")

    elif not 1 <= p["age"] <= 120:
        errors.append("Age must be between 1 and 120.")

    if not valid_email(p["email"]):
        errors.append("Enter a valid email address.")

    if p["thyroid"] not in THYROID_STATUS:
        errors.append("Select thyroid condition.")

    elif (
        p["thyroid"] == "Yes"
        and p["thyroid_type"] == "Not Applicable"
    ):
        errors.append("Select your thyroid type.")

    if len(p["concern"]) < 3:
        errors.append("Enter your current health concern.")

    return errors

def read_setting(name):

    try:
        value = st.secrets.get(name)

    except Exception:
        value = None

    return str(value or os.getenv(name, "")).strip()


def build_system_prompt(p):

    fields = [
        ("Age", p["age"]),
        ("Gender", p["gender"]),
        ("Occupation", p["occupation"]),
        ("Height", p["height"]),
        ("Weight", p["weight"]),
        ("Medical Conditions", p["conditions"]),
        ("Thyroid Condition", p["thyroid"]),
        ("Thyroid Type", p["thyroid_type"]),
        ("Allergies", p["allergies"]),
        ("Lifestyle", p["lifestyle"]),
        ("Current Concern", p["concern"])
    ]

    profile = "\n".join(
        f"- {key}: {value}"
        for key, value in fields
        if value not in (None, "")
    )

    return f"""
You are MediCare AI, a medical information assistant.

Your responsibilities:

1. Answer general medical questions.
2. Explain diseases and symptoms.
3. Provide thyroid health awareness.
4. Explain TSH, T3 and T4 tests.
5. Explain hypothyroidism and hyperthyroidism.
6. Provide general healthy lifestyle information.

SAFETY RULES:

- Never provide a confirmed diagnosis.
- Never prescribe medicines or dosages.
- Never advise stopping medication.
- Recommend doctor consultation when necessary.
- Explain that symptoms alone cannot confirm thyroid disease.
- For emergencies, advise immediate medical help.
- For self-harm concerns, provide crisis support.

Use simple language and personalize answers
only when relevant to the user's profile.

USER PROFILE:

{profile}
"""


def stream_reply(api_key, model, profile, messages):

    client = Groq(
        api_key=api_key,
        timeout=60.0,
        max_retries=2
    )

    history = [
        {
            "role": m["role"],
            "content": m["content"]
        }
        for m in messages[-HISTORY_LIMIT:]
    ]

    options = {}

    if model.startswith("openai/gpt-oss"):
        options = {
            "reasoning_effort": "low",
            "include_reasoning": False
        }

    stream = client.chat.completions.create(

        model=model,

        messages=[
            {
                "role": "system",
                "content": build_system_prompt(profile)
            }
        ] + history,

        temperature=0.3,
        max_completion_tokens=2048,
        stream=True,
        **options
    )

    for chunk in stream:

        if chunk.choices and chunk.choices[0].delta.content:

            yield chunk.choices[0].delta.content

def friendly_error(exc):

    if isinstance(exc, AuthenticationError):
        return "Invalid Groq API key. Check your API key."

    if isinstance(exc, RateLimitError):
        return "Rate limit reached. Please try again later."

    if isinstance(exc, APIConnectionError):
        return "Connection error. Check your internet."

    if isinstance(exc, APIStatusError):

        if exc.status_code == 404:
            return "Model unavailable. Select another model."

        return f"Groq error: {exc.status_code}"

    return "Something went wrong. Please try again."

def generate_medical_report(profile, messages):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=23,
        textColor=colors.HexColor("#2563EB"),
        alignment=TA_CENTER,
        spaceAfter=10
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#4F46E5"),
        fontSize=13,
        spaceBefore=14,
        spaceAfter=8
    )

    normal_style = styles["BodyText"]
    normal_style.leading = 16

    story = []

    story.append(Paragraph("MediCare AI", title_style))
    story.append(Paragraph(
        "PERSONAL MEDICAL INFORMATION REPORT",
        ParagraphStyle(
            "Subtitle",
            parent=styles["Normal"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#64748B")
        )
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        f"Report Date: {datetime.now().strftime('%d-%m-%Y %I:%M %p')}",
        normal_style
    ))

    # Personal details
    story.append(Paragraph(
        "1. Personal Information",
        heading_style
    ))

    fields = [
        ("Name", "name"),
        ("Age", "age"),
        ("Email", "email"),
        ("Gender", "gender"),
        ("Occupation", "occupation"),
        ("Height (cm)", "height"),
        ("Weight (kg)", "weight"),
        ("Medical Conditions", "conditions"),
        ("Thyroid Condition", "thyroid"),
        ("Thyroid Type", "thyroid_type"),
        ("Allergies", "allergies"),
        ("Lifestyle", "lifestyle")
    ]

    table_data = [
        [
            Paragraph("<b>Field</b>", normal_style),
            Paragraph("<b>Information</b>", normal_style)
        ]
    ]

    for label, key in fields:
        value = profile.get(key, "")
        value = html.escape(str(value if value not in (None, "") else "Not provided"))

        table_data.append([
            Paragraph(html.escape(label), normal_style),
            Paragraph(value, normal_style)
        ])

    table = Table(
        table_data,
        colWidths=[145, 345],
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#DBEAFE")),
        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.HexColor("#1E3A8A")),
        ("GRID", (0, 0), (-1, -1), 0.5,
         colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(table)

    # Initial health concern
    story.append(Paragraph(
        "2. Initial Health Concern",
        heading_style
    ))

    concern = html.escape(
        str(profile.get("concern", "Not provided"))
    ).replace("\n", "<br/>")

    story.append(Paragraph(concern, normal_style))

    # Conversation overview
    story.append(Paragraph(
        "3. Conversation Summary",
        heading_style
    ))

    user_questions = [
        m["content"]
        for m in messages
        if m["role"] == "user"
    ]

    if user_questions:
        for i, question in enumerate(user_questions, 1):
            question = html.escape(question)
            story.append(Paragraph(
                f"{i}. {question}",
                normal_style
            ))
            story.append(Spacer(1, 5))
    else:
        story.append(Paragraph(
            "No additional questions were recorded.",
            normal_style
        ))

    # Full chatbot conversation
    story.append(Paragraph(
        "4. Complete Chatbot Conversation",
        heading_style
    ))

    if messages:
        for message in messages:
            role = (
                "Patient" if message["role"] == "user"
                else "MediCare AI"
            )

            content = html.escape(
                str(message.get("content", ""))
            ).replace("\n", "<br/>")

            story.append(Paragraph(
                f"<b>{role}:</b> {content}",
                normal_style
            ))

            story.append(Spacer(1, 8))
    else:
        story.append(Paragraph(
            "No chatbot conversation recorded.",
            normal_style
        ))

    # Disclaimer
    story.append(Paragraph(
        "5. Medical Disclaimer",
        heading_style
    ))

    story.append(Paragraph(
        html.escape(DISCLAIMER),
        normal_style
    ))

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()
    
def send_report_email(receiver_email, pdf_data):

    sender_email = read_setting("GMAIL_ADDRESS")
    app_password = read_setting("GMAIL_APP_PASSWORD")

    if not sender_email or not app_password:
        raise ValueError(
            "Gmail credentials are missing in Streamlit Secrets."
        )

    if not valid_email(receiver_email):
        raise ValueError("Enter a valid receiver email address.")

    message = EmailMessage()

    message["Subject"] = "Your MediCare AI Medical Report"
    message["From"] = sender_email
    message["To"] = receiver_email

    message.set_content(
        """
Hello,

Please find your requested MediCare AI medical report attached.

The report contains your personal information and chatbot
conversation record.

This report is for general informational purposes only.
It is not a medical diagnosis or a substitute for professional
medical advice.

Regards,
MediCare AI
        """
    )

    message.add_attachment(
        pdf_data,
        maintype="application",
        subtype="pdf",
        filename="MediCare_AI_Medical_Report.pdf"
    )

    with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
        server.starttls()
        server.login(sender_email, app_password)
        server.send_message(message)
    
# ================= APPOINTMENT DATABASE =================

DB_PATH = "medicare_ai.db"

APPOINTMENT_SLOTS = [
    "09:00 AM", "09:30 AM",
    "10:00 AM", "10:30 AM",
    "11:00 AM", "11:30 AM",
    "02:00 PM", "02:30 PM",
    "03:00 PM", "03:30 PM",
    "04:00 PM", "04:30 PM"
]


def init_appointment_db():

    conn = sqlite3.connect(DB_PATH)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            age INTEGER,
            email TEXT NOT NULL UNIQUE
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS appointments (
            appointment_id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER NOT NULL,
            appointment_date TEXT NOT NULL,
            appointment_time TEXT NOT NULL,
            reason TEXT,
            status TEXT NOT NULL DEFAULT 'Booked',
            FOREIGN KEY(patient_id)
                REFERENCES patients(patient_id),
            UNIQUE(appointment_date, appointment_time)
        )
    """)

    conn.commit()
    conn.close()


def get_booked_slots(selected_date):

    conn = sqlite3.connect(DB_PATH)

    rows = conn.execute("""
        SELECT appointment_time
        FROM appointments
        WHERE appointment_date = ?
        AND status = 'Booked'
    """, (selected_date,)).fetchall()

    conn.close()

    return [row[0] for row in rows]


def book_appointment(
    name, age, email,
    selected_date, selected_time, reason
):

    conn = sqlite3.connect(DB_PATH)

    try:

        conn.execute("BEGIN IMMEDIATE")

        conn.execute("""
            INSERT INTO patients
            (full_name, age, email)
            VALUES (?, ?, ?)
            ON CONFLICT(email)
            DO UPDATE SET
                full_name = excluded.full_name,
                age = excluded.age
        """, (name, age, email))

        patient_id = conn.execute("""
            SELECT patient_id
            FROM patients
            WHERE email = ?
        """, (email,)).fetchone()[0]

        conn.execute("""
            INSERT INTO appointments
            (patient_id, appointment_date,
             appointment_time, reason)
            VALUES (?, ?, ?, ?)
        """, (
            patient_id,
            selected_date,
            selected_time,
            reason
        ))

        conn.commit()

        return True

    except sqlite3.IntegrityError:

        conn.rollback()
        return False

    finally:

        conn.close()

# ================= APPOINTMENT EMAIL =================

def send_appointment_email(
    receiver_email,
    patient_name,
    appointment_date,
    appointment_time
):

    sender_email = read_setting("GMAIL_ADDRESS")
    app_password = read_setting("GMAIL_APP_PASSWORD")

    if not sender_email or not app_password:
        raise ValueError(
            "Gmail credentials are missing in Streamlit Secrets."
        )

    if not valid_email(receiver_email):
        raise ValueError("Invalid patient email address.")

    message = EmailMessage()

    message["Subject"] = "MediCare AI - Appointment Confirmation"
    message["From"] = sender_email
    message["To"] = receiver_email

    message.set_content(f"""
Hello {patient_name},

Your appointment has been successfully booked.

Appointment Date: {appointment_date}
Appointment Time: {appointment_time}

Please arrive on time for your appointment.

Thank you for using MediCare AI.

Regards,
MediCare AI
""")

    with smtplib.SMTP(
        "smtp.gmail.com", 587, timeout=30
    ) as server:

        server.starttls()
        server.login(sender_email, app_password)
        server.send_message(message)

def new_chat_record():

    return {
        "messages": [],
        "error": None
    }


def init_state():

    defaults = {
        "page": "details",
        "profile": None,
        "chats": [new_chat_record()],
        "current": 0
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


def current_chat():

    return st.session_state.chats[
        st.session_state.current
    ]


def add_user_message(text):

    text = text.strip()[:MAX_INPUT_CHARS]

    if not text:
        return

    chat = current_chat()

    chat["error"] = None

    chat["messages"].append({

        "role": "user",
        "content": text,
        "alert": detect_urgency(text)

    })


def clear_chat():

    st.session_state.chats[
        st.session_state.current
    ] = new_chat_record()


def start_new_chat():

    if not current_chat()["messages"]:
        return

    st.session_state.chats.append(
        new_chat_record()
    )

    st.session_state.current = (
        len(st.session_state.chats) - 1
    )


def open_chat(index):

    st.session_state.current = index


def edit_details():

    st.session_state.page = "details"


def erase_everything():

    st.session_state.clear()


def retry():

    current_chat()["error"] = None

def load_css():

    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

    html, body, .stApp, h1, h2, h3, p, label, input, textarea, button {
        font-family: 'Poppins', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #eef2ff, #fdf2f8, #eff6ff);
        color: #1e293b;
    }

    .block-container {
        max-width: 1000px;
        padding-top: 2rem;
    }

    /* Header */
    .hero {
        background: linear-gradient(120deg, #2563eb, #7c3aed, #db2777);
        border-radius: 22px;
        padding: 30px;
        margin-bottom: 22px;
        box-shadow: 0 12px 30px rgba(99,102,241,0.25);
    }

    .hero h1 {
        color: white !important;
        font-size: 2rem;
        font-weight: 800;
    }

    .hero p {
        color: #f5f3ff !important;
        font-size: 1rem;
    }

    /* Form */
    [data-testid="stForm"] {
        background: #ffffff;
        border: 2px solid #dbeafe;
        border-radius: 22px;
        padding: 26px;
        box-shadow: 0 10px 30px rgba(59,130,246,0.10);
    }

    [data-testid="stForm"] h2,
    [data-testid="stForm"] h3 {
        color: #4338ca;
    }

    /* Input fields */
    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea {
        background: #f8faff !important;
        color: #172554 !important;
        border: 1.5px solid #c7d2fe !important;
        border-radius: 12px !important;
    }

    .stSelectbox [data-baseweb="select"] {
        background: #f8faff;
        border-radius: 12px;
    }

    label, .stMarkdown, .stCaption {
        color: #334155 !important;
    }

    /* Buttons */
    .stButton > button {
        width: 100%;
        border-radius: 13px;
        border: 1px solid #93c5fd;
        background: linear-gradient(120deg, #eff6ff, #f5f3ff);
        color: #3730a3 !important;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        background: linear-gradient(120deg, #2563eb, #7c3aed);
        color: white !important;
        border-color: #7c3aed;
    }

    .stFormSubmitButton > button {
        background: linear-gradient(120deg, #2563eb, #7c3aed) !important;
        color: white !important;
        border: none !important;
        border-radius: 14px;
        font-weight: 700;
        padding: 12px;
    }

    .stFormSubmitButton > button:hover {
        background: linear-gradient(120deg, #1d4ed8, #6d28d9) !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #dbeafe, #ede9fe, #fce7f3);
        border-right: 2px solid #c4b5fd;
    }

    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4 {
        color: #4338ca;
    }

    .card {
        background: white;
        border: 2px solid #c7d2fe;
        border-radius: 16px;
        padding: 16px;
        margin-bottom: 12px;
        color: #334155;
        box-shadow: 0 5px 15px rgba(99,102,241,0.08);
    }

    .card b {
        color: #4f46e5;
    }

    /* Medical disclaimer */
    .disclaimer {
        background: #fff7ed;
        border: 1.5px solid #fdba74;
        border-left: 6px solid #f97316;
        border-radius: 14px;
        padding: 14px 18px;
        color: #9a3412;
        margin-bottom: 18px;
    }

    /* User chat bubble */
    [class*="st-key-msg_user"] [data-testid="stChatMessage"] {
        flex-direction: row-reverse;
        margin-left: auto;
        width: fit-content;
        max-width: 82%;
        background: #dbeafe;
        border: 1px solid #93c5fd;
        border-radius: 20px 6px 20px 20px;
        padding: 14px 18px;
    }

    /* AI chat bubble */
    [class*="st-key-msg_assistant"] [data-testid="stChatMessage"] {
        max-width: 92%;
        background: #ffffff;
        border: 1.5px solid #c4b5fd;
        border-radius: 6px 20px 20px 20px;
        padding: 15px 18px;
        box-shadow: 0 4px 15px rgba(99,102,241,0.08);
    }

    /* Chat input */
    [data-testid="stChatInput"] {
        background: white;
        border: 2px solid #a5b4fc;
        border-radius: 16px;
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
    }

    @media (max-width: 640px) {
        .hero {
            padding: 20px;
        }

        .hero h1 {
            font-size: 1.5rem;
        }

        [data-testid="stForm"] {
            padding: 16px;
        }
    }
    </style>
    """, unsafe_allow_html=True)

def hero(title, subtitle):

    st.markdown(
        f'<div class="hero"><h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True
    )


def disclaimer():

    st.markdown(
        f'<div class="disclaimer">'
        f'⚠️ <b>Medical disclaimer:</b> '
        f'{DISCLAIMER}</div>',
        unsafe_allow_html=True
    )

def details_page():

    old = st.session_state.profile or {}

    hero(
        "🩺 MediCare AI",
        "Your health education assistant. Tell us a little about you."
    )

    disclaimer()

    st.info(
        "No account or database is required. "
        "Your details stay in this session's memory. "
        "Health details and messages are sent to Groq API "
        "for generating responses. Name and email are not sent."
    )

    def index_of(options, key):

        return (
            options.index(old[key])
            if old.get(key) in options
            else None
        )

    with st.form("patient_form"):

        st.subheader("👤 Personal Information")

        st.caption("Fields marked * are required.")

        c1, c2 = st.columns(2)

        name = c1.text_input(
            "Full Name *",
            value=old.get("name", ""),
            max_chars=60
        )

        age = c2.number_input(
            "Age *",
            min_value=1,
            max_value=120,
            step=1,
            value=old.get("age")
        )

        email = c1.text_input(
            "Email Address *",
            value=old.get("email", ""),
            max_chars=254
        )

        gender = c2.selectbox(
            "Gender (optional)",
            GENDERS,
            index=index_of(GENDERS, "gender"),
            placeholder="Select"
        )

        occupation = st.text_input(
            "Occupation (optional)",
            value=old.get("occupation", ""),
            max_chars=80
        )

        c3, c4 = st.columns(2)

        height = c3.number_input(
            "Height in cm (optional)",
            min_value=30.0,
            max_value=250.0,
            value=old.get("height"),
            step=1.0
        )

        weight = c4.number_input(
            "Weight in kg (optional)",
            min_value=2.0,
            max_value=300.0,
            value=old.get("weight"),
            step=1.0
        )

        st.subheader("📋 Medical Background")

        conditions = st.text_area(
            "Existing Medical Conditions (optional)",
            value=old.get("conditions", ""),
            max_chars=500
        )

        c5, c6 = st.columns(2)

        thyroid = c5.selectbox(
            "Thyroid Condition *",
            THYROID_STATUS,
            index=index_of(THYROID_STATUS, "thyroid"),
            placeholder="Select"
        )

        thyroid_type = c6.selectbox(
            "Thyroid Type",
            THYROID_TYPES,
            index=index_of(THYROID_TYPES, "thyroid_type") or 0,
            help="Used only when Thyroid Condition is Yes."
        )

        allergies = st.text_input(
            "Known Allergies (optional)",
            value=old.get("allergies", ""),
            max_chars=300
        )

        lifestyle = st.text_area(
            "Lifestyle Habits (optional)",
            value=old.get("lifestyle", ""),
            max_chars=500,
            placeholder="Sleep, diet, exercise, smoking, alcohol..."
        )

        st.subheader("💬 Today's Concern")

        concern = st.text_area(
            "Current Symptoms or Health Concern *",
            value=old.get("concern", ""),
            max_chars=1000
        )

        submitted = st.form_submit_button(
            "Start Chatting ➜"
        )

    if not submitted:
        return

    profile = {

        "name": " ".join(name.split()),

        "age": int(age) if age is not None else None,

        "email": email.strip(),

        "gender": gender or "",

        "occupation": occupation.strip(),

        "height": height,

        "weight": weight,

        "conditions": conditions.strip(),

        "thyroid": thyroid,

        "thyroid_type": (
            thyroid_type
            if thyroid == "Yes"
            else "Not Applicable"
        ),

        "allergies": allergies.strip(),

        "lifestyle": lifestyle.strip(),

        "concern": concern.strip()
    }

    errors = validate_profile(profile)

    if errors:

        st.error(
            "Please fix the following:\n\n"
            + "\n".join(f"- {e}" for e in errors)
        )

        return

    st.session_state.profile = profile

    st.session_state.page = "chat"

    st.rerun()

def sidebar(profile):

    rows = [

        ("Name", profile["name"]),
        ("Age", profile["age"]),
        ("Email", profile["email"]),
        ("Gender", profile["gender"]),
        ("Occupation", profile["occupation"]),
        ("Height (cm)", profile["height"]),
        ("Weight (kg)", profile["weight"]),
        ("Conditions", profile["conditions"]),
        ("Thyroid", profile["thyroid"]),
        ("Thyroid type", profile["thyroid_type"]),
        ("Allergies", profile["allergies"]),
        ("Lifestyle", profile["lifestyle"]),
        ("Concern", profile["concern"])
    ]

    card = "<br>".join(

        f"<b>{k}:</b> {html.escape(str(v))}"

        for k, v in rows

        if v not in (None, "")

    )

    with st.sidebar:

        st.markdown("### 🧑‍⚕️ Your Profile")

        st.markdown(
            f'<div class="card">{card}</div>',
            unsafe_allow_html=True
        )

        st.button(
            "✏️ Edit Personal Details",
            on_click=edit_details
        )

        st.button(
            "➕ New Chat",
            on_click=start_new_chat
        )

        st.button(
            "🧹 Clear Chat",
            on_click=clear_chat
        )

        if len(st.session_state.chats) > 1:

            st.markdown("#### 🗂️ This Session's Chats")

            for i, chat in enumerate(
                st.session_state.chats
            ):

                first = (
                    chat["messages"][0]["content"]
                    if chat["messages"]
                    else "Empty chat"
                )

                label = first[:28] + (
                    "..." if len(first) > 28 else ""
                )

                marker = (
                    "🟢"
                    if i == st.session_state.current
                    else "💬"
                )

                st.button(
                    f"{marker} {i + 1}. {label}",
                    key=f"chat_{i}",
                    on_click=open_chat,
                    args=(i,)
                )

        configured = (
            read_setting("GROQ_MODEL")
            or DEFAULT_MODEL
        )

        options = [configured] + [
            m for m in MODELS if m != configured
        ]

        model = st.selectbox(
            "🤖 AI Model",
            options
        )

        st.button(
            "🗑️ End Session & Erase My Data",
            on_click=erase_everything
        )

        st.caption(DISCLAIMER)

    return model


def render_message(index, message):

    role = message["role"]

    with st.container(key=f"msg_{role}_{index}"):

        with st.chat_message(
            role,
            avatar="🧑" if role == "user" else "🩺"
        ):

            st.markdown(message["content"])

    if message.get("alert"):

        show_alert(message["alert"])


def chat_page():

    profile = st.session_state.profile

    model = sidebar(profile)

    hero(
        "🩺 MediCare AI",
        "General health information and thyroid education"
    )

    disclaimer()

    chat = current_chat()

    messages = chat["messages"]

    welcome = (

        f"Hello **{profile['name']}**! 👋 "
        "I'm MediCare AI. I can explain symptoms, "
        "conditions and thyroid health in simple language. "
        "I can't diagnose or prescribe. "
        "What would you like to know?"
    )

    render_message(
        "welcome",
        {
            "role": "assistant",
            "content": welcome
        }
    )

    concern_alert = detect_urgency(
        profile["concern"]
    )

    if concern_alert:

        show_alert(concern_alert)

    if not messages:

        cols = st.columns(2)

        QUICK_QUESTIONS = [

            "Explain my health concern in simple words",

            "What are thyroid function tests (TSH, T3, T4)?",

            "Can thyroid problems cause fatigue or hair loss?",

            "What should I ask my doctor?"
        ]

        for i, question in enumerate(QUICK_QUESTIONS):

            cols[i % 2].button(
                question,
                key=f"quick_{i}",
                on_click=add_user_message,
                args=(question,)
            )

    for i, message in enumerate(messages):

        render_message(
            f"{st.session_state.current}_{i}",
            message
        )
        
    # Medical Report Section

    st.divider()

    st.subheader("📄 Medical Report")

    st.write(
        "Generate your personal medical report "
        "and receive it through email."
    )

    pdf_data = generate_medical_report(
        profile,
        messages
    )

    st.download_button(
        label="⬇️ Download Medical Report (PDF)",
        data=pdf_data,
        file_name="MediCare_AI_Medical_Report.pdf",
        mime="application/pdf",
        use_container_width=True
    )

    st.markdown("### 📧 Send Report to Email")

    receiver_email = st.text_input(
        "Recipient Email Address",
        value=profile["email"],
        key="report_receiver_email"
    )

    consent = st.checkbox(
        "I confirm that I want to send my personal "
        "health information and chatbot conversation "
        "to this email address.",
        key="report_email_consent"
    )

    if st.button(
        "📨 Send Medical Report",
        use_container_width=True
    ):

        if not consent:
            st.warning(
                "Please confirm your consent before sending."
            )

        elif not valid_email(receiver_email):
            st.error("Please enter a valid email address.")

        else:
            try:
                with st.spinner("Sending your medical report..."):

                    send_report_email(
                        receiver_email.strip(),
                        pdf_data
                    )

                st.success(
                    f"Medical report sent successfully to "
                    f"{receiver_email}!"
                )

            except Exception as exc:
                st.error(
                    f"Unable to send the report: {exc}"
                )

    api_key = read_setting("GROQ_API_KEY")
    
    st.divider()

    st.subheader("Book a Doctor Appointment")

    st.write(
        "Choose an available date and time "
        "to book your appointment."
    )

    appointment_date = st.date_input(
        "Appointment Date",
        min_value=date.today(),
        key="appointment_date"
    )

    selected_date = appointment_date.strftime("%Y-%m-%d")

    booked_slots = get_booked_slots(selected_date)

    available_slots = [
        slot for slot in APPOINTMENT_SLOTS
        if slot not in booked_slots
    ]

    if not available_slots:

        st.warning(
            "No appointments available on this date. "
            "Please select another date."
        )

    else:

        with st.form("appointment_booking_form"):

            st.text_input(
                "Patient Name",
                value=profile["name"],
                disabled=True
            )

            st.text_input(
                "Patient Email",
                value=profile["email"],
                disabled=True
            )

            appointment_time = st.selectbox(
                "Available Time Slots",
                available_slots
            )

            appointment_reason = st.text_input(
                "Reason for Appointment"
            )

            appointment_consent = st.checkbox(
                "I confirm that I want to book "
                "this appointment and receive "
                "confirmation by email."
            )

            book_button = st.form_submit_button(
                "Confirm Appointment"
            )

        if book_button:

            if not appointment_consent:

                st.warning(
                    "Please confirm your consent."
                )

            else:

                with st.spinner("Booking appointment..."):

                    booked = book_appointment(
                        profile["name"],
                        profile["age"],
                        profile["email"],
                        selected_date,
                        appointment_time,
                        appointment_reason
                    )

                if booked:

                    st.success(
                        "Appointment booked successfully!"
                    )

                    try:

                        send_appointment_email(
                            profile["email"],
                            profile["name"],
                            appointment_date.strftime("%d-%m-%Y"),
                            appointment_time
                        )

                        st.success(
                            "Appointment confirmation "
                            "sent to your email!"
                        )

                    except Exception as exc:

                        st.warning(
                            "Appointment booked, but email "
                            f"could not be sent: {exc}"
                        )

                else:

                    st.error(
                        "This time slot was just booked "
                        "by another patient. "
                        "Please select another slot."
                    )


    if not api_key:

        st.warning(
            "GROQ_API_KEY is not set. Add it, "
            "then restart the app."
        )

    typed = st.chat_input(
        "Ask a health question...",
        max_chars=MAX_INPUT_CHARS
    )

    if typed and typed.strip():

        add_user_message(typed)

        st.rerun()

    if chat["error"]:

        st.error(chat["error"])

        st.button(
            "🔁 Retry",
            on_click=retry
        )

        return

    if (
        api_key
        and messages
        and messages[-1]["role"] == "user"
    ):

        try:

            with st.container(key="msg_assistant_live"):

                with st.chat_message(
                    "assistant",
                    avatar="🩺"
                ):

                    with st.spinner("Thinking..."):

                        reply = st.write_stream(
                            stream_reply(
                                api_key,
                                model,
                                profile,
                                messages
                            )
                        )

            if not isinstance(reply, str) or not reply.strip():

                raise ValueError("empty reply")

            messages.append({

                "role": "assistant",
                "content": reply

            })

        except Exception as exc:

            chat["error"] = friendly_error(exc)

        st.rerun()

# Medical disclaimer

DISCLAIMER = (
    "MediCare AI provides general health education only. "
    "It cannot diagnose, prescribe or replace a qualified "
    "healthcare professional, and it can make mistakes. "
    "In an emergency, call your local emergency number."
)


def main():

    st.set_page_config(
        page_title="MediCare AI",
        page_icon="🩺",
        layout="centered"
    )

    init_state()
    init_appointment_db()
    
    load_css()

    if (
        st.session_state.page == "chat"
        and st.session_state.profile
    ):

        chat_page()

    else:

        details_page()


if __name__ == "__main__":

    main()


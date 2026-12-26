import json

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types

MODEL = "gemini-3.5-flash-lite"

st.title("AI Ops Assistant")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

@st.cache_data
def load_data():
    return pd.read_csv("participants_feedback.csv")

def prepare_data(raw_df):
    df = raw_df.copy()
    issues = []

    for column in ["participant_id", "name", "division", "attendance"]:
        if column in df.columns:
            df[column] = df[column].astype("string").str.strip()

    attendance_map = {
        "present": "Present",
        "attended": "Present",
        "absent": "Absent",
        "not attended": "Absent",
    }

    if "attendance" in df.columns:
        normalized = df["attendance"].str.casefold()
        df["attendance"] = normalized.map(attendance_map).fillna(df["attendance"])

    for column in ["pre_score", "post_score"]:
        if column in df.columns:
            original = df[column]
            df[column] = pd.to_numeric(original, errors="coerce")
            invalid = original.notna() & df[column].isna()

            if invalid.any():
                issues.append({
                    "issue": f"Could not parse {column} as a number",
                    "row_indexes": df.index[invalid].tolist(),
                })

    duplicate_mask = df.duplicated(subset=["participant_id"], keep=False)
    if duplicate_mask.any():
        issues.append({
            "issue": "Possible duplicate participant IDs",
            "row_indexes": df.index[duplicate_mask].tolist(),
        })

    return df, issues


raw_df = load_data()
df, data_issues = prepare_data(raw_df)

# These are the functions Gemini is allowed to use.
def attendance_summary() -> str:
    """Count participants for each attendance category."""
    counts = df["attendance"].fillna("Unknown").value_counts()
    result = {str(category): int(count) for category, count in counts.items()}
    return json.dumps(result)


def score_summary() -> str:
    """Summarize how participants' scores changed from pre_score to post_score."""
    change = df["post_score"] - df["pre_score"]
    result = {
        "participants_with_scores": int(change.notna().sum()),
        "average_score_change": round(float(change.mean()), 2),
        "improved": int((change > 0).sum()),
        "unchanged": int((change == 0).sum()),
        "declined": int((change < 0).sum()),
    }
    return json.dumps(result)


def division_summary(division: str) -> str:
    """Summarize participant count and average score change for one division."""
    selected = df[df["division"].astype(str).str.casefold() == division.casefold()]

    if selected.empty:
        return json.dumps({"message": f"No rows found for division '{division}'."})

    change = selected["post_score"] - selected["pre_score"]
    result = {
        "division": division,
        "participants": int(len(selected)),
        "average_score_change": round(float(change.mean()), 2),
    }
    return json.dumps(result)


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


if prompt := st.chat_input("Ask about attendance, scores, or a division"):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    # Send the displayed chat history along with the new question.
    history = [
        types.Content(
            role="user" if message["role"] == "user" else "model",
            parts=[types.Part.from_text(text=message["content"])],
        )
        for message in st.session_state.messages
    ]

    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are an operations data assistant. "
                    "Use the provided tools for questions about the dataset. "
                    "Do not invent figures. Explain tool results clearly."
                ),
                tools=[attendance_summary, score_summary, division_summary],
            ),
        )

        answer = response.text or "I couldn't produce a text response."

    except Exception as error:
        answer = f"Gemini request failed: {error}"

    with st.chat_message("assistant"):
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
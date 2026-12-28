import json

import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
from itertools import combinations

MODEL = "gemini-3.5-flash-lite"

st.title("AI Ops Assistant")

client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

@st.cache_data
def load_data():
    return pd.read_csv("participants_feedback.csv")

@st.cache_data
def load_expenses():
    return pd.read_csv("expenses.csv")

def find_duplicate_groups(df, keys, combination_size):
    matches = {}

    for columns in combinations(keys, combination_size):
        mask = df.duplicated(subset=list(columns), keep=False)

        if mask.any():
            matches[columns] = (
                df.loc[mask]
                .sort_values(list(columns))
            )

    return matches


def prepare_participants(raw):
    df = raw.copy()
    audit = []

    # Normalise text and parse scores
    for column in ["participant_id", "name", "division", "attendance"]:
        df[column] = df[column].astype("string").str.strip()

    for column in ["pre_score", "post_score"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove exact duplicate rows, such as the duplicate participant record
    exact_duplicate = df.duplicated(keep="first")
    audit.append({
        "decision": "Removed exact duplicate participant rows",
        "rows": df.index[exact_duplicate].tolist(),
    })
    df = df.loc[~exact_duplicate].copy()

    # Apply the notebook's reviewed corrections
    df.loc[df["participant_id"] == "P008", "pre_score"] = 80

    remove_ids = ["P999", "P998"]
    removed = df["participant_id"].isin(remove_ids)
    audit.append({
        "decision": "Removed reviewed malformed participant records",
        "participant_ids": df.loc[removed, "participant_id"].tolist(),
    })
    df = df.loc[~removed].copy()

    df["score_change"] = df["post_score"] - df["pre_score"]
    return df, audit


def parse_idr(value):
    if pd.isna(value):
        return pd.NA

    # This dataset uses Indonesian thousands separators, e.g. "Rp 1.500.000"
    text = str(value).strip().lower().replace("rp", "").replace(" ", "")
    text = text.replace(".", "").replace(",", "")
    return pd.to_numeric(text, errors="coerce")


def prepare_expenses(raw):
    df = raw.copy()
    audit = []

    for column in ["expense_id", "project", "category", "paid_by", "receipt"]:
        df[column] = df[column].astype("string").str.strip()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["amount_idr"] = df["amount_idr"].map(parse_idr)

    # Remove full copies, while retaining rows that only look similar
    exact_duplicate = df.duplicated(keep="first")
    audit.append({
        "decision": "Removed exact duplicate expense rows",
        "rows": df.index[exact_duplicate].tolist(),
    })
    df = df.loc[~exact_duplicate].copy()

    # Apply the reviewed correction: E999 is the newer amount for E011
    source = df["expense_id"] == "E999"
    target = df["expense_id"] == "E011"

    if source.any() and target.any():
        corrected_amount = df.loc[source, "amount_idr"].iloc[-1]
        df.loc[target, "amount_idr"] = corrected_amount
        df = df.loc[~source].copy()
        audit.append({
            "decision": "Applied E999 amount to E011 and removed E999",
            "corrected_amount_idr": int(corrected_amount),
        })

    return df, audit

raw_participants = load_data()
participants_feedback, participant_audit = prepare_participants(raw_participants)

raw_expenses = load_expenses()
expenses, expense_audit = prepare_expenses(raw_expenses)

df = participants_feedback  # Keeps your existing participant tools working

# Then your Gemini tool functions and chat UI continue below
participant_duplicates = find_duplicate_groups(
    df,
    ["participant_id", "name", "division"],
    combination_size=2,
)

expense_duplicates = find_duplicate_groups(
    expenses,
    ["expense_id", "date", "project", "category", "paid_by"],
    combination_size=3,
)

# These are the functions Gemini is allowed to use.
def data_quality_summary() -> str:
    """Report the reviewed data-cleaning decisions applied to both datasets."""
    return json.dumps({
        "participants": participant_audit,
        "expenses": expense_audit,
    }, default=str)

def attendance_summary() -> str:
    """Count participants for each attendance category."""
    counts = df["attendance"].fillna("Unknown").value_counts()
    result = {str(category): int(count) for category, count in counts.items()}
    return json.dumps(result)


def score_summary() -> str:
    """Summarise how participants' scores changed from pre_score to post_score."""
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
    """Summarise participant count and average score change for one division."""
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

def expense_summary() -> str:
    """Summarise expenses by project and category, including receipt status when available."""
    result = {
        "expense_rows": int(len(expenses)),
        "total_amount_idr": (
            float(expenses["amount_idr"].sum())
            if "amount_idr" in expenses.columns else None
        ),
    }

    for column in ["project", "category", "receipt"]:
        if column in expenses.columns:
            counts = expenses[column].fillna("Unknown").value_counts()
            result[f"by_{column}"] = {
                str(label): int(count) for label, count in counts.items()
            }

    if "project" in expenses.columns and "amount_idr" in expenses.columns:
        totals = expenses.groupby("project", dropna=False)["amount_idr"].sum()
        result["amount_by_project_idr"] = {
            str(label): float(amount) for label, amount in totals.items()
        }

    return json.dumps(result)

def participant_duplicate_summary() -> str:
    """Show participant rows that match on any configured pair of identity fields."""
    return json.dumps(
        {
            str(columns): rows.to_dict(orient="records")
            for columns, rows in participant_duplicates.items()
        },
        default=str,
    )


def expense_duplicate_summary() -> str:
    """Show expense rows that match on any configured set of three identity fields."""
    return json.dumps(
        {
            str(columns): rows.to_dict(orient="records")
            for columns, rows in expense_duplicates.items()
        },
        default=str,
    )

# End of functions

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


if prompt := st.chat_input("Ask about participants, expenses, or possible duplicates"):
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
                    "You can answer questions about participant and expense data, "
                    "including possible duplicates. Use the relevant tool and don't invent figures."
                ),
                tools=[
                    attendance_summary,
                    score_summary,
                    division_summary,
                    expense_summary,
                    data_quality_summary,
                    participant_duplicate_summary,
                    expense_duplicate_summary,
                ],),
        )

        answer = response.text or "I couldn't produce a text response."

    except Exception as error:
        answer = f"Gemini request failed: {error}"

    with st.chat_message("assistant"):
        st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
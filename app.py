import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import io
import json
from pathlib import Path
import time
from google import genai
from google.genai import types
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn

st.set_page_config(
    page_title="RetainCraft",
    page_icon="✦",
    layout="wide",
)

DEFAULT_PRICE = 1499.0
DEFAULT_DAYS = 3.0
GEMINI_MODELS = ["gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-2.5-flash"]
MODEL_JOBLIB_PATH = Path("retaincraft_triage_model.joblib")
DL_WEIGHTS_PATH = Path("retaincraft_dl_head.pt")
ID_TO_URGENCY = {0: "Low Risk", 1: "At Risk", 2: "High Urgency"}


class RetentionNeuralNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def fmt_int(val):
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        if pd.isna(val):
            return "—"
        return f"{int(round(val)):,}"
    return "—" if val in (None, "", "—") else str(val)


def fmt_inr(val):
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        if pd.isna(val):
            return "—"
        return f"₹{int(round(val)):,}"
    return "—" if val in (None, "", "—") else str(val)


def fmt_pct(val):
    if isinstance(val, (int, float, np.integer, np.floating)) and not isinstance(val, bool):
        if pd.isna(val):
            return "—"
        return f"{float(val):.1f}%"
    return "—" if val in (None, "", "—") else str(val)


def compute_retention_pulse(summary: dict | None, scored_df: pd.DataFrame | None) -> dict:
    if not summary or scored_df is None or scored_df.empty:
        return {
            "score": None,
            "color": "#B8A996",
            "bg": "#F6EFE6",
            "mood": "steady",
            "band": "Awaiting Data",
            "breakdown": "Paste a review or upload a CSV and click Analyze Reviews to calculate Retention Health Pulse.",
        }

    avg_churn = float(summary.get("avg_churn_pct", 30.0))
    total_rows = max(len(scored_df), 1)
    high_cnt = int(summary.get("high_urgency", 0))
    low_cnt = int(summary.get("low_risk", 0))

    raw_score = 100.0 - (avg_churn * 0.85) - ((high_cnt / total_rows) * 18.0) + ((low_cnt / total_rows) * 8.0)
    score = int(round(max(5.0, min(99.0, raw_score))))

    if score < 50:
        color = "#C93B2B"
        bg = "#FDECE8"
        mood = "concerned"
        band = "Urgent (<50)"
    elif score <= 75:
        color = "#C4820E"
        bg = "#FDF4E3"
        mood = "steady"
        band = "Watch (50–75)"
    else:
        color = "#15803D"
        bg = "#EEF6EE"
        mood = "happy"
        band = "Healthy (>75)"

    high_share = (high_cnt / total_rows) * 100.0
    low_share = (low_cnt / total_rows) * 100.0
    engine_tag = summary.get("engine_label", "ML + DL + GenAI")
    breakdown = (
        f"Pulse {score}/100 [{engine_tag}]: Avg churn {avg_churn:.1f}% | "
        f"Low-risk share {low_share:.1f}% (+lift) | High-urgency share {high_share:.1f}% (-drag)"
    )

    return {
        "score": score,
        "color": color,
        "bg": bg,
        "mood": mood,
        "band": band,
        "breakdown": breakdown,
    }


@st.cache_resource
def load_ml_and_dl_models():
    ml_pipe = None
    dl_net = None
    metrics = {}

    if MODEL_JOBLIB_PATH.exists():
        try:
            ml_pipe = joblib.load(MODEL_JOBLIB_PATH)
            print("Loaded scikit-learn ML pipeline for RetainCraft.")
        except Exception as err:
            print(f"Failed loading ML pipeline: {err}")
            ml_pipe = None

    if DL_WEIGHTS_PATH.exists():
        try:
            checkpoint = torch.load(DL_WEIGHTS_PATH, map_location="cpu")
            in_dim = int(checkpoint.get("input_dim", 0))
            n_cls = int(checkpoint.get("num_classes", 3))
            metrics = checkpoint.get("metrics", {}) or {}
            if in_dim > 0:
                net = RetentionNeuralNet(input_dim=in_dim, num_classes=n_cls)
                net.load_state_dict(checkpoint["state_dict"])
                net.eval()
                dl_net = net
                print("Loaded PyTorch Deep Learning model for RetainCraft.")
        except Exception as err:
            print(f"Failed loading PyTorch DL model: {err}")
            dl_net = None

    return ml_pipe, dl_net, metrics


def _find_best_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in df.columns:
        col_l = str(col).strip().lower()
        if any(cand.lower() in col_l for cand in candidates):
            return col
    return None


def score_reviews_dataframe(df_in: pd.DataFrame):
    df_work = df_in.copy()
    n_rows = len(df_work)

    if n_rows == 0:
        empty_summary = {
            "high_urgency": 0,
            "at_risk": 0,
            "low_risk": 0,
            "at_risk_revenue_inr": 0.0,
            "avg_churn_pct": 0.0,
            "total_goodwill_inr": 0.0,
            "engine_label": "ML + DL + GenAI",
            "model_metrics": {},
        }
        return df_work, empty_summary

    text_col = _find_best_column(
        df_work,
        [
            "review_text", "review", "feedback", "comment", "comments",
            "text", "body", "message", "description", "summary", "title", "notes",
        ],
    )
    if text_col is not None:
        review_series = df_work[text_col].fillna("").astype(str)
    else:
        obj_cols = df_work.select_dtypes(include=["object", "string"]).columns.tolist()
        if obj_cols:
            review_series = (
                df_work[obj_cols].fillna("").astype(str).agg(" - ".join, axis=1).str.strip(" -")
            )
        else:
            review_series = pd.Series([f"Row {i + 1}" for i in range(n_rows)], index=df_work.index)

    df_work["review_text"] = review_series

    if "review_id" not in df_work.columns:
        df_work["review_id"] = [f"REV-{i + 1:04d}" for i in range(n_rows)]

    price_col = _find_best_column(
        df_work,
        ["price_inr", "order_value", "amount", "price", "revenue", "total", "cost", "fare", "value"],
    )
    if price_col is not None:
        prices_series = pd.to_numeric(df_work[price_col], errors="coerce").fillna(DEFAULT_PRICE)
    else:
        num_cols = df_work.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            prices_series = pd.to_numeric(df_work[num_cols[0]], errors="coerce").abs().fillna(DEFAULT_PRICE)
        else:
            prices_series = pd.Series(DEFAULT_PRICE, index=df_work.index, dtype="float64")

    days_col = _find_best_column(
        df_work,
        ["days_since_delivery", "delivery_days", "days", "delay", "tat", "age", "tenure"],
    )
    if days_col is not None:
        days_series = pd.to_numeric(df_work[days_col], errors="coerce").fillna(DEFAULT_DAYS)
    else:
        days_series = pd.Series(DEFAULT_DAYS, index=df_work.index, dtype="float64")

    cat_col = _find_best_column(
        df_work, ["category", "product_category", "segment", "type", "department", "plan"]
    )
    category_series = (
        df_work[cat_col].fillna("General").astype(str)
        if cat_col is not None
        else pd.Series("General", index=df_work.index)
    )

    city_col = _find_best_column(df_work, ["city", "location", "region", "state", "country"])
    city_series = (
        df_work[city_col].fillna("Bengaluru").astype(str)
        if city_col is not None
        else pd.Series("Bengaluru", index=df_work.index)
    )

    df_work["price_inr"] = prices_series
    df_work["days_since_delivery"] = days_series
    df_work["category"] = category_series
    df_work["city"] = city_series

    model_input = pd.DataFrame(
        {
            "review_text": df_work["review_text"],
            "price_inr": df_work["price_inr"],
            "days_since_delivery": df_work["days_since_delivery"],
            "category": df_work["category"],
            "city": df_work["city"],
        }
    )

    ml_pipe, dl_net, metrics = load_ml_and_dl_models()
    ml_probs = None
    dl_probs = None

    if ml_pipe is not None and hasattr(ml_pipe, "predict_proba"):
        try:
            probs = ml_pipe.predict_proba(model_input)
            if probs.shape == (n_rows, 3):
                ml_probs = probs
        except Exception as err:
            print(f"ML predict_proba error: {err}")
            ml_probs = None

    if ml_pipe is not None and dl_net is not None and "prep" in ml_pipe.named_steps:
        try:
            x_feat = ml_pipe.named_steps["prep"].transform(model_input)
            if hasattr(x_feat, "toarray"):
                x_feat = x_feat.toarray()
            if x_feat.shape[1] == dl_net.network[0].in_features:
                with torch.no_grad():
                    logits = dl_net(torch.tensor(x_feat, dtype=torch.float32))
                    dl_probs = torch.softmax(logits, dim=1).numpy()
        except Exception as err:
            print(f"PyTorch DL inference error: {err}")
            dl_probs = None

    if ml_probs is not None and dl_probs is not None:
        blended_probs = (0.55 * ml_probs) + (0.45 * dl_probs)
        engine_label = "Trained ML (RandomForest) + DL (PyTorch MLP)"
    elif ml_probs is not None:
        blended_probs = ml_probs
        engine_label = "Trained ML Pipeline (RandomForest)"
    elif dl_probs is not None:
        blended_probs = dl_probs
        engine_label = "Trained DL Neural Net (PyTorch)"
    else:
        urgent_words = (
            "broken", "damaged", "late", "delay", "refund", "fake", "counterfeit",
            "heat", "burnt", "worst", "missing", "leaking", "horrible", "refused", "error", "fail",
        )
        risk_words = (
            "dull", "tight", "average", "flimsy", "missing", "delay", "okay", "dented", "slow", "issue",
        )
        fallback_rows = []
        for txt, d_days in zip(df_work["review_text"].str.lower(), df_work["days_since_delivery"]):
            if any(w in txt for w in urgent_words) or d_days >= 8:
                fallback_rows.append([0.08, 0.22, 0.70])
            elif any(w in txt for w in risk_words) or d_days >= 4:
                fallback_rows.append([0.18, 0.56, 0.26])
            else:
                fallback_rows.append([0.78, 0.15, 0.07])
        blended_probs = np.array(fallback_rows, dtype="float64")
        engine_label = "Heuristic Fallback (Run train_ml_dl_models.py to train ML + DL weights)"

    pred_ids = np.argmax(blended_probs, axis=1)
    urgency_labels = [ID_TO_URGENCY[int(i)] for i in pred_ids]

    churn_risk_pct = np.clip(
        np.round(((blended_probs[:, 1] * 0.45) + (blended_probs[:, 2] * 0.85)) * 100.0, 1),
        2.0,
        98.5,
    )

    goodwill_inr = []
    for lbl, price, c_pct in zip(urgency_labels, df_work["price_inr"], churn_risk_pct):
        p_val = float(price) if pd.notna(price) else DEFAULT_PRICE
        risk_factor = float(c_pct) / 100.0
        if lbl == "High Urgency":
            goodwill_inr.append(round(min(max(p_val * (0.15 + 0.10 * risk_factor), 150.0), 1500.0)))
        elif lbl == "At Risk":
            goodwill_inr.append(round(min(max(p_val * (0.06 + 0.08 * risk_factor), 75.0), 750.0)))
        else:
            goodwill_inr.append(0)

    df_work["urgency_class"] = urgency_labels
    df_work["churn_risk_pct"] = churn_risk_pct
    df_work["goodwill_credit_inr"] = goodwill_inr
    df_work["scoring_engine"] = engine_label

    high_count = int(sum(1 for x in urgency_labels if x == "High Urgency"))
    at_risk_count = int(sum(1 for x in urgency_labels if x == "At Risk"))
    low_count = int(sum(1 for x in urgency_labels if x == "Low Risk"))

    elevated_mask = df_work["urgency_class"].isin(["High Urgency", "At Risk"])
    at_risk_revenue_inr = float(df_work.loc[elevated_mask, "price_inr"].sum())
    avg_churn_pct = float(np.mean(churn_risk_pct)) if n_rows > 0 else 0.0
    total_goodwill_inr = float(df_work["goodwill_credit_inr"].sum())

    summary = {
        "high_urgency": high_count,
        "at_risk": at_risk_count,
        "low_risk": low_count,
        "at_risk_revenue_inr": at_risk_revenue_inr,
        "avg_churn_pct": avg_churn_pct,
        "total_goodwill_inr": total_goodwill_inr,
        "engine_label": engine_label,
        "model_metrics": metrics,
    }
    print(f"Scored {n_rows} rows using {engine_label}")
    return df_work, summary


def _get_raw_gemini_key() -> str:
    val = ""
    try:
        raw = st.secrets.get("GEMINI_API_KEY", "")
        if raw is not None:
            val = str(raw).strip()
    except Exception:
        val = ""
    if not val:
        val = str(os.getenv("GEMINI_API_KEY", "")).strip()
    return val


def get_gemini_client():
    api_key = _get_raw_gemini_key()
    if not api_key:
        return None
    try:
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def call_gemini_with_fallback(contents, config=None) -> str | None:
    client = get_gemini_client()
    if client is None:
        return None

    for model_name in GEMINI_MODELS:
        for attempt in range(2):
            try:
                if config is not None:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                else:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                    )
                txt = (resp.text or "").strip()
                if txt:
                    return txt
            except Exception as e:
                err_str = str(e)
                is_transient = ("503" in err_str) or ("UNAVAILABLE" in err_str) or ("429" in err_str)
                if is_transient and attempt == 0:
                    time.sleep(0.25)
                    continue
                break
    return None


def _fallback_theme(text: str) -> str:
    t = str(text).lower()
    if any(k in t for k in ["late", "delay", "slow", "tracking", "delivery"]):
        return "Logistics & Delivery Delay"
    if any(k in t for k in ["broken", "damaged", "leaking", "dented", "burnt", "heat"]):
        return "Damaged / Defective Item"
    if any(k in t for k in ["fake", "counterfeit", "wrong item", "missing"]):
        return "Authenticity / Fulfillment Mismatch"
    if any(k in t for k in ["tight", "size", "fit", "stiff", "flimsy"]):
        return "Product Fit & Build Quality"
    if any(k in t for k in ["refund", "support", "refused", "reply"]):
        return "Support & Refund Friction"
    return "Positive / General Feedback"


@st.cache_data(show_spinner=False)
def _cached_gemini_themes(sample_json: str) -> dict[int, str]:
    allowed_themes = [
        "Logistics & Delivery Delay",
        "Damaged / Defective Item",
        "Authenticity / Fulfillment Mismatch",
        "Product Fit & Build Quality",
        "Support & Refund Friction",
        "Positive / General Feedback",
    ]
    prompt = (
        f"Classify each item into one of these exact themes: {allowed_themes}. "
        f'Return ONLY a valid JSON list of objects with keys "idx" (int) and "theme" (str). '
        f"Items: {sample_json}"
    )
    raw_json = call_gemini_with_fallback(
        prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    mapped: dict[int, str] = {}
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, list):
                for item in parsed:
                    idx = item.get("idx")
                    th = item.get("theme")
                    if isinstance(idx, int) and th in allowed_themes:
                        mapped[idx] = th
        except Exception:
            pass
    return mapped


def tag_root_causes_and_chart(scored_df: pd.DataFrame, use_gemini: bool = True) -> pd.DataFrame:
    df_out = scored_df.copy()
    texts = df_out["review_text"].fillna("").astype(str).tolist()
    themes = [_fallback_theme(t) for t in texts]

    if use_gemini and len(texts) > 0 and get_gemini_client() is not None:
        sample_items = [
            {"idx": i, "text": texts[i][:160], "urgency": str(df_out.iloc[i]["urgency_class"])}
            for i in range(min(len(texts), 20))
        ]
        mapped = _cached_gemini_themes(json.dumps(sample_items))
        for idx, th in mapped.items():
            if 0 <= idx < len(themes):
                themes[idx] = th

    df_out["root_cause_theme"] = themes
    return df_out


def build_category_scorecards(scored_df: pd.DataFrame) -> list[dict]:
    theme_specs = [
        (
            "Logistics & Delivery Delay",
            "Delivery speed, tracking updates, and dispatch timing.",
            "Timely arrivals keep repeat orders steady; delays raise churn.",
        ),
        (
            "Damaged / Defective Item",
            "Item condition, safety, and outer packaging integrity.",
            "Damaged or faulty goods need quick replacement to save trust.",
        ),
        (
            "Authenticity / Fulfillment Mismatch",
            "Exact item match, completeness, and genuine quality.",
            "Wrong or missing items require fast resolution and verification.",
        ),
        (
            "Product Fit & Build Quality",
            "Sizing accuracy, sturdiness, and material feel.",
            "Fit or finish issues can often be solved with exchange or guidance.",
        ),
        (
            "Support & Refund Friction",
            "Resolution speed, refund clarity, and support responsiveness.",
            "Smooth support turns complaints into loyal repeat customers.",
        ),
        (
            "Positive / General Feedback",
            "Overall satisfaction, smooth delivery, and repeat intent.",
            "Healthy baseline feedback to reinforce with loyalty nudges.",
        ),
    ]
    total = max(len(scored_df), 1)
    counts = (
        scored_df["root_cause_theme"].value_counts().to_dict()
        if "root_cause_theme" in scored_df.columns
        else {}
    )
    cards = []
    for name, focus, note in theme_specs:
        cnt = int(counts.get(name, 0))
        share = cnt / total
        if name == "Positive / General Feedback":
            score_5 = round(min(5.0, max(2.5, 3.2 + share * 3.0)), 1)
        else:
            score_5 = round(max(1.5, min(4.8, 4.7 - share * 4.5)), 1)
        cards.append(
            {
                "theme": name,
                "count": cnt,
                "score": f"{score_5}/5",
                "summary": f"{cnt} mentions ({share * 100:.1f}%) — {focus} {note}",
            }
        )
    return cards


def build_strengths_and_complaints(scored_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    low_df = scored_df[scored_df["urgency_class"] == "Low Risk"]
    risk_df = scored_df[scored_df["urgency_class"].isin(["High Urgency", "At Risk"])]

    strengths = []
    for txt in low_df["review_text"].dropna().astype(str).head(4):
        clean = txt.strip()
        if clean:
            strengths.append(clean[:110])
    if not strengths:
        strengths = ["Consistent fulfillment across low-risk rows."]

    complaints = []
    if "root_cause_theme" in risk_df.columns and not risk_df.empty:
        for th, cnt in risk_df["root_cause_theme"].value_counts().head(4).items():
            if th != "Positive / General Feedback":
                complaints.append(f"{th} ({int(cnt)})")
    if not complaints:
        for txt in risk_df["review_text"].dropna().astype(str).head(4):
            clean = txt.strip()
            if clean:
                complaints.append(clean[:110])
    if not complaints:
        complaints = ["No elevated-risk complaints in this batch."]

    return strengths, complaints


def _local_insights_fallback(scored_df: pd.DataFrame, summary: dict, file_label: str) -> str:
    top_theme = "General Feedback"
    if "root_cause_theme" in scored_df.columns and not scored_df["root_cause_theme"].empty:
        top_theme = str(scored_df["root_cause_theme"].value_counts().index[0])

    return (
        f"- **Batch ({file_label}):** {fmt_int(len(scored_df))} rows — "
        f"{fmt_int(summary.get('high_urgency'))} High Urgency, {fmt_int(summary.get('at_risk'))} At Risk, "
        f"{fmt_int(summary.get('low_risk'))} Low Risk (top theme: {top_theme}).\n"
        f"- **Exposure:** {fmt_inr(summary.get('at_risk_revenue_inr'))} at-risk value; "
        f"{fmt_pct(summary.get('avg_churn_pct'))} avg churn risk; "
        f"{fmt_inr(summary.get('total_goodwill_inr'))} goodwill pool."
    )


@st.cache_data(show_spinner=False)
def _cached_insights(prompt: str, fallback_text: str) -> str:
    ai_text = call_gemini_with_fallback(prompt)
    return ai_text if ai_text else fallback_text


def generate_genai_insights(scored_df: pd.DataFrame, summary: dict, file_label: str = "uploaded dataset") -> str:
    fallback = _local_insights_fallback(scored_df, summary, file_label)
    if get_gemini_client() is None:
        return fallback

    numeric_cols = scored_df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_stats = {}
    for col in numeric_cols[:6]:
        s = pd.to_numeric(scored_df[col], errors="coerce").dropna()
        if not s.empty:
            numeric_stats[col] = {
                "mean": round(float(s.mean()), 2),
                "min": round(float(s.min()), 2),
                "max": round(float(s.max()), 2),
                "sum": round(float(s.sum()), 2),
            }

    sample_rows = scored_df.head(4).to_dict(orient="records")
    prompt = f"""
Analyze this customer review & retention batch and return 4 concise bullet points:
1. Main patterns across customer feedback and metrics.
2. Key complaint and churn risk drivers.
3. Priority support & retention actions.
4. Practical next steps for the team.

Source: {file_label}
Rows: {len(scored_df)}
Summary: {summary}
Numeric Stats: {numeric_stats}
Sample Rows: {sample_rows}
""".strip()

    return _cached_insights(prompt, fallback)


@st.cache_data(show_spinner=False)
def _cached_playbook(prompt: str, fallback_text: str) -> str:
    ai_text = call_gemini_with_fallback(prompt)
    return ai_text if ai_text else fallback_text


def generate_retention_playbook(scored_df: pd.DataFrame, summary: dict) -> str:
    fallback = (
        f"- **High Urgency ({fmt_int(summary.get('high_urgency'))}):** Fast replacement/refund + priority follow-up with capped goodwill.\n"
        f"- **At Risk ({fmt_int(summary.get('at_risk'))}):** Proactive outreach, delivery/fit fix, and targeted loyalty offer.\n"
        f"- **Low Risk ({fmt_int(summary.get('low_risk'))}):** Low-cost repeat-purchase or loyalty nudge."
    )
    if get_gemini_client() is None:
        return fallback

    sample_rows = scored_df.head(5).to_dict(orient="records")
    prompt = f"""
Create a concise Retention Playbook & Offer Strategy for these triage results.
Show when to use non-monetary retention actions vs. goodwill credits to protect margin.

Summary: {summary}
Sample Rows: {sample_rows}
""".strip()

    return _cached_playbook(prompt, fallback)


def draft_personalized_goodwill_and_email(row_dict: dict) -> str:
    gw_val = fmt_inr(row_dict.get("goodwill_credit_inr", 0))
    order_val = fmt_inr(row_dict.get("price_inr", DEFAULT_PRICE))
    rev_id = row_dict.get("review_id", "Ticket")
    urgency = row_dict.get("urgency_class", "At Risk")
    churn_val = fmt_pct(row_dict.get("churn_risk_pct", 0))
    theme = row_dict.get("root_cause_theme", "Customer Experience")

    prompt = f"""
Create a personalized retention package for this customer record in two clear sections:
1. **Personalized Goodwill Offer** (exact goodwill amount {gw_val}, why it fits {urgency} / {churn_val} churn risk on a {order_val} order, and how to apply it cleanly)
2. **Personalized Email** (include a clear **Subject:** line and a warm, specific customer email body addressing {theme} and offering {gw_val} goodwill)

Record: {row_dict}
""".strip()

    ai_text = call_gemini_with_fallback(prompt)
    if ai_text:
        return ai_text

    return (
        f"**Personalized Goodwill Offer:** Issue **{gw_val}** goodwill credit on order/ticket **{rev_id}** "
        f"(order value {order_val}, urgency **{urgency}**, churn risk **{churn_val}**).\n\n"
        f"**Personalized Email**\n"
        f"**Subject:** Making things right for your order ({rev_id})\n\n"
        f"Hello,\n\n"
        f"We are sorry for the inconvenience regarding **{theme}** on your recent order ({order_val}). "
        f"As a gesture of goodwill, we have added **{gw_val}** in credit to your account and prioritized your case "
        f"with our care team.\n\nWarm regards,\nRetainCraft Care Team"
    )


def draft_customer_and_escalation(row_dict: dict) -> str:
    prompt = f"""
Write two short sections for this ticket:
1. **Customer Reply** (empathetic, clear, action-oriented)
2. **Internal Escalation Note** (priority, root cause, goodwill guidance)

Record: {row_dict}
""".strip()

    ai_text = call_gemini_with_fallback(prompt)
    if ai_text:
        return ai_text

    return (
        "**Customer Reply:** We apologize for the issue with your order "
        f"({row_dict.get('review_id', 'Ticket')}) and are prioritizing a resolution now.\n\n"
        "**Internal Escalation Note:** Urgency="
        f"{row_dict.get('urgency_class', 'N/A')}, Churn Risk={row_dict.get('churn_risk_pct', 'N/A')}%, "
        f"Goodwill={fmt_inr(row_dict.get('goodwill_credit_inr', 0))}."
    )


def _extract_matching_reviews_table(question: str, scored_df: pd.DataFrame) -> pd.DataFrame | None:
    q = question.lower()
    pos_words = ["great", "good", "love", "loved", "best", "reliable", "smooth", "happy", "satisfied", "fits", "fast", "authentic", "fresh", "helpful"]
    neg_words = ["refund", "late", "delay", "damaged", "broken", "counterfeit", "fake", "flimsy", "tight", "duller", "worst", "leaking", "burnt"]

    if any(k in q for k in ["positive", "good review", "happy", "praise", "best review", "top 3 positive", "top three positive"]):
        low_df = scored_df[scored_df["urgency_class"] == "Low Risk"].copy()
        if low_df.empty:
            low_df = scored_df.copy()
        pos_scores = low_df["review_text"].fillna("").astype(str).apply(
            lambda t: sum(1 for w in pos_words if w in t.lower())
        )
        low_df = low_df.assign(_pos_score=pos_scores).sort_values(by=["_pos_score", "churn_risk_pct"], ascending=[False, True])
        return low_df[["review_id", "review_text"]].head(3).reset_index(drop=True)

    if any(k in q for k in ["negative", "complaint", "bad review", "urgent", "high urgency"]):
        hi_df = scored_df[scored_df["urgency_class"] == "High Urgency"].copy()
        if hi_df.empty:
            hi_df = scored_df.copy()
        neg_scores = hi_df["review_text"].fillna("").astype(str).apply(
            lambda t: sum(1 for w in neg_words if w in t.lower())
        )
        hi_df = hi_df.assign(_neg_score=neg_scores).sort_values(by=["_neg_score", "churn_risk_pct"], ascending=[False, False])
        return hi_df[["review_id", "review_text"]].head(3).reset_index(drop=True)

    if any(k in q for k in ["top 3", "top three", "sample", "reviews"]):
        return scored_df[["review_id", "review_text"]].head(3).reset_index(drop=True)

    return None


def ask_data_copilot(question: str, scored_df: pd.DataFrame, summary: dict) -> tuple[str, pd.DataFrame | None]:
    result_table = _extract_matching_reviews_table(question, scored_df)

    theme_counts = (
        scored_df["root_cause_theme"].value_counts().to_dict()
        if "root_cause_theme" in scored_df.columns
        else {}
    )
    cat_counts = (
        scored_df["category"].value_counts().head(6).to_dict()
        if "category" in scored_df.columns
        else {}
    )
    sample_rows = scored_df.head(10).to_dict(orient="records")

    prompt = f"""
Answer this question concisely and directly using the scored dataset below.
If the user asks for specific reviews (like top positive reviews), list their exact review_id and review_text clearly.

Question: {question}
Total Rows: {len(scored_df)}
Summary: {summary}
Themes: {theme_counts}
Categories: {cat_counts}
Sample Rows: {sample_rows}
""".strip()

    ai_text = call_gemini_with_fallback(prompt)
    if ai_text:
        return ai_text, result_table

    if result_table is not None and not result_table.empty:
        return f"Showing top {len(result_table)} matching reviews for: **{question}**", result_table

    top_themes_str = ", ".join(f"{k} ({v})" for k, v in list(theme_counts.items())[:3]) or "N/A"
    fallback_msg = (
        f"**Summary for:** {question}\n"
        f"- **Rows:** {fmt_int(len(scored_df))} ({fmt_int(summary.get('high_urgency'))} High Urgency, "
        f"{fmt_int(summary.get('at_risk'))} At Risk, {fmt_int(summary.get('low_risk'))} Low Risk)\n"
        f"- **At-Risk Value:** {fmt_inr(summary.get('at_risk_revenue_inr'))} | **Goodwill Pool:** {fmt_inr(summary.get('total_goodwill_inr'))} | **Top Themes:** {top_themes_str}"
    )
    return fallback_msg, None


def _prepare_image_part(raw_bytes: bytes, mime_type: str | None) -> tuple[types.Part, dict]:
    meta = {"width": 0, "height": 0, "kb": round(len(raw_bytes) / 1024, 1), "format": "JPEG"}
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        w, h = img.size
        meta["width"] = w
        meta["height"] = h
        if img.mode in ("RGBA", "P", "LA"):
            bg = Image.new("RGB", img.size, (255, 255, 255))
            if img.mode == "P":
                img = img.convert("RGBA")
            bg.paste(img, mask=img.split()[-1] if "A" in img.mode else None)
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")

        max_side = 1024
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82, optimize=True)
        clean_bytes = buf.getvalue()
        return types.Part.from_bytes(data=clean_bytes, mime_type="image/jpeg"), meta
    except Exception:
        safe_mime = mime_type if mime_type and mime_type.startswith("image/") else "image/jpeg"
        if safe_mime == "image/jpg":
            safe_mime = "image/jpeg"
        return types.Part.from_bytes(data=raw_bytes, mime_type=safe_mime), meta


def inspect_defect_photo_with_gemini(image_bytes: bytes, mime_type: str, context_note: str, file_name: str = "uploaded_photo") -> str:
    img_part, meta = _prepare_image_part(image_bytes, mime_type)
    prompt = f"""
Inspect this uploaded product or packaging photo for customer retention & QA triage.
Provide a clear, structured response covering:
1. **Visible Condition & Defect Findings** (what is visible on the item/packaging/label)
2. **Severity & Churn Risk** (Low / Medium / High and why)
3. **Recommended Retention Action** (Instant Replacement, Refund, Goodwill Credit, or QA Escalation)

Uploaded File: {file_name} ({meta['width']}x{meta['height']}px, {meta['kb']} KB)
Context Note: {context_note or "Customer defect photo inspection"}
""".strip()

    ai_text = call_gemini_with_fallback([img_part, prompt])
    if ai_text:
        return ai_text

    note_l = (context_note or "").lower()
    is_severe = any(k in note_l for k in ["broken", "burnt", "leak", "leaking", "torn", "cracked", "fake", "damaged"])
    severity = "High" if is_severe else "Medium"
    action = "Instant Replacement / Refund + Capped Goodwill" if is_severe else "Targeted Goodwill / Exchange Offer"
    dims_str = f"{meta['width']}×{meta['height']}px, {meta['kb']} KB" if meta["width"] else f"{meta['kb']} KB"

    return (
        f"**Defect Inspection Report (`{file_name}` — {dims_str}):**\n"
        f"- **Visible Findings:** Image received and processed for inspection"
        f"{f' with note: *{context_note}*' if context_note else ''}.\n"
        f"- **Severity & Churn Impact:** **{severity}** — visual defect evidence indicates elevated churn risk if unresolved.\n"
        f"- **Recommended Action:** **{action}**."
    )


def render_live_comment_ticker():
    html_code = """
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
          background: transparent;
          font-family: system-ui, -apple-system, sans-serif;
          overflow: hidden;
        }
        .ticker-bar {
          background: #DCE8D8;
          border: 1px solid #C2D5BD;
          border-radius: 14px;
          padding: 10px 18px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 14px;
          color: #233823;
        }
        .comment-stage {
          display: flex;
          align-items: center;
          gap: 12px;
          flex: 1;
          min-width: 0;
        }
        .stars {
          color: #2F6B36;
          font-size: 0.95rem;
          letter-spacing: 1px;
          white-space: nowrap;
        }
        .comment-text {
          font-size: 0.92rem;
          font-weight: 700;
          color: #1F2E1F;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
          transition: opacity 0.35s ease, transform 0.35s ease;
        }
        .comment-tag {
          font-size: 0.75rem;
          font-weight: 700;
          background: #FFFDF9;
          color: #2B1810;
          border: 1px solid #C7B7A3;
          border-radius: 999px;
          padding: 3px 10px;
          white-space: nowrap;
        }
        .fade-out {
          opacity: 0;
          transform: translateY(-4px);
        }
      </style>
    </head>
    <body>
      <div class="ticker-bar">
        <div class="comment-stage">
          <span id="starsEl" class="stars">★★★★★</span>
          <span id="commentEl" class="comment-text">Had a great experience — fast delivery and crisp finish.</span>
        </div>
        <span id="tagEl" class="comment-tag">Low Risk</span>
      </div>
      <script>
        const items = [
          { stars: "★★★★★", text: "Had a great experience — fast delivery and crisp finish.", tag: "Low Risk" },
          { stars: "★★★☆☆", text: "Could be improved — sizing runs slightly tight on first try.", tag: "At Risk" },
          { stars: "★★☆☆☆", text: "Delivery arrived late — tracking stayed stuck for days.", tag: "High Urgency" },
          { stars: "★★★★★", text: "Super helpful support — resolved my question in minutes.", tag: "Low Risk" },
          { stars: "★★★☆☆", text: "Could be improved — outer box had a small dent on arrival.", tag: "At Risk" },
          { stars: "★★★★☆", text: "Loved the packaging and smooth doorstep exchange.", tag: "Low Risk" }
        ];
        let idx = 0;
        const starsEl = document.getElementById("starsEl");
        const commentEl = document.getElementById("commentEl");
        const tagEl = document.getElementById("tagEl");

        setInterval(() => {
          commentEl.classList.add("fade-out");
          setTimeout(() => {
            idx = (idx + 1) % items.length;
            starsEl.textContent = items[idx].stars;
            commentEl.textContent = items[idx].text;
            tagEl.textContent = items[idx].tag;
            commentEl.classList.remove("fade-out");
          }, 220);
        }, 2400);
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=58, scrolling=False)


def render_pulse_and_robot_hero(
    pulse: dict,
    batch_name: str = "—",
    rows_label: str = "—",
    goodwill_label: str = "—",
    robot_state: str = "Idle",
    boost: bool = False,
):
    raw_score = pulse["score"]
    has_score = raw_score is not None
    score = int(raw_score) if has_score else 0
    display_score = str(score) if has_score else "—"
    color = pulse["color"]
    mood = pulse["mood"]
    band = pulse["band"]
    breakdown = pulse["breakdown"].replace('"', "&quot;")
    radius = 52
    circumference = 2 * 3.14159265 * radius
    dash_offset = circumference * (1.0 - (score / 100.0)) if has_score else circumference
    boost_js = "true" if boost else "false"

    if not has_score:
        mouth_path = "M234 96 L250 96"
        mood_label = "Ready"
    elif mood == "concerned":
        mouth_path = "M234 99 Q242 92 250 99"
        mood_label = "Concerned"
    elif mood == "steady":
        mouth_path = "M234 96 L250 96"
        mood_label = "Steady"
    else:
        mouth_path = "M234 94 Q242 102 250 94"
        mood_label = "Happy"

    state_badge_text = f"{robot_state} · {mood_label}"
    safe_batch = str(batch_name).replace("<", "&lt;").replace(">", "&gt;")
    sub_label = "/ 100" if has_score else ""

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
          background: transparent;
          font-family: system-ui, -apple-system, sans-serif;
          color: #2B1810;
          overflow: hidden;
        }}
        .hero-wrap {{
          display: grid;
          grid-template-columns: 185px 1fr 330px;
          align-items: center;
          gap: 16px;
          padding: 6px 12px;
          height: 215px;
        }}
        .pulse-box {{
          position: relative;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          cursor: pointer;
        }}
        .pulse-ring-wrap {{
          position: relative;
          width: 126px;
          height: 126px;
          display: flex;
          align-items: center;
          justify-content: center;
        }}
        .pulse-center {{
          position: absolute;
          text-align: center;
        }}
        .pulse-num {{
          font-size: 1.95rem;
          font-weight: 800;
          color: #2B1810;
          line-height: 1;
        }}
        .pulse-sub {{
          font-size: 0.7rem;
          font-weight: 700;
          color: #5C4536;
          margin-top: 3px;
        }}
        .pulse-title {{
          font-size: 0.84rem;
          font-weight: 800;
          color: #2B1810;
          margin-top: 5px;
        }}
        .tooltip-card {{
          display: none;
          position: absolute;
          top: 132px;
          left: 10px;
          width: 270px;
          background: #2B1810;
          color: #FFFDF9;
          font-size: 0.76rem;
          line-height: 1.35;
          padding: 8px 10px;
          border-radius: 10px;
          z-index: 20;
          box-shadow: 0 8px 20px rgba(43, 24, 16, 0.22);
        }}
        .pulse-box:hover .tooltip-card {{
          display: block;
        }}
        .center-hub {{
          background: #FFFDF9;
          border: 1px solid #E3D5C3;
          border-left: 4px solid #7C8B6F;
          border-radius: 16px;
          padding: 14px 16px;
          display: flex;
          flex-direction: column;
          gap: 10px;
          box-shadow: 0 4px 14px rgba(43, 24, 16, 0.04);
        }}
        .hub-top-row {{
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }}
        .hub-title {{
          font-size: 0.92rem;
          font-weight: 800;
          color: #2B1810;
        }}
        .hub-band {{
          font-size: 0.75rem;
          font-weight: 700;
          padding: 3px 9px;
          border-radius: 999px;
          background: {pulse["bg"]};
          color: {color};
          border: 1px solid {color};
        }}
        .hub-stats {{
          display: grid;
          grid-template-columns: repeat(3, 1fr);
          gap: 8px;
        }}
        .hub-stat {{
          background: #F8F2EA;
          border: 1px solid #E8DCCB;
          border-radius: 10px;
          padding: 8px 10px;
        }}
        .hub-stat-k {{
          font-size: 0.7rem;
          color: #6A5344;
          font-weight: 600;
        }}
        .hub-stat-v {{
          font-size: 0.9rem;
          color: #2B1810;
          font-weight: 800;
          margin-top: 2px;
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }}
        .hub-bottom-row {{
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          font-size: 0.75rem;
          color: #564134;
        }}
        .boost-btn {{
          background: #6E3B1E;
          color: #FFFDF9;
          border: none;
          border-radius: 999px;
          padding: 6px 12px;
          font-size: 0.75rem;
          font-weight: 700;
          cursor: pointer;
          white-space: nowrap;
        }}
        .boost-btn:hover {{
          background: #522A14;
        }}
        .robot-stage {{
          position: relative;
          width: 100%;
          height: 205px;
          display: flex;
          flex-direction: column;
          align-items: center;
          justify-content: center;
          cursor: pointer;
        }}
        .state-chip {{
          font-size: 0.74rem;
          font-weight: 700;
          background: #FFFDF9;
          border: 1px solid #DFD0BE;
          color: #4A3224;
          padding: 3px 10px;
          border-radius: 999px;
          margin-bottom: 2px;
        }}
        @keyframes glide {{
          0%, 100% {{ transform: translateX(0px) translateY(0px); }}
          50% {{ transform: translateX(9px) translateY(-3px); }}
        }}
        @keyframes spinWork {{
          0% {{ transform: rotate(-3deg) scale(1.02); }}
          50% {{ transform: rotate(3deg) scale(1.04); }}
          100% {{ transform: rotate(-3deg) scale(1.02); }}
        }}
        @keyframes waveArm {{
          0%, 100% {{ transform: rotate(0deg); }}
          50% {{ transform: rotate(-16deg); }}
        }}
        @keyframes wheelSpin {{
          0% {{ transform: rotate(0deg); }}
          100% {{ transform: rotate(360deg); }}
        }}
        @keyframes burstMove {{
          0% {{ transform: translateX(0px) rotate(0deg) scale(1); }}
          25% {{ transform: translateX(16px) rotate(3deg) scale(1.05); }}
          50% {{ transform: translateX(-8px) rotate(-3deg) scale(1.02); }}
          75% {{ transform: translateX(12px) rotate(2deg) scale(1.04); }}
          100% {{ transform: translateX(0px) rotate(0deg) scale(1); }}
        }}
        .mover {{
          animation: glide 2.5s ease-in-out infinite;
          transform-origin: center;
        }}
        .robot-stage.analyzing .mover {{
          animation: spinWork 0.65s ease-in-out infinite;
        }}
        .robot-stage.burst .mover {{
          animation: burstMove 0.85s ease-in-out 2;
        }}
        .wave-hand {{
          transform-box: fill-box;
          transform-origin: bottom center;
          animation: waveArm 1.4s ease-in-out infinite;
        }}
        .wheel {{
          transform-box: fill-box;
          transform-origin: center;
          animation: wheelSpin 2.2s linear infinite;
        }}
      </style>
    </head>
    <body>
      <div class="hero-wrap">
        <div class="pulse-box" title="{breakdown}">
          <div class="pulse-ring-wrap">
            <svg width="126" height="126" viewBox="0 0 132 132">
              <circle cx="66" cy="66" r="{radius}" fill="none" stroke="#E5D8C7" stroke-width="11"/>
              <circle
                cx="66" cy="66" r="{radius}" fill="none"
                stroke="{color}" stroke-width="11" stroke-linecap="round"
                stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}"
                transform="rotate(-90 66 66)"
                style="transition: stroke-dashoffset 0.7s ease, stroke 0.4s ease;"
              />
            </svg>
            <div class="pulse-center">
              <div class="pulse-num" id="pulseVal">{display_score}</div>
              <div class="pulse-sub">{sub_label}</div>
            </div>
          </div>
          <div class="pulse-title">Retention Health Pulse</div>
          <div class="tooltip-card">{breakdown}</div>
        </div>

        <div class="center-hub">
          <div class="hub-top-row">
            <span class="hub-title">Retention Command Hub</span>
            <span class="hub-band">{band}</span>
          </div>
          <div class="hub-stats">
            <div class="hub-stat">
              <div class="hub-stat-k">Batch</div>
              <div class="hub-stat-v">{safe_batch}</div>
            </div>
            <div class="hub-stat">
              <div class="hub-stat-k">Rows</div>
              <div class="hub-stat-v">{rows_label}</div>
            </div>
            <div class="hub-stat">
              <div class="hub-stat-k">Goodwill Pool</div>
              <div class="hub-stat-v">{goodwill_label}</div>
            </div>
          </div>
          <div class="hub-bottom-row">
            <span>Bands: &lt;50 Red · 50–75 Amber · &gt;75 Green</span>
            <button class="boost-btn" onclick="triggerBurst()">Boost Basket</button>
          </div>
        </div>

        <div id="robotStage" class="robot-stage {'analyzing' if robot_state == 'Analyzing...' else ''}" onclick="triggerBurst()">
          <div class="state-chip">{state_badge_text}</div>
          <svg viewBox="0 0 360 185" width="100%" height="178" xmlns="http://www.w3.org/2000/svg">
            <ellipse cx="185" cy="168" rx="130" ry="9" fill="#5C3317" opacity="0.14"/>
            <g class="mover">
              <line x1="226" y1="24" x2="226" y2="44" stroke="#2B1810" stroke-width="3" stroke-linecap="round"/>
              <circle cx="226" cy="21" r="5" fill="{color}"/>
              <rect x="190" y="44" width="72" height="54" rx="17" fill="#2B1810"/>
              <rect x="199" y="53" width="54" height="32" rx="9" fill="#FFFDF9"/>
              <circle cx="215" cy="69" r="4.2" fill="#7C4722"/>
              <circle cx="239" cy="69" r="4.2" fill="#7C4722"/>
              <path d="{mouth_path}" stroke="#2B1810" stroke-width="2.5" fill="none" stroke-linecap="round"/>
              <rect x="200" y="102" width="52" height="26" rx="9" fill="#E6D7C3" stroke="#2B1810" stroke-width="2"/>

              <path d="M200 114 L168 128" stroke="#2B1810" stroke-width="4" stroke-linecap="round"/>
              <g class="wave-hand">
                <path d="M252 110 L276 92" stroke="#2B1810" stroke-width="4" stroke-linecap="round"/>
                <circle cx="278" cy="90" r="5.5" fill="#C86D3B" stroke="#2B1810" stroke-width="1.5"/>
              </g>

              <path d="M84 120 L170 120 L160 154 L94 154 Z" fill="#8C4A27" stroke="#2B1810" stroke-width="2.2"/>
              <path d="M97 120 Q127 92 157 120" stroke="#2B1810" stroke-width="2.4" fill="none"/>
              <line x1="107" y1="126" x2="111" y2="148" stroke="#FFFDF9" stroke-width="1.8" opacity="0.85"/>
              <line x1="127" y1="126" x2="127" y2="148" stroke="#FFFDF9" stroke-width="1.8" opacity="0.85"/>
              <line x1="147" y1="126" x2="143" y2="148" stroke="#FFFDF9" stroke-width="1.8" opacity="0.85"/>

              <g class="wheel">
                <circle cx="104" cy="162" r="7" fill="#2B1810"/>
                <circle cx="104" cy="162" r="2.2" fill="#E6D7C3"/>
              </g>
              <g class="wheel">
                <circle cx="148" cy="162" r="7" fill="#2B1810"/>
                <circle cx="148" cy="162" r="2.2" fill="#E6D7C3"/>
              </g>
            </g>

            <rect x="294" y="122" width="11" height="34" rx="3.5" fill="#C9B7A3"/>
            <rect x="311" y="102" width="11" height="54" rx="3.5" fill="#9A6842"/>
            <rect x="328" y="80" width="11" height="76" rx="3.5" fill="#5C3317"/>
          </svg>
        </div>
      </div>
      <script>
        const stage = document.getElementById("robotStage");
        function triggerBurst() {{
          stage.classList.remove("burst");
          void stage.offsetWidth;
          stage.classList.add("burst");
        }}
        if ({boost_js}) {{
          triggerBurst();
        }}
        const hasScore = {"true" if has_score else "false"};
        if (hasScore) {{
          const target = {score};
          const el = document.getElementById("pulseVal");
          let cur = Math.max(0, target - 18);
          const step = Math.max(1, Math.ceil((target - cur) / 14));
          const timer = setInterval(() => {{
            cur = Math.min(target, cur + step);
            el.textContent = cur;
            if (cur >= target) clearInterval(timer);
          }}, 28);
        }}
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=215, scrolling=False)


for k, v in {
    "scored_table": None,
    "scored_summary": None,
    "genai_insights": None,
    "playbook_text": None,
    "reply_draft": None,
    "goodwill_email_draft": None,
    "copilot_answer": None,
    "copilot_table": None,
    "defect_report": None,
    "uploaded_df": None,
    "uploaded_name": None,
    "active_page": "Triage & KPIs",
    "robot_state": "Idle",
    "basket_boost": False,
    "quick_review_input": "",
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

st.markdown(
    """
    <style>
    @keyframes cacaoReveal {
        0% { opacity: 0; transform: translateY(10px); }
        100% { opacity: 1; transform: translateY(0px); }
    }
    @keyframes kpiPop {
        0% { opacity: 0.45; transform: scale(0.97); }
        100% { opacity: 1; transform: scale(1); }
    }
    .stApp {
        background: linear-gradient(180deg, #FBF8F3 0%, #F4EDE2 100%);
        color: #2B1810;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    button[data-testid="stBaseButton-secondary"],
    .stButton > button[kind="secondary"] {
        background: #FFFDF9 !important;
        color: #2B1810 !important;
        border: 1px solid #DFD2C0 !important;
        border-radius: 999px !important;
        font-weight: 600 !important;
        transition: all 0.16s ease !important;
    }
    button[data-testid="stBaseButton-secondary"]:hover,
    .stButton > button[kind="secondary"]:hover {
        background: #F1E6D6 !important;
        border-color: #6E3B1E !important;
    }
    button[data-testid="stBaseButton-primary"],
    .stButton > button[kind="primary"] {
        background: #2F4F2F !important;
        color: #FFFDF9 !important;
        border: 1px solid #223A22 !important;
        border-radius: 999px !important;
        font-weight: 700 !important;
        transition: all 0.16s ease !important;
    }
    button[data-testid="stBaseButton-primary"]:hover,
    .stButton > button[kind="primary"]:hover {
        background: #233C23 !important;
    }
    [data-testid="stTextInput"] input {
        background-color: #FFFDF9 !important;
        color: #2B1810 !important;
        border: 1px solid #D8C9B5 !important;
        border-radius: 999px !important;
        padding: 10px 18px !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFDF9 !important;
        color: #2B1810 !important;
        border: 1px solid #D8C9B5 !important;
        border-radius: 14px !important;
        padding: 8px 14px !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #6E3B1E !important;
        color: #FFFDF9 !important;
        border: none !important;
        border-radius: 8px !important;
    }
    .top-brand-left {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #2B1810;
        padding-top: 4px;
    }
    .top-help-right {
        text-align: right;
        font-size: 0.9rem;
        font-weight: 600;
        color: #4A3224;
        padding-top: 8px;
    }
    .hero-center-block {
        text-align: center;
        padding: 4px 0 10px 0;
        animation: cacaoReveal 0.45s ease-out both;
    }
    .hero-main-title {
        font-size: 2.15rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #2B1810;
        margin-bottom: 6px;
    }
    .hero-sub-copy {
        font-size: 0.96rem;
        color: #564134;
        margin-bottom: 10px;
    }
    .positive-banner {
        background: #FFFDF9;
        border: 1px solid #E4D7C5;
        border-left: 4px solid #2F4F2F;
        border-radius: 16px;
        padding: 16px 20px;
        margin-top: 22px;
        margin-bottom: 14px;
        box-shadow: 0 4px 16px rgba(43, 24, 16, 0.04);
        animation: cacaoReveal 0.45s ease-out both;
    }
    .positive-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin-top: 10px;
    }
    .pos-item {
        background: #F9F4EC;
        border: 1px solid #EADFD0;
        border-radius: 12px;
        padding: 10px 12px;
        font-size: 0.85rem;
        color: #3A2519;
        line-height: 1.4;
    }
    .metric-high {
        background: #FDECE8;
        border: 1px solid #E9B6AA;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
        animation: kpiPop 0.4s ease-out both;
    }
    .metric-risk {
        background: #FDF4E3;
        border: 1px solid #E8CFA2;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
        animation: kpiPop 0.45s ease-out both;
    }
    .metric-low {
        background: #EEF6EE;
        border: 1px solid #BBD8BC;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
        animation: kpiPop 0.5s ease-out both;
    }
    .metric-neutral {
        background: #FFFDF9;
        border: 1px solid #E2D5C3;
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 12px;
        animation: kpiPop 0.55s ease-out both;
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 700;
        color: #4A3224;
        margin-bottom: 6px;
    }
    .metric-num {
        font-size: 1.75rem;
        font-weight: 800;
        color: #2B1810;
        line-height: 1.15;
    }
    .cat-card {
        background: #FFFDF9;
        border: 1px solid #E4D7C5;
        border-left: 4px solid #7C8B6F;
        border-radius: 14px;
        padding: 14px;
        margin-bottom: 10px;
        transition: transform 0.16s ease, border-color 0.16s ease;
    }
    .cat-card:hover {
        transform: translateY(-2px);
        border-color: #6E3B1E;
    }
    .cat-header {
        display: flex;
        justify-content: space-between;
        font-weight: 700;
        color: #2B1810;
        margin-bottom: 4px;
    }
    .cat-score {
        font-weight: 800;
        color: #6E3B1E;
    }
    .cat-desc {
        font-size: 0.86rem;
        color: #564134;
        line-height: 1.45;
    }
    .info-box {
        background: #FFFDF9;
        border: 1px solid #E4D7C5;
        border-left: 4px solid #7C8B6F;
        border-radius: 14px;
        padding: 16px;
        margin-top: 8px;
        color: #2B1810;
        animation: cacaoReveal 0.45s ease-out both;
    }
    .compact-bottom-callout {
        background: #F4ECE0;
        border: 1px solid #DFD1BE;
        border-radius: 16px;
        padding: 14px 20px;
        margin-top: 12px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

h_left, h_right = st.columns([4, 1])
with h_left:
    st.markdown('<div class="top-brand-left">RetainCraft</div>', unsafe_allow_html=True)
with h_right:
    st.markdown('<div class="top-help-right">? Help</div>', unsafe_allow_html=True)

nav_pages = ["Triage & KPIs", "Themes & Scorecards", "AI Studio", "Scored Queue"]
nav_cols = st.columns(len(nav_pages), gap="medium")
for idx, page_name in enumerate(nav_pages):
    with nav_cols[idx]:
        is_active = st.session_state.active_page == page_name
        btn_type = "primary" if is_active else "secondary"
        label = f"● {page_name}" if is_active else page_name
        if st.button(label, key=f"nav_{page_name}", type=btn_type, use_container_width=True):
            st.session_state.active_page = page_name

st.markdown("---")

current_page = st.session_state.active_page

if current_page == "Triage & KPIs":
    st.markdown(
        """
        <div class="hero-center-block">
            <div class="hero-main-title">Turn every review into lasting customer loyalty</div>
            <div class="hero-sub-copy">Spot churn risk early, measure retention health, and craft personalized goodwill in seconds.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_live_comment_ticker()

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    _, line_col, btn_col, _ = st.columns([0.8, 3.6, 1.3, 0.8], gap="small")
    with line_col:
        review_line_val = st.text_input(
            "Review line or CSV",
            value=st.session_state.quick_review_input,
            placeholder="Paste a review line or upload CSV file...",
            label_visibility="collapsed",
            key="single_review_line",
        )
        st.session_state.quick_review_input = review_line_val
    with btn_col:
        analyze_clicked = st.button("Analyze Reviews", type="primary", use_container_width=True)

    _, csv_col, _ = st.columns([0.8, 4.9, 0.8])
    with csv_col:
        uploaded_csv = st.file_uploader("Upload CSV file", type=["csv"], label_visibility="collapsed")
        if uploaded_csv is not None:
            df_loaded = pd.read_csv(uploaded_csv)
            st.session_state.uploaded_df = df_loaded
            st.session_state.uploaded_name = uploaded_csv.name
            st.caption(f"Attached CSV: {uploaded_csv.name} ({len(df_loaded)} rows)")

    if analyze_clicked:
        st.session_state.robot_state = "Analyzing..."
        if st.session_state.get("uploaded_df") is not None and not st.session_state.uploaded_df.empty:
            scored_df, summary = score_reviews_dataframe(st.session_state.uploaded_df)
            scored_df = tag_root_causes_and_chart(scored_df, use_gemini=True)
            batch_label = st.session_state.get("uploaded_name") or "Uploaded CSV"
        else:
            raw_line = st.session_state.quick_review_input.strip()
            if raw_line:
                df_input = pd.DataFrame({"review_text": [raw_line]})
                scored_df, summary = score_reviews_dataframe(df_input)
                scored_df = tag_root_causes_and_chart(scored_df, use_gemini=True)
                batch_label = "Pasted Review"
            else:
                scored_df, summary, batch_label = None, None, None
                st.session_state.robot_state = "Idle"
                st.warning("Paste a review line or upload a CSV file first.")

        if scored_df is not None and summary is not None:
            st.session_state.scored_table = scored_df
            st.session_state.scored_summary = summary
            st.session_state.genai_insights = generate_genai_insights(scored_df, summary, batch_label)
            st.session_state.playbook_text = generate_retention_playbook(scored_df, summary)
            st.session_state.reply_draft = None
            st.session_state.goodwill_email_draft = None
            st.session_state.copilot_answer = None
            st.session_state.copilot_table = None
            st.session_state.robot_state = "Complete"
            st.session_state.basket_boost = True

    has_scored_batch = st.session_state.scored_table is not None and not st.session_state.scored_table.empty

    if has_scored_batch:
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        active_summary = st.session_state.get("scored_summary") or {}
        batch_rows_label = fmt_int(len(st.session_state.scored_table))
        batch_gw_label = fmt_inr(active_summary.get("total_goodwill_inr", "—"))
        batch_name_label = st.session_state.get("uploaded_name") or "Pasted Review"

        pulse_data = compute_retention_pulse(st.session_state.get("scored_summary"), st.session_state.get("scored_table"))
        render_pulse_and_robot_hero(
            pulse=pulse_data,
            batch_name=batch_name_label,
            rows_label=batch_rows_label,
            goodwill_label=batch_gw_label,
            robot_state=st.session_state.get("robot_state", "Complete"),
            boost=bool(st.session_state.get("basket_boost", False)),
        )
        st.session_state.basket_boost = False

        st.markdown("### Results & KPIs")
        summary = st.session_state.get("scored_summary") or {}
        high_val = summary.get("high_urgency", "—")
        at_risk_val = summary.get("at_risk", "—")
        low_risk_val = summary.get("low_risk", "—")
        at_risk_rev_val = summary.get("at_risk_revenue_inr", "—")
        avg_churn_val = summary.get("avg_churn_pct", "—")
        total_goodwill_val = summary.get("total_goodwill_inr", "—")

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                f'<div class="metric-high"><div class="metric-label">High Urgency</div><div class="metric-num">{fmt_int(high_val)}</div></div>',
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                f'<div class="metric-risk"><div class="metric-label">At Risk</div><div class="metric-num">{fmt_int(at_risk_val)}</div></div>',
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                f'<div class="metric-low"><div class="metric-label">Low Risk</div><div class="metric-num">{fmt_int(low_risk_val)}</div></div>',
                unsafe_allow_html=True,
            )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(
                f'<div class="metric-neutral"><div class="metric-label">At-Risk Revenue</div><div class="metric-num">{fmt_inr(at_risk_rev_val)}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f'<div class="metric-neutral"><div class="metric-label">Avg Churn Risk</div><div class="metric-num">{fmt_pct(avg_churn_val)}</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f'<div class="metric-neutral"><div class="metric-label">Goodwill KPI Pool</div><div class="metric-num">{fmt_inr(total_goodwill_val)}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.caption(f"Scoring Engine: {summary.get('engine_label', 'ML + DL + GenAI')}")
        if st.session_state.get("genai_insights"):
            st.markdown(st.session_state.genai_insights)
        else:
            st.write(
                f"- High Urgency: {fmt_int(high_val)} | At Risk: {fmt_int(at_risk_val)} | "
                f"At-Risk Revenue: {fmt_inr(at_risk_rev_val)} | Goodwill KPI Pool: {fmt_inr(total_goodwill_val)}"
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="positive-banner">
            <div style="font-size:1.05rem; font-weight:800; color:#2B1810;">
                RetainCraft turns everyday customer feedback into faster saves and stronger loyalty.
            </div>
            <div class="positive-grid">
                <div class="pos-item"><strong>Spot Churn Early:</strong> Catch urgent complaints and high-risk orders before customers walk away.</div>
                <div class="pos-item"><strong>Act With Clarity:</strong> Pinpoint exact themes, revenue at risk, and fair goodwill amounts in seconds.</div>
                <div class="pos-item"><strong>Win Back Trust:</strong> Pair smart triage with warm, tailored outreach that keeps customers coming back.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b_left, b_right = st.columns([4.2, 1.3], gap="medium")
    with b_left:
        st.markdown(
            """
            <div class="compact-bottom-callout">
                <div>
                    <div style="font-size:1.05rem; font-weight:800; color:#2B1810;">Take Your Retention to the Next Level</div>
                    <div style="font-size:0.84rem; color:#564134; margin-top:2px;">
                        Turn raw reviews and churn signals into faster saves, personalized goodwill, and clear AI actions.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b_right:
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        if st.button("Open AI Studio", type="primary", key="bottom_open_ai_studio", use_container_width=True):
            st.session_state.active_page = "AI Studio"
            st.rerun()

elif current_page == "Themes & Scorecards":
    if st.session_state.scored_table is None or st.session_state.scored_table.empty:
        st.info("Analyze reviews on **Triage & KPIs** first to view root-cause themes and category scorecards.")
        if st.button("Go to Triage & KPIs", type="primary"):
            st.session_state.active_page = "Triage & KPIs"
    else:
        df_scored = st.session_state.scored_table

        row_a_left, row_a_right = st.columns([1.1, 1.0], gap="large")
        with row_a_left:
            st.markdown("### Root-Cause Breakdown")
            if "root_cause_theme" in df_scored.columns:
                st.bar_chart(df_scored["root_cause_theme"].value_counts(), color="#7C8B6F")
        with row_a_right:
            st.markdown("### Strengths vs. Complaints")
            strengths, complaints = build_strengths_and_complaints(df_scored)
            s_col, c_col = st.columns(2)
            with s_col:
                st.markdown("**Strengths**")
                for item in strengths:
                    st.markdown(f"- {item}")
            with c_col:
                st.markdown("**Complaints**")
                for item in complaints:
                    st.markdown(f"- {item}")

        st.markdown("### Category Scorecards")
        cards = build_category_scorecards(df_scored)
        for idx in range(0, len(cards), 2):
            c_left, c_right = st.columns(2, gap="medium")
            for col_container, card in [(c_left, cards[idx]), (c_right, cards[idx + 1] if idx + 1 < len(cards) else None)]:
                if card:
                    with col_container:
                        st.markdown(
                            f"""
                            <div class="cat-card">
                                <div class="cat-header"><span>{card['theme']}</span><span class="cat-score">{card['score']}</span></div>
                                <div class="cat-desc">{card['summary']}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

elif current_page == "AI Studio":
    st.markdown("### AI Studio — Personalized Goodwill, Emails, Copilot & Defect Vision")
    if st.session_state.scored_table is None or st.session_state.scored_table.empty:
        st.info("Analyze reviews on the **Triage & KPIs** page first so AI Studio can work on your scored tickets.")
        if st.button("Go to Triage & KPIs", type="primary"):
            st.session_state.active_page = "Triage & KPIs"
    else:
        df_scored = st.session_state.scored_table
        ticket_options = [
            f"{row['review_id']} | {row['urgency_class']} | {fmt_inr(row['goodwill_credit_inr'])} | {str(row['review_text'])[:38]}"
            for _, row in df_scored.head(50).iterrows()
        ]

        row_gw_left, row_gw_right = st.columns(2, gap="large")
        with row_gw_left:
            st.markdown("### Personalized Goodwill & Email")
            selected_gw_ticket = st.selectbox("Customer Ticket", ticket_options, key="sel_gw_ticket", label_visibility="collapsed")
            if st.button("Generate Goodwill & Personalized Email", type="primary", key="btn_goodwill_email"):
                sel_idx = ticket_options.index(selected_gw_ticket)
                st.session_state.goodwill_email_draft = draft_personalized_goodwill_and_email(df_scored.iloc[sel_idx].to_dict())
            if st.session_state.get("goodwill_email_draft"):
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown(st.session_state.goodwill_email_draft)
                st.markdown("</div>", unsafe_allow_html=True)

        with row_gw_right:
            st.markdown("### Retention Playbook")
            if st.session_state.get("playbook_text"):
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown(st.session_state.playbook_text)
                st.markdown("</div>", unsafe_allow_html=True)

        row_c_left, row_c_right = st.columns(2, gap="large")
        with row_c_left:
            st.markdown("### Reply & Escalation Drafter")
            selected_ticket = st.selectbox("Ticket", ticket_options, key="sel_reply_ticket", label_visibility="collapsed")
            if st.button("Draft Response", key="btn_draft_reply"):
                sel_idx = ticket_options.index(selected_ticket)
                st.session_state.reply_draft = draft_customer_and_escalation(df_scored.iloc[sel_idx].to_dict())
            if st.session_state.get("reply_draft"):
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown(st.session_state.reply_draft)
                st.markdown("</div>", unsafe_allow_html=True)

        with row_c_right:
            st.markdown("### Ask Your Data")
            copilot_q = st.text_input("Question", placeholder="Ask about this batch (e.g., top 3 positive reviews)...", label_visibility="collapsed")
            if st.button("Ask Copilot", key="btn_ask_copilot"):
                if copilot_q.strip():
                    ans_text, ans_table = ask_data_copilot(
                        copilot_q.strip(), df_scored, st.session_state.scored_summary or {}
                    )
                    st.session_state.copilot_answer = ans_text
                    st.session_state.copilot_table = ans_table
                else:
                    st.warning("Enter a question.")
            if st.session_state.get("copilot_answer"):
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown(st.session_state.copilot_answer)
                st.markdown("</div>", unsafe_allow_html=True)
            if st.session_state.get("copilot_table") is not None and not st.session_state.copilot_table.empty:
                st.dataframe(st.session_state.copilot_table, width="stretch", hide_index=True)

        st.markdown("### Defect Photo Inspector")
        ph_left, ph_right = st.columns(2, gap="large")
        with ph_left:
            defect_photo = st.file_uploader(
                "Photo", type=["png", "jpg", "jpeg", "webp"], key="defect_photo_uploader", label_visibility="collapsed"
            )
            if defect_photo is not None:
                st.image(defect_photo, caption=defect_photo.name, width=220)
            defect_note = st.text_input("Context", placeholder="Defect context...", label_visibility="collapsed")
            if st.button("Inspect Photo", key="btn_inspect_photo"):
                if defect_photo is not None:
                    st.session_state.defect_report = inspect_defect_photo_with_gemini(
                        defect_photo.getvalue(),
                        defect_photo.type or "image/jpeg",
                        defect_note,
                        file_name=defect_photo.name,
                    )
                else:
                    st.warning("Upload an image first.")
        with ph_right:
            if st.session_state.get("defect_report"):
                st.markdown('<div class="info-box">', unsafe_allow_html=True)
                st.markdown(st.session_state.defect_report)
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.markdown('<div class="info-box">Upload a defect or packaging image on the left and click **Inspect Photo**.</div>', unsafe_allow_html=True)

elif current_page == "Scored Queue":
    st.markdown("### Scored Table & Export")
    if st.session_state.scored_table is None or st.session_state.scored_table.empty:
        st.info("Analyze reviews on **Triage & KPIs** first to view and download your scored queue.")
        if st.button("Go to Triage & KPIs", type="primary"):
            st.session_state.active_page = "Triage & KPIs"
    else:
        df_scored = st.session_state.scored_table
        st.dataframe(df_scored, width="stretch")
        st.download_button(
            label="Download Full Scored CSV",
            data=df_scored.to_csv(index=False).encode("utf-8"),
            file_name="retaincraft_scored_output.csv",
            mime="text/csv",
        )
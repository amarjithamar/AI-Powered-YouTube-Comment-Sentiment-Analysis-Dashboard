"""
YouTube Comment Sentiment Analyzer
-----------------------------------
Pipeline:
  URL -> Video ID -> Fetch Comments (YouTube Data API v3) -> Clean ->
  Sentiment (HuggingFace transformer) -> Classify -> Display (stats, table, pie chart)
"""

import re
import html
import os
import requests
import pandas as pd
import streamlit as st
import plotly.express as px
from transformers import pipeline

# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(page_title="YouTube Comment Sentiment Analyzer", page_icon="📊", layout="wide")

# --------------------------------------------------------------------------
# 1. EXTRACT VIDEO ID
# --------------------------------------------------------------------------
def extract_video_id(url: str) -> str | None:
    """Extract the 11-character YouTube video ID from any common URL format."""
    patterns = [
        r"(?:youtube\.com/watch\?v=|youtube\.com/embed/|youtube\.com/v/|youtu\.be/|youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    # Fallback: maybe the user just pasted the raw ID
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url.strip()):
        return url.strip()
    return None


# --------------------------------------------------------------------------
# 2. FETCH COMMENTS (YouTube Data API v3)
# --------------------------------------------------------------------------
def fetch_comments(video_id: str, api_key: str, max_comments: int = 200) -> list[str]:
    """Fetch top-level comments for a video using the YouTube Data API v3."""
    comments = []
    url = "https://www.googleapis.com/youtube/v3/commentThreads"
    params = {
        "part": "snippet",
        "videoId": video_id,
        "key": api_key,
        "maxResults": 100,
        "textFormat": "plainText",
        "order": "relevance",
    }

    while len(comments) < max_comments:
        response = requests.get(url, params=params, timeout=15)
        data = response.json()

        if "error" in data:
            reason = data["error"].get("message", "Unknown error")
            raise RuntimeError(f"YouTube API error: {reason}")

        for item in data.get("items", []):
            top_comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
            comments.append(top_comment)
            if len(comments) >= max_comments:
                break

        next_page = data.get("nextPageToken")
        if not next_page:
            break
        params["pageToken"] = next_page

    return comments


# --------------------------------------------------------------------------
# 3. CLEAN COMMENTS
# --------------------------------------------------------------------------
def clean_comment(text: str) -> str:
    text = html.unescape(text)                     # decode &amp; &#39; etc.
    text = re.sub(r"http\S+|www\.\S+", "", text)     # remove URLs
    text = re.sub(r"<.*?>", "", text)                # remove leftover HTML tags
    text = re.sub(r"\s+", " ", text).strip()          # collapse whitespace
    return text


# --------------------------------------------------------------------------
# 4. LOAD MODEL (HuggingFace) — cached so it only loads once per session
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading sentiment model from HuggingFace…")
def load_sentiment_model():
    # cardiffnlp/twitter-roberta-base-sentiment-latest natively outputs
    # negative / neutral / positive — trained on ~124M tweets, great for
    # short, informal, emoji-heavy social comments like YouTube's.
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest",
        truncation=True,
        max_length=512,
    )


LABEL_MAP = {
    "positive": "Positive",
    "neutral": "Neutral",
    "negative": "Negative",
    # some model variants return LABEL_0/1/2 instead of names
    "label_0": "Negative",
    "label_1": "Neutral",
    "label_2": "Positive",
}


def analyze_sentiment(comments: list[str], model) -> pd.DataFrame:
    rows = []
    batch_size = 32
    for i in range(0, len(comments), batch_size):
        batch = comments[i : i + batch_size]
        results = model(batch)
        for comment, result in zip(batch, results):
            label = LABEL_MAP.get(result["label"].lower(), result["label"])
            rows.append(
                {
                    "Comment": comment,
                    "Sentiment": label,
                    "Confidence": round(result["score"], 3),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# STREAMLIT UI
# --------------------------------------------------------------------------
st.title("📊 YouTube Comment Sentiment Analyzer")
st.caption("Comments are analyzed with a HuggingFace transformer model, not a lexicon-based tool.")

with st.sidebar:
    st.header("Settings")
    youtube_api_key = st.text_input(
        "YouTube Data API v3 key",
        value=os.getenv("YOUTUBE_API_KEY", ""),
        type="password",
        help="Enter your key or set the YOUTUBE_API_KEY environment variable.",
    )
    max_comments = st.slider("Max comments to fetch", 50, 500, 200, step=50)
    st.markdown("---")
    st.markdown(
        "**Model:** [cardiffnlp/twitter-roberta-base-sentiment-latest]"
        "(https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)"
    )

video_url = st.text_input("Enter YouTube Video URL", placeholder="https://www.youtube.com/watch?v=...")
run_button = st.button("Analyze Comments", type="primary", use_container_width=True)

if run_button:
    if not youtube_api_key:
        st.error(
            "No API key found. Enter a YouTube Data API v3 key in the sidebar "
            "or set the YOUTUBE_API_KEY environment variable."
        )
        st.stop()

    video_id = extract_video_id(video_url)
    if not video_id:
        st.error("Couldn't extract a video ID from that URL. Please check the link.")
        st.stop()

    # --- Fetch ---
    with st.spinner("Fetching comments from YouTube…"):
        try:
            raw_comments = fetch_comments(video_id, youtube_api_key, max_comments)
        except RuntimeError as e:
            st.error(str(e))
            st.stop()

    if not raw_comments:
        st.warning("No comments found for this video (comments may be disabled).")
        st.stop()

    st.success(f"Fetched {len(raw_comments)} comments.")

    # --- Clean ---
    cleaned_comments = [clean_comment(c) for c in raw_comments]
    cleaned_comments = [c for c in cleaned_comments if c]  # drop empties

    # --- Sentiment ---
    model = load_sentiment_model()
    with st.spinner("Running sentiment analysis…"):
        df = analyze_sentiment(cleaned_comments, model)

    # --------------------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------------------
    st.markdown("## Results")

    counts = df["Sentiment"].value_counts()
    pos = int(counts.get("Positive", 0))
    neu = int(counts.get("Neutral", 0))
    neg = int(counts.get("Negative", 0))
    total = len(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Comments", total)
    col2.metric("😊 Positive", f"{pos} ({pos/total:.0%})")
    col3.metric("😐 Neutral", f"{neu} ({neu/total:.0%})")
    col4.metric("😞 Negative", f"{neg} ({neg/total:.0%})")

    left, right = st.columns([1, 1])

    with left:
        fig = px.pie(
            df,
            names="Sentiment",
            title="Sentiment Distribution",
            color="Sentiment",
            color_discrete_map={"Positive": "#2ECC71", "Neutral": "#95A5A6", "Negative": "#E74C3C"},
            hole=0.35,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("#### Comment Table")
        st.dataframe(
            df.sort_values("Confidence", ascending=False),
            use_container_width=True,
            height=420,
        )

    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download results as CSV", csv, "sentiment_results.csv", "text/csv")

else:
    st.info("Enter a video URL and your API key, then click **Analyze Comments**.")
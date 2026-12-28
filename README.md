# YouTube Comment Sentiment Analyzer

Streamlit app that pulls comments from a YouTube video and classifies each one as
**Positive / Neutral / Negative** using a HuggingFace transformer model
(`cardiffnlp/twitter-roberta-base-sentiment-latest`) instead of a lexicon tool
like TextBlob or VADER.

## Pipeline

```
URL -> Extract Video ID -> Fetch Comments (YouTube Data API v3) -> Clean
     -> Sentiment Analysis (HuggingFace RoBERTa) -> Classify
     -> Display (stats, table, pie chart)
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Get a **YouTube Data API v3 key**:
   - Go to [Google Cloud Console](https://console.cloud.google.com/)
   - Create a project (or use an existing one)
   - Enable **YouTube Data API v3**
   - Go to *Credentials* → *Create Credentials* → *API Key*
   - Copy the key; enter it in the app sidebar when running the app

3. Run the app:
   ```bash
   streamlit run app.py
   ```

4. Paste a YouTube video URL, enter your API key in the sidebar, and click
   **Analyze Comments**.

Alternatively, set `YOUTUBE_API_KEY` in your environment before starting the app:

```bash
YOUTUBE_API_KEY="your-key" streamlit run app.py
```

On Windows PowerShell:

```powershell
$env:YOUTUBE_API_KEY="your-key"
streamlit run app.py
```

Do not commit API keys or other credentials.

## Notes on the model

- The first run will download the model (~500MB) from HuggingFace and cache it
  locally — this can take a minute or two the first time only.
- `cardiffnlp/twitter-roberta-base-sentiment-latest` was chosen because it:
  - Natively outputs 3 classes (positive/neutral/negative) — no manual thresholding
  - Was trained on ~124M tweets, so it's well suited to short, informal,
    emoji-heavy text like YouTube comments
- If you'd rather use a Kaggle-hosted model/dataset instead, swap the
  `load_sentiment_model()` function in `app.py` to load your own fine-tuned
  model checkpoint (e.g. via `AutoModelForSequenceClassification.from_pretrained(<path>)`).

## Possible extensions

- Add reply comments, not just top-level ones
- Add a date filter / trend-over-time chart
- Add a word cloud per sentiment class
- Swap in a fine-tuned model from Kaggle for domain-specific comments (e.g. gaming, tech reviews)

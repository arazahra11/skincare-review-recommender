# Skincare Recommender: Based on What Real Reviewers Say (Not What's Trending)

Buying skincare online is tricky. Most platforms push products with the highest star ratings or the most reviews, but a 4.7-star moisturizer that goes viral on social media can still break out oily skin—or turn out to have hundreds of 5-star reviews from people who got it for free.

I built this project to flip that approach. Instead of ranking products by hype or global star ratings, this recommender reads **710,000+ Sephora skincare reviews** to figure out how products actually perform for **your specific skin type** across six practical aspects: **texture, hydration, breakouts, scent, price, and irritation**. Every recommendation comes with aspect scores and real review snippets so you can see *why* a product was picked.

---

## Why Star Ratings Aren't Enough (Key Findings from EDA)

Before building any models, I audited 710,434 cleaned reviews across 1,043 products (Moisturizers, Treatments, and Cleansers). Four clear patterns stood out:

1. **Free products inflate ratings.** About 10.5% of the reviews (~74.7K) were incentivized (gifted or free samples). Organic buyers are **4.4x more likely to leave 1–2 star reviews** than incentivized reviewers (10.72% vs. 2.43%), with a noticeably lower average rating (4.30 vs. 4.54).
2. **One global rating hides skin-type mismatches.** The exact same product can work great for one skin type and fail completely for another—with gaps of up to **1.53 stars**. For example, *Murad Oil and Pore Control Mattifier* averages **4.65** among dry skin users, but drops to **3.12** for oily skin.
3. **High star ratings still hide real complaints.** Even inside 4- and 5-star organic reviews, nearly **10%** of reviewers still complain about texture (sticky, greasy, or pilling under makeup), and roughly **6.8%** still mention breakouts or irritation.
4. **Simple keyword matching fails on skincare reviews.** During early exploration, *Murad Deep Relief Acne Treatment* showed an 83.8% "complaint rate" using regex—not because it caused acne, but because happy buyers wrote *"this cleared my acne!"*. That proved keyword counting wasn't enough and justified moving to a transformer model that understands context.

*(EDA visuals are stored in the `assets/` folder: `01_incentivized_bias.png`, `02_trending_trap.png`, `03_skin_type_divergence.png`, and `04_hidden_complaints.png`.)*

---

## How the System Works

To keep the final app fast and lightweight, all heavy NLP work is done offline in Google Colab, and the final product-level results are saved into a single clean Parquet file that powers the Streamlit UI.

```text
Raw Sephora Reviews (1M+ rows)
        │
        ▼
[1. Cleaning & Bias Flagging]  ──► DuckDB + Pandas (710K clean reviews, 1,043 products, incentivized flag)
        │
        ▼
[2. Aspect Sentiment (ABSA)]   ──► Sentence splitting + RoBERTa sentiment across 6 skincare aspects
        │
        ▼
[3. Theme Discovery]           ──► bge-small-en-v1.5 embeddings + UMAP + HDBSCAN / BERTopic
        │
        ▼
[4. Skin-Type Ranking]         ──► Downweight gifted reviews (0.5x) + Bayesian smoothing (prior m=10)
        │
        ▼
[5. Lightweight Serving]       ──► skincare_recommender_ready.parquet ──► Streamlit App
```

### A few design choices worth noting:
* **Why RoBERTa at the sentence level?** About 80% of Sephora reviews are 4–5 stars, so document-level sentiment misses nuance. Scoring individual sentences uncovered **20.19% negative** and **19.99% neutral** feedback hidden inside otherwise positive reviews.
* **Why Bayesian smoothing?** A product with 2 glowing mentions shouldn't outrank a proven product with 200 reviews. Pulling low-sample scores gently toward the global aspect mean (`m = 10`) keeps rankings fair.
* **Handling missing skin types:** The dataset has `Combination`, `Dry`, `Normal`, and `Oily` labels, but no `Sensitive` label. Tracking the `irritation` aspect directly from review text fills that gap.

---

## Does It Actually Beat Popularity & Star Ratings?

Since this dataset doesn't include click or purchase logs, I validated the recommender using an **80/20 holdout test on organic reviews**. To prevent data leakage, all aspect scores and baselines were computed strictly on the 80% training split, then evaluated against real user sentiment in the unseen 20% test split per skin type.

| Method | Mean Test Sentiment@10 | NDCG@10 (Skin-Type Holdout) | Unique Products Surfaced (out of 40) |
| :--- | :---: | :---: | :---: |
| Popularity Baseline (Most Reviews) | 0.4619 | 0.7480 | 11 |
| Global Rating Baseline (Highest Stars) | 0.6005 | 0.8499 | 21 |
| **Skin-Type ABSA Model (Ours)** | **0.6775** | **0.9090** | **29** |

**What these numbers mean:**
* **Better ranking accuracy:** Outperforms the popularity baseline by **+21.5% NDCG@10** and global star ratings by **+7.0%**.
* **Better real-world experience:** Recommended products average **+46.7% higher actual review sentiment** on unseen test data compared to simply picking the most popular items.
* **Less repetition, more personalization:** The popularity baseline recommends almost the same 11 viral products regardless of skin type. This model surfaces **29 unique products (2.6x more diverse)** tailored to each cohort.

---

## Project Structure

```text
skincare-review-recommender/
├── app/
│   └── streamlit_app.py                  # Interactive recommender & bias dashboard
├── assets/                               # Exported EDA charts & app screenshots
├── data/
│   └── processed/
│       └── skincare_recommender_ready.parquet  # Final aggregated product-cohort table
├── notebooks/                            # Colab notebooks (cleaning, EDA, ABSA, BERTopic, eval)
├── requirements.txt                      # Lightweight dependencies for running the app
└── README.md
```

---

## Running Locally

You don't need a GPU or PyTorch to run the app locally—the processed Parquet file is already included in the repo.

```bash
# 1. Clone the repository
git clone [https://github.com/arazahra11/skincare-review-recommender.git](https://github.com/arazahra11/skincare-review-recommender.git)
cd skincare-review-recommender

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app/streamlit_app.py
```

---

## Data Source & Stack

* **Dataset:** [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) (Kaggle)
* **Offline NLP & Data Pipeline:** Python, DuckDB, Pandas, `cardiffnlp/twitter-roberta-base-sentiment-latest`, `BAAI/bge-small-en-v1.5`, UMAP, HDBSCAN, BERTopic
* **App & Visualization:** Streamlit, Plotly, PyArrow (Parquet)
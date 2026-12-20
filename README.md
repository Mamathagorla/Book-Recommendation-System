# Book Recommendation System

An interactive machine-learning application that explores book-rating data and recommends books using popularity-based ranking and collaborative filtering.

**Live demo:** https://book-recommender-syst.streamlit.app/

## Features

- **Dataset overview:** inspect the Books, Ratings, and Users datasets, sample records, duplicates, missing values, and unique-value counts.
- **Exploratory data analysis:** explore user-age, publication-year, rating, and country distributions.
- **Popularity-based recommendations:** rank books by average rating, with an adjustable minimum-rating threshold.
- **Collaborative filtering:** find similar books using cosine similarity and K-Nearest Neighbors (KNN).
- **SVD recommendations:** use matrix factorization to learn latent user-book preferences and generate recommendations for a selected user.

## Tech Stack

- Python
- Streamlit
- Pandas and NumPy
- Scikit-learn
- SciPy
- Matplotlib and Seaborn

## Project Structure

```text
Book-Recommendation-System/
├── brs_streamlit_app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Mamathagorla/Book-Recommendation-System.git
cd Book-Recommendation-System
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

** macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start the app

```bash
streamlit run brs_streamlit_app.py
```

Open the local URL shown in the terminal (usually http://localhost:8501).

## Dataset Input

The application expects these three CSV files:

- `Books.csv`
- `Ratings.csv`
- `Users.csv`

Upload all three files using the **Data Input** section in the app's sidebar. The deployed demo also requires users to upload the files; it does not automatically read files from your computer.

## Recommendation Methods

| Method | Approach | What it does |
|---|---|---|
| Popularity-based | Rating statistics | Ranks books using average ratings and rating counts |
| Cosine similarity | Memory-based collaborative filtering | Finds books with similar user-rating patterns |
| KNN | Nearest-neighbour collaborative filtering | Finds books close to a selected book in rating space |
| SVD | Matrix-factorization collaborative filtering | Learns latent patterns from user-book interactions |

## Notes

- The full datasets and collaborative-filtering calculations can require substantial memory. Large uploads or model calculations may be slow or exceed the resources available on a free hosting tier.
- The SVD model is trained when requested from the **Recommend** tab.
- This project demonstrates data cleaning, exploratory analysis, recommendation algorithms, and deployment of a Streamlit machine-learning application.

## Author

**Mamatha Gorla**

[GitHub](https://github.com/Mamathagorla)

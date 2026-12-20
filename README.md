# Book-Recommendation-System
A Machine Learning–powered Book Recommendation System built using Python, Scikit-Learn, and Streamlit.
This project analyzes user–book interaction data and provides personalized book recommendations using multiple recommendation techniques including Popularity-Based Filtering, Collaborative Filtering, Matrix Factorization (SVD), and Content-Based Recommendation (TF-IDF).

The project also includes an interactive Streamlit web application that allows users to explore the dataset, visualize insights, and generate recommendations dynamically.

## 🚀 Features

## 📊 Dataset Overview

View dataset statistics (Books, Ratings, Users)

Inspect sample records

## 🔎 Exploratory Data Analysis (EDA)

Age distribution of users

Publication year distribution

Ratings distribution

Top countries with users

## ⭐ Popularity-Based Recommendation

Suggests books with the highest number of ratings

Adjustable minimum ratings threshold

## 🤝 Collaborative Filtering

Cosine Similarity

K-Nearest Neighbors (KNN)

## 🧠 Matrix Factorization

SVD (Singular Value Decomposition) for latent feature learning

## 💻 Interactive Dashboard

Built using Streamlit

Allows real-time recommendation generation

## 🛠️ Technologies Used

Python

Pandas

NumPy

Scikit-learn

SciPy

Matplotlib

Seaborn

Streamlit

## 📂 Project Structure
Book-Recommendation-System
│
├── brs_streamlit_app.py      # Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
├── images                    # Screenshots of app (optional)
└── .gitignore

## ⚙️ Installation

### 1️⃣ Clone the repository
git clone https://github.com/YOUR_USERNAME/Book-Recommendation-System.git
 cd Book-Recommendation-System

### 2️⃣ Create a virtual environment
python -m venv .venv

Activate environment:
Windows:
  .venv\Scripts\activate
Mac/Linux:
   source .venv/bin/activate
### 3️⃣ Install dependencies
pip install -r requirements.txt
### ▶️ Run the Application
Start the Streamlit app:

streamlit run brs_streamlit_app.py

The application will open in your browser:

http://localhost:8501

## Example sections:

Dataset Overview

EDA Visualizations

Popularity-Based Recommendations

Collaborative Filtering

SVD Recommendations

## 🧠 Recommendation Algorithms Used
Algorithm	Type	Description
Popularity-Based	Non-personalized	Recommends books with highest ratings
Cosine Similarity	Memory-based CF	Measures similarity between book vectors
KNN	Collaborative Filtering	Finds nearest similar books/users
SVD	Model-based CF	Matrix factorization to learn latent features

## 📈 Outcome

This project demonstrates how different recommendation techniques perform on a large dataset containing 1M+ book ratings and shows how machine learning can be used to build personalized recommendation systems.



## Live Demo

Try the Book Recommendation System here:
https://book-recommender-syst.streamlit.app/

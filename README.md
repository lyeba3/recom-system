# 🎯 Course Recommendation System

## Description

This project implements a Content-Based Recommendation System using TF-IDF Vectorization and Cosine Similarity. The system analyzes a user's interests and recommends relevant courses based on the similarity between user preferences and course attributes.

The recommendation logic follows the principles of Content-Based Filtering, where items are matched according to their features rather than user history.

## Technologies Used

- Python
- Pandas
- Scikit-Learn

## How to Run

Install dependencies:

```bash
pip install pandas scikit-learn
```

Run the project:

```bash
python recommendation_system.py
```

Enter your interests when prompted, for example:

```text
python, machine learning, data science
```

The system will display the most relevant course recommendations ranked by similarity score.

## Concepts Used

- Content-Based Filtering
- TF-IDF Vectorization
- Cosine Similarity
- Recommendation Systems
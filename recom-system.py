import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

courses = [
    {
        "course": "Python Programming",
        "skills": "python programming coding automation"
    },
    {
        "course": "Machine Learning",
        "skills": "python machine learning data science"
    },
    {
        "course": "Web Development",
        "skills": "html css javascript frontend backend"
    },
    {
        "course": "Data Science",
        "skills": "python data science pandas numpy"
    },
    {
        "course": "Cloud Computing",
        "skills": "cloud aws devops infrastructure"
    },
    {
        "course": "Artificial Intelligence",
        "skills": "ai machine learning neural networks python"
    },
    {
        "course": "Cyber Security",
        "skills": "security networking ethical hacking"
    },
    {
        "course": "Deep Learning",
        "skills": "deep learning neural networks tensorflow python"
    }
]

df = pd.DataFrame(courses)

user_interests = input(
    "Enter your interests separated by commas: "
)

documents = list(df["skills"])
documents.append(user_interests)

vectorizer = TfidfVectorizer()

tfidf_matrix = vectorizer.fit_transform(documents)

user_vector = tfidf_matrix[-1]
course_vectors = tfidf_matrix[:-1]

scores = cosine_similarity(
    user_vector,
    course_vectors
).flatten()

df["similarity_score"] = scores

recommendations = df.sort_values(
    by="similarity_score",
    ascending=False
)

print("\nRecommended Courses:\n")

for _, row in recommendations.head(5).iterrows():
    print(
        f"{row['course']} "
        f"(Score: {row['similarity_score']:.2f})"
    )
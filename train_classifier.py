"""Entraîne le classifieur TF-IDF + régression logistique et le sauvegarde."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/train_texts.csv")
print(df["categorie"].value_counts(), "\n")

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, strip_accents="unicode",
                              ngram_range=(1, 2), sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000, C=5)),
])

# Validation croisée : estimation de la qualité avant le test sur les audios
scores = cross_val_score(pipeline, df["texte"], df["categorie"], cv=4)
print(f"Accuracy validation croisée : {scores.mean():.2f} (+/- {scores.std():.2f})")

pipeline.fit(df["texte"], df["categorie"])
joblib.dump(pipeline, "models/classifieur.joblib")
print("Modèle sauvegardé dans models/classifieur.joblib")

# Test sur les textes de référence des audios (jamais vus à l'entraînement)
test = pd.read_csv("data/metadata.csv")
pred = pipeline.predict(test["texte_reference"])
print("\nRésultats sur les textes de référence :")
print(classification_report(test["categorie"], pred, zero_division=0))

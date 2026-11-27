# Transcription automatique des demandes vocales (Sujet 18)

Application web (Streamlit) qui reçoit un message vocal, le transcrit avec Faster-Whisper,
laisse l'utilisateur corriger le texte, puis prédit la catégorie administrative de la
demande avec un score de confiance (TF-IDF + régression logistique).

Pipeline : **audio → vérification/conversion → transcription → correction → classification**.
Un script d'évaluation compare les transcriptions automatiques aux textes de référence (WER).

## Catégories

attestation, releve_notes, inscription, bourse, reclamation, rendez_vous

## Structure du projet

```
projet_transcription/
├── data/
│   ├── audio/            12 fichiers audio (.mp4)
│   ├── metadata.csv      fichier, texte_reference, categorie, condition
│   └── train_texts.csv   120 phrases d'entraînement (20 par catégorie)
├── models/               classifieur sauvegardé (créé par train_classifier.py)
├── src/
│   ├── audio_utils.py    vérification + conversion en WAV mono 16 kHz
│   ├── transcriber.py    transcription avec Faster-Whisper
│   └── classifier.py     prédiction de la catégorie
├── app.py                interface Streamlit
├── train_classifier.py   entraînement du classifieur
├── evaluate.py           calcul du WER et test de la classification
└── requirements.txt
```

## Installation

1. Installer Python 3.10 ou plus et **ffmpeg** (Windows : `winget install ffmpeg`, puis rouvrir le terminal).
2. Créer et activer un environnement virtuel :

```
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux
```

3. Installer les bibliothèques :

```
pip install -r requirements.txt
```

Au premier lancement, Faster-Whisper télécharge le modèle depuis Hugging Face
(Internet nécessaire une seule fois).

## Utilisation

```
python train_classifier.py     # entraîne et sauvegarde models/classifieur.joblib
streamlit run app.py           # lance l'interface sur http://localhost:8501
python evaluate.py             # WER + classification sur les 12 audios
```

## Résultats

- Classifieur : validation croisée d'environ 0,88 sur les 120 phrases d'entraînement.
- WER : voir `resultats_evaluation.csv` (généré par `evaluate.py`).

## Auteur

Mariem asma mariem – 3e année Mathématiques et Informatique, FST.
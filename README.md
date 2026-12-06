# Transcription automatique des demandes vocales (Sujet 18)

Application web qui transforme un message vocal en texte, permet de corriger la transcription, puis prédit la catégorie administrative de la demande avec un score de confiance.

**Pipeline :** audio → vérification/conversion → transcription → correction → classification

---

## 1. Description du projet

### Objectif
Construire une application (Streamlit) qui reçoit un message vocal, le transcrit avec Faster-Whisper, laisse l'utilisateur corriger le texte, puis prédit la catégorie de la demande (attestation, relevé de notes, inscription, bourse, réclamation, rendez-vous) avec un score de confiance.

### Problématique
Dans une administration (ici, une faculté), les demandes arrivent souvent sous forme de messages vocaux. Un agent doit les écouter, les comprendre, puis les orienter vers le bon service : c'est long et répétitif. Comment automatiser ce tri, et dans quelle mesure la qualité de la transcription (bruit, débit, prononciation, vocabulaire) influence-t-elle la classification ?

---

## 2. Travail réalisé

**Données**
- 12 messages audio enregistrés au téléphone (format mp4), 2 par catégorie, avec leur texte de référence (`data/metadata.csv`). Conditions : 8 en calme, 2 avec bruit, 2 à débit rapide.
- 120 phrases écrites (20 par catégorie) pour entraîner le classifieur (`data/train_texts.csv`), séparées des phrases de test pour éviter toute fuite de données.

**Fonctionnalités**
- Dépôt d'un fichier audio dans l'interface.
- Vérification du fichier (format, lisibilité, fréquence, canaux, durée de 0,5 s à 120 s) et conversion en WAV mono 16 kHz.
- Transcription avec Faster-Whisper (modèle `small`, langue forcée en français).
- Zone de correction modifiable.
- Classification (TF-IDF + régression logistique) avec catégorie, score et scores des six catégories ; avertissement « Score faible » sous 50 %.
- Script d'évaluation : WER pour chaque audio, WER moyen, exactitude de la classification.
- Analyse des difficultés : bruit, débit de parole, prononciation, vocabulaire.
- Bonus : comparaison de trois tailles de modèle (base, small, medium) et essai de `initial_prompt`.

**Structure du projet**
```
projet_transcription/
├── data/
│   ├── audio/            12 fichiers audio (.mp4)
│   ├── tests/            fichiers pour tester les erreurs de l'interface
│   ├── metadata.csv      fichier, texte_reference, categorie, condition
│   └── train_texts.csv   120 phrases d'entraînement
├── models/               classifieur sauvegardé (créé par train_classifier.py)
├── src/
│   ├── audio_utils.py    vérification + conversion
│   ├── transcriber.py    transcription Faster-Whisper
│   └── classifier.py     prédiction de la catégorie
├── app.py                interface Streamlit
├── train_classifier.py   entraînement du classifieur
├── evaluate.py           calcul du WER
├── resultats_*.csv       résultats détaillés des évaluations
└── requirements.txt
```

---

## 3. Technologies et bibliothèques

| Outil | Rôle |
|---|---|
| Python 3.10+ | Langage du projet |
| faster-whisper | Transcription de l'audio en texte |
| streamlit | Interface web |
| librosa, soundfile | Lecture et conversion de l'audio |
| ffmpeg | Décodage des formats compressés (mp4, mp3, m4a) |
| scikit-learn | TF-IDF et régression logistique |
| pandas | Lecture des fichiers CSV |
| joblib | Sauvegarde du classifieur |
| jiwer | Calcul du WER |
| VS Code, Git, GitHub | Développement et partage |

---

## 4. Partie intelligence artificielle

### 4.1 Ce qui relève de l'IA dans le projet

| Composant | Type | Rôle | Entraîné par nous ? |
|---|---|---|---|
| Faster-Whisper (modèle `small`) | Deep learning (Transformer encodeur-décodeur) | Transcription audio → texte | **Non** : modèle préentraîné, utilisé tel quel (inférence seulement) |
| TF-IDF + régression logistique | Machine learning classique (apprentissage supervisé) | Texte → catégorie + score | **Oui**, sur nos 120 phrases |

Le reste (interface Streamlit, vérification et conversion audio, calcul du WER, seuil d'avertissement de 50 %) est de la programmation classique, sans apprentissage.

### 4.2 Modèle 1 : transcription (Whisper)

- **Modèle :** Whisper (OpenAI), exécuté via **Faster-Whisper**, une réimplémentation optimisée (CTranslate2). Taille `small` (environ 244 millions de paramètres).
- **Principe :** Transformer encodeur-décodeur. L'audio est converti en spectrogramme log-Mel (fenêtres de 30 s) ; l'encodeur le lit en entier, le décodeur écrit le texte token par token. Whisper a été préentraîné par OpenAI sur environ 680 000 heures d'audio multilingue.
- **Paramètres d'inférence :** langue forcée en français (`language="fr"`), recherche en faisceau `beam_size=5`, filtre de silence `vad_filter=True`, CPU avec quantification `int8`.
- **Pas de fine-tuning :** nous n'avons pas réentraîné Whisper. Nous avons seulement comparé trois tailles (`base`, `small`, `medium`) et testé `initial_prompt` (vocabulaire administratif fourni au modèle).

### 4.3 Modèle 2 : classification de la demande

- **Algorithme :** `Pipeline` scikit-learn = `TfidfVectorizer` + `LogisticRegression` (6 classes, sortie softmax ; le score affiché est `predict_proba`).
- **Pourquoi ce choix :** simple, rapide, explicable, adapté à un petit jeu de données, et il fournit directement un score de confiance.
- **Prétraitement du texte :** passage en minuscules, suppression des accents (`strip_accents="unicode"`), unigrammes et bigrammes (`ngram_range=(1, 2)`), pondération TF avec échelle logarithmique (`sublinear_tf=True`). Les mots vides ne sont pas supprimés, pour garder les négations (« ne… pas »).
- **Hyperparamètres :** `LogisticRegression(max_iter=1000, C=5)`. Ils ont été fixés, sans recherche systématique (pas de grid search).
- **Entraînement :** le vectoriseur et le classifieur sont ajustés ensemble (`fit`) sur les 120 phrases, puis sauvegardés avec `joblib` (`models/classifieur.joblib`). Le `Pipeline` garantit que le vocabulaire et les IDF sont appris uniquement sur les données d'entraînement.

### 4.4 Bibliothèques d'IA

`faster-whisper` (transcription), `scikit-learn` (TF-IDF, régression logistique, validation croisée, métriques), `jiwer` (WER), `librosa` et `soundfile` (traitement du signal audio), `pandas` (données), `joblib` (sauvegarde).

### 4.5 Données : source, taille et répartition

| Jeu | Contenu | Taille | Source | Usage |
|---|---|---|---|---|
| Entraînement | Phrases écrites, 6 catégories | **120** phrases (20 par catégorie, équilibré) | Rédigées par nous, avec l'aide d'un assistant IA, puis relues | Entraîner le classifieur |
| Test (texte) | Textes de référence des audios | **12** phrases (2 par catégorie) | Rédigées par nous, avec l'aide d'un assistant IA, puis relues | Tester le classifieur sur du texte propre |
| Test (audio) | Messages vocaux | **12** audios (2 par catégorie), de 5 à 15 s | **Enregistrés par nous** au téléphone (format mp4) | Test de bout en bout et calcul du WER |

- Aucun jeu public n'existe pour ce sujet : les données ont été créées pour le projet.
- Les 12 audios couvrent trois conditions : 8 en calme, 2 avec bruit de fond, 2 à débit rapide.
- Les phrases d'entraînement sont **différentes** des phrases de test (vérifié : aucune phrase en commun), pour éviter toute fuite de données.

### 4.6 Protocole de test

1. **Validation croisée à 4 plis** sur les 120 phrases d'entraînement (estimation de la qualité sur des phrases non vues pendant l'apprentissage).
2. **Test sur les 12 textes de référence**, jamais vus à l'entraînement : mesure du classifieur sur du texte propre.
3. **Test de bout en bout** sur les 12 audios : conversion, transcription Whisper, puis classification de la **transcription brute** (sans correction manuelle), comparée à la vraie catégorie.
4. **Calcul du WER** entre la transcription et le texte de référence, après normalisation des deux textes (minuscules, apostrophes et traits d'union remplacés par des espaces, ponctuation retirée).
5. **Analyses complémentaires :** résultats par condition (calme, bruit, débit rapide), comparaison de trois tailles de modèle, effet de `initial_prompt`.

### 4.7 Métriques d'évaluation

| Métrique | Définition | Utilisée pour |
|---|---|---|
| **WER** | (S + D + I) / N : substitutions, suppressions, insertions rapportées au nombre de mots de la référence | Qualité de la transcription |
| **Accuracy** | Part des demandes classées dans la bonne catégorie | Qualité de la classification |
| **Précision, rappel, F1** | Calculés par catégorie (`classification_report`) | Détail du classifieur sur les textes de référence |
| **Score de confiance** | Probabilité de la catégorie choisie (`predict_proba`) | Aide à la décision ; avertissement sous 50 % |

### 4.8 Résultats obtenus

| Évaluation | Résultat |
|---|---|
| Classifieur, validation croisée à 4 plis (120 phrases) | environ **0,88** (± 0,05) |
| Classifieur, 12 textes de référence | **12/12** |
| Transcription, WER moyen sur 12 audios (`resultats_evaluation.csv`) | **0,045** |
| Classification de bout en bout (transcriptions brutes) | **12/12** (100 %) |
| Meilleur modèle Whisper parmi base / small / medium | **medium** (WER 0,045), au prix d'un calcul plus lent |
| Effet de `initial_prompt` sur le WER | 0,110 → **0,080** (modèle `small`) |

Exemple : la phrase « …une attestation de scolarité… » est transcrite « …une attestation de scolaire ici… » (erreur de prononciation), mais elle reste classée `attestation` avec un score de 64 %.

### 4.9 Limites

- **Peu de données :** 120 phrases d'entraînement et 12 audios de test. Les résultats ont une forte variance : un seul audio change l'accuracy de plus de 8 points.
- **Données artificielles :** les phrases ont été rédigées par nous, pas collectées auprès de vrais étudiants. Le style est homogène, donc les scores (0,88 et 12/12) sont probablement plus optimistes que sur de vraies demandes.
- **Peu de locuteurs :** les audios sont enregistrés par un nombre très limité de voix et d'accents, sans variété de micros. Les conclusions sur la prononciation ne se généralisent pas.
- **Conditions difficiles limitées :** seulement 2 audios bruités et 2 à débit rapide.
- **Classification saturée :** l'accuracy vaut 100 % pour tous les modèles Whisper, y compris `base` (WER 0,152) : ce test est trop facile pour les départager, seul le WER les distingue.
- **Effet du bruit non mesuré :** le WER des audios bruités (0,022) est plus bas que celui des audios calmes (0,048). Avec 2 audios par condition et un bruit dont le rapport signal/bruit n'a pas été mesuré, on ne peut pas conclure sur son effet.
- **Classes fermées :** le classifieur ne connaît que 6 catégories, sans classe « autre ». Une demande hors sujet est quand même rangée dans l'une d'elles ; seul le score bas (< 50 %) signale le doute, et nous n'avons pas vérifié que ces probabilités sont bien calibrées.
- **Limites de TF-IDF :** il ignore l'ordre des mots et la similarité entre synonymes (un mot jamais vu à l'entraînement est ignoré).
- **Pas de réglage fin :** Whisper n'est pas fine-tuné, et les hyperparamètres du classifieur ne sont pas optimisés.
- **Sensibilité du WER :** il dépend de la normalisation choisie (ponctuation, apostrophes) et pénalise autant une erreur sans conséquence qu'une erreur qui change la catégorie.
- **Données personnelles :** les audios contiennent des voix réelles ; le dépôt est public.

---

## 5. Résultats obtenus

### Captures d'écran
> À ajouter : place les images dans `docs/images/` puis garde les liens ci-dessous.

| Étape | Capture |
|---|---|
| Interface après dépôt d'un audio |<img width="1917" height="1022" alt="Capture d’écran 2026-11-27 104222" src="https://github.com/user-attachments/assets/2c405299-6411-4dae-a79e-16c31d87c17b" />

| Transcription et zone de correction |<img width="1197" height="882" alt="Capture d’écran 2026-11-27 105221" src="https://github.com/user-attachments/assets/49b2d05e-30e6-4ec9-a422-8b996f8cb631" />

| Catégorie, score et graphique |<img width="1197" height="882" alt="Capture d’écran 2026-11-27 105221" src="https://github.com/user-attachments/assets/baec4da9-586f-4449-bdcd-fb81ea85627d" />

| Cas d'erreur (fichier illisible) |<img width="1128" height="702" alt="Capture d’écran 2026-11-27 120950" src="https://github.com/user-attachments/assets/d408bc4b-42e4-4384-8090-eae88bd49605" />

### Exemple d'exécution
Audio `01_attestation.mp4`, modèle `small` :

- **Référence :** « Bonjour, je voudrais une attestation de scolarité pour compléter mon dossier de demande de visa. Pouvez-vous me dire quand elle sera prête ? »
- **Transcription :** « Bonjour, je voudrais une attestation de scolaire ici pour complétement de si, de demandes, de visas. Pouvez-vous me le dire quand elle sera prête ? »
- **Classification :** `attestation`, score 64 %. La catégorie reste correcte malgré les erreurs de transcription.

### Classifieur
- Validation croisée : environ 0,88 (± 0,05) sur les 120 phrases d'entraînement.
- 12/12 textes de référence correctement classés. Ce test est facile (phrases propres) : le vrai test est la classification des transcriptions de Whisper.

### Évaluation de la transcription (WER)
Le WER = (S + D + I) / N compte les substitutions, suppressions et insertions par rapport au nombre de mots de la référence.

| Condition | Nb d'audios | WER moyen | Classification correcte |
|---|---|---|---|
| Calme | 8 | 0,048 | 100 % |
| Bruit | 2 | 0,022 | 100 % |
| Débit rapide | 2 | 0,053 | 100 % |
| **Ensemble** | 12 | **0,045** | **100 %** |

Résultats du fichier `resultats_evaluation.csv`, obtenus avec le modèle Whisper `[small ou medium]`. Avec 2 audios par condition, ces écarts ne sont pas statistiquement interprétables.

Comparaison des modèles (fichiers `resultats_base.csv`, `resultats_small.csv`, `resultats_medium.csv`) :

| Modèle | WER moyen |
|---|---|
| base | 0,152 |
| small | 0,110 |
| medium | 0,045 |

### Tests de l'interface

| Test | Résultat |
|---|---|
| Audio normal (`01_attestation.mp4`) | Transcription, catégorie `attestation`, score 64 % |
| Fichier mp4 du téléphone | Message « Conversion effectuée », puis transcription |
| Faux fichier audio (`faux_audio.mp3`) | Erreur « Fichier illisible », pas de plantage |
| Audio de 0,3 s | Erreur « Audio trop court » |
| Audio de 5 min 55 s | Erreur « Audio trop long (> 120 s) » |
| Texte corrigé puis prédiction | La catégorie est calculée sur le texte corrigé |
| Zone de texte vide | Avertissement « Le texte est vide » |
| Phrase ambiguë (« bonjour je voudrais des informations ») | Score de 25 % et avertissement « Score faible » |

---

## 6. Difficultés rencontrées et solutions

| Difficulté | Solution |
|---|---|
| Les audios du téléphone sont en mp4, un format que le code ne reconnaissait pas | Ajout de `.mp4` aux formats acceptés et installation de ffmpeg pour le décodage |
| `ffmpeg` introuvable au départ | Installation avec `winget install ffmpeg`, puis réouverture du terminal |
| PowerShell bloque l'activation de l'environnement virtuel | `Set-ExecutionPolicy -Scope Process Bypass` pour la session |
| Erreurs de transcription liées à l'accent et à la prononciation (ex. « scolarité » → « scolaire ici ») | Correction manuelle dans l'interface avant la classification ; analyse des erreurs dans le rapport |
| Peu de données d'entraînement (120 phrases écrites par nous) | Phrases variées (formulations polies, familières, synonymes) et séparation stricte entre entraînement et test |
| Résultat 12/12 trop optimiste sur des textes propres | Évaluation de la classification sur les transcriptions brutes de Whisper |
| Dossier `venv` ajouté à Git par erreur | Création d'un `.gitignore` et réinitialisation du dépôt local avant l'envoi |

---

## 7. Répartition du travail

Le projet a été réalisé **en commun par tous les membres du groupe** : [mariem aouichi], [mariem ben hssin] et [esme hafien ]. Chaque étape a été menée ensemble, sans répartition par parties :

- installation de l'environnement (Python, ffmpeg, environnement virtuel) ;
- enregistrement des 12 audios et rédaction des textes de référence et des 120 phrases d'entraînement ;
- vérification et conversion audio (`src/audio_utils.py`) ;
- transcription avec Faster-Whisper (`src/transcriber.py`) ;
- classification TF-IDF + régression logistique (`train_classifier.py`, `src/classifier.py`) ;
- interface Streamlit (`app.py`) et tests de l'interface ;
- évaluation du WER, comparaison des modèles et analyse des difficultés (`evaluate.py`) ;
- rédaction du README, du rapport et de la présentation, et mise en ligne sur GitHub.

## Installation et utilisation

1. Installer Python 3.10 ou plus et **ffmpeg** (Windows : `winget install ffmpeg`, puis rouvrir le terminal).
2. Créer et activer un environnement virtuel :
```
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux
```
3. Installer les bibliothèques : `pip install -r requirements.txt`
4. Lancer :
```
python train_classifier.py     # entraîne et sauvegarde models/classifieur.joblib
streamlit run app.py           # interface sur http://localhost:8501
python evaluate.py             # WER + classification sur les 12 audios
```

Au premier lancement, Faster-Whisper télécharge le modèle depuis Hugging Face (Internet nécessaire une seule fois).

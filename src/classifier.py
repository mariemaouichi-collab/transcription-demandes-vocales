"""Classification du texte en catégorie administrative."""
import joblib

CHEMIN_MODELE = "models/classifieur.joblib"
_pipeline = None


def charger_classifieur(chemin=CHEMIN_MODELE):
    global _pipeline
    if _pipeline is None:
        _pipeline = joblib.load(chemin)
    return _pipeline


def predire_categorie(texte):
    """Retourne la catégorie prédite, son score et les scores de toutes les classes."""
    pipe = charger_classifieur()
    probas = pipe.predict_proba([texte])[0]
    classes = pipe.classes_
    scores = {c: round(float(p), 3) for c, p in zip(classes, probas)}
    meilleure = max(scores, key=scores.get)
    return {"categorie": meilleure, "score": scores[meilleure], "scores": scores}

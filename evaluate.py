"""Compare la transcription automatique au texte de référence (WER) et teste la classification."""
import argparse
import re
from pathlib import Path

import jiwer
import pandas as pd

from src.audio_utils import convertir_audio
from src.classifier import predire_categorie
from src.transcriber import transcrire


# Vocabulaire administratif GÉNÉRAL (ne recopie pas les phrases de metadata.csv,
# sinon le test est faussé).
PROMPT_ADMIN = (
    "Demande administrative universitaire : attestation de scolarité, relevé de notes, "
    "inscription, réinscription, bourse, réclamation, rendez-vous, semestre, filière, licence, master."
)


def normaliser(texte):
    """Met les deux textes dans la même forme avant de les comparer."""
    texte = texte.lower()
    texte = re.sub(r"[’'\-]", " ", texte)      # l'agent -> l agent
    texte = re.sub(r"[^\w\s]", " ", texte)     # retire la ponctuation
    return re.sub(r"\s+", " ", texte).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--modele", default="small")
    parser.add_argument("--prompt", action="store_true", help="active initial_prompt (vocabulaire administratif)")
    args = parser.parse_args()

    df = pd.read_csv(args.metadata)
    Path("tmp").mkdir(exist_ok=True)
    resultats = []

    for _, ligne in df.iterrows():
        wav = convertir_audio(Path("data/audio") / ligne["fichier"], Path("tmp") / "eval.wav")
        auto = transcrire(wav, taille=args.modele, prompt=PROMPT_ADMIN if args.prompt else None)["texte"]
        ref_n, auto_n = normaliser(ligne["texte_reference"]), normaliser(auto)
        mesures = jiwer.process_words(ref_n, auto_n)
        pred = predire_categorie(auto)
        resultats.append({
            "fichier": ligne["fichier"],
            "condition": ligne.get("condition", "propre"),
            "reference": ligne["texte_reference"],
            "transcription": auto,
            "WER": round(mesures.wer, 3),
            "substitutions": mesures.substitutions,
            "suppressions": mesures.deletions,
            "insertions": mesures.insertions,
            "categorie_reelle": ligne["categorie"],
            "categorie_predite": pred["categorie"],
            "score": pred["score"],
            "correct": pred["categorie"] == ligne["categorie"],
        })
        print(f"{ligne['fichier']:<26} WER={mesures.wer:.2f} -> {pred['categorie']} ({pred['score']:.2f})")

    res = pd.DataFrame(resultats)
    sortie = "resultats_evaluation_prompt.csv" if args.prompt else "resultats_evaluation.csv"
    res.to_csv(sortie, index=False, encoding="utf-8-sig")
    print("\nWER moyen :", round(res["WER"].mean(), 3))
    print("Accuracy classification :", round(res["correct"].mean(), 3))
    if res["condition"].nunique() > 1:
        print("\nPar condition :")
        print(res.groupby("condition")[["WER", "correct"]].mean().round(3))
    print(f"\nDétail enregistré dans {sortie}")


if __name__ == "__main__":
    main()
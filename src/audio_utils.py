"""Vérification et conversion des fichiers audio."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import librosa
import soundfile as sf

FORMATS_ACCEPTES = {".wav", ".mp3", ".m4a", ".mp4", ".ogg", ".flac", ".webm"}
SR_CIBLE = 16000   # Whisper travaille en 16 kHz
DUREE_MAX = 120    # secondes : on refuse les messages trop longs


def _charger(chemin, sr=None, mono=False):
    """Lit un fichier audio. Les formats autres que WAV passent par ffmpeg,
    plus fiable que librosa seul pour mp4, m4a, webm..."""
    chemin = Path(chemin)
    if chemin.suffix.lower() == ".wav" or shutil.which("ffmpeg") is None:
        return librosa.load(chemin, sr=sr, mono=mono)

    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "tmp.wav"
        res = subprocess.run(
            ["ffmpeg", "-y", "-i", str(chemin), "-vn", str(wav)],
            capture_output=True, text=True,
        )
        if res.returncode != 0 or not wav.exists():
            derniere = (res.stderr.strip().splitlines() or [""])[-1]
            raise RuntimeError(f"ffmpeg n'a pas pu lire le fichier ({derniere})")
        return librosa.load(wav, sr=sr, mono=mono)


def verifier_audio(chemin):
    """Retourne un dict d'informations sur le fichier + la liste des problèmes."""
    chemin = Path(chemin)
    infos = {"fichier": chemin.name, "extension": chemin.suffix.lower(), "problemes": []}

    if infos["extension"] not in FORMATS_ACCEPTES:
        infos["problemes"].append(f"Format {infos['extension']} non accepté")
        return infos

    try:
        signal, sr = _charger(chemin, sr=None, mono=False)
    except Exception as e:
        infos["problemes"].append(f"Fichier illisible : {e}")
        return infos

    nb_canaux = 1 if signal.ndim == 1 else signal.shape[0]
    duree = librosa.get_duration(y=signal, sr=sr)
    infos.update({"frequence": sr, "canaux": nb_canaux, "duree_s": round(duree, 2)})

    if infos["extension"] != ".wav":
        infos["problemes"].append("Format à convertir en WAV")
    if sr != SR_CIBLE:
        infos["problemes"].append(f"Fréquence {sr} Hz à ramener à {SR_CIBLE} Hz")
    if nb_canaux > 1:
        infos["problemes"].append("Stéréo à convertir en mono")
    if duree < 0.5:
        infos["problemes"].append("Audio trop court (< 0,5 s)")
    if duree > DUREE_MAX:
        infos["problemes"].append(f"Audio trop long (> {DUREE_MAX} s)")
    return infos


def convertir_audio(chemin_entree, chemin_sortie):
    """Convertit n'importe quel audio en WAV mono 16 kHz, 16 bits."""
    signal, _ = _charger(chemin_entree, sr=SR_CIBLE, mono=True)
    sf.write(chemin_sortie, signal, SR_CIBLE, subtype="PCM_16")
    return str(chemin_sortie)
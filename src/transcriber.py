"""Transcription avec Faster-Whisper."""
import librosa
from faster_whisper import WhisperModel

SR_WHISPER = 16000
_modele = None


def charger_modele(taille="small", device="cpu", compute_type="int8"):
    """Charge le modèle une seule fois (le premier appel le télécharge)."""
    global _modele
    if _modele is None:
        _modele = WhisperModel(taille, device=device, compute_type=compute_type)
    return _modele


def transcrire(chemin_audio, taille="small", langue="fr", prompt=None):
    """Retourne le texte transcrit et quelques informations utiles.

    prompt : texte facultatif (vocabulaire attendu) donné à Whisper pour l'orienter.
    """
    modele = charger_modele(taille)
    # On lit l'audio nous-mêmes (WAV 16 kHz mono) et on donne le signal à Whisper :
    # cela évite le décodeur interne de faster-whisper (PyAV).
    signal, _ = librosa.load(chemin_audio, sr=SR_WHISPER, mono=True)
    segments, info = modele.transcribe(
        signal,
        language=langue,   # on force le français
        beam_size=5,
        vad_filter=True,   # supprime les silences
        initial_prompt=prompt,  # vocabulaire attendu (None = pas de prompt)
    )
    segments = list(segments)  # la transcription se fait réellement ici
    texte = " ".join(s.text.strip() for s in segments).strip()
    return {
        "texte": texte,
        "langue": info.language,
        "proba_langue": round(info.language_probability, 3),
        "duree": round(info.duration, 2),
    }
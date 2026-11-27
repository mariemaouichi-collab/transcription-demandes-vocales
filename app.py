"""Interface Streamlit : audio -> transcription -> correction -> classification."""
from pathlib import Path

import streamlit as st

from src.audio_utils import convertir_audio, verifier_audio
from src.classifier import predire_categorie
from src.transcriber import transcrire

st.set_page_config(page_title="Demandes vocales", page_icon="🎙", layout="centered")

# Nom affiché et icône de chaque catégorie (le code garde les noms du CSV)
CATEGORIES = {
    "attestation": ("📄", "Attestation"),
    "releve_notes": ("📊", "Relevé de notes"),
    "inscription": ("📝", "Inscription"),
    "bourse": ("🎓", "Bourse"),
    "reclamation": ("⚠️", "Réclamation"),
    "rendez_vous": ("📅", "Rendez-vous"),
}
ETAPES = ["Dépôt", "Vérification", "Transcription", "Classification"]

st.markdown(
    """
<style>
.hero {padding:1.4rem 1.6rem; border-radius:16px; margin-bottom:1rem;
       background:linear-gradient(135deg,#1f4e79,#3b82f6);}
.hero-title {font-size:1.7rem; font-weight:700; color:#ffffff; margin:0;}
.hero-sub {color:#e6efff; margin:.3rem 0 0 0;}
.stepper {display:flex; gap:.5rem; margin:.4rem 0 1.2rem 0;}
.step {flex:1; text-align:center; padding:.5rem .3rem; border-radius:10px;
       font-size:.85rem; border:1px solid rgba(128,128,128,.35);}
.step.done {background:rgba(22,163,74,.15); border-color:#16a34a;}
.step.now {background:rgba(59,130,246,.18); border-color:#3b82f6; font-weight:600;}
.result {padding:1rem 1.2rem; border-radius:14px; border:2px solid;
         background:rgba(128,128,128,.07); margin:.5rem 0 1rem 0;}
.result-cat {font-size:1.5rem; font-weight:700;}
.result-score {font-size:1rem; opacity:.85;}
.bar-row {display:flex; align-items:center; gap:.6rem; margin:.3rem 0; font-size:.9rem;}
.bar-label {width:9.5rem;}
.bar-track {flex:1; height:10px; border-radius:6px; background:rgba(128,128,128,.25);}
.bar-fill {height:100%; border-radius:6px;}
.bar-val {width:3rem; text-align:right;}
</style>
""",
    unsafe_allow_html=True,
)


def html_etapes(niveau):
    """Barre de progression : niveau = nombre d'étapes terminées (0 à 4)."""
    cases = []
    for i, nom in enumerate(ETAPES, start=1):
        if i <= niveau:
            cases.append(f'<div class="step done">✓ {nom}</div>')
        elif i == niveau + 1:
            cases.append(f'<div class="step now">{i}. {nom}</div>')
        else:
            cases.append(f'<div class="step">{i}. {nom}</div>')
    return '<div class="stepper">' + "".join(cases) + "</div>"


def couleur_score(score):
    if score >= 0.7:
        return "#16a34a"  # vert : confiant
    if score >= 0.5:
        return "#f59e0b"  # orange : moyen
    return "#dc2626"  # rouge : hésitation


def nom_categorie(code):
    icone, nom = CATEGORIES.get(code, ("📁", code))
    return icone, nom


# ---------- Barre latérale ----------
with st.sidebar:
    st.header("⚙️ Réglages")
    modele = st.selectbox("Modèle Whisper", ["tiny", "base", "small", "medium"], index=2)
    st.caption("Plus le modèle est gros, plus il est précis et lent. "
               "Pour changer de taille, relancer l'application.")
    st.divider()
    st.subheader("Catégories reconnues")
    for code, (icone, nom) in CATEGORIES.items():
        st.write(f"{icone} {nom}")

# ---------- En-tête ----------
st.markdown(
    '<div class="hero"><div class="hero-title">🎙 Demandes vocales</div>'
    '<p class="hero-sub">Déposez un message audio : il est transcrit, vous le corrigez, '
    "puis la demande est classée automatiquement.</p></div>",
    unsafe_allow_html=True,
)
bandeau = st.empty()
bandeau.markdown(html_etapes(0), unsafe_allow_html=True)

# ---------- 1) Dépôt du fichier ----------
with st.container(border=True):
    st.markdown("**1. Déposer un message audio**")
    fichier = st.file_uploader(
        "Fichier audio",
        type=["wav", "mp3", "m4a", "mp4", "ogg", "flac", "webm"],
        label_visibility="collapsed",
    )
    if fichier is None:
        st.info("Formats acceptés : wav, mp3, m4a, mp4, ogg, flac, webm.")
        st.stop()

dossier = Path("tmp")
dossier.mkdir(exist_ok=True)
chemin_brut = dossier / fichier.name
chemin_brut.write_bytes(fichier.getbuffer())
bandeau.markdown(html_etapes(1), unsafe_allow_html=True)

with st.container(border=True):
    st.audio(str(chemin_brut))

    # ---------- 2) Vérification et conversion ----------
    st.markdown("**2. Vérification du fichier**")
    infos = verifier_audio(chemin_brut)
    if any("illisible" in p or "non accepté" in p or "trop" in p for p in infos["problemes"]):
        st.error(" / ".join(infos["problemes"]))
        st.stop()

    c1, c2, c3 = st.columns(3)
    c1.metric("Durée", f"{infos.get('duree_s', '?')} s")
    c2.metric("Fréquence", f"{infos.get('frequence', '?')} Hz")
    c3.metric("Canaux", infos.get("canaux", "?"))

    chemin_wav = convertir_audio(chemin_brut, dossier / "converti.wav")
    if infos["problemes"]:
        st.caption("Conversion effectuée : " + ", ".join(infos["problemes"]))
    with st.expander("Détail de la vérification"):
        st.json(infos)
bandeau.markdown(html_etapes(2), unsafe_allow_html=True)

# ---------- 3) Transcription (gardée en mémoire tant que le fichier ne change pas) ----------
cle = f"{fichier.name}-{fichier.size}-{modele}"
if st.session_state.get("cle") != cle:
    with st.spinner("Transcription en cours…"):
        resultat = transcrire(chemin_wav, taille=modele)
    st.session_state.update(
        cle=cle,
        transcription=resultat["texte"],
        texte_corrige=resultat["texte"],
        pred=None,
    )
bandeau.markdown(html_etapes(3), unsafe_allow_html=True)

st.markdown("**3. Transcription et correction**")
col_auto, col_corr = st.columns(2)
with col_auto:
    with st.container(border=True):
        st.caption("Transcription automatique (Whisper)")
        st.write(st.session_state["transcription"])
with col_corr:
    texte = st.text_area("Texte corrigé (modifiable)", key="texte_corrige", height=150)

if texte.strip() != st.session_state["transcription"].strip():
    st.caption("✏️ Le texte a été modifié par rapport à la transcription automatique.")

# ---------- 4) Classification ----------
st.markdown("**4. Classer la demande**")
if st.button("Analyser la demande", type="primary"):
    if not texte.strip():
        st.warning("Le texte est vide.")
    else:
        st.session_state["pred"] = predire_categorie(texte)
        st.session_state["pred_texte"] = texte

pred = st.session_state.get("pred")
if pred:
    bandeau.markdown(html_etapes(4), unsafe_allow_html=True)
    couleur = couleur_score(pred["score"])
    icone, nom = nom_categorie(pred["categorie"])
    st.markdown(
        f'<div class="result" style="border-color:{couleur}">'
        f'<div class="result-cat">{icone} {nom}</div>'
        f'<div class="result-score">Score de confiance : '
        f'<b style="color:{couleur}">{pred["score"]:.0%}</b></div></div>',
        unsafe_allow_html=True,
    )
    if pred["score"] < 0.5:
        st.warning("Score faible : la demande est peut-être ambiguë.")
    if st.session_state.get("pred_texte", "").strip() != texte.strip():
        st.caption("Le texte a changé depuis la dernière analyse : relancez l'analyse.")

    st.markdown("**Scores de toutes les catégories**")
    lignes = ""
    for code, s in sorted(pred["scores"].items(), key=lambda kv: kv[1], reverse=True):
        ic, nm = nom_categorie(code)
        coul = couleur if code == pred["categorie"] else "#94a3b8"
        lignes += (
            f'<div class="bar-row"><div class="bar-label">{ic} {nm}</div>'
            f'<div class="bar-track"><div class="bar-fill" '
            f'style="width:{s * 100:.0f}%; background:{coul}"></div></div>'
            f'<div class="bar-val">{s:.0%}</div></div>'
        )
    st.markdown(lignes, unsafe_allow_html=True)
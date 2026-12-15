# -*- coding: utf-8 -*-
"""
Accounting Anomaly Detection - application Streamlit multi-pages (design pro)

Pages : Accueil | Détection | Anomalies | Dashboard | Alertes
Lancer : streamlit run app.py

Tests automatiques (fichier unique) :
    python app.py --test                         # cherche journal_entries_4203.csv
    python app.py --test chemin/vers/fichier.csv
    (Colab)  !python /content/accounting_anomaly_app/app.py --test /content/journal_entries_4203.csv

Dépendances : streamlit pandas numpy joblib scikit-learn xgboost plotly
Fichiers nécessaires dans le même dossier :
    - app.py
    - accounting_anomaly_bundle.pkl
"""

import html
import io
import itertools
import os
import sys
import time
from pathlib import Path

if "--test" in sys.argv:  # mode auto-test : on masque les avertissements Streamlit
    import logging
    import warnings

    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =====================================================================
# Configuration
# =====================================================================
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:  # code lancé dans une cellule Colab/Jupyter
    BASE_DIR = Path("/content/accounting_anomaly_app")

MODEL_PATH = Path(
    os.environ.get("ANOMALY_MODEL_PATH", BASE_DIR / "accounting_anomaly_bundle.pkl")
)

REQUIRED_COLUMNS = [
    "gl_account", "amount", "cd_flag", "user",
    "tax_rate", "text", "document_date", "entered_date",
]
NUMERIC_COLUMNS = ["gl_account", "amount", "tax_rate"]
DATE_COLUMNS = ["document_date", "entered_date"]
N_INPUT_FEATURES = 15  # variables créées par prepare_data()

# Niveaux de sévérité (probabilité d'anomalie)
CRITICAL_LEVEL = 0.95
HIGH_LEVEL = 0.85
SEVERITY_ORDER = ["Critique", "Élevée", "Modérée"]
SEVERITY_ICON = {"Critique": "🔴", "Élevée": "🟠", "Modérée": "🟡", "Normale": "🟢"}
SEVERITY_COLOR = {
    "Critique": "#DC2626", "Élevée": "#F97316",
    "Modérée": "#EAB308", "Normale": "#16A34A",
}

# Palette
PRIMARY = "#2563EB"
DANGER = "#DC2626"
OK = "#16A34A"
VIOLET = "#7C3AED"

PAGES = [
    "🏠 Accueil",
    "🔍 Détection",
    "⚠️ Anomalies",
    "📊 Dashboard",
    "🚨 Alertes",
]

MAX_ROWS_DISPLAY = 5000
DAYS_FR = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
DAYS_FR_LONG = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


# =====================================================================
# Feature Engineering (identique à l'entraînement - ne pas modifier)
# =====================================================================
def prepare_data(raw):

    data = raw.copy()

    doc = pd.to_datetime(
        data["document_date"], errors="coerce"
    )

    ent = pd.to_datetime(
        data["entered_date"], errors="coerce"
    )

    features = pd.DataFrame(index=data.index)

    features["gl_account"] = pd.to_numeric(
        data["gl_account"], errors="coerce"
    )

    features["amount"] = pd.to_numeric(
        data["amount"], errors="coerce"
    )

    features["cd_flag"] = data["cd_flag"]
    features["user"] = data["user"]

    features["tax_rate"] = pd.to_numeric(
        data["tax_rate"], errors="coerce"
    )

    features["text"] = data["text"]

    features["delay_posting_entered"] = (
        ent.dt.normalize() - doc
    ).dt.days.clip(lower=0)

    features["document_year"] = doc.dt.year
    features["document_month"] = doc.dt.month
    features["document_day"] = doc.dt.day
    features["document_dayofweek"] = doc.dt.dayofweek

    features["entered_year"] = ent.dt.year
    features["entered_month"] = ent.dt.month
    features["entered_dayofweek"] = ent.dt.dayofweek
    features["entered_hour"] = ent.dt.hour

    return features


# =====================================================================
# Lecture et contrôle du fichier CSV
# =====================================================================
@st.cache_data(show_spinner=False)
def parse_csv_bytes(raw):
    """Lit un CSV (séparateur et encodage détectés automatiquement).

    Retourne (DataFrame, séparateur). Lève ValueError si le fichier est
    vide ou illisible.
    """
    if not raw or not raw.strip():
        raise ValueError("Le fichier est vide.")

    last_error = None
    for sep in [";", ",", "\t", "|"]:
        for enc in ["utf-8-sig", "latin-1"]:
            try:
                df = pd.read_csv(
                    io.BytesIO(raw), sep=sep, encoding=enc, low_memory=False
                )
            except UnicodeDecodeError:
                continue
            except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
                last_error = e
                break
            if df.shape[1] > 1:
                return normalize_columns(df), sep
            break  # une seule colonne : mauvais séparateur, on essaie le suivant

    raise ValueError(
        "Impossible de lire ce fichier comme un CSV valide "
        "(séparateur ';' ou ',' attendu)."
        + (f" Détail : {last_error}" if last_error else "")
    )


def normalize_columns(df):
    """Supprime les espaces et met en minuscules les noms de colonnes requis."""
    required = set(REQUIRED_COLUMNS)
    rename = {}
    for c in df.columns:
        clean = str(c).strip()
        rename[c] = clean.lower() if clean.lower() in required else clean
    return df.rename(columns=rename)


def missing_required_columns(df):
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def data_quality_report(df):
    """Valeurs manquantes / invalides pour chaque colonne requise."""
    n = max(len(df), 1)
    rows = []
    for col in REQUIRED_COLUMNS:
        s = df[col]
        missing = int(s.isna().sum())
        invalid = 0
        if col in NUMERIC_COLUMNS:
            invalid = int((pd.to_numeric(s, errors="coerce").isna() & s.notna()).sum())
        elif col in DATE_COLUMNS:
            invalid = int((pd.to_datetime(s, errors="coerce").isna() & s.notna()).sum())
        rows.append({
            "colonne": col,
            "valeurs manquantes": missing,
            "valeurs invalides": invalid,
            "% à problème": round(100 * (missing + invalid) / n, 2),
        })
    return pd.DataFrame(rows)


# =====================================================================
# Détection
# =====================================================================
def severity_levels(proba, threshold, critical=CRITICAL_LEVEL, high=HIGH_LEVEL):
    high = max(high, threshold)
    critical = max(critical, high)
    return np.select(
        [proba >= critical, proba >= high, proba >= threshold],
        ["Critique", "Élevée", "Modérée"],
        default="Normale",
    )


def run_detection(df_raw, bundle):
    """Applique le modèle. Retourne (résultats, variables auxiliaires)."""
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    threshold = float(bundle["threshold"])

    X = prepare_data(df_raw)
    X_processed = preprocessor.transform(X)

    proba = model.predict_proba(X_processed)[:, 1]
    pred = (proba >= threshold).astype(int)

    res = df_raw.copy()
    res["anomaly_probability"] = proba
    res["anomaly_prediction"] = pred
    res["anomaly_status"] = np.where(pred == 1, "Anomalie", "Normale")
    res["severity"] = severity_levels(proba, threshold)

    # Variables auxiliaires (dates, période...) pour filtres et graphiques
    year, month = X["document_year"], X["document_month"]
    period = np.where(
        year.notna() & month.notna(),
        year.fillna(0).astype(int).astype(str)
        + "-"
        + month.fillna(0).astype(int).astype(str).str.zfill(2),
        "Inconnue",
    )
    aux = pd.DataFrame(
        {
            "doc_date": pd.to_datetime(df_raw["document_date"], errors="coerce"),
            "period": period,
            "delay_days": X["delay_posting_entered"],
            "entered_hour": X["entered_hour"],
            "entered_dow": X["entered_dayofweek"],
        },
        index=df_raw.index,
    )
    return res, aux


def to_csv_bytes(df):
    return df.to_csv(index=False, sep=";").encode("utf-8-sig")


def save_results(res, aux, filename):
    st.session_state["results"] = res
    st.session_state["aux"] = aux
    st.session_state["filename"] = filename
    anomalies = res[res["anomaly_prediction"] == 1].sort_values(
        "anomaly_probability", ascending=False
    )
    st.session_state["csv_all"] = to_csv_bytes(res)
    st.session_state["csv_anom"] = to_csv_bytes(anomalies)


# =====================================================================
# Design : CSS, composants et thème des graphiques
# =====================================================================
CSS = """
<style>
.block-container {padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1400px;}
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}

/* ---------- Bandeau de page ---------- */
.hero {background: linear-gradient(120deg, #1E3A8A 0%, #2563EB 55%, #7C3AED 100%);
       border-radius: 18px; padding: 26px 32px; margin-bottom: 1.4rem; color: #fff;
       box-shadow: 0 8px 24px rgba(37,99,235,.25);}
.hero .hero-title {font-size: 1.9rem; font-weight: 750; line-height: 1.2; color: #fff;}
.hero .hero-icon {margin-right: .6rem;}
.hero .hero-sub {margin-top: .35rem; font-size: 1rem; opacity: .92; color: #fff;}

/* ---------- Cartes KPI (st.metric) ---------- */
[data-testid="stMetric"] {background: rgba(127,127,127,.07);
       border: 1px solid rgba(127,127,127,.22); border-left: 5px solid #2563EB;
       border-radius: 14px; padding: 14px 18px;}
[data-testid="stMetricLabel"] p {font-size: .76rem; text-transform: uppercase;
       letter-spacing: .05em; opacity: .75; font-weight: 600;}
[data-testid="stMetricValue"] {font-weight: 750;}
[class*="st-key-kpi-danger"] [data-testid="stMetric"] {border-left-color: #DC2626;}
[class*="st-key-kpi-ok"] [data-testid="stMetric"] {border-left-color: #16A34A;}
[class*="st-key-kpi-orange"] [data-testid="stMetric"] {border-left-color: #F97316;}
[class*="st-key-kpi-yellow"] [data-testid="stMetric"] {border-left-color: #EAB308;}
[class*="st-key-kpi-violet"] [data-testid="stMetric"] {border-left-color: #7C3AED;}

/* ---------- Cartes génériques ---------- */
.card {border: 1px solid rgba(127,127,127,.22); background: rgba(127,127,127,.06);
       border-radius: 14px; padding: 18px 20px; height: 100%;}
.card h4 {margin: 0 0 .35rem 0; font-size: 1.02rem;}
.card p {margin: 0; opacity: .8; font-size: .9rem; line-height: 1.45;}
.step-num {display: inline-flex; width: 28px; height: 28px; border-radius: 50%;
       background: #2563EB; color: #fff; align-items: center; justify-content: center;
       font-weight: 700; margin-bottom: .55rem; font-size: .85rem;}
.pill {display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: .78rem;
       font-weight: 600; margin: 3px 5px 3px 0; border: 1px solid rgba(127,127,127,.3);
       background: rgba(127,127,127,.08);}
.sev-pill {color: #fff; border: none; padding: 4px 14px; font-size: .85rem;}
.insight {border-radius: 14px; padding: 14px 16px; border: 1px solid rgba(127,127,127,.22);
       background: rgba(127,127,127,.06); height: 100%;}
.insight .i-label {font-size: .72rem; text-transform: uppercase; letter-spacing: .05em;
       opacity: .7; font-weight: 600;}
.insight .i-value {font-size: 1.2rem; font-weight: 700; margin: .2rem 0;}
.insight .i-sub {font-size: .82rem; opacity: .75;}

/* ---------- Bannières d'alerte ---------- */
.banner {border-radius: 14px; padding: 16px 20px; margin: .4rem 0 1.1rem; border: 1px solid;
       display: flex; gap: .9rem; align-items: flex-start; line-height: 1.45;}
.banner .b-icon {font-size: 1.6rem; line-height: 1.2;}
.banner.critical {background: rgba(220,38,38,.10); border-color: rgba(220,38,38,.45);}
.banner.warn {background: rgba(245,158,11,.12); border-color: rgba(245,158,11,.5);}
.banner.ok {background: rgba(22,163,74,.10); border-color: rgba(22,163,74,.45);}
.banner.info {background: rgba(37,99,235,.08); border-color: rgba(37,99,235,.4);}

/* ---------- Titres de section ---------- */
.section-title {font-size: 1.2rem; font-weight: 700; margin: 1.6rem 0 .1rem;}
.section-sub {opacity: .7; font-size: .88rem; margin-bottom: .7rem;}

/* ---------- Étapes (page Détection) ---------- */
.stepper {display: flex; gap: .6rem; flex-wrap: wrap; margin-bottom: 1.1rem;}
.step {display: flex; align-items: center; gap: .5rem; padding: .4rem .95rem;
       border-radius: 999px; border: 1px solid rgba(127,127,127,.3); font-size: .88rem; opacity: .65;}
.step.active {opacity: 1; border-color: #2563EB; background: rgba(37,99,235,.12); font-weight: 600;}
.step.done {opacity: 1; border-color: rgba(22,163,74,.5); background: rgba(22,163,74,.10);}
.step-dot {width: 22px; height: 22px; border-radius: 50%; background: rgba(127,127,127,.35);
       display: inline-flex; align-items: center; justify-content: center;
       font-size: .75rem; color: #fff; font-weight: 700;}
.step.active .step-dot {background: #2563EB;}
.step.done .step-dot {background: #16A34A;}

/* ---------- Barre de probabilité ---------- */
.probbar {height: 12px; border-radius: 999px; background: rgba(127,127,127,.22); overflow: hidden;}
.probbar > div {height: 100%; border-radius: 999px;}

/* ---------- Barre latérale ---------- */
section[data-testid="stSidebar"] {border-right: 1px solid rgba(127,127,127,.2);}
.brand {display: flex; align-items: center; gap: .65rem; padding: .2rem 0 1.1rem;}
.brand-logo {width: 42px; height: 42px; border-radius: 12px; display: flex; font-size: 1.35rem;
       background: linear-gradient(135deg, #2563EB, #7C3AED); align-items: center; justify-content: center;}
.brand-name {font-weight: 750; line-height: 1.15;}
.brand-sub {font-size: .74rem; opacity: .65;}
section[data-testid="stSidebar"] div[role="radiogroup"] {gap: .25rem;}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {padding: .55rem .8rem;
       border-radius: 10px; border: 1px solid transparent; width: 100%; cursor: pointer;}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {background: rgba(37,99,235,.10);}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
       background: rgba(37,99,235,.16); border-color: rgba(37,99,235,.45); font-weight: 600;}
.side-card {border: 1px solid rgba(127,127,127,.25); background: rgba(127,127,127,.06);
       border-radius: 12px; padding: 12px 14px; font-size: .85rem; margin-bottom: .6rem;}
.side-card .s-file {opacity: .75; word-break: break-all; margin-bottom: .3rem;}
.side-card .s-num {font-size: 1.5rem; font-weight: 750;}

/* ---------- Couleur principale (remplace .streamlit/config.toml) ---------- */
span[data-baseweb="tag"] {background-color: #2563EB !important;}
div[data-baseweb="slider"] div[role="slider"] {background-color: #2563EB !important;}
[data-testid="stSliderThumbValue"], [data-testid="stThumbValue"] {color: #2563EB !important;}
a {color: #2563EB;}

/* ---------- Composants Streamlit ---------- */
button[data-baseweb="tab"] {font-weight: 600;}
button[kind="primary"] {background: #2563EB; border-color: #2563EB; border-radius: 10px; font-weight: 600;}
button[kind="primary"]:hover {background: #1D4ED8; border-color: #1D4ED8;}
button[kind="secondary"] {border-radius: 10px;}
[data-testid="stDownloadButton"] button {border-radius: 10px; font-weight: 600;}
[data-testid="stDataFrame"] {border-radius: 12px; overflow: hidden; border: 1px solid rgba(127,127,127,.22);}
[data-testid="stExpander"] {border-radius: 12px;}
</style>
"""

_kpi_counter = itertools.count()


def esc(value):
    return html.escape(str(value))


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(icon, title, subtitle):
    st.markdown(
        f'<div class="hero"><div class="hero-title"><span class="hero-icon">{icon}</span>'
        f'{esc(title)}</div><div class="hero-sub">{esc(subtitle)}</div></div>',
        unsafe_allow_html=True,
    )


def section(title, subtitle=""):
    sub = f'<div class="section-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="section-title">{esc(title)}</div>{sub}', unsafe_allow_html=True)


def banner(kind, icon, html_text):
    """kind : critical | warn | ok | info.  html_text peut contenir <b>."""
    st.markdown(
        f'<div class="banner {kind}"><div class="b-icon">{icon}</div>'
        f'<div>{html_text}</div></div>',
        unsafe_allow_html=True,
    )


def kpi(col, label, value, accent="primary", delta=None, help=None):
    """Carte indicateur. accent : primary | danger | ok | orange | yellow | violet."""
    with col:
        try:
            box = st.container(key=f"kpi-{accent}-{next(_kpi_counter)}")
        except TypeError:  # anciennes versions de Streamlit
            box = st.container()
        with box:
            st.metric(label, value, delta=delta, delta_color="off", help=help)


def kpi_row(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        kpi(col, **item)


def insight_card(label, value, sub=""):
    return (
        f'<div class="insight"><div class="i-label">{esc(label)}</div>'
        f'<div class="i-value">{esc(value)}</div><div class="i-sub">{esc(sub)}</div></div>'
    )


def severity_pill(level):
    return (
        f'<span class="pill sev-pill" style="background:{SEVERITY_COLOR.get(level, "#64748B")}">'
        f'{SEVERITY_ICON.get(level, "")} {esc(level)}</span>'
    )


def stepper(active):
    steps = ["Importer", "Vérifier", "Détecter", "Explorer"]
    parts = []
    for i, name in enumerate(steps, 1):
        cls = "done" if i < active else ("active" if i == active else "")
        dot = "✓" if i < active else str(i)
        parts.append(f'<div class="step {cls}"><span class="step-dot">{dot}</span>{name}</div>')
    st.markdown('<div class="stepper">' + "".join(parts) + "</div>", unsafe_allow_html=True)


def style_fig(fig, height=340, legend=False):
    """Thème commun des graphiques Plotly (fond transparent, grille discrète)."""
    fig.update_layout(
        height=height,
        margin=dict(t=30, b=30, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, 'Segoe UI', Roboto, sans-serif", size=13),
        showlegend=legend,
        hoverlabel=dict(font_size=13),
        bargap=0.28,
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(128,128,128,.4)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,.18)", zeroline=False)
    return fig


def show_fig(fig):
    st.plotly_chart(fig, config={"displayModeBar": False, "displaylogo": False})


# =====================================================================
# Fonctions utilitaires
# =====================================================================
@st.cache_resource(show_spinner="Chargement du modèle...")
def load_bundle(path_str):
    return joblib.load(path_str)


def get_bundle():
    if not MODEL_PATH.exists():
        st.error(
            f"Modèle introuvable : `{MODEL_PATH}`. "
            "Placez `accounting_anomaly_bundle.pkl` dans le même dossier que `app.py`."
        )
        st.stop()
    try:
        return load_bundle(str(MODEL_PATH))
    except Exception as e:
        st.error(f"Impossible de charger le modèle : {e}")
        st.stop()


def has_results():
    return "results" in st.session_state


def require_results():
    if not has_results():
        banner(
            "info", "ℹ️",
            "<b>Aucun résultat disponible.</b><br>Allez d'abord dans la page "
            "<b>🔍 Détection</b> et importez un fichier CSV.",
        )
        st.stop()
    return st.session_state["results"], st.session_state["aux"]


def display_order(df):
    first = [c for c in ["anomaly_probability", "severity"] if c in df.columns]
    last = [c for c in ["anomaly_prediction", "anomaly_status"] if c in df.columns]
    middle = [c for c in df.columns if c not in first + last]
    return df[first + middle + last]


def column_config():
    return {
        "anomaly_probability": st.column_config.ProgressColumn(
            "Probabilité", min_value=0.0, max_value=1.0, format="%.3f"
        ),
        "severity": st.column_config.TextColumn("Sévérité"),
    }


def show_table(df, max_rows=MAX_ROWS_DISPLAY):
    if len(df) > max_rows:
        st.caption(
            f"Affichage des {max_rows:,} premières lignes sur {len(df):,} "
            "(le téléchargement contient toutes les lignes)."
        )
    shown = display_order(df.head(max_rows)).copy()
    if "severity" in shown.columns:
        shown["severity"] = shown["severity"].map(
            lambda s: f"{SEVERITY_ICON.get(s, '')} {s}"
        )
    st.dataframe(shown, column_config=column_config())


def group_stats(res, by, top=15):
    """Nombre d'écritures, d'anomalies et taux, par groupe."""
    g = res.groupby(by, dropna=False).agg(
        ecritures=("anomaly_prediction", "size"),
        anomalies=("anomaly_prediction", "sum"),
        proba_max=("anomaly_probability", "max"),
    )
    g["taux_anomalies_%"] = (100 * g["anomalies"] / g["ecritures"]).round(2)
    g = g.sort_values(["anomalies", "taux_anomalies_%"], ascending=False)
    g.index = g.index.astype(str)
    g.index.name = by
    return g.head(top).reset_index()


def sidebar_brand():
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-logo">📊</div><div>'
        '<div class="brand-name">Anomaly Detection</div>'
        '<div class="brand-sub">Écritures comptables · XGBoost</div></div></div>',
        unsafe_allow_html=True,
    )


def sidebar_status():
    st.sidebar.divider()
    if not has_results():
        st.sidebar.markdown(
            '<div class="side-card">Aucun fichier analysé.<br>'
            '<span style="opacity:.7">Commencez par la page Détection.</span></div>',
            unsafe_allow_html=True,
        )
        return
    res = st.session_state["results"]
    n_anom = int(res["anomaly_prediction"].sum())
    n_crit = int((res["severity"] == "Critique").sum())
    st.sidebar.markdown(
        f'<div class="side-card"><div class="s-file">📄 {esc(st.session_state.get("filename", "fichier"))}</div>'
        f'<div class="s-num">{n_anom:,}</div><div>anomalies sur {len(res):,} écritures</div></div>',
        unsafe_allow_html=True,
    )
    if n_crit:
        st.sidebar.error(f"🚨 {n_crit:,} alerte(s) critique(s)")
    elif n_anom:
        st.sidebar.warning("⚠️ Anomalies à vérifier")
    else:
        st.sidebar.success("✅ Aucune anomalie")


# =====================================================================
# Page 1 : Accueil
# =====================================================================
def page_accueil(bundle):
    page_header(
        "📊", "Accounting Anomaly Detection",
        "Détection automatique des anomalies dans les écritures comptables "
        "grâce à un modèle d'apprentissage automatique XGBoost.",
    )

    n_encoded = len(bundle.get("feature_names", []))
    kpi_row([
        dict(label="Modèle", value=type(bundle["model"]).__name__, accent="primary"),
        dict(label="Seuil de décision", value=f"{float(bundle['threshold']):.4f}", accent="violet",
             help="Une écriture est classée « anomalie » si sa probabilité atteint ce seuil."),
        dict(label="Variables d'entrée", value=str(N_INPUT_FEATURES), accent="ok",
             delta=f"{n_encoded} après encodage" if n_encoded else None),
    ])

    section("Comment utiliser l'application ?", "Quatre étapes, de l'import du fichier à l'analyse des alertes.")
    steps = [
        ("🔍", "Détection", "Importez un fichier CSV d'écritures comptables et lancez l'analyse."),
        ("⚠️", "Anomalies", "Filtrez, triez et consultez le détail de chaque écriture suspecte."),
        ("📊", "Dashboard", "Visualisez les statistiques globales, les tendances et les sources d'anomalies."),
        ("🚨", "Alertes", "Repérez les écritures critiques et les utilisateurs ou comptes à surveiller."),
    ]
    for col, (i, (icon, title, text)) in zip(st.columns(4), enumerate(steps, 1)):
        col.markdown(
            f'<div class="card"><div class="step-num">{i}</div>'
            f'<h4>{icon} {esc(title)}</h4><p>{esc(text)}</p></div>',
            unsafe_allow_html=True,
        )

    section("Format du fichier CSV", "Colonnes obligatoires — séparateur « ; » ou « , » détecté automatiquement.")
    st.markdown(
        "".join(f'<span class="pill">{esc(c)}</span>' for c in REQUIRED_COLUMNS),
        unsafe_allow_html=True,
    )

    if has_results():
        st.write("")
        banner(
            "ok", "✅",
            f"Un fichier est déjà analysé : <b>{esc(st.session_state.get('filename'))}</b>. "
            "Utilisez le menu à gauche pour consulter les résultats.",
        )


# =====================================================================
# Page 2 : Détection
# =====================================================================
def page_detection(bundle):
    page_header(
        "🔍", "Détection des anomalies",
        "Importez vos écritures comptables : le fichier est contrôlé puis analysé par le modèle.",
    )
    top = st.container()
    step = _detection_flow(bundle)
    with top:
        stepper(step)


def _detection_flow(bundle):
    """Affiche la page et retourne l'étape atteinte (1 à 4)."""
    uploaded = st.file_uploader("Choisir un fichier CSV", type=["csv"])

    if uploaded is None:
        if has_results():
            banner(
                "info", "ℹ️",
                f"Résultats du fichier <b>{esc(st.session_state.get('filename'))}</b> déjà "
                "disponibles. Importez un autre fichier pour les remplacer.",
            )
            show_summary_and_downloads()
            return 4
        banner("info", "📥", "Importez un fichier CSV pour commencer.")
        return 1

    # 1) Lecture
    try:
        df_new, sep = parse_csv_bytes(uploaded.getvalue())
    except Exception as e:
        st.error(f"❌ Fichier invalide : {e}")
        return 1

    st.success(
        f"Fichier lu : {len(df_new):,} lignes, {len(df_new.columns)} colonnes "
        f"(séparateur « {sep} »)."
    )

    # 2) Colonnes obligatoires
    missing = missing_required_columns(df_new)
    if missing:
        st.error(f"❌ Colonnes manquantes : {missing}")
        st.write("Colonnes trouvées :", df_new.columns.tolist())
        return 1
    if len(df_new) == 0:
        st.error("❌ Le fichier ne contient aucune ligne de données.")
        return 1

    section("Aperçu des données")
    st.dataframe(df_new.head(10))

    # 3) Qualité des données
    quality = data_quality_report(df_new)
    n_problem = int((quality["valeurs manquantes"] + quality["valeurs invalides"]).sum())
    if n_problem:
        st.warning(
            f"⚠️ {n_problem:,} valeur(s) manquante(s) ou invalide(s) détectée(s). "
            "Elles seront traitées automatiquement (imputation du modèle)."
        )
    else:
        st.success("Aucune valeur manquante ou invalide.")
    with st.expander("Rapport de qualité des données", expanded=bool(n_problem)):
        st.dataframe(quality)

    # 4) Lancement
    step = 2
    if st.button("🚀 Lancer la détection", type="primary"):
        with st.spinner("Analyse en cours..."):
            try:
                res, aux = run_detection(df_new, bundle)
            except Exception as e:
                st.error(
                    "❌ Erreur pendant la prédiction. Vérifiez le format des "
                    f"colonnes (dates, montants...). Détail : {e}"
                )
                return 2
            save_results(res, aux, uploaded.name)
        st.success("Détection terminée !")

    if has_results() and st.session_state.get("filename") == uploaded.name:
        show_summary_and_downloads()
        step = 4
    return step


def show_summary_and_downloads():
    res = st.session_state["results"]
    n_total = len(res)
    n_anom = int(res["anomaly_prediction"].sum())
    n_crit = int((res["severity"] == "Critique").sum())

    kpi_row([
        dict(label="Écritures analysées", value=f"{n_total:,}", accent="primary"),
        dict(label="Anomalies détectées", value=f"{n_anom:,}", accent="danger",
             delta=f"{100 * n_anom / max(n_total, 1):.2f} % du total"),
        dict(label="Écritures normales", value=f"{n_total - n_anom:,}", accent="ok"),
    ])

    section("Anomalies détectées", "Classées de la plus à la moins suspecte.")
    anomalies = res[res["anomaly_prediction"] == 1].sort_values(
        "anomaly_probability", ascending=False
    )

    if anomalies.empty:
        banner("ok", "✅", "<b>Aucune anomalie détectée</b> dans ce fichier.")
    else:
        if n_crit:
            banner(
                "critical", "🚨",
                f"<b>{n_crit:,} anomalie(s) critique(s)</b> (probabilité ≥ {CRITICAL_LEVEL:.0%}). "
                "Consultez la page Alertes.",
            )
        show_table(anomalies, max_rows=1000)

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Télécharger les anomalies (CSV)",
        st.session_state["csv_anom"],
        file_name="accounting_anomalies_only.csv",
        mime="text/csv",
    )
    d2.download_button(
        "⬇️ Télécharger tous les résultats (CSV)",
        st.session_state["csv_all"],
        file_name="accounting_anomaly_results.csv",
        mime="text/csv",
    )
    st.caption("➡️ Consultez les pages Anomalies, Dashboard et Alertes dans le menu à gauche.")


# =====================================================================
# Page 3 : Anomalies
# =====================================================================
def apply_filters(anom, aux):
    """Interface de filtres + application. Retourne le DataFrame filtré."""
    present = [s for s in SEVERITY_ORDER if s in set(anom["severity"])]

    with st.expander("🔎 Filtres et recherche", expanded=True):
        c1, c2, c3 = st.columns(3)
        users = c1.multiselect(
            "Utilisateur", sorted(anom["user"].dropna().astype(str).unique())
        )
        accounts = c2.multiselect(
            "Compte comptable",
            sorted(anom["gl_account"].dropna().astype(str).unique()),
        )
        severities = c3.multiselect("Sévérité", present, default=present)

        c4, c5, c6 = st.columns(3)
        dates = aux.loc[anom.index, "doc_date"].dropna()
        date_range, dmin, dmax = None, None, None
        if not dates.empty:
            dmin, dmax = dates.min().date(), dates.max().date()
            date_range = c4.date_input(
                "Date du document", value=(dmin, dmax), min_value=dmin, max_value=dmax
            )
        pmin = c5.slider(
            "Probabilité minimale",
            min_value=0.0, max_value=1.0,
            value=float(anom["anomaly_probability"].min()), step=0.01,
        )
        search = c6.text_input("Recherche dans le texte")

    mask = pd.Series(True, index=anom.index)
    if users:
        mask &= anom["user"].astype(str).isin(users)
    if accounts:
        mask &= anom["gl_account"].astype(str).isin(accounts)
    if severities:
        mask &= anom["severity"].isin(severities)
    mask &= anom["anomaly_probability"] >= pmin
    if search:
        mask &= anom["text"].astype(str).str.contains(
            search, case=False, na=False, regex=False
        )
    if date_range is not None and len(date_range) == 2:
        start, end = date_range
        if (start, end) != (dmin, dmax):  # filtre actif seulement s'il est modifié
            d = aux.loc[anom.index, "doc_date"]
            mask &= d.between(pd.Timestamp(start), pd.Timestamp(end))
    return anom[mask]


def sort_anomalies(df, aux):
    option = st.selectbox(
        "Trier par",
        [
            "Sévérité (probabilité décroissante)",
            "Probabilité croissante",
            "Montant décroissant",
            "Date du document (récent d'abord)",
        ],
    )
    if option.startswith("Sévérité"):
        return df.sort_values("anomaly_probability", ascending=False)
    if option.startswith("Probabilité croissante"):
        return df.sort_values("anomaly_probability", ascending=True)
    if option.startswith("Montant"):
        amount = pd.to_numeric(df["amount"], errors="coerce").abs()
        return df.iloc[np.argsort(-amount.fillna(-1).to_numpy(), kind="stable")]
    dates = aux.loc[df.index, "doc_date"]
    return df.loc[dates.sort_values(ascending=False, na_position="last").index]


def page_anomalies():
    page_header(
        "⚠️", "Gestion des anomalies",
        "Filtrez, triez et analysez chaque écriture suspecte.",
    )
    res, aux = require_results()

    anom = res[res["anomaly_prediction"] == 1]
    if anom.empty:
        banner("ok", "✅", "<b>Aucune anomalie détectée</b> dans ce fichier.")
        return

    filtered = apply_filters(anom, aux)
    filtered = sort_anomalies(filtered, aux)

    kpi_row([
        dict(label="Anomalies (total)", value=f"{len(anom):,}", accent="danger"),
        dict(label="Après filtres", value=f"{len(filtered):,}", accent="primary"),
        dict(label="Critiques", value=f"{int((filtered['severity'] == 'Critique').sum()):,}",
             accent="orange"),
    ])

    if filtered.empty:
        st.warning("Aucune anomalie ne correspond aux filtres.")
        return

    section("Liste des anomalies")
    show_table(filtered)
    st.download_button(
        "⬇️ Télécharger la sélection (CSV)",
        to_csv_bytes(filtered),
        file_name="anomalies_selection.csv",
        mime="text/csv",
    )

    # ------------------------------------------------------------ détail
    section("🔬 Détail d'une écriture suspecte", "Choisissez une écriture pour voir son contexte.")

    subset = filtered.head(MAX_ROWS_DISPLAY)
    labels = {
        idx: f"Ligne {idx} | {row.severity} | p={row.anomaly_probability:.3f} | "
             f"{row.user} | compte {row.gl_account} | montant {row.amount}"
        for idx, row in zip(subset.index, subset.itertuples())
    }
    by_label = {text: idx for idx, text in labels.items()}
    chosen_label = st.selectbox("Choisir une écriture", list(by_label))
    show_entry_detail(res, aux, by_label[chosen_label])


def show_entry_detail(res, aux, idx):
    row = res.loc[idx]
    prob = float(row["anomaly_probability"])
    sev = row["severity"]
    color = SEVERITY_COLOR.get(sev, PRIMARY)

    left, right = st.columns([3, 2])

    with left:
        st.markdown(f"**Écriture n° {idx}**")
        detail = row.drop(
            labels=["anomaly_probability", "anomaly_prediction", "anomaly_status", "severity"],
            errors="ignore",
        )
        st.dataframe(detail.astype(str).to_frame("valeur"))

    with right:
        st.markdown(
            f'<div class="card"><div style="display:flex;justify-content:space-between;'
            f'align-items:center;margin-bottom:.7rem"><b>Niveau de risque</b>{severity_pill(sev)}</div>'
            f'<div style="font-size:2.1rem;font-weight:750;color:{color}">{prob:.1%}</div>'
            f'<div style="opacity:.7;font-size:.85rem;margin-bottom:.5rem">probabilité d\'anomalie</div>'
            f'<div class="probbar"><div style="width:{min(max(prob, 0), 1) * 100:.1f}%;'
            f'background:{color}"></div></div></div>',
            unsafe_allow_html=True,
        )
        st.write("")

        a = aux.loc[idx]
        amounts = pd.to_numeric(res["amount"], errors="coerce")
        amount = pd.to_numeric(pd.Series([row["amount"]]), errors="coerce").iloc[0]
        same_account = res["gl_account"] == row["gl_account"]
        median = amounts[same_account].abs().median()
        if pd.notna(amount) and pd.notna(median) and median > 0:
            st.metric("Montant / médiane du compte", f"× {abs(amount) / median:.1f}")
        if pd.notna(a["delay_days"]):
            st.metric("Délai document → saisie", f"{int(a['delay_days'])} jour(s)")
        if pd.notna(a["entered_dow"]):
            hour = f" à {int(a['entered_hour'])} h" if pd.notna(a["entered_hour"]) else ""
            st.metric("Saisie effectuée le", f"{DAYS_FR_LONG[int(a['entered_dow'])]}{hour}")

        same_user = res["user"] == row["user"]
        st.caption(
            f"Utilisateur « {row['user']} » : {int(same_user.sum()):,} écritures, "
            f"dont {int(res.loc[same_user, 'anomaly_prediction'].sum()):,} anomalies."
        )


# =====================================================================
# Page 4 : Dashboard
# =====================================================================
def fig_donut(n_norm, n_anom, pct):
    fig = go.Figure(go.Pie(
        labels=["Normales", "Anomalies"], values=[n_norm, n_anom], hole=0.72,
        marker=dict(colors=[OK, DANGER], line=dict(color="rgba(0,0,0,0)", width=0)),
        sort=False, direction="clockwise", pull=[0, 0.03], textinfo="none",
        hovertemplate="%{label}<br>%{value:,} écritures (%{percent})<extra></extra>",
    ))
    fig.update_layout(annotations=[dict(
        text=f"<b>{pct:.2f}%</b><br><span style='font-size:12px'>d'anomalies</span>",
        x=0.5, y=0.5, showarrow=False, font=dict(size=24),
    )])
    style_fig(fig, height=330, legend=True)
    fig.update_layout(legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
    return fig


def fig_severity(anom):
    counts = anom["severity"].value_counts().reindex(SEVERITY_ORDER, fill_value=0)
    fig = go.Figure(go.Bar(
        x=counts.values, y=counts.index, orientation="h",
        marker_color=[SEVERITY_COLOR[s] for s in counts.index],
        text=[f"{v:,}" for v in counts.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y} : %{x:,}<extra></extra>",
    ))
    style_fig(fig, height=330)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(title="Nombre d'anomalies", showgrid=True,
                     gridcolor="rgba(128,128,128,.18)")
    fig.update_layout(margin=dict(t=30, b=30, l=10, r=50))
    return fig


def fig_timeline(timeline):
    fig = go.Figure()
    fig.add_bar(
        x=timeline["Période"], y=timeline["Anomalies"], name="Anomalies",
        marker_color="rgba(220,38,38,.80)",
        hovertemplate="%{x}<br>%{y:,} anomalies<extra></extra>",
    )
    fig.add_scatter(
        x=timeline["Période"], y=timeline["Taux (%)"], name="Taux d'anomalies (%)",
        yaxis="y2", mode="lines+markers", line=dict(color=PRIMARY, width=3),
        marker=dict(size=7),
        hovertemplate="%{x}<br>Taux : %{y:.2f} %<extra></extra>",
    )
    style_fig(fig, height=360, legend=True)
    fig.update_layout(
        legend=dict(orientation="h", y=1.12, x=0),
        yaxis=dict(title="Anomalies"),
        yaxis2=dict(title="Taux (%)", overlaying="y", side="right", showgrid=False),
        xaxis=dict(type="category", tickangle=-45),
        margin=dict(t=50, b=40, l=10, r=10),
    )
    return fig


def fig_top_bars(stats, by, label, colors):
    stats = stats.sort_values("anomalies", ascending=True)
    fig = go.Figure(go.Bar(
        x=stats["anomalies"], y=stats[by].astype(str), orientation="h",
        marker=dict(color=stats["taux_anomalies_%"], colorscale=colors,
                    colorbar=dict(title="Taux (%)", thickness=12, len=0.8)),
        text=[f"{v:,}" for v in stats["anomalies"]], textposition="outside", cliponaxis=False,
        customdata=np.stack([stats["ecritures"], stats["taux_anomalies_%"], stats["proba_max"]], axis=-1),
        hovertemplate=(f"{label} %{{y}}<br>Anomalies : %{{x:,}}<br>Écritures : %{{customdata[0]:,}}"
                       "<br>Taux : %{customdata[1]:.2f} %<br>Probabilité max : %{customdata[2]:.3f}<extra></extra>"),
    ))
    style_fig(fig, height=max(360, 38 * len(stats) + 80))
    fig.update_yaxes(type="category", showgrid=False)
    fig.update_xaxes(title="Nombre d'anomalies", showgrid=True,
                     gridcolor="rgba(128,128,128,.18)")
    fig.update_layout(margin=dict(t=20, b=30, l=10, r=60))
    return fig


def fig_heatmap(anom_aux):
    sub = anom_aux[["entered_dow", "entered_hour"]].dropna().astype(int)
    sub = sub[sub["entered_dow"].between(0, 6) & sub["entered_hour"].between(0, 23)]
    mat = np.zeros((7, 24), dtype=int)
    for (d, h), n in sub.groupby(["entered_dow", "entered_hour"]).size().items():
        mat[d, h] = n
    fig = go.Figure(go.Heatmap(
        z=mat, x=[f"{h:02d}h" for h in range(24)], y=DAYS_FR,
        colorscale=[[0, "rgba(37,99,235,.06)"], [0.35, "#FCA5A5"], [1, DANGER]],
        xgap=3, ygap=3, colorbar=dict(title="Anomalies", thickness=12),
        hovertemplate="%{y} à %{x}<br>%{z} anomalie(s)<extra></extra>",
    ))
    style_fig(fig, height=340)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def fig_probabilities(anom, threshold):
    lo = float(anom["anomaly_probability"].min())
    counts, edges = np.histogram(
        anom["anomaly_probability"], bins=20, range=(min(lo, 0.999), 1.0)
    )
    mids = (edges[:-1] + edges[1:]) / 2
    colors = [SEVERITY_COLOR[s] for s in severity_levels(mids, threshold)]
    fig = go.Figure(go.Bar(
        x=mids, y=counts, width=(edges[1] - edges[0]) * 0.92, marker_color=colors,
        customdata=np.stack([edges[:-1], edges[1:]], axis=-1),
        hovertemplate="Probabilité %{customdata[0]:.2f} – %{customdata[1]:.2f}<br>%{y:,} anomalies<extra></extra>",
    ))
    style_fig(fig, height=340)
    fig.update_xaxes(title="Probabilité prédite", tickformat=".2f")
    fig.update_yaxes(title="Nombre d'anomalies")
    for level, name in [(max(HIGH_LEVEL, threshold), "Élevée"), (max(CRITICAL_LEVEL, HIGH_LEVEL), "Critique")]:
        if lo < level < 1.0:
            fig.add_vline(x=level, line_dash="dot", line_color="rgba(128,128,128,.7)",
                          annotation_text=name, annotation_position="top")
    return fig


def page_dashboard():
    page_header(
        "📊", "Dashboard analytique",
        "Vue synthétique des écritures comptables et des anomalies détectées par le modèle XGBoost.",
    )
    res, aux = require_results()
    bundle = get_bundle()

    # --------------------------- Filtre période ---------------------------
    dates = aux["doc_date"].dropna()
    filtered_res, filtered_aux = res, aux
    if not dates.empty:
        min_date, max_date = dates.min().date(), dates.max().date()
        date_range = st.date_input(
            "📅 Période des écritures (date du document)",
            value=(min_date, max_date), min_value=min_date, max_value=max_date,
            key="dashboard_date_range",
        )
        if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
            start_date, end_date = date_range
            date_mask = aux["doc_date"].between(
                pd.Timestamp(start_date),
                pd.Timestamp(end_date) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1),
            )
            filtered_res, filtered_aux = res.loc[date_mask], aux.loc[date_mask]

    if filtered_res.empty:
        st.warning("Aucune écriture disponible pour la période sélectionnée.")
        return

    n_total = len(filtered_res)
    n_anom = int(filtered_res["anomaly_prediction"].sum())
    n_norm = n_total - n_anom
    pct = 100 * n_anom / n_total if n_total else 0.0
    n_critical = int((filtered_res["severity"] == "Critique").sum())
    anom = filtered_res[filtered_res["anomaly_prediction"] == 1]
    mean_p = float(anom["anomaly_probability"].mean()) if n_anom else 0.0

    # --------------------------- KPI ---------------------------
    kpi_row([
        dict(label="Écritures analysées", value=f"{n_total:,}", accent="primary"),
        dict(label="Anomalies détectées", value=f"{n_anom:,}", accent="danger",
             delta=f"{pct:.2f} % du total"),
        dict(label="Écritures normales", value=f"{n_norm:,}", accent="ok"),
        dict(label="Anomalies critiques", value=f"{n_critical:,}", accent="orange"),
        dict(label="Probabilité moyenne", value=f"{mean_p:.1%}" if n_anom else "—", accent="violet",
             help="Probabilité moyenne des écritures classées anomalies."),
    ])

    if n_anom == 0:
        banner("ok", "✅", "<b>Aucune anomalie détectée</b> dans la période sélectionnée.")
        return

    # --------------------------- Points clés ---------------------------
    timeline = pd.DataFrame({
        "Période": filtered_aux["period"].astype(str),
        "Anomalie": filtered_res["anomaly_prediction"].astype(int),
    }).groupby("Période").agg(
        Écritures=("Anomalie", "size"), Anomalies=("Anomalie", "sum"),
    ).reset_index().sort_values("Période")
    timeline["Taux (%)"] = (100 * timeline["Anomalies"] / timeline["Écritures"]).round(2)

    top_user = group_stats(filtered_res, "user", top=1).iloc[0]
    top_acc = group_stats(filtered_res, "gl_account", top=1).iloc[0]
    peak_month = timeline.sort_values("Anomalies", ascending=False).iloc[0]
    hours = filtered_aux.loc[anom.index, "entered_hour"].dropna().astype(int)
    section("Points clés")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(insight_card(
        "Utilisateur le plus concerné", top_user["user"],
        f"{int(top_user['anomalies']):,} anomalies · taux {top_user['taux_anomalies_%']:.2f} %"),
        unsafe_allow_html=True)
    c2.markdown(insight_card(
        "Compte le plus concerné", top_acc["gl_account"],
        f"{int(top_acc['anomalies']):,} anomalies · taux {top_acc['taux_anomalies_%']:.2f} %"),
        unsafe_allow_html=True)
    c3.markdown(insight_card(
        "Mois le plus touché", peak_month["Période"],
        f"{int(peak_month['Anomalies']):,} anomalies · taux {peak_month['Taux (%)']:.2f} %"),
        unsafe_allow_html=True)
    c4.markdown(insight_card(
        "Heure de saisie la plus fréquente",
        f"{int(hours.mode().iloc[0]):02d} h" if not hours.empty else "—",
        "parmi les anomalies détectées"),
        unsafe_allow_html=True)

    # --------------------------- Répartition ---------------------------
    section("Vue globale des transactions", "Part des anomalies et répartition par niveau de sévérité.")
    left, right = st.columns([1, 1.4])
    with left:
        show_fig(fig_donut(n_norm, n_anom, pct))
    with right:
        show_fig(fig_severity(anom))

    # --------------------------- Évolution temporelle ---------------------------
    section("Évolution dans le temps", "Nombre d'anomalies (barres) et taux d'anomalies (courbe) par mois.")
    show_fig(fig_timeline(timeline))

    # --------------------------- Sources d'anomalies ---------------------------
    section("Principales sources d'anomalies")
    tab_user, tab_acc, tab_time, tab_prob = st.tabs(
        ["👤 Utilisateurs", "📒 Comptes comptables", "🕒 Moment de saisie", "🎯 Probabilités"]
    )

    with tab_user:
        stats_user = group_stats(filtered_res, "user", top=10)
        st.caption("Top 10 des utilisateurs · la couleur indique le taux d'anomalies.")
        show_fig(fig_top_bars(stats_user, "user", "Utilisateur", ["#BFDBFE", "#2563EB", "#1E3A8A"]))
        with st.expander("Voir les statistiques détaillées par utilisateur"):
            st.dataframe(group_stats(filtered_res, "user", top=50))

    with tab_acc:
        stats_acc = group_stats(filtered_res, "gl_account", top=10)
        st.caption("Top 10 des comptes comptables · la couleur indique le taux d'anomalies.")
        show_fig(fig_top_bars(stats_acc, "gl_account", "Compte", ["#FED7AA", "#F97316", "#9A3412"]))
        with st.expander("Voir les statistiques détaillées par compte"):
            st.dataframe(group_stats(filtered_res, "gl_account", top=50))

    with tab_time:
        st.caption("Jour et heure de saisie des anomalies : les zones foncées révèlent les horaires atypiques.")
        show_fig(fig_heatmap(filtered_aux.loc[anom.index]))

    with tab_prob:
        show_fig(fig_probabilities(anom, float(bundle["threshold"])))
        st.caption(
            "Une probabilité élevée indique que le modèle considère l'écriture comme plus "
            "suspecte. Elle ne constitue pas, à elle seule, une preuve de fraude."
        )

    with st.expander("📋 Consulter les anomalies de la période"):
        anomalies_display = anom.sort_values("anomaly_probability", ascending=False)
        show_table(anomalies_display, max_rows=500)
        st.download_button(
            "⬇️ Télécharger les anomalies de cette période (CSV)",
            to_csv_bytes(anomalies_display),
            file_name="accounting_anomalies_dashboard.csv",
            mime="text/csv",
        )


# =====================================================================
# Page 5 : Alertes
# =====================================================================
def page_alertes():
    page_header(
        "🚨", "Système d'alertes",
        "Repérez en priorité les écritures les plus suspectes et les sources à surveiller.",
    )
    res, aux = require_results()

    anom = res[res["anomaly_prediction"] == 1]
    if anom.empty:
        banner("ok", "✅", "<b>Aucune écriture suspecte</b> : aucune alerte.")
        return

    pmin = float(anom["anomaly_probability"].min())
    c1, c2 = st.columns(2)
    alert_level = c1.slider(
        "Seuil d'alerte forte (probabilité)",
        min_value=pmin, max_value=1.0,
        value=float(max(CRITICAL_LEVEL, pmin)), step=0.01,
    )
    min_anom = c2.number_input(
        "Minimum d'anomalies pour surveiller un utilisateur/compte",
        min_value=1, value=5, step=1,
    )

    strong = anom[anom["anomaly_probability"] >= alert_level].sort_values(
        "anomaly_probability", ascending=False
    )

    # Bannière principale
    if len(strong):
        banner(
            "critical", "🚨",
            f"<b>{len(strong):,} écriture(s)</b> avec une probabilité d'anomalie "
            f"≥ {alert_level:.0%}.<br>Une vérification par le responsable comptable "
            "est recommandée.",
        )
    else:
        banner(
            "warn", "⚠️",
            f"<b>{len(anom):,} écriture(s) suspecte(s)</b>, mais aucune avec une "
            f"probabilité ≥ {alert_level:.0%}.",
        )

    accents = {"Critique": "danger", "Élevée": "orange", "Modérée": "yellow"}
    kpi_row([
        dict(label=f"{SEVERITY_ICON[level]} {level}",
             value=f"{int((anom['severity'] == level).sum()):,}", accent=accents[level])
        for level in SEVERITY_ORDER
    ])

    tab_strong, tab_users, tab_acc, tab_signals = st.tabs(
        ["🔴 Écritures à forte probabilité", "👤 Utilisateurs à surveiller",
         "📒 Comptes à surveiller", "🕵️ Signaux complémentaires"]
    )

    with tab_strong:
        if strong.empty:
            st.info("Aucune écriture au-dessus du seuil d'alerte.")
        else:
            show_table(strong, max_rows=200)
            st.download_button(
                "⬇️ Télécharger les alertes (CSV)", to_csv_bytes(strong),
                file_name="alertes_fortes.csv", mime="text/csv",
            )

    global_rate = 100 * len(anom) / len(res)

    with tab_users:
        st.caption(
            f"Taux global d'anomalies : {global_rate:.2f} %. "
            "Un élément est signalé si son taux dépasse 2× le taux global."
        )
        watch_table(res, "user", global_rate, int(min_anom))

    with tab_acc:
        watch_table(res, "gl_account", global_rate, int(min_anom))

    with tab_signals:
        a = aux.loc[anom.index]
        night = (a["entered_hour"] < 6) | (a["entered_hour"] >= 22)
        weekend = a["entered_dow"] >= 5
        late = a["delay_days"] >= 30
        kpi_row([
            dict(label="Saisies de nuit (22h-6h)", value=f"{int(night.sum()):,}", accent="violet"),
            dict(label="Saisies le week-end", value=f"{int(weekend.sum()):,}", accent="violet"),
            dict(label="Délai de saisie ≥ 30 jours", value=f"{int(late.sum()):,}", accent="violet"),
        ])
        flagged = anom[night | weekend | late].sort_values(
            "anomaly_probability", ascending=False
        )
        st.caption("Anomalies présentant au moins un de ces signaux :")
        if flagged.empty:
            st.info("Aucune.")
        else:
            show_table(flagged, max_rows=200)


def watch_table(res, by, global_rate, min_anom):
    stats = group_stats(res, by, top=100000)
    watch = stats[
        (stats["anomalies"] >= min_anom) & (stats["taux_anomalies_%"] > 2 * global_rate)
    ]
    if watch.empty:
        banner("ok", "✅", "Aucun élément ne dépasse les critères de surveillance.")
    else:
        banner("warn", "⚠️", f"<b>{len(watch)} élément(s)</b> à surveiller.")
        st.dataframe(
            watch,
            column_config={
                "taux_anomalies_%": st.column_config.NumberColumn("Taux (%)", format="%.2f"),
                "proba_max": st.column_config.ProgressColumn(
                    "Probabilité max", min_value=0.0, max_value=1.0, format="%.3f"),
            },
        )


# =====================================================================
# Application
# =====================================================================
def main():
    global _kpi_counter
    _kpi_counter = itertools.count()

    st.set_page_config(
        page_title="Accounting Anomaly Detection",
        page_icon="📊",
        layout="wide",
    )
    inject_css()

    bundle = get_bundle()

    sidebar_brand()
    page = st.sidebar.radio("Pages", PAGES, label_visibility="collapsed", key="page")
    sidebar_status()

    if page == PAGES[0]:
        page_accueil(bundle)
    elif page == PAGES[1]:
        page_detection(bundle)
    elif page == PAGES[2]:
        page_anomalies()
    elif page == PAGES[3]:
        page_dashboard()
    elif page == PAGES[4]:
        page_alertes()

# =====================================================================
# Tests automatiques (Étape 15) : python app.py --test [fichier.csv]
# =====================================================================
def run_self_tests(csv_arg=None):
    """Lance les tests (fichiers incorrects, prédictions, pages...). Retourne 0 si tout passe."""
    import warnings

    warnings.filterwarnings("ignore")
    app = sys.modules[__name__]
    HERE = BASE_DIR
    APP_FILE = str(Path(__file__).resolve())
    SAMPLE_SIZE = 20000
    RESULTS = []


    # =====================================================================
    # Petit moteur de tests
    # =====================================================================
    def check(name, fn):
        t0 = time.time()
        try:
            out = fn()
            ok = out is None or out is True
            msg = "" if ok else str(out)
        except AssertionError as e:
            ok, msg = False, str(e) or "assertion échouée"
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"{type(e).__name__}: {e}"
        RESULTS.append((name, ok, msg, time.time() - t0))
        print(("✅" if ok else "❌"), name, ("" if ok else f"\n     → {msg}"))


    def section(title):
        print(f"\n=== {title} ===")


    def find_csv():
        if csv_arg:
            return Path(csv_arg)
        for p in [HERE / "journal_entries_4203.csv",
                  Path("journal_entries_4203.csv"),
                  Path("/content/journal_entries_4203.csv")]:
            if p.exists():
                return p
        return None


    def to_bytes(df, sep=";", encoding="utf-8-sig"):
        return df.to_csv(index=False, sep=sep).encode(encoding)


    # =====================================================================
    # Données de test
    # =====================================================================
    csv_path = find_csv()
    if csv_path is None or not csv_path.exists():
        print("❌ Fichier CSV introuvable. Lancez : python app.py --test chemin/fichier.csv")
        return 1

    print(f"Fichier de test : {csv_path}")
    bundle = joblib.load(app.MODEL_PATH)
    raw_all = pd.read_csv(csv_path, sep=";", encoding="utf-8-sig", low_memory=False)
    raw_all = app.normalize_columns(raw_all)
    sample = raw_all.sample(min(SAMPLE_SIZE, len(raw_all)), random_state=42).sort_index()
    print(f"Lignes : {len(raw_all):,} (échantillon de test : {len(sample):,})")

    res, aux = app.run_detection(sample, bundle)


    # =====================================================================
    # 1. Modèle
    # =====================================================================
    section("1. Modèle")


    def t_bundle():
        for k in ["model", "preprocessor", "threshold", "feature_names"]:
            assert k in bundle, f"clé manquante : {k}"
        assert 0 < float(bundle["threshold"]) < 1


    check("Le bundle contient model / preprocessor / threshold / feature_names", t_bundle)


    # =====================================================================
    # 2. Fichiers incorrects
    # =====================================================================
    section("2. Fichiers incorrects")


    def rejected(raw):
        """Vrai si le fichier est refusé proprement (erreur claire ou colonnes manquantes)."""
        try:
            df, _ = app.parse_csv_bytes(raw)
        except ValueError:
            return True
        return len(app.missing_required_columns(df)) > 0


    check("Fichier vide refusé", lambda: rejected(b""))
    check("Fichier avec seulement des espaces refusé", lambda: rejected(b"   \n  \n"))
    check("Texte quelconque refusé", lambda: rejected(b"bonjour ceci n'est pas un csv"))
    check("Fichier binaire refusé", lambda: rejected(os.urandom(2000)))


    def t_missing_col():
        df = sample.head(50).drop(columns=["user"])
        parsed, _ = app.parse_csv_bytes(to_bytes(df))
        assert app.missing_required_columns(parsed) == ["user"]


    check("Colonne obligatoire manquante détectée", t_missing_col)


    def t_header_only():
        parsed, _ = app.parse_csv_bytes(to_bytes(sample.head(0)))
        assert len(parsed) == 0


    check("Fichier avec en-tête seulement (0 ligne) lu sans erreur", t_header_only)


    def t_comma():
        parsed, sep = app.parse_csv_bytes(to_bytes(sample.head(50), sep=","))
        assert sep == "," and not app.missing_required_columns(parsed)


    check("Séparateur « , » détecté automatiquement", t_comma)


    def t_latin1():
        df = sample.head(50).copy()
        df["text"] = "Écriture à vérifier"
        parsed, _ = app.parse_csv_bytes(to_bytes(df, encoding="latin-1"))
        assert not app.missing_required_columns(parsed)
        assert parsed["text"].iloc[0] == "Écriture à vérifier"


    check("Encodage latin-1 (accents) lu correctement", t_latin1)


    def t_case_spaces():
        df = sample.head(50).rename(columns={"user": " User ", "amount": "AMOUNT"})
        parsed, _ = app.parse_csv_bytes(to_bytes(df))
        assert not app.missing_required_columns(parsed)


    check("Noms de colonnes avec espaces / majuscules acceptés", t_case_spaces)


    # =====================================================================
    # 3. Valeurs manquantes et invalides
    # =====================================================================
    section("3. Valeurs manquantes et invalides")


    def dirty_sample():
        d = sample.head(300).copy().astype(object)
        d.iloc[0:30, d.columns.get_loc("amount")] = np.nan
        d.iloc[30:60, d.columns.get_loc("user")] = np.nan
        d.iloc[60:90, d.columns.get_loc("text")] = np.nan
        d.iloc[90:120, d.columns.get_loc("cd_flag")] = np.nan
        d.iloc[120:150, d.columns.get_loc("document_date")] = np.nan
        d.iloc[150:180, d.columns.get_loc("entered_date")] = "pas une date"
        d.iloc[180:210, d.columns.get_loc("amount")] = "abc"
        d.iloc[210:240, d.columns.get_loc("user")] = "UTILISATEUR_INCONNU"
        d.iloc[240:270, d.columns.get_loc("gl_account")] = 999999999
        d.iloc[270:300, d.columns.get_loc("tax_rate")] = np.nan
        return d


    def t_dirty():
        d = dirty_sample()
        q = app.data_quality_report(d)
        assert q["valeurs manquantes"].sum() > 0 and q["valeurs invalides"].sum() > 0
        r, _ = app.run_detection(d, bundle)
        assert len(r) == len(d)
        assert np.isfinite(r["anomaly_probability"]).all()
        assert r["anomaly_probability"].between(0, 1).all()


    check("Valeurs manquantes, invalides et inconnues : prédiction sans erreur", t_dirty)


    def t_report():
        q = app.data_quality_report(dirty_sample())
        assert list(q["colonne"]) == app.REQUIRED_COLUMNS
        row = q.set_index("colonne")
        assert row.loc["amount", "valeurs manquantes"] == 30
        assert row.loc["amount", "valeurs invalides"] == 30
        assert row.loc["entered_date", "valeurs invalides"] == 30


    check("Rapport de qualité : comptes exacts", t_report)


    def t_one_row():
        r, _ = app.run_detection(sample.head(1), bundle)
        assert len(r) == 1


    check("Fichier d'une seule ligne", t_one_row)


    # =====================================================================
    # 4. Prédictions
    # =====================================================================
    section("4. Prédictions")
    thr = float(bundle["threshold"])


    def t_basic():
        assert len(res) == len(sample)
        assert (res.index == sample.index).all()
        assert res["anomaly_probability"].between(0, 1).all()
        assert ((res["anomaly_probability"] >= thr).astype(int) == res["anomaly_prediction"]).all()


    check("Taille, index, probabilités dans [0,1] et seuil respecté", t_basic)


    def t_direct():
        X = app.prepare_data(sample)
        p = bundle["model"].predict_proba(bundle["preprocessor"].transform(X))[:, 1]
        assert np.allclose(p, res["anomaly_probability"].to_numpy())


    check("Résultats identiques à l'appel direct du modèle", t_direct)


    def t_deterministic():
        r2, _ = app.run_detection(sample, bundle)
        assert np.allclose(r2["anomaly_probability"], res["anomaly_probability"])


    check("Prédictions déterministes (2 exécutions identiques)", t_deterministic)


    def t_shuffle():
        sh = sample.sample(frac=1, random_state=1)
        r2, _ = app.run_detection(sh, bundle)
        assert np.allclose(r2["anomaly_probability"].sort_index(), res["anomaly_probability"].sort_index())


    check("L'ordre des lignes n'influence pas les prédictions", t_shuffle)


    def t_status():
        anom = res["anomaly_prediction"] == 1
        assert (res.loc[anom, "anomaly_status"] == "Anomalie").all()
        assert (res.loc[~anom, "anomaly_status"] == "Normale").all()
        assert (res.loc[~anom, "severity"] == "Normale").all()
        assert res.loc[anom, "severity"].isin(app.SEVERITY_ORDER).all()


    check("Statuts et sévérités cohérents", t_status)


    def t_severity_monotone():
        a = res[res["anomaly_prediction"] == 1]
        lo = a.groupby("severity")["anomaly_probability"].min()
        hi = a.groupby("severity")["anomaly_probability"].max()
        if {"Modérée", "Élevée"} <= set(lo.index):
            assert hi["Modérée"] <= lo["Élevée"]
        if {"Élevée", "Critique"} <= set(lo.index):
            assert hi["Élevée"] <= lo["Critique"]


    check("Sévérités ordonnées selon la probabilité", t_severity_monotone)

    n_anom = int(res["anomaly_prediction"].sum())
    print(f"   ℹ️  {n_anom:,} anomalies sur {len(res):,} lignes ({100 * n_anom / len(res):.2f} %)")
    for label_col in ["is_anomaly", "anomaly", "label", "target", "y", "class"]:
        if label_col in sample.columns and sample[label_col].dropna().isin([0, 1]).all():
            y = sample[label_col].astype(int)
            p = res["anomaly_prediction"]
            tp = int(((p == 1) & (y == 1)).sum())
            print(f"   ℹ️  Colonne « {label_col} » trouvée : "
                  f"précision {tp / max(int(p.sum()), 1):.3f} | rappel {tp / max(int(y.sum()), 1):.3f}")


    # =====================================================================
    # 5. Téléchargement
    # =====================================================================
    section("5. Téléchargement")
    csv_all = app.to_csv_bytes(res)
    csv_anom = app.to_csv_bytes(res[res["anomaly_prediction"] == 1].sort_values(
        "anomaly_probability", ascending=False))


    def t_download_all():
        back = pd.read_csv(io.BytesIO(csv_all), sep=";", encoding="utf-8-sig", low_memory=False)
        assert len(back) == len(res)
        assert list(back.columns) == list(res.columns)
        assert np.allclose(back["anomaly_probability"], res["anomaly_probability"], atol=1e-9)
        assert (back["anomaly_prediction"].to_numpy() == res["anomaly_prediction"].to_numpy()).all()


    check("CSV « tous les résultats » : relecture identique", t_download_all)


    def t_download_anom():
        back = pd.read_csv(io.BytesIO(csv_anom), sep=";", encoding="utf-8-sig", low_memory=False)
        assert len(back) == n_anom
        assert (back["anomaly_prediction"] == 1).all()
        assert back["anomaly_probability"].is_monotonic_decreasing


    check("CSV « anomalies » : uniquement des anomalies, triées", t_download_anom)
    check("Le CSV exporté s'ouvre correctement dans Excel (BOM UTF-8)",
          lambda: csv_all[:3] == b"\xef\xbb\xbf")


    # =====================================================================
    # 6. Pages et fonctionnalités (interface Streamlit simulée)
    # =====================================================================
    section("6. Pages et fonctionnalités")
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as e:  # noqa: BLE001
        AppTest = None
        print(f"⚠️  AppTest indisponible ({e}) : tests d'interface ignorés.")

    if AppTest is not None:
        def new_app(with_results=True):
            at = AppTest.from_file(APP_FILE, default_timeout=180)
            if with_results:
                at.session_state["results"] = res
                at.session_state["aux"] = aux
                at.session_state["filename"] = "test.csv"
                at.session_state["csv_all"] = csv_all
                at.session_state["csv_anom"] = csv_anom
            return at.run()

        def goto(at, page):
            return at.sidebar.radio[0].set_value(page).run()

        def metric(at, label):
            for m in at.metric:
                if m.label == label:
                    return m.value
            raise AssertionError(f"métrique « {label} » introuvable")

        for page in app.PAGES:
            def t_page(page=page):
                at = goto(new_app(True), page)
                assert not at.exception, [e.value for e in at.exception]
            check(f"Page {page} (avec résultats)", t_page)

        for page in app.PAGES[2:]:
            def t_page_empty(page=page):
                at = goto(new_app(False), page)
                assert not at.exception, [e.value for e in at.exception]
                texts = " ".join(m.value for m in at.markdown)
                assert "Aucun résultat disponible" in texts, "message d'information attendu"
            check(f"Page {page} sans résultats : message clair, pas d'erreur", t_page_empty)

        def t_dashboard_numbers():
            at = goto(new_app(True), app.PAGES[3])
            assert not at.exception, [e.value for e in at.exception]
            assert metric(at, "Écritures analysées") == f"{len(res):,}"
            assert metric(at, "Anomalies détectées") == f"{n_anom:,}"
            assert metric(at, "Écritures normales") == f"{len(res) - n_anom:,}"
            n_crit = int((res["severity"] == "Critique").sum())
            assert metric(at, "Anomalies critiques") == f"{n_crit:,}"
            delta = [m.delta for m in at.metric if m.label == "Anomalies détectées"][0]
            assert f"{100 * n_anom / len(res):.2f}" in str(delta), delta
        check("Dashboard : totaux, critiques et pourcentage exacts", t_dashboard_numbers)

        def t_dashboard_period():
            at = goto(new_app(True), app.PAGES[3])
            dates = aux["doc_date"].dropna()
            start = dates.min().date()
            end = dates.sort_values().iloc[len(dates) // 3].date()
            at.date_input[0].set_value((start, end)).run()
            assert not at.exception, [e.value for e in at.exception]
            mask = aux["doc_date"].between(
                pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1))
            assert metric(at, "Écritures analysées") == f"{int(mask.sum()):,}"
            assert metric(at, "Anomalies détectées") == f"{int(res.loc[mask, 'anomaly_prediction'].sum()):,}"
        check("Dashboard : filtre par période", t_dashboard_period)

        def t_filter_user():
            at = goto(new_app(True), app.PAGES[2])
            anom = res[res["anomaly_prediction"] == 1]
            user = anom["user"].astype(str).value_counts().index[0]
            at.multiselect[0].set_value([user]).run()
            assert not at.exception
            expected = int((anom["user"].astype(str) == user).sum())
            assert metric(at, "Après filtres") == f"{expected:,}", metric(at, "Après filtres")
        check("Anomalies : filtre par utilisateur", t_filter_user)

        def t_filter_account():
            at = goto(new_app(True), app.PAGES[2])
            anom = res[res["anomaly_prediction"] == 1]
            acc = anom["gl_account"].astype(str).value_counts().index[0]
            at.multiselect[1].set_value([acc]).run()
            assert not at.exception
            expected = int((anom["gl_account"].astype(str) == acc).sum())
            assert metric(at, "Après filtres") == f"{expected:,}"
        check("Anomalies : filtre par compte comptable", t_filter_account)

        def t_search_text():
            at = goto(new_app(True), app.PAGES[2])
            anom = res[res["anomaly_prediction"] == 1]
            word = str(anom["text"].dropna().astype(str).iloc[0])[:4]
            at.text_input[0].set_value(word).run()
            assert not at.exception
            expected = int(anom["text"].astype(str).str.contains(word, case=False, regex=False).sum())
            assert metric(at, "Après filtres") == f"{expected:,}"
        check("Anomalies : recherche dans le texte", t_search_text)

        def t_filter_date():
            at = goto(new_app(True), app.PAGES[2])
            anom = res[res["anomaly_prediction"] == 1]
            dates = aux.loc[anom.index, "doc_date"].dropna()
            start = dates.min().date()
            end = dates.sort_values().iloc[len(dates) // 2].date()
            at.date_input[0].set_value((start, end)).run()
            assert not at.exception
            d = aux.loc[anom.index, "doc_date"]
            expected = int(d.between(pd.Timestamp(start), pd.Timestamp(end)).sum())
            assert metric(at, "Après filtres") == f"{expected:,}"
        check("Anomalies : filtre par date", t_filter_date)

        def t_sort():
            at = goto(new_app(True), app.PAGES[2])
            for option in at.selectbox[0].options:
                at.selectbox[0].set_value(option).run()
                assert not at.exception, f"{option}: {[e.value for e in at.exception]}"
        check("Anomalies : toutes les options de tri", t_sort)

        def t_detail():
            at = goto(new_app(True), app.PAGES[2])
            assert len(at.selectbox) >= 2, "sélecteur de détail introuvable"
            for i in range(min(3, len(at.selectbox[1].options))):
                at.selectbox[1].select_index(i).run()
                assert not at.exception, [e.value for e in at.exception]
        check("Anomalies : détail d'une écriture suspecte", t_detail)

        def t_alerts():
            at = goto(new_app(True), app.PAGES[4])
            assert not at.exception
            n_crit = int((res["severity"] == "Critique").sum())
            assert metric(at, "🔴 Critique") == f"{n_crit:,}"
            at.slider[0].set_value(float(res.loc[res["anomaly_prediction"] == 1, "anomaly_probability"].min())).run()
            assert not at.exception
        check("Alertes : compteurs et changement de seuil", t_alerts)

        # ---------- parcours complet : import → détection → pages ----------
        def upload_flow(content, name="test.csv"):
            at = goto(new_app(False), app.PAGES[1])
            at.file_uploader[0].upload(name, content, "text/csv").run()
            return at

        try:
            from streamlit.testing.v1.element_tree import FileUploader
            has_upload = hasattr(FileUploader, "upload")
        except Exception:  # noqa: BLE001
            has_upload = False

        if has_upload:
            def t_e2e():
                small = sample.head(2000)
                at = upload_flow(to_bytes(small))
                assert not at.exception and not at.error, [e.value for e in at.error]
                btn = [b for b in at.button if "Lancer" in b.label]
                assert btn, "bouton « Lancer la détection » introuvable"
                btn[0].click().run()
                assert not at.exception and not at.error, [e.value for e in at.error]
                assert metric(at, "Écritures analysées") == f"{len(small):,}"
                expected, _ = app.run_detection(small, bundle)
                assert metric(at, "Anomalies détectées") == f"{int(expected['anomaly_prediction'].sum()):,}"
                assert len(at.get("download_button")) == 2, "2 boutons de téléchargement attendus"
                for page in app.PAGES[2:]:
                    at = goto(at, page)
                    assert not at.exception, f"{page}: {[e.value for e in at.exception]}"
            check("Parcours complet : import CSV → détection → 2 boutons → pages", t_e2e)

            def t_e2e_bad(content, expect):
                def run():
                    at = upload_flow(content)
                    assert not at.exception, [e.value for e in at.exception]
                    assert any(expect in e.value for e in at.error), \
                        f"message d'erreur attendu (« {expect} ») : {[e.value for e in at.error]}"
                return run

            check("Interface : fichier vide → message d'erreur clair", t_e2e_bad(b"", "invalide"))
            check("Interface : colonnes manquantes → message d'erreur clair",
                  t_e2e_bad(to_bytes(sample.head(20).drop(columns=["amount", "user"])), "Colonnes manquantes"))
            check("Interface : texte quelconque → message d'erreur clair",
                  t_e2e_bad(b"abc def ghi", "invalide"))

            def t_e2e_dirty():
                at = upload_flow(to_bytes(dirty_sample()))
                assert not at.exception
                assert any("manquante" in w.value for w in at.warning), "avertissement qualité attendu"
                [b for b in at.button if "Lancer" in b.label][0].click().run()
                assert not at.exception and not at.error, [e.value for e in at.error]
            check("Interface : fichier avec valeurs manquantes → avertissement + détection", t_e2e_dirty)
        else:
            print("⚠️  Cette version de Streamlit ne simule pas l'upload : parcours complet ignoré.")


    # =====================================================================
    # Résumé
    # =====================================================================
    section("Résumé")
    ok = sum(1 for r in RESULTS if r[1])
    print(f"{ok}/{len(RESULTS)} tests réussis")
    for name, passed, msg, _ in RESULTS:
        if not passed:
            print(f"  ❌ {name}\n       {msg}")
    return 0 if ok == len(RESULTS) else 1



# =====================================================================
# Point d'entrée
# =====================================================================
def _running_in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _running_in_streamlit():
        main()
    elif "--test" in sys.argv:
        pos = sys.argv.index("--test")
        sys.exit(run_self_tests(sys.argv[pos + 1] if len(sys.argv) > pos + 1 else None))
    else:
        print("Cette application se lance avec :  streamlit run app.py")
        print("Tests automatiques                :  python app.py --test [fichier.csv]")

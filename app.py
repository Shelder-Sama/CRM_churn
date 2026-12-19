"""Tableau de bord Streamlit : pilotage du churn et de la rétention abonnés télécoms.

Lit les scores produits par `src/pipeline.py` (data/scored_customers.csv).
L'habillage est défini dans `.streamlit/config.toml` et `assets/style.css`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "scored_customers.csv"
MODEL_CARD_PATH = ROOT / "data" / "model_metrics.json"
CSS_PATH = ROOT / "assets" / "style.css"

st.set_page_config(
    page_title="Pilotage du churn · Rétention abonnés",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Charte graphique
# ---------------------------------------------------------------------------
# Inspirée de Campus Pro Ayiti : fond bleu nuit, sarcelle et corail, police Garamond.
TEAL = "#2EC4B6"
TEAL_DIM = "#24505A"
CORAL = "#EE7A55"
INK = "#E8ECEF"
MUTED = "#8FA0AE"
GRID = "#1D3242"
LINE = "#2A4152"
PANEL = "#132532"
FONT = '"EB Garamond", Garamond, Georgia, serif'

RISK_ORDER = ["Élevé", "Moyen", "Faible"]
RISK_COLORS = {"Élevé": CORAL, "Moyen": "#E9B44C", "Faible": "#5B7083"}

CONTRACT_LABELS = {"Month-to-month": "Mensuel", "One year": "1 an", "Two year": "2 ans"}
CONTRACT_ORDER = ["Mensuel", "1 an", "2 ans"]
CONTRACT_COLORS = {"Mensuel": TEAL, "1 an": "#1B7F78", "2 ans": "#4E6B7A"}

TENURE_BINS = [-1, 6, 12, 24, 48, 1000]
TENURE_LABELS = ["0–6 mois", "7–12 mois", "13–24 mois", "25–48 mois", "49 mois et +"]
BILL_BINS = [0, 35, 70, 90, 1000]
BILL_LABELS = ["< 35 $", "35–70 $", "70–90 $", "≥ 90 $"]

PLOTLY_CONFIG = {"displayModeBar": False}

st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Données et utilitaires
# ---------------------------------------------------------------------------
def suggest_retention_action(row: pd.Series) -> str:
    """Règles métier indicatives pour proposer une action de rétention."""
    if row.get("Contract") == "Month-to-month" and row.get("tenure", 99) <= 6:
        return "Offre contrat 12 mois + geste de bienvenue"
    if row.get("Contract") == "Month-to-month" and row.get("MonthlyCharges", 0) >= 75:
        return "Remise fidélité ciblée contre engagement 12 mois"
    if row.get("Active_Services_Count", 0) <= 1:
        return "Appel conseil options / support technique"
    return "Suivi proactif satisfaction & revue forfait"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Churn_Pct"] = (df["Churn_Probability"] * 100).round(1)
    df["Contrat"] = df["Contract"].map(CONTRACT_LABELS).fillna(df["Contract"])
    df["Action_Recommandee"] = df.apply(suggest_retention_action, axis=1)
    df["Tranche_Anciennete"] = pd.cut(df["tenure"], TENURE_BINS, labels=TENURE_LABELS)
    df["Tranche_Facture"] = pd.cut(df["MonthlyCharges"], BILL_BINS, labels=BILL_LABELS, right=False)
    return df


FEATURE_LABELS = {
    "Is_Month_To_Month": "Contrat mensuel (indicateur)",
    "Active_Services_Count": "Nombre de services actifs",
    "Price_Trend_Ratio": "Évolution de la facture",
    "Avg_Monthly_Computed": "Facture moyenne historique",
    "MonthlyCharges": "Facture mensuelle",
    "TotalCharges": "Montant total facturé",
    "tenure": "Ancienneté",
    "SeniorCitizen": "Senior",
}


def feature_label(name: str) -> str:
    """Nom lisible d'une variable du modèle (les variables encodées gardent « colonne = modalité »)."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    col, sep, level = name.partition("_")
    return f"{col} = {level}" if sep else name


@st.cache_data
def load_model_card(path: Path) -> dict | None:
    """Résumé du modèle écrit par src/pipeline.py (absent : l'onglet l'indique)."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def fr(val: float, decimals: int = 0) -> str:
    """Nombre au format français : espace fine pour les milliers, virgule décimale."""
    return f"{val:,.{decimals}f}".replace(",", " ").replace(".", ",")


def pct(val: float) -> str:
    """Pourcentage lisible : 1 décimale sous 10 %, « moins de 0,1 » pour les toutes petites parts."""
    if 0 < val < 0.1:
        return "moins de 0,1"
    return fr(val, 1 if val < 10 else 0)


def abonnes(n: int) -> str:
    return f"{fr(n)} abonné" + ("s" if n > 1 else "")


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=4, r=12, t=8, b=8),
        font=dict(family=FONT, size=14, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        separators=", ",
        hoverlabel=dict(bgcolor=PANEL, bordercolor=LINE, font=dict(family=FONT, size=14, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE, tickfont=dict(color=MUTED), title_font=dict(size=13, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), title_font=dict(size=13, color=MUTED))
    return fig


def show(fig: go.Figure) -> None:
    # theme=None : la mise en forme de style_fig n'est pas écrasée par le thème Streamlit.
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def card_header(title: str, sub: str = "") -> None:
    html = f'<div class="card-title">{title}</div>'
    if sub:
        html += f'<div class="card-sub">{sub}</div>'
    st.markdown(html, unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str, accent: bool = False) -> str:
    cls = "kpi-value accent" if accent else "kpi-value"
    return (
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="{cls}">{value}</div><div class="kpi-sub">{sub}</div></div>'
    )


if not DATA_PATH.exists():
    st.error(f"Fichier introuvable : `{DATA_PATH}`. Lance d'abord `python src/pipeline.py`.")
    st.stop()

df = load_data(DATA_PATH)
model_card = load_model_card(MODEL_CARD_PATH)

# Repères sur la base complète
base_n = len(df)
base_risk = df["Churn_Probability"].mean() * 100
base_bill = df["MonthlyCharges"].mean()
base_exposed = df["Expected_Monthly_Revenue_At_Risk"].sum()

# ---------------------------------------------------------------------------
# Barre latérale : filtres
# ---------------------------------------------------------------------------
SEGMENTS = sorted(df["Segment_Client"].dropna().unique().tolist())
CONTRACTS = [c for c in CONTRACT_ORDER if c in set(df["Contrat"])]
RISKS = [r for r in RISK_ORDER if r in set(df["Risk_Level"])]
# Listes déroulantes à choix unique : chaque option correspond à une liste de valeurs.
SEGMENT_CHOICES = {"Tous les segments": SEGMENTS, **{seg: [seg] for seg in SEGMENTS}}
CONTRACT_CHOICES = {"Tous les contrats": CONTRACTS, **{c: [c] for c in CONTRACTS}}
RISK_CHOICES = {
    "Élevé et moyen": [r for r in ("Élevé", "Moyen") if r in RISKS],
    **{r: [r] for r in RISKS},
    "Tous les niveaux": RISKS,
}
DEFAULTS = {
    "f_segment": "Tous les segments",
    "f_contract": "Tous les contrats",
    "f_risk": "Élevé et moyen",
    "f_threshold": 50,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)


def reset_filters() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = value


with st.sidebar:
    st.markdown(
        '<div class="brand"><span class="brand-mark">CR</span>'
        '<span class="brand-name">Churn &amp; Rétention</span></div>'
        '<div class="nav-label">Filtres</div>',
        unsafe_allow_html=True,
    )

    segment_choice = st.selectbox("Segment client", list(SEGMENT_CHOICES), key="f_segment")
    contract_choice = st.selectbox("Type de contrat", list(CONTRACT_CHOICES), key="f_contract")
    risk_choice = st.selectbox("Niveau de risque", list(RISK_CHOICES), key="f_risk")
    threshold = st.slider(
        "Probabilité de churn minimale",
        min_value=10,
        max_value=90,
        step=5,
        format="%d %%",
        key="f_threshold",
        help="Seuls les abonnés dont la probabilité de départ atteint ce seuil sont ciblés.",
    ) / 100

    st.button("Réinitialiser", on_click=reset_filters, icon=":material/restart_alt:", width="stretch")

    st.markdown('<div class="nav-label">Modèle</div>', unsafe_allow_html=True)
    card_metrics = (model_card or {}).get("metrics", {})
    model_scores = (
        f"ROC-AUC <b>{fr(card_metrics['roc_auc'], 3)}</b> · PR-AUC <b>{fr(card_metrics['pr_auc'], 3)}</b><br>"
        if {"roc_auc", "pr_auc"} <= card_metrics.keys()
        else ""
    )
    st.markdown(
        f"""
        <div class="model-box">
            <b>Modèle XGBoost</b> · jeu de test<br>
            {model_scores}
            Base : <b>{fr(base_n)}</b> abonnés · churn observé <b>{fr((df["Churn"] == "Yes").mean() * 100, 1)} %</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

filtered = df[
    df["Segment_Client"].isin(SEGMENT_CHOICES[segment_choice])
    & df["Contrat"].isin(CONTRACT_CHOICES[contract_choice])
    & df["Risk_Level"].isin(RISK_CHOICES[risk_choice])
    & (df["Churn_Probability"] >= threshold)
].copy()

# ---------------------------------------------------------------------------
# En-tête et indicateurs
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="header">
        <div>
            <div class="page-title">Des abonnés à risque.<br><em>Des actions</em> pour les retenir.</div>
            <div class="page-sub">Qui risque de partir, ce que cela représente, et quelle action mener en priorité.</div>
        </div>
        <div class="meta">
            <span class="chip">Seuil <b>{fr(threshold * 100)} %</b></span>
            <span class="chip">Montants <b>mensuels, en $</b></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

n = len(filtered)
exposed = filtered["Expected_Monthly_Revenue_At_Risk"].sum()
risk = filtered["Churn_Probability"].mean() * 100 if n else 0.0
bill = filtered["MonthlyCharges"].mean() if n else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    kpi("Abonnés ciblés", fr(n), f"<b>{pct(n / base_n * 100)} %</b> de la base ({fr(base_n)})"),
    unsafe_allow_html=True,
)
k2.markdown(
    kpi(
        "Revenu exposé",
        f"{fr(exposed)} $",
        f"<b>{pct(exposed / base_exposed * 100 if base_exposed else 0)} %</b> du total exposé",
        accent=True,
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    kpi("Risque moyen", f"{fr(risk, 1)} %", f"Base complète : <b>{fr(base_risk, 1)} %</b>"),
    unsafe_allow_html=True,
)
k4.markdown(
    kpi("Facture moyenne", f"{fr(bill, 2)} $", f"Base complète : <b>{fr(base_bill, 2)} $</b>"),
    unsafe_allow_html=True,
)

if n == 0:
    st.write("")
    st.info(
        "Aucun abonné ne correspond à ces filtres. Baisse le seuil ou élargis la sélection dans le panneau de gauche.",
        icon=":material/filter_alt_off:",
    )
    st.stop()

# Synthèse automatique
seg_df = (
    filtered.groupby("Segment_Client", as_index=False)
    .agg(
        Revenu=("Expected_Monthly_Revenue_At_Risk", "sum"),
        Abonnes=("customerID", "count"),
        Risque=("Churn_Probability", "mean"),
    )
    .sort_values("Revenu")
)
seg_df["Part"] = seg_df["Revenu"] / exposed if exposed else 0.0
top_seg = seg_df.iloc[-1]

actions = (
    filtered.groupby("Action_Recommandee", as_index=False)
    .agg(
        Abonnes=("customerID", "count"),
        Revenu=("Expected_Monthly_Revenue_At_Risk", "sum"),
        Risque=("Churn_Probability", "mean"),
        Facture=("MonthlyCharges", "mean"),
    )
    .sort_values("Revenu", ascending=False)
)
actions["Part"] = actions["Revenu"] / exposed if exposed else 0.0
top_action = actions.iloc[0]
# Chaque phrase n'est affichée que si elle apporte une information (pas d'évidence
# du type « 100 % du revenu » quand un seul segment est sélectionné).
points = []
if n < 30:
    points.append(f"Sélection réduite ({abonnes(n)}) : chiffres à lire comme indicatifs.")
if len(seg_df) > 1:
    points.append(
        f"Le segment <b>{top_seg['Segment_Client']}</b> concentre <b>{pct(top_seg['Part'] * 100)} %</b> du revenu exposé."
    )
else:
    points.append(
        ("Cet abonné représente" if n == 1 else f"Ces {abonnes(n)} représentent") + " <b>"
        + f"{pct(exposed / base_exposed * 100 if base_exposed else 0)} %</b> "
        f"du revenu exposé de toute la base."
    )
if filtered["Contrat"].nunique() > 1:
    share_monthly = (filtered["Contrat"] == "Mensuel").mean() * 100
    points.append(f"<b>{pct(share_monthly)} %</b> des abonnés ciblés sont en contrat mensuel.")
if len(actions) > 1:
    points.append(
        f"Action prioritaire (plus gros revenu exposé) : <b>{top_action['Action_Recommandee']}</b> "
        f"({abonnes(int(top_action['Abonnes']))}, {fr(top_action['Revenu'])} $ exposés par mois, "
        f"{pct(top_action['Part'] * 100)} % de la sélection)."
    )
else:
    points.append(f"Action suggérée pour toute la sélection : <b>{top_action['Action_Recommandee']}</b>.")

st.markdown(
    f'<div class="insight"><span class="insight-tag">À retenir</span>{" ".join(points)}</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["Vue direction", "Segments & contrats", "Fiches clients & actions", "Modèle & MLOps"]
)

# ---------------------------------------------------------------------------
# Onglet 1 : vue direction
# ---------------------------------------------------------------------------
with tab1:
    c_left, c_right = st.columns([1.1, 1], gap="medium")

    with c_left, st.container(border=True):
        card_header("Revenu mensuel exposé par segment", "Où se concentre l'enjeu financier")
        fig = px.bar(
            seg_df,
            x="Revenu",
            y="Segment_Client",
            orientation="h",
            text=[f"{fr(r)} $  ·  {fr(p * 100)} %" for r, p in zip(seg_df["Revenu"], seg_df["Part"])],
            custom_data=["Abonnes", "Risque"],
        )
        fig.update_traces(
            marker_color=[TEAL if s == top_seg["Segment_Client"] else TEAL_DIM for s in seg_df["Segment_Client"]],
            textposition="outside",
            textfont=dict(size=13, color=INK),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Revenu exposé : %{x:,.0f} $"
            "<br>Abonnés : %{customdata[0]:,}<br>Risque moyen : %{customdata[1]:.1%}<extra></extra>",
        )
        style_fig(fig)
        fig.update_layout(margin=dict(r=120), bargap=0.35)
        fig.update_xaxes(title_text="", showticklabels=False, showgrid=False, showline=False)
        fig.update_yaxes(title_text="", showgrid=False, ticklabelstandoff=10)
        show(fig)

    with c_right, st.container(border=True):
        card_header("Distribution du risque par contrat", "Nombre d'abonnés par tranche de 5 points de probabilité")
        # Tranches calculées ici (et non par Plotly) pour un rendu identique d'une version à l'autre
        bins = filtered.assign(Tranche=(filtered["Churn_Pct"].clip(upper=99.9) // 5) * 5)
        hist = bins.groupby(["Tranche", "Contrat"], as_index=False).size()
        hist["Libelle"] = hist["Tranche"].map(lambda t: f"{t:.0f}–{t + 5:.0f} %")
        fig = px.bar(
            hist,
            x=hist["Tranche"] + 2.5,
            y="size",
            color="Contrat",
            category_orders={"Contrat": CONTRACT_ORDER},
            color_discrete_map=CONTRACT_COLORS,
            custom_data=["Libelle"],
        )
        fig.update_traces(
            width=4.7,
            marker_line_width=0,
            hovertemplate="%{fullData.name} · %{customdata[0]} : %{y} abonnés<extra></extra>",
        )
        style_fig(fig)
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title_text="Probabilité de churn", ticksuffix=" %")
        fig.update_yaxes(title_text="Abonnés")
        show(fig)

    with st.container(border=True):
        card_header("Plan d'action rétention", "Actions suggérées, classées par revenu mensuel exposé")
        st.dataframe(
            actions[["Action_Recommandee", "Abonnes", "Revenu", "Part", "Risque"]].round({"Part": 2, "Risque": 2}),
            width="stretch",
            hide_index=True,
            column_config={
                "Action_Recommandee": st.column_config.TextColumn("Action", width="large"),
                "Abonnes": st.column_config.NumberColumn("Abonnés", format="localized"),
                "Revenu": st.column_config.NumberColumn("Revenu exposé", format="dollar"),
                "Part": st.column_config.ProgressColumn("Part du revenu exposé", format="percent", min_value=0, max_value=1),
                "Risque": st.column_config.NumberColumn("Risque moyen", format="percent"),
            },
        )

# ---------------------------------------------------------------------------
# Onglet 2 : segments & contrats
# ---------------------------------------------------------------------------
with tab2:
    col_a, col_b = st.columns([1.15, 1], gap="medium")

    with col_a, st.container(border=True):
        card_header("Revenu exposé par ancienneté et facture", "Montant mensuel exposé et nombre d'abonnés par case")
        grid = (
            filtered.groupby(["Tranche_Facture", "Tranche_Anciennete"], observed=False)
            .agg(Revenu=("Expected_Monthly_Revenue_At_Risk", "sum"), Abonnes=("customerID", "count"))
            .reset_index()
        )
        z = grid.pivot(index="Tranche_Facture", columns="Tranche_Anciennete", values="Revenu").reindex(
            index=BILL_LABELS[::-1], columns=TENURE_LABELS
        )
        cnt = grid.pivot(index="Tranche_Facture", columns="Tranche_Anciennete", values="Abonnes").reindex(
            index=BILL_LABELS[::-1], columns=TENURE_LABELS
        )
        text = [
            [f"{fr(v)} $<br><span style='font-size:11px'>{int(c)} ab.</span>" if c else "" for v, c in zip(zr, cr)]
            for zr, cr in zip(z.values, cnt.values)
        ]
        zmax = float(z.values.max()) or 1.0
        fig = go.Figure(
            go.Heatmap(
                z=z.values,
                x=TENURE_LABELS,
                y=z.index.tolist(),
                text=text,
                texttemplate="%{text}",
                customdata=cnt.values,
                colorscale=[[0, PANEL], [0.3, "#5A3B3A"], [0.65, "#B65E46"], [1, CORAL]],
                zmin=0,
                zmax=zmax,
                xgap=3,
                ygap=3,
                showscale=False,
                hovertemplate="Ancienneté %{x} · facture %{y}<br>Revenu exposé : %{z:,.0f} $"
                "<br>Abonnés : %{customdata}<extra></extra>",
            )
        )
        style_fig(fig, height=400)
        fig.update_traces(textfont=dict(size=13, color=INK))
        fig.update_xaxes(title_text="Ancienneté", showgrid=False, side="bottom")
        fig.update_yaxes(title_text="Facture mensuelle", showgrid=False)
        show(fig)

    with col_b, st.container(border=True):
        card_header("Mix des contrats par segment", "Abonnés ciblés par type d'engagement")
        mix = filtered.groupby(["Segment_Client", "Contrat"], as_index=False).size()
        seg_order = mix.groupby("Segment_Client")["size"].sum().sort_values(ascending=False).index.tolist()
        fig = px.bar(
            mix,
            x="size",
            y="Segment_Client",
            color="Contrat",
            orientation="h",
            category_orders={"Contrat": CONTRACT_ORDER, "Segment_Client": seg_order},
            color_discrete_map=CONTRACT_COLORS,
        )
        fig.update_traces(hovertemplate="%{y} · %{fullData.name} : %{x:,} abonnés<extra></extra>")
        style_fig(fig, height=400)
        fig.update_layout(bargap=0.4)
        fig.update_xaxes(title_text="Abonnés ciblés")
        fig.update_yaxes(title_text="", showgrid=False, ticklabelstandoff=10)
        show(fig)

    with st.container(border=True):
        card_header("Synthèse par segment", "Classée par revenu mensuel exposé")
        summary = (
            filtered.groupby("Segment_Client", as_index=False)
            .agg(
                Abonnes=("customerID", "count"),
                Anciennete=("tenure", "mean"),
                Facture=("MonthlyCharges", "mean"),
                Risque=("Churn_Probability", "mean"),
                Revenu=("Expected_Monthly_Revenue_At_Risk", "sum"),
            )
            .sort_values("Revenu", ascending=False)
        )
        summary["Anciennete"] = summary["Anciennete"].round().astype(int)
        summary["Risque"] = summary["Risque"].round(2)
        st.dataframe(
            summary,
            width="stretch",
            hide_index=True,
            column_config={
                "Segment_Client": st.column_config.TextColumn("Segment", width="medium"),
                "Abonnes": st.column_config.NumberColumn("Abonnés", format="localized"),
                "Anciennete": st.column_config.NumberColumn("Ancienneté moyenne", format="%d mois"),
                "Facture": st.column_config.NumberColumn("Facture moyenne", format="dollar"),
                "Risque": st.column_config.ProgressColumn("Risque moyen", format="percent", min_value=0, max_value=1),
                "Revenu": st.column_config.NumberColumn("Revenu exposé", format="dollar"),
            },
        )

# ---------------------------------------------------------------------------
# Onglet 3 : fiches clients & actions
# ---------------------------------------------------------------------------
with tab3:
    ranked = filtered.sort_values("Expected_Monthly_Revenue_At_Risk", ascending=False).reset_index(drop=True)
    labels = {
        r.customerID: f"{r.customerID}  ·  risque {fr(r.Churn_Pct, 1)} %  ·  {fr(r.Expected_Monthly_Revenue_At_Risk, 2)} $ exposés"
        for r in ranked.itertuples()
    }

    with st.container(border=True):
        card_header("Fiche abonné", "Abonnés classés par revenu mensuel exposé décroissant")
        chosen_id = st.selectbox(
            "Abonné", options=ranked["customerID"].tolist(), format_func=labels.get, label_visibility="collapsed"
        )
        row = ranked[ranked["customerID"] == chosen_id].iloc[0]

        d1, d2, d3, d4 = st.columns(4)
        d1.markdown(kpi("Risque de churn", f"{fr(row['Churn_Pct'], 1)} %", f"Base : {fr(base_risk, 1)} %"), unsafe_allow_html=True)
        d2.markdown(
            kpi("Revenu exposé", f"{fr(row['Expected_Monthly_Revenue_At_Risk'], 2)} $", "Par mois · facture × risque", accent=True),
            unsafe_allow_html=True,
        )
        d3.markdown(kpi("Facture", f"{fr(row['MonthlyCharges'], 2)} $", f"Base : {fr(base_bill, 2)} $"), unsafe_allow_html=True)
        d4.markdown(
            kpi("Ancienneté", f"{int(row['tenure'])} mois", f"{int(row['Active_Services_Count'])} service(s) actif(s)"),
            unsafe_allow_html=True,
        )

        badge_color = RISK_COLORS.get(row["Risk_Level"], MUTED)
        factors = [f.strip() for f in str(row["Key_Churn_Factors"]).split("|") if f.strip()]
        st.markdown(
            f'<div style="margin:14px 0 10px 0"><span class="badge" style="background:{badge_color}">'
            f'Risque {row["Risk_Level"].lower()}</span><span class="client-meta">{row["Segment_Client"]} · '
            f'contrat {row["Contrat"].lower()} · internet : {row["InternetService"]}</span></div>',
            unsafe_allow_html=True,
        )
        f_col, a_col = st.columns([1.2, 1], gap="medium")
        with f_col:
            st.markdown('<div class="section-label">Facteurs de risque observés</div>', unsafe_allow_html=True)
            st.markdown("".join(f'<span class="factor">{f}</span>' for f in factors) or "—", unsafe_allow_html=True)
        with a_col:
            st.markdown('<div class="section-label">Action de rétention suggérée</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="action">{row["Action_Recommandee"]}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        table = ranked[
            [
                "customerID",
                "Segment_Client",
                "Contrat",
                "tenure",
                "MonthlyCharges",
                "Churn_Probability",
                "Risk_Level",
                "Expected_Monthly_Revenue_At_Risk",
                "Action_Recommandee",
                "Key_Churn_Factors",
            ]
        ]
        h_col, b_col = st.columns([3, 1], vertical_alignment="center")
        with h_col:
            card_header("Liste prioritaire", f"{fr(n)} abonnés · prête pour une campagne CRM")
        with b_col:
            export = table.rename(
                columns={
                    "customerID": "client",
                    "Segment_Client": "segment",
                    "Contrat": "contrat",
                    "tenure": "anciennete_mois",
                    "MonthlyCharges": "facture_mensuelle",
                    "Churn_Probability": "probabilite_churn",
                    "Risk_Level": "niveau_risque",
                    "Expected_Monthly_Revenue_At_Risk": "revenu_mensuel_expose",
                    "Action_Recommandee": "action_suggeree",
                    "Key_Churn_Factors": "facteurs",
                }
            )
            st.download_button(
                "Exporter la liste (CSV)",
                type="primary",
                data=export.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                file_name="abonnes_prioritaires_churn.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        st.dataframe(
            table.round({"Churn_Probability": 2}),
            width="stretch",
            hide_index=True,
            height=420,
            column_config={
                "customerID": st.column_config.TextColumn("Client"),
                "Segment_Client": st.column_config.TextColumn("Segment"),
                "Contrat": st.column_config.TextColumn("Contrat"),
                "tenure": st.column_config.NumberColumn("Ancienneté", format="%d mois"),
                "MonthlyCharges": st.column_config.NumberColumn("Facture", format="dollar"),
                "Churn_Probability": st.column_config.ProgressColumn("Risque", format="percent", min_value=0, max_value=1),
                "Risk_Level": st.column_config.TextColumn("Niveau"),
                "Expected_Monthly_Revenue_At_Risk": st.column_config.NumberColumn("Revenu exposé", format="dollar"),
                "Action_Recommandee": st.column_config.TextColumn("Action suggérée", width="medium"),
                "Key_Churn_Factors": st.column_config.TextColumn("Facteurs", width="large"),
            },
        )

# ---------------------------------------------------------------------------
# Onglet 4 : performances du modèle et chaîne MLOps
# ---------------------------------------------------------------------------
with tab4:
    card = model_card
    if card is None:
        st.info("Résumé du modèle indisponible : lance `python src/pipeline.py` pour le générer.")
    else:
        m = card.get("metrics", {})
        p = card.get("params", {})

        def metric_txt(key: str, decimals: int = 3) -> str:
            return fr(m[key], decimals) if key in m else "–"

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            kpi("ROC-AUC", metric_txt("roc_auc"), "Capacité à classer un partant devant un fidèle", accent=True),
            unsafe_allow_html=True,
        )
        c2.markdown(
            kpi("PR-AUC", metric_txt("pr_auc"), f"Taux de départ de référence : <b>{fr(p.get('churn_rate_train', 0) * 100, 1)} %</b>"),
            unsafe_allow_html=True,
        )
        c3.markdown(
            kpi(
                "Départs captés",
                f"{fr(m.get('recall_top20pct', 0) * 100)} %",
                "en ciblant les <b>20 %</b> d'abonnés les plus risqués",
            ),
            unsafe_allow_html=True,
        )
        c4.markdown(
            kpi("Score de Brier", metric_txt("brier_score"), f"ROC-AUC entraînement : <b>{metric_txt('roc_auc_train')}</b>"),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Mesures sur le jeu de test ({fr(p.get('n_test', 0))} abonnés, {fr(p.get('test_size', 0) * 100)} % de la base), "
            f"modèle entraîné le {card.get('trained_at', '?')[:10]}."
        )

        left, right = st.columns([3, 2], gap="large")
        with left:
            card_header("Variables les plus influentes", "Importance des variables dans le modèle XGBoost (top 10)")
            imp = pd.DataFrame(card.get("top_features", []))
            if not imp.empty:
                imp["feature"] = imp["feature"].map(feature_label)
                imp = imp.sort_values("importance")
                fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[TEAL])
                fig.update_traces(hovertemplate="%{y} : %{x:.3f}<extra></extra>")
                fig.update_layout(xaxis_title="Importance", yaxis_title="")
                show(style_fig(fig, height=380))
        with right:
            card_header("Hyperparamètres", "XGBoost, avec rééquilibrage des classes")
            params_view = pd.DataFrame(
                [
                    ("Nombre d'arbres", p.get("xgb_n_estimators")),
                    ("Profondeur maximale", p.get("xgb_max_depth")),
                    ("Taux d'apprentissage", p.get("xgb_learning_rate")),
                    ("Sous-échantillonnage", p.get("xgb_subsample")),
                    ("Variables par arbre", p.get("xgb_colsample_bytree")),
                    ("Poids de la classe « départ »", p.get("xgb_scale_pos_weight")),
                    ("Segments K-Means", p.get("kmeans_n_clusters")),
                ],
                columns=["Paramètre", "Valeur"],
            )
            params_view["Valeur"] = params_view["Valeur"].map(
                lambda v: "–" if v is None else fr(v) if float(v).is_integer() else fr(v, 2 if v >= 1 else 3).rstrip("0")
            )
            st.dataframe(params_view, hide_index=True, width="stretch")

        card_header("Chaîne MLOps", "Du code à la démo en ligne")
        st.markdown(
            """
            - **Suivi des expériences (MLflow)** : chaque entraînement enregistre paramètres, métriques,
              jeu de données et modèle versionné (`python src/pipeline.py --mlflow`).
            - **Intégration continue (GitHub Actions)** : à chaque push, tests automatiques du pipeline et
              de l'application, entraînement tracé avec MLflow et construction de l'image Docker.
            - **Déploiement continu** : sur la branche principale, l'image Docker est publiée sur GitHub
              Container Registry et Streamlit Community Cloud redéploie la démo.
            - **Conteneurisation (Docker)** : `docker run -p 8501:8501 ghcr.io/shelder-sama/crm_churn`.
            """
        )

# ---------------------------------------------------------------------------
# Pied de page
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="footer">
        <b>Source :</b> jeu de données public <i>Telco Customer Churn</i> (IBM, 7 043 abonnés, montants mensuels en dollars US).
        <b>Méthode :</b> segmentation K-Means et probabilités de départ XGBoost calculées par <code>src/pipeline.py</code> ;
        revenu mensuel exposé = facture mensuelle × probabilité de départ.
        Le modèle est entraîné avec rééquilibrage des classes : ses probabilités, non calibrées, surestiment le taux de
        départ réel (moyenne {fr(base_risk, 1)} % contre {fr((df["Churn"] == "Yes").mean() * 100, 1)} % observés) et se lisent comme un score de priorité.
        Les actions proposées sont des règles métier indicatives, à valider par les équipes CRM.
    </div>
    """,
    unsafe_allow_html=True,
)

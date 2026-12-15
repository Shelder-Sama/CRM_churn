"""Tableau de bord Streamlit : pilotage du churn et de la rétention abonnés télécoms.

Lit les scores produits par `src/pipeline.py` (data/scored_customers.csv).
L'habillage est défini dans `.streamlit/config.toml` et `assets/style.css`.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "scored_customers.csv"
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
PRIMARY = "#3B5BDB"
PRIMARY_LIGHT = "#C5D0F5"
INK = "#1F2937"
MUTED = "#6B7280"
GRID = "#EEF1F6"
FONT = '"Source Sans", "Source Sans Pro", sans-serif'

RISK_ORDER = ["Élevé", "Moyen", "Faible"]
RISK_COLORS = {"Élevé": "#E8590C", "Moyen": "#F59F00", "Faible": "#A5B4C8"}

CONTRACT_LABELS = {"Month-to-month": "Mensuel", "One year": "1 an", "Two year": "2 ans"}
CONTRACT_ORDER = ["Mensuel", "1 an", "2 ans"]
CONTRACT_COLORS = {"Mensuel": "#3B5BDB", "1 an": "#748FFC", "2 ans": "#BAC8FF"}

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


def fr(val: float, decimals: int = 0) -> str:
    """Nombre au format français : espace fine pour les milliers, virgule décimale."""
    return f"{val:,.{decimals}f}".replace(",", " ").replace(".", ",")


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=4, r=12, t=8, b=8),
        font=dict(family=FONT, size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        separators=", ",
        hoverlabel=dict(bgcolor="white", bordercolor="#D5DAE3", font=dict(family=FONT, size=13, color=INK)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#D5DAE3", title_font=dict(size=12, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font=dict(size=12, color=MUTED))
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
DEFAULTS = {
    "f_segments": SEGMENTS,
    "f_contracts": CONTRACTS,
    "f_risks": [r for r in ("Élevé", "Moyen") if r in RISKS],
    "f_threshold": 50,
}
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, list(value) if isinstance(value, list) else value)


def reset_filters() -> None:
    for key, value in DEFAULTS.items():
        st.session_state[key] = list(value) if isinstance(value, list) else value


with st.sidebar:
    st.markdown('<div class="sidebar-title">Paramètres de pilotage</div>', unsafe_allow_html=True)
    st.caption("Filtre le portefeuille et règle le seuil de déclenchement d'une action de rétention.")

    selected_segments = st.pills("Segments clients", SEGMENTS, selection_mode="multi", key="f_segments")
    selected_contracts = st.pills("Type de contrat", CONTRACTS, selection_mode="multi", key="f_contracts")
    selected_risks = st.pills("Niveau de risque", RISKS, selection_mode="multi", key="f_risks")
    threshold = st.slider(
        "Probabilité de churn minimale",
        min_value=10,
        max_value=90,
        step=5,
        format="%d %%",
        key="f_threshold",
        help="Seuls les abonnés dont la probabilité de départ atteint ce seuil sont ciblés.",
    ) / 100

    st.button("Réinitialiser les filtres", on_click=reset_filters, icon=":material/restart_alt:", width="stretch")

    st.write("")
    st.markdown(
        f"""
        <div class="model-box">
            <b>Modèle XGBoost</b> · jeu de test<br>
            ROC-AUC <b>0,844</b> · PR-AUC <b>0,663</b><br>
            Base : <b>{fr(base_n)}</b> abonnés · churn observé <b>{fr((df["Churn"] == "Yes").mean() * 100, 1)} %</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

filtered = df[
    df["Segment_Client"].isin(selected_segments or [])
    & df["Contrat"].isin(selected_contracts or [])
    & df["Risk_Level"].isin(selected_risks or [])
    & (df["Churn_Probability"] >= threshold)
].copy()

# ---------------------------------------------------------------------------
# En-tête et indicateurs
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="header">
        <div>
            <div class="eyebrow">CRM · Rétention abonnés télécoms</div>
            <div class="page-title">Pilotage du churn</div>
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
    kpi("Abonnés ciblés", fr(n), f"<b>{fr(n / base_n * 100, 1)} %</b> de la base ({fr(base_n)})"),
    unsafe_allow_html=True,
)
k2.markdown(
    kpi(
        "Revenu mensuel exposé",
        f"{fr(exposed)} $",
        f"<b>{fr(exposed / base_exposed * 100 if base_exposed else 0, 0)} %</b> du revenu exposé total",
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
share_monthly = (filtered["Contrat"] == "Mensuel").mean() * 100

st.markdown(
    f"""
    <div class="insight"><span class="insight-tag">À retenir</span>
    Le segment <b>{top_seg["Segment_Client"]}</b> concentre <b>{fr(top_seg["Part"] * 100)} %</b> du revenu exposé ;
    <b>{fr(share_monthly)} %</b> des abonnés ciblés sont en contrat mensuel.
    Action prioritaire (plus gros revenu exposé) : <b>{top_action["Action_Recommandee"]}</b>
    ({fr(top_action["Abonnes"])} abonnés, {fr(top_action["Revenu"])} $ exposés par mois).</div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(["Vue direction", "Segments & contrats", "Fiches clients & actions"])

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
            marker_color=[PRIMARY if s == top_seg["Segment_Client"] else PRIMARY_LIGHT for s in seg_df["Segment_Client"]],
            textposition="outside",
            textfont=dict(size=12, color=INK),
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
        fig = px.histogram(
            filtered,
            x="Churn_Pct",
            color="Contrat",
            barmode="stack",
            category_orders={"Contrat": CONTRACT_ORDER},
            color_discrete_map=CONTRACT_COLORS,
        )
        fig.update_traces(
            xbins=dict(start=0, end=100, size=5),
            marker_line_width=1,
            marker_line_color="white",
            hovertemplate="%{fullData.name} · %{x} % : %{y} abonnés<extra></extra>",
        )
        style_fig(fig)
        fig.update_layout(bargap=0.04)
        fig.update_xaxes(title_text="Probabilité de churn", ticksuffix=" %")
        fig.update_yaxes(title_text="Abonnés")
        show(fig)

    with st.container(border=True):
        card_header("Plan d'action rétention", "Actions suggérées, classées par revenu mensuel exposé")
        st.dataframe(
            actions[["Action_Recommandee", "Abonnes", "Revenu", "Part", "Risque", "Facture"]].round({"Part": 2, "Risque": 2}),
            width="stretch",
            hide_index=True,
            column_config={
                "Action_Recommandee": st.column_config.TextColumn("Action", width="large"),
                "Abonnes": st.column_config.NumberColumn("Abonnés", format="localized"),
                "Revenu": st.column_config.NumberColumn("Revenu exposé", format="dollar"),
                "Part": st.column_config.ProgressColumn("Part du revenu exposé", format="percent", min_value=0, max_value=1),
                "Risque": st.column_config.NumberColumn("Risque moyen", format="percent"),
                "Facture": st.column_config.NumberColumn("Facture moyenne", format="dollar"),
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
                colorscale=[[0, "#F8F9FC"], [0.25, "#FFE8CC"], [0.6, "#FD9A4E"], [1, "#D9480F"]],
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
        # Texte blanc sur les cases foncées, sombre ailleurs
        fig.update_traces(textfont=dict(size=12, color=INK))
        for row_i, row_vals in enumerate(z.values):
            for col_i, val in enumerate(row_vals):
                if val > 0.55 * zmax:
                    fig.add_annotation(
                        x=TENURE_LABELS[col_i], y=z.index[row_i], showarrow=False,
                        text=text[row_i][col_i], font=dict(color="white", size=12, family=FONT),
                    )
                    text[row_i][col_i] = ""
        fig.data[0].text = text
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
        d1.markdown(kpi("Probabilité de churn", f"{fr(row['Churn_Pct'], 1)} %", f"Base : {fr(base_risk, 1)} %"), unsafe_allow_html=True)
        d2.markdown(
            kpi("Revenu mensuel exposé", f"{fr(row['Expected_Monthly_Revenue_At_Risk'], 2)} $", "Facture × probabilité", accent=True),
            unsafe_allow_html=True,
        )
        d3.markdown(kpi("Facture mensuelle", f"{fr(row['MonthlyCharges'], 2)} $", f"Base : {fr(base_bill, 2)} $"), unsafe_allow_html=True)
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

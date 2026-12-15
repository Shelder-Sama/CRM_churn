from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Pilotage Churn & Rétention Télécoms",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Charte graphique
# ---------------------------------------------------------------------------
PRIMARY = "#3B5BDB"
INK = "#1F2937"
MUTED = "#6B7280"
GRID = "#EEF1F6"

RISK_COLORS = {"Élevé": "#E8590C", "Moyen": "#F59F00", "Faible": "#A5B4C8"}
RISK_ORDER = ["Élevé", "Moyen", "Faible"]

CONTRACT_LABELS = {"Month-to-month": "Mensuel", "One year": "1 an", "Two year": "2 ans"}
CONTRACT_ORDER = ["Mensuel", "1 an", "2 ans"]
CONTRACT_COLORS = {"Mensuel": "#3B5BDB", "1 an": "#91A7FF", "2 ans": "#DBE4FF"}

st.markdown(
    f"""
    <style>
        .block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }}
        h1, h2, h3, h4 {{ letter-spacing: -0.01em; color: {INK}; }}

        .eyebrow {{ font-size: .75rem; font-weight: 700; color: {PRIMARY};
                    text-transform: uppercase; letter-spacing: .08em; margin-bottom: .2rem; }}
        .page-title {{ font-size: 1.9rem; font-weight: 750; color: {INK}; margin: 0; line-height: 1.2; }}
        .page-sub {{ color: {MUTED}; font-size: .98rem; margin: .35rem 0 1.4rem 0; }}

        .kpi {{ background: #FFFFFF; border: 1px solid #E6E9F0; border-radius: 12px;
                padding: 16px 18px; height: 100%; }}
        .kpi-label {{ font-size: .78rem; color: {MUTED}; font-weight: 600; }}
        .kpi-value {{ font-size: 1.75rem; font-weight: 750; color: {INK}; margin: 6px 0 2px 0;
                      font-variant-numeric: tabular-nums; }}
        .kpi-value.accent {{ color: #D9480F; }}
        .kpi-sub {{ font-size: .8rem; color: {MUTED}; }}

        .card-title {{ font-size: 1rem; font-weight: 700; color: {INK}; margin-bottom: .1rem; }}
        .card-sub {{ font-size: .82rem; color: {MUTED}; margin-bottom: .4rem; }}

        .badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px;
                  font-size: .78rem; font-weight: 700; color: #FFFFFF; }}
        .factor {{ display: inline-block; background: #F4F6FA; border: 1px solid #E6E9F0;
                   border-radius: 8px; padding: 4px 10px; margin: 0 6px 6px 0;
                   font-size: .85rem; color: {INK}; }}
        .action {{ background: #EDF2FF; border-left: 4px solid {PRIMARY}; border-radius: 8px;
                   padding: 12px 14px; color: {INK}; font-size: .95rem; }}

        section[data-testid="stSidebar"] .sidebar-title {{ font-weight: 700; font-size: 1rem; color: {INK}; }}
        div[data-testid="stTabs"] button p {{ font-size: .95rem; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "scored_customers.csv"


# ---------------------------------------------------------------------------
# Données et utilitaires
# ---------------------------------------------------------------------------
def suggest_retention_action(row: pd.Series) -> str:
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
    return df


def fr(val: float, decimals: int = 0) -> str:
    """Format français : espace fine pour les milliers, virgule décimale."""
    s = f"{val:,.{decimals}f}"
    return s.replace(",", " ").replace(".", ",")


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=4, r=12, t=8, b=8),
        font=dict(family="Source Sans Pro, Source Sans 3, sans-serif", size=12, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        separators=", ",
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor="#D5DAE3")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def card_header(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="card-title">{title}</div>' + (f'<div class="card-sub">{sub}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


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

# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">Paramètres de pilotage</div>', unsafe_allow_html=True)
    st.caption("Filtre le portefeuille et ajuste le seuil de déclenchement d'une action rétention.")

    segments = sorted(df["Segment_Client"].dropna().unique().tolist())
    selected_segments = st.pills(
        "Segments clients", options=segments, default=segments, selection_mode="multi"
    )

    contracts = [c for c in CONTRACT_ORDER if c in df["Contrat"].unique()]
    selected_contracts = st.pills(
        "Type de contrat", options=contracts, default=contracts, selection_mode="multi"
    )

    available_risks = [r for r in RISK_ORDER if r in df["Risk_Level"].dropna().unique()]
    selected_risks = st.pills(
        "Niveau de risque",
        options=available_risks,
        default=[r for r in ["Élevé", "Moyen"] if r in available_risks],
        selection_mode="multi",
    )

    prob_threshold = st.slider(
        "Probabilité de churn minimale",
        min_value=10,
        max_value=90,
        value=50,
        step=5,
        format="%d %%",
    ) / 100

    st.divider()
    st.caption(
        f"**Modèle XGBoost** (jeu de test)  \n"
        f"ROC-AUC **0,844** · PR-AUC **0,663**  \n"
        f"Base totale : **{fr(len(df))}** abonnés"
    )

filtered = df[
    df["Segment_Client"].isin(selected_segments or [])
    & df["Contrat"].isin(selected_contracts or [])
    & df["Risk_Level"].isin(selected_risks or [])
    & (df["Churn_Probability"] >= prob_threshold)
].copy()

# ---------------------------------------------------------------------------
# En-tête et indicateurs
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="eyebrow">CRM · Rétention abonnés télécoms</div>'
    '<div class="page-title">Pilotage du churn</div>'
    '<div class="page-sub">Qui risque de partir, combien cela représente, et quelle action mener en priorité.</div>',
    unsafe_allow_html=True,
)

nb_cibles = len(filtered)
part_base = nb_cibles / len(df) * 100 if len(df) else 0.0
rev_expose = filtered["Expected_Monthly_Revenue_At_Risk"].sum() if nb_cibles else 0.0
proba_moy = filtered["Churn_Probability"].mean() * 100 if nb_cibles else 0.0
facture_moy = filtered["MonthlyCharges"].mean() if nb_cibles else 0.0

k1, k2, k3, k4 = st.columns(4)
k1.markdown(kpi("Abonnés ciblés", fr(nb_cibles), f"{fr(part_base, 1)} % de la base"), unsafe_allow_html=True)
k2.markdown(
    kpi("Revenu mensuel exposé", f"{fr(rev_expose)} $", "Facture × probabilité de départ", accent=True),
    unsafe_allow_html=True,
)
k3.markdown(
    kpi("Risque moyen", f"{fr(proba_moy, 1)} %", f"Seuil actif : {fr(prob_threshold * 100)} % et plus"),
    unsafe_allow_html=True,
)
k4.markdown(kpi("Facture moyenne", f"{fr(facture_moy, 2)} $", "Par abonné ciblé et par mois"), unsafe_allow_html=True)

st.write("")

if nb_cibles == 0:
    st.info("Aucun abonné ne correspond à ces filtres. Baisse le seuil ou élargis la sélection dans le panneau de gauche.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Vue direction", "Segments & contrats", "Fiches clients & actions"])

# ---------------------------------------------------------------------------
# Onglet 1 : vue direction
# ---------------------------------------------------------------------------
with tab1:
    c_left, c_right = st.columns([1.1, 1], gap="medium")

    with c_left, st.container(border=True):
        card_header("Revenu mensuel exposé par segment", "Où se concentre l'enjeu financier")
        seg_df = (
            filtered.groupby("Segment_Client", as_index=False)
            .agg(
                Revenu_Expose=("Expected_Monthly_Revenue_At_Risk", "sum"),
                Abonnes=("customerID", "count"),
                Proba_Moy=("Churn_Pct", "mean"),
            )
            .sort_values("Revenu_Expose")
        )
        top_seg = seg_df["Segment_Client"].iloc[-1]
        fig_seg = px.bar(
            seg_df,
            x="Revenu_Expose",
            y="Segment_Client",
            orientation="h",
            text=seg_df["Revenu_Expose"].apply(lambda x: f"{fr(x)} $"),
            custom_data=["Abonnes", "Proba_Moy"],
        )
        fig_seg.update_traces(
            marker_color=[PRIMARY if s == top_seg else "#C5D0F5" for s in seg_df["Segment_Client"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Revenu exposé : %{x:,.0f} $"
            "<br>Abonnés : %{customdata[0]}<br>Risque moyen : %{customdata[1]:.1f} %<extra></extra>",
        )
        style_fig(fig_seg)
        fig_seg.update_layout(margin=dict(r=70))
        fig_seg.update_xaxes(title_text="", showticklabels=False, showgrid=False)
        fig_seg.update_yaxes(title_text="", showgrid=False)
        st.plotly_chart(fig_seg, width="stretch", config={"displayModeBar": False})

    with c_right, st.container(border=True):
        card_header("Distribution du risque par contrat", "Nombre d'abonnés par tranche de probabilité")
        fig_hist = px.histogram(
            filtered,
            x="Churn_Pct",
            color="Contrat",
            barmode="stack",
            category_orders={"Contrat": CONTRACT_ORDER},
            color_discrete_map=CONTRACT_COLORS,
        )
        fig_hist.update_traces(xbins=dict(start=0, end=100, size=5), marker_line_width=1, marker_line_color="white")
        style_fig(fig_hist)
        fig_hist.update_layout(bargap=0.05)
        fig_hist.update_xaxes(title_text="Probabilité de churn (%)", ticksuffix=" %")
        fig_hist.update_yaxes(title_text="Abonnés")
        st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# Onglet 2 : segments & contrats
# ---------------------------------------------------------------------------
with tab2:
    col_a, col_b = st.columns([1.1, 1], gap="medium")

    with col_a, st.container(border=True):
        card_header("Ancienneté vs facture mensuelle", "Taille des points = revenu exposé")
        fig_scat = px.scatter(
            filtered,
            x="tenure",
            y="MonthlyCharges",
            color="Risk_Level",
            size="Expected_Monthly_Revenue_At_Risk",
            size_max=10,
            opacity=0.55,
            category_orders={"Risk_Level": RISK_ORDER},
            color_discrete_map=RISK_COLORS,
            custom_data=["customerID", "Segment_Client", "Contrat", "Churn_Pct"],
        )
        fig_scat.update_traces(
            marker_line_width=0,
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}"
            "<br>Ancienneté : %{x} mois<br>Facture : %{y:.2f} $<br>Risque : %{customdata[3]:.1f} %<extra></extra>",
        )
        style_fig(fig_scat, height=420)
        fig_scat.update_xaxes(title_text="Ancienneté (mois)")
        fig_scat.update_yaxes(title_text="Facture mensuelle ($)")
        st.plotly_chart(fig_scat, width="stretch", config={"displayModeBar": False})

    with col_b, st.container(border=True):
        card_header("Mix des contrats par segment", "Abonnés ciblés par type d'engagement")
        mix = filtered.groupby(["Segment_Client", "Contrat"], as_index=False).size()
        seg_order = mix.groupby("Segment_Client")["size"].sum().sort_values(ascending=False).index.tolist()
        fig_mix = px.bar(
            mix,
            x="size",
            y="Segment_Client",
            color="Contrat",
            orientation="h",
            category_orders={"Contrat": CONTRACT_ORDER, "Segment_Client": seg_order},
            color_discrete_map=CONTRACT_COLORS,
        )
        fig_mix.update_traces(hovertemplate="%{y} · %{fullData.name} : %{x} abonnés<extra></extra>")
        style_fig(fig_mix, height=420)
        fig_mix.update_xaxes(title_text="Abonnés ciblés")
        fig_mix.update_yaxes(title_text="", showgrid=False)
        st.plotly_chart(fig_mix, width="stretch", config={"displayModeBar": False})

    with st.container(border=True):
        card_header("Synthèse par segment", "Trié par revenu exposé")
        summary = (
            filtered.groupby("Segment_Client", as_index=False)
            .agg(
                Abonnes=("customerID", "count"),
                Anciennete=("tenure", "mean"),
                Facture=("MonthlyCharges", "mean"),
                Risque=("Churn_Pct", "mean"),
                Revenu=("Expected_Monthly_Revenue_At_Risk", "sum"),
            )
            .sort_values("Revenu", ascending=False)
        )
        st.dataframe(
            summary,
            width="stretch",
            hide_index=True,
            column_config={
                "Segment_Client": st.column_config.TextColumn("Segment"),
                "Abonnes": st.column_config.NumberColumn("Abonnés", format="%d"),
                "Anciennete": st.column_config.NumberColumn("Ancienneté moy.", format="%.1f mois"),
                "Facture": st.column_config.NumberColumn("Facture moy.", format="%.2f $"),
                "Risque": st.column_config.ProgressColumn("Risque moy.", format="%.1f %%", min_value=0, max_value=100),
                "Revenu": st.column_config.NumberColumn("Revenu exposé", format="%.0f $"),
            },
        )

# ---------------------------------------------------------------------------
# Onglet 3 : fiches clients & actions
# ---------------------------------------------------------------------------
with tab3:
    ranked = filtered.sort_values("Expected_Monthly_Revenue_At_Risk", ascending=False).reset_index(drop=True)
    labels = {
        r.customerID: f"{r.customerID} · risque {fr(r.Churn_Pct, 1)} % · {fr(r.Expected_Monthly_Revenue_At_Risk, 2)} $ exposés"
        for r in ranked.itertuples()
    }

    with st.container(border=True):
        card_header("Fiche abonné", "Abonnés triés par revenu exposé décroissant")
        chosen_id = st.selectbox(
            "Abonné",
            options=ranked["customerID"].tolist(),
            format_func=labels.get,
            label_visibility="collapsed",
        )
        row = ranked[ranked["customerID"] == chosen_id].iloc[0]

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Probabilité de churn", f"{fr(row['Churn_Pct'], 1)} %")
        d2.metric("Revenu mensuel exposé", f"{fr(row['Expected_Monthly_Revenue_At_Risk'], 2)} $")
        d3.metric("Facture mensuelle", f"{fr(row['MonthlyCharges'], 2)} $")
        d4.metric("Ancienneté", f"{int(row['tenure'])} mois")

        badge_color = RISK_COLORS.get(row["Risk_Level"], MUTED)
        factors = [f.strip() for f in str(row["Key_Churn_Factors"]).split("|") if f.strip()]
        st.markdown(
            f'<span class="badge" style="background:{badge_color}">Risque {row["Risk_Level"].lower()}</span>'
            f'&nbsp; <span style="color:{MUTED};font-size:.9rem">{row["Segment_Client"]} · contrat {row["Contrat"].lower()}'
            f' · {int(row["Active_Services_Count"])} service(s) actif(s)</span>',
            unsafe_allow_html=True,
        )
        st.write("")
        f_col, a_col = st.columns([1.2, 1], gap="medium")
        with f_col:
            st.markdown("**Facteurs de risque observés**")
            st.markdown("".join(f'<span class="factor">{f}</span>' for f in factors) or "—", unsafe_allow_html=True)
        with a_col:
            st.markdown("**Action rétention suggérée**")
            st.markdown(f'<div class="action">{row["Action_Recommandee"]}</div>', unsafe_allow_html=True)

    with st.container(border=True):
        table = ranked[
            [
                "customerID",
                "Segment_Client",
                "Contrat",
                "tenure",
                "MonthlyCharges",
                "Churn_Pct",
                "Risk_Level",
                "Expected_Monthly_Revenue_At_Risk",
                "Action_Recommandee",
                "Key_Churn_Factors",
            ]
        ]
        h_col, b_col = st.columns([3, 1], vertical_alignment="center")
        with h_col:
            card_header("Liste prioritaire", f"{fr(nb_cibles)} abonnés · prête pour une campagne CRM")
        with b_col:
            st.download_button(
                "Télécharger (CSV)",
                data=table.to_csv(index=False).encode("utf-8"),
                file_name="abonnes_prioritaires_churn.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
            height=420,
            column_config={
                "customerID": st.column_config.TextColumn("Client"),
                "Segment_Client": st.column_config.TextColumn("Segment"),
                "Contrat": st.column_config.TextColumn("Contrat"),
                "tenure": st.column_config.NumberColumn("Ancienneté", format="%d mois"),
                "MonthlyCharges": st.column_config.NumberColumn("Facture", format="%.2f $"),
                "Churn_Pct": st.column_config.ProgressColumn("Risque", format="%.1f %%", min_value=0, max_value=100),
                "Risk_Level": st.column_config.TextColumn("Niveau"),
                "Expected_Monthly_Revenue_At_Risk": st.column_config.NumberColumn("Revenu exposé", format="%.2f $"),
                "Action_Recommandee": st.column_config.TextColumn("Action suggérée", width="medium"),
                "Key_Churn_Factors": st.column_config.TextColumn("Facteurs", width="large"),
            },
        )

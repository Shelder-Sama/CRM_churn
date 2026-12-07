from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Pilotage Churn & Rétention Télécoms",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Style visuel léger et propre pour les cartes KPI et titres
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
        }
        .kpi-card.danger {
            border-left-color: #DC2626;
        }
        .kpi-card.warning {
            border-left-color: #D97706;
        }
        .kpi-card.success {
            border-left-color: #059669;
        }
        .kpi-label {
            font-size: 0.82rem;
            color: #6B7280;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #111827;
            margin: 4px 0 2px 0;
        }
        .kpi-sub {
            font-size: 0.80rem;
            color: #4B5563;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "scored_customers.csv"


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Churn_Pct"] = (df["Churn_Probability"] * 100).round(1)
    return df


def suggest_retention_action(row: pd.Series) -> str:
    if row.get("Contract") == "Month-to-month" and row.get("tenure", 99) <= 6:
        return "Offre contrat 12 mois + geste de bienvenue"
    if row.get("Contract") == "Month-to-month" and row.get("MonthlyCharges", 0) >= 75:
        return "Remise fidélité ciblée contre engagement 12 mois"
    if row.get("Active_Services_Count", 0) <= 1:
        return "Appel conseil options / support technique"
    return "Suivi proactif satisfaction & revue forfait"


def fmt_num(val: float, decimals: int = 0) -> str:
    if decimals == 0:
        return f"{val:,.0f}".replace(",", " ")
    return f"{val:,.{decimals}f}".replace(",", " ")


if not DATA_PATH.exists():
    st.error(f"Fichier introuvable : `{DATA_PATH}`. Lance d'abord `python src/pipeline.py`.")
    st.stop()

df = load_data(DATA_PATH)
df["Action_Recommandee"] = df.apply(suggest_retention_action, axis=1)

# --- Barre latérale ---
with st.sidebar:
    st.markdown("### 🎛️ Paramètres de pilotage")
    st.caption("Filtre le portefeuille et ajuste le seuil de déclenchement d'une action rétention.")

    segments = sorted(df["Segment_Client"].dropna().unique().tolist())
    selected_segments = st.multiselect(
        "Segments clients (K-Means)",
        options=segments,
        default=segments,
    )

    contracts = sorted(df["Contract"].dropna().unique().tolist())
    selected_contracts = st.multiselect(
        "Types de contrat",
        options=contracts,
        default=contracts,
    )

    risk_levels = ["Élevé", "Moyen", "Faible"]
    available_risks = [r for r in risk_levels if r in df["Risk_Level"].dropna().unique()]
    selected_risks = st.multiselect(
        "Niveaux de risque",
        options=available_risks,
        default=[r for r in ["Élevé", "Moyen"] if r in available_risks],
    )

    prob_threshold = st.slider(
        "Seuil minimal de probabilité de churn",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        format="%.2f",
    )

    st.divider()
    st.caption("**Modèle XGBoost (jeu de test)**")
    st.caption("ROC-AUC : **0,8436** · PR-AUC : **0,6630**")
    st.caption(f"Base totale : **{len(df):,}** abonnés".replace(",", " "))

filtered = df[
    df["Segment_Client"].isin(selected_segments)
    & df["Contract"].isin(selected_contracts)
    & df["Risk_Level"].isin(selected_risks)
    & (df["Churn_Probability"] >= prob_threshold)
].copy()

# --- En-tête ---
st.title("📡 Pilotage du Churn & Rétention Abonnés")
st.markdown(
    "Identification des abonnés à risque, priorisation du revenu mensuel exposé et recommandations d'actions CRM."
)

# --- Cartes KPI ---
nb_cibles = len(filtered)
part_base = (nb_cibles / len(df) * 100) if len(df) > 0 else 0.0
rev_expose = filtered["Expected_Monthly_Revenue_At_Risk"].sum() if nb_cibles > 0 else 0.0
proba_moy = filtered["Churn_Probability"].mean() * 100 if nb_cibles > 0 else 0.0
facture_moy = filtered["MonthlyCharges"].mean() if nb_cibles > 0 else 0.0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Abonnés ciblés</div>
            <div class="kpi-value">{fmt_num(nb_cibles)}</div>
            <div class="kpi-sub">{part_base:.1f} % de la base ({fmt_num(len(df))} clients)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card danger">
            <div class="kpi-label">Revenu mensuel exposé</div>
            <div class="kpi-value">{fmt_num(rev_expose, 2)} $</div>
            <div class="kpi-sub">Somme pondérée par la probabilité de départ</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card warning">
            <div class="kpi-label">Risque moyen ciblé</div>
            <div class="kpi-value">{proba_moy:.1f} %</div>
            <div class="kpi-sub">Seuil actif : {prob_threshold * 100:.0f} % et plus</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card success">
            <div class="kpi-label">Facture mensuelle moyenne</div>
            <div class="kpi-value">{fmt_num(facture_moy, 2)} $</div>
            <div class="kpi-sub">Panier mensuel moyen sur la sélection</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

if nb_cibles == 0:
    st.warning("Aucun abonné ne correspond à ces filtres et à ce seuil. Réduis le seuil ou élargis les filtres à gauche.")
    st.stop()

# --- Onglets ---
tab1, tab2, tab3 = st.tabs([
    "📊 Vue direction",
    "🧩 Segments & contrats",
    "🎯 Fiches clients & actions",
])

with tab1:
    c_left, c_right = st.columns([1.15, 1])

    with c_left:
        st.subheader("Revenu mensuel exposé par segment")
        seg_df = (
            filtered.groupby("Segment_Client", as_index=False)
            .agg(
                Revenu_Expose=("Expected_Monthly_Revenue_At_Risk", "sum"),
                Abonnes=("customerID", "count"),
                Proba_Moy=("Churn_Pct", "mean"),
            )
            .sort_values("Revenu_Expose", ascending=True)
        )
        fig_seg = px.bar(
            seg_df,
            x="Revenu_Expose",
            y="Segment_Client",
            orientation="h",
            text=seg_df["Revenu_Expose"].apply(lambda x: f"{x:,.0f} $".replace(",", " ")),
            hover_data={"Abonnes": True, "Proba_Moy": ":.1f"},
            labels={
                "Revenu_Expose": "Revenu mensuel exposé ($)",
                "Segment_Client": "",
                "Abonnes": "Abonnés ciblés",
                "Proba_Moy": "Risque moyen (%)",
            },
            color_discrete_sequence=["#2563EB"],
        )
        fig_seg.update_traces(textposition="outside", cliponaxis=False)
        fig_seg.update_layout(
            template="plotly_white",
            height=360,
            margin=dict(l=10, r=55, t=20, b=30),
        )
        st.plotly_chart(fig_seg, use_container_stretch=True)

    with c_right:
        st.subheader("Répartition du risque par type de contrat")
        fig_hist = px.histogram(
            filtered,
            x="Churn_Pct",
            nbins=16,
            color="Contract",
            barmode="stack",
            labels={
                "Churn_Pct": "Probabilité de churn (%)",
                "Contract": "Contrat",
                "count": "Abonnés",
            },
            color_discrete_map={
                "Month-to-month": "#DC2626",
                "One year": "#D97706",
                "Two year": "#059669",
            },
        )
        fig_hist.update_layout(
            template="plotly_white",
            height=360,
            margin=dict(l=10, r=10, t=20, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_hist, use_container_stretch=True)

with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Ancienneté vs facture mensuelle")
        fig_scat = px.scatter(
            filtered,
            x="tenure",
            y="MonthlyCharges",
            color="Risk_Level",
            size="Expected_Monthly_Revenue_At_Risk",
            size_max=18,
            hover_data=["customerID", "Segment_Client", "Contract", "Churn_Pct"],
            labels={
                "tenure": "Ancienneté (mois)",
                "MonthlyCharges": "Facture mensuelle ($)",
                "Risk_Level": "Niveau de risque",
                "Expected_Monthly_Revenue_At_Risk": "Revenu exposé ($)",
            },
            color_discrete_map={
                "Élevé": "#DC2626",
                "Moyen": "#D97706",
                "Faible": "#059669",
            },
        )
        fig_scat.update_layout(
            template="plotly_white",
            height=380,
            margin=dict(l=10, r=10, t=20, b=30),
        )
        st.plotly_chart(fig_scat, use_container_stretch=True)

    with col_b:
        st.subheader("Synthèse par segment")
        summary_table = (
            filtered.groupby("Segment_Client", as_index=False)
            .agg(
                Abonnes=("customerID", "count"),
                Anciennete_Moy=("tenure", "mean"),
                Facture_Moy=("MonthlyCharges", "mean"),
                Risque_Moy=("Churn_Pct", "mean"),
                Revenu_Expose=("Expected_Monthly_Revenue_At_Risk", "sum"),
            )
            .sort_values("Revenu_Expose", ascending=False)
        )
        summary_table["Anciennete_Moy"] = summary_table["Anciennete_Moy"].round(1)
        summary_table["Facture_Moy"] = summary_table["Facture_Moy"].round(2)
        summary_table["Risque_Moy"] = summary_table["Risque_Moy"].round(1)
        summary_table["Revenu_Expose"] = summary_table["Revenu_Expose"].round(2)
        st.dataframe(summary_table, use_container_stretch=True, hide_index=True)

with tab3:
    st.subheader("Inspecter un abonné prioritaire")
    top_ids = filtered.sort_values("Churn_Probability", ascending=False)["customerID"].tolist()
    chosen_id = st.selectbox("Choisir un identifiant client (`customerID`)", options=top_ids)

    client_row = filtered[filtered["customerID"] == chosen_id].iloc[0]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Probabilité de churn", f"{client_row['Churn_Pct']:.1f} %")
    d2.metric("Revenu mensuel exposé", f"{client_row['Expected_Monthly_Revenue_At_Risk']:.2f} $")
    d3.metric("Segment", client_row["Segment_Client"])
    d4.metric("Contrat / Ancienneté", f"{client_row['Contract']} · {client_row['tenure']} mois")

    st.info(
        f"**Facteurs observés :** {client_row['Key_Churn_Factors']}  \n"
        f"**Action rétention suggérée :** {client_row['Action_Recommandee']}"
    )

    st.subheader("Liste prioritaire des abonnés")
    table_cols = [
        "customerID",
        "Segment_Client",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "Churn_Pct",
        "Risk_Level",
        "Expected_Monthly_Revenue_At_Risk",
        "Action_Recommandee",
        "Key_Churn_Factors",
    ]
    available_cols = [c for c in table_cols if c in filtered.columns]
    sorted_filtered = filtered[available_cols].sort_values("Churn_Pct", ascending=False)

    st.dataframe(sorted_filtered, use_container_stretch=True, hide_index=True)

    st.download_button(
        label="⬇️ Télécharger la liste ciblée (CSV)",
        data=sorted_filtered.to_csv(index=False).encode("utf-8"),
        file_name="abonnes_prioritaires_churn.csv",
        mime="text/csv",
    )
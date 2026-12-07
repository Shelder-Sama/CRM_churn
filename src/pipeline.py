from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])

    df["Churn_Flag"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)

    df["Is_Month_To_Month"] = (df["Contract"] == "Month-to-month").astype(int)
    df["Avg_Monthly_Computed"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["Price_Trend_Ratio"] = np.where(
        df["Avg_Monthly_Computed"] > 0,
        df["MonthlyCharges"] / df["Avg_Monthly_Computed"],
        1.0,
    )

    service_cols = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    existing_services = [c for c in service_cols if c in df.columns]
    df["Active_Services_Count"] = sum(
        (df[col].astype(str).str.strip() == "Yes").astype(int)
        for col in existing_services
    )

    return df


def add_customer_segments(df: pd.DataFrame) -> pd.DataFrame:
    seg_features = ["tenure", "MonthlyCharges", "Active_Services_Count"]
    scaler = StandardScaler()
    X_seg = scaler.fit_transform(df[seg_features])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    raw_clusters = kmeans.fit_predict(X_seg)

    df = df.copy()
    df["_cluster"] = raw_clusters
    cluster_summary = df.groupby("_cluster")[seg_features].mean()

    names = {}
    used_labels = set()
    for cid, row in cluster_summary.iterrows():
        if row["tenure"] < 15 and row["MonthlyCharges"] >= cluster_summary["MonthlyCharges"].median():
            label = "Nouveaux gros payeurs"
        elif row["tenure"] < 15:
            label = "Nouveaux petits forfaits"
        elif row["MonthlyCharges"] >= cluster_summary["MonthlyCharges"].median():
            label = "Abonnés fidèles premium"
        else:
            label = "Abonnés fidèles essentiels"

        if label in used_labels:
            label = f"{label} ({cid})"
        used_labels.add(label)
        names[cid] = label

    df["Segment_Client"] = df["_cluster"].map(names)
    return df.drop(columns=["_cluster"])


def train_and_score(df: pd.DataFrame):
    drop_cols = {"customerID", "Churn", "Churn_Flag", "Segment_Client"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols]
    y = df["Churn_Flag"]

    num_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in feature_cols if c not in num_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        random_state=42,
    )

    clf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    clf_pipeline.fit(X_train, y_train)

    test_proba = clf_pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, test_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_proba)), 4),
    }

    scored = df.copy()
    scored["Churn_Probability"] = clf_pipeline.predict_proba(X)[:, 1]
    scored["Expected_Monthly_Revenue_At_Risk"] = (
        scored["MonthlyCharges"] * scored["Churn_Probability"]
    ).round(2)

    scored["Risk_Level"] = pd.cut(
        scored["Churn_Probability"],
        bins=[-0.01, 0.35, 0.65, 1.01],
        labels=["Faible", "Moyen", "Élevé"],
    ).astype(str)

    ohe_step = clf_pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    encoded_cat_names = ohe_step.get_feature_names_out(cat_cols).tolist() if cat_cols else []
    all_feature_names = num_cols + encoded_cat_names

    importances = clf_pipeline.named_steps["model"].feature_importances_
    top_idx = np.argsort(importances)[::-1][:3]
    top_drivers = ", ".join([all_feature_names[i] for i in top_idx if importances[i] > 0])

    def build_client_reasons(row):
        reasons = []
        if row.get("Is_Month_To_Month", 0) == 1:
            reasons.append("Contrat mensuel sans engagement")
        if row.get("tenure", 999) <= 6:
            reasons.append("Ancienneté faible (6 mois ou moins)")
        if row.get("MonthlyCharges", 0) >= df["MonthlyCharges"].quantile(0.75):
            reasons.append("Facturation mensuelle élevée")
        if row.get("Price_Trend_Ratio", 1.0) > 1.05:
            reasons.append("Hausse récente vs moyenne historique")
        if not reasons:
            reasons.append(f"Profil lié aux variables clés : {top_drivers}")
        return " | ".join(reasons[:3])

    scored["Key_Churn_Factors"] = scored.apply(build_client_reasons, axis=1)

    cols_to_keep = [
        "customerID",
        "Segment_Client",
        "tenure",
        "Contract",
        "InternetService",
        "MonthlyCharges",
        "TotalCharges",
        "Active_Services_Count",
        "Churn_Probability",
        "Risk_Level",
        "Expected_Monthly_Revenue_At_Risk",
        "Key_Churn_Factors",
        "Churn",
    ]
    available_cols = [c for c in cols_to_keep if c in scored.columns]
    return scored[available_cols].sort_values("Churn_Probability", ascending=False), metrics


def main():
    base_dir = Path(__file__).resolve().parent.parent
    input_csv = base_dir / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    output_csv = base_dir / "data" / "scored_customers.csv"

    df_clean = load_and_clean_data(input_csv)
    df_segmented = add_customer_segments(df_clean)
    scored_df, metrics = train_and_score(df_segmented)

    scored_df.to_csv(output_csv, index=False)
    print(f"Fichier généré : {output_csv} ({len(scored_df)} lignes)")
    print(f"Performances sur le jeu de test -> ROC-AUC : {metrics['roc_auc']} | PR-AUC : {metrics['pr_auc']}")


if __name__ == "__main__":
    main()
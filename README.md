#  Pilotage du Churn & Rétention Abonnés Télécoms

[![CI/CD](https://github.com/Shelder-Sama/CRM_churn/actions/workflows/ci.yml/badge.svg)](https://github.com/Shelder-Sama/CRM_churn/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/Mod%C3%A8le-XGBoost-189FDD)
![MLflow](https://img.shields.io/badge/Suivi-MLflow-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Conteneur-Docker-2496ED?logo=docker&logoColor=white)

Application interactive de scoring d'attrition client (churn), de segmentation comportementale et de priorisation du revenu mensuel exposé, développée en Python et déployée sur Streamlit Community Cloud.

🔗 **Démo en ligne :** [Ouvrir l'application Streamlit](https://shelder-sama-crm-churn-app-vewzex.streamlit.app/)

---

##  Objectif métier

Dans le secteur des télécommunications, retenir un abonné coûte nettement moins cher que d'en acquérir un nouveau. Cet outil permet aux équipes CRM et Marketing de :
1. **Identifier les abonnés à haut risque de départ** à partir de leurs usages, contrats et facturation.
2. **Prioriser les actions selon l'enjeu financier** (*Revenu mensuel exposé = Facture mensuelle × Probabilité de churn*).
3. **Adapter le plan d'action rétention** selon le segment client et les facteurs explicatifs individuels.

---

##  Architecture & Méthodologie Data

Le pipeline complet (`src/pipeline.py`) repose sur le jeu de données *Telco Customer Churn* (7 043 abonnés) :

* **Préparation & Feature Engineering :** nettoyage des données (`TotalCharges`), calcul du nombre de services actifs (`Active_Services_Count`), ratios d'engagement et d'ancienneté.
* **Segmentation non supervisée (K-Means) :** regroupement de la base en profils homogènes (*Abonnés fidèles essentiels*, *Abonnés fidèles premium*, *Nouveaux gros payeurs*, *Nouveaux petits forfaits*).
* **Modélisation prédictive (XGBoost) :**
  * **ROC-AUC :** `0,8441`
  * **PR-AUC :** `0,6541`
  * **Départs captés en ciblant les 20 % d'abonnés les plus risqués :** `52 %`
* **Suivi des expériences (MLflow) :** chaque entraînement peut être enregistré (paramètres, métriques, jeu de données, modèle versionné) pour comparer les runs et recharger le modèle (voir plus bas).
* **Industrialisation :** tests automatisés (pytest), image Docker et chaîne CI/CD GitHub Actions (tests, entraînement tracé avec MLflow, construction et publication de l'image).
* **Explicabilité & Recommandations CRM :** extraction des facteurs clés par client et attribution automatique d'une action de rétention ciblée.

---

##  Fonctionnalités de l'application (`app.py`)

![Aperçu du tableau de bord](docs/apercu.png)

* **Design :** thème sombre bleu nuit, accents sarcelle et corail, police EB Garamond (inspiré de Campus Pro Ayiti).
* **Filtres et seuil réglable :** segment K-Means, type de contrat, niveau de risque et probabilité de départ minimale, avec un bouton de réinitialisation.
* **Indicateurs clés :** abonnés ciblés, revenu mensuel exposé, risque moyen et facture moyenne, chacun comparé à la base complète, suivis d'une synthèse automatique « À retenir ».
* **Vue direction :** revenu exposé par segment, distribution du risque par contrat et plan d'action rétention chiffré (abonnés, revenu exposé, part du total).
* **Segments & contrats :** carte de chaleur ancienneté × facture du revenu exposé, mix des contrats par segment et tableau de synthèse.
* **Fiches clients & actions :** fiche individuelle (risque, facteurs observés, action suggérée) et liste prioritaire exportable en CSV (séparateur `;`, décimales à la française, compatible Excel).
* **Modèle & MLOps :** performances du modèle sur le jeu de test (ROC-AUC, PR-AUC, départs captés, score de Brier), variables les plus influentes, hyperparamètres et chaîne MLOps. Ces chiffres sont lus dans `data/model_metrics.json`, régénéré à chaque entraînement.

![Onglet Modèle & MLOps](docs/modele.png)

> **À propos des probabilités :** le modèle est entraîné avec rééquilibrage des classes (`scale_pos_weight`). Ses probabilités ne sont pas calibrées et surestiment le taux de départ réel ; elles servent à classer les abonnés par priorité.

---

##  Structure du dépôt

```
app.py                   tableau de bord Streamlit
src/pipeline.py          préparation, segmentation K-Means, modèle XGBoost, scoring
src/tracking.py          suivi des expériences MLflow (activé avec --mlflow)
data/                    données sources, scores (scored_customers.csv) et résumé du modèle (model_metrics.json)
tests/                   tests du pipeline et de l'application (pytest)
Dockerfile               image de l'application
.github/workflows/ci.yml chaîne CI/CD GitHub Actions
assets/style.css         habillage de l'interface
.streamlit/config.toml   thème Streamlit
docs/                    captures d'écran
```

---

##  Installation et exécution en local

```bash
# Cloner le dépôt
git clone https://github.com/Shelder-Sama/CRM_churn.git
cd CRM_churn

# Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Installer les dépendances
pip install -r requirements.txt

# Générer les scores et lancer l'application
python src/pipeline.py
streamlit run app.py
```

---

##  Suivi des expériences avec MLflow

L'entraînement peut être tracé avec [MLflow](https://mlflow.org/). MLflow n'est pas nécessaire pour l'application Streamlit : il s'installe à part.

```bash
pip install -r requirements-mlflow.txt

# Entraîner le modèle et enregistrer le run
python src/pipeline.py --mlflow

# Optionnel : versionner le modèle dans le Model Registry
python src/pipeline.py --mlflow --run-name xgb-baseline --register-model churn-xgboost

# Explorer et comparer les runs (http://127.0.0.1:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Chaque run enregistre :

| Élément | Contenu |
|---|---|
| **Paramètres** | hyperparamètres XGBoost (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `scale_pos_weight`), taille du jeu de test, graine, nombre de segments K-Means, nombre de variables |
| **Métriques (jeu de test)** | `roc_auc`, `pr_auc`, `log_loss`, `brier_score`, `recall_top20pct` (part des départs captés en ciblant les 20 % d'abonnés les plus risqués) et `roc_auc_train` pour surveiller le surapprentissage |
| **Jeu de données** | jeu *Telco Customer Churn* avec son empreinte (traçabilité des données d'entraînement) |
| **Modèle** | pipeline scikit-learn complet (prétraitement + XGBoost) avec signature d'entrée et exemple, rechargeable via `mlflow.sklearn.load_model` ou servi avec `mlflow models serve` |
| **Artefacts** | importance des variables et fichier de scores `scored_customers.csv` |

Par défaut, les runs sont stockés dans une base SQLite locale (`mlflow.db`, ignorée par Git). Pour utiliser un serveur MLflow distant : `--tracking-uri http://mon-serveur:5000` ou la variable d'environnement `MLFLOW_TRACKING_URI`.

Recharger le modèle enregistré :

```python
import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/churn-xgboost/1")
proba = model.predict_proba(X)[:, 1]   # X : variables préparées par src/pipeline.py
```

---

##  Docker

```bash
# Image publiée automatiquement par la CI/CD
docker run -p 8501:8501 ghcr.io/shelder-sama/crm_churn:latest

# Ou construction locale
docker build -t crm-churn .
docker run -p 8501:8501 crm-churn
```

L'application est alors accessible sur http://localhost:8501. L'image intègre une vérification de santé (`/_stcore/health`) et tourne avec un utilisateur non root. Pour réentraîner le modèle pendant la construction : `docker build --build-arg RETRAIN=1 -t crm-churn .`

---

##  Tests et CI/CD

```bash
pip install -r requirements-dev.txt
pytest -v
```

Les tests vérifient la préparation des données, la segmentation, la cohérence des scores, des performances minimales du modèle (ROC-AUC ≥ 0,82, PR-AUC ≥ 0,60) et le démarrage de l'application Streamlit.

Le workflow GitHub Actions (`.github/workflows/ci.yml`) s'exécute à chaque push et pull request :

1. **Tests** : pytest sur le pipeline et l'application.
2. **Entraînement tracé avec MLflow** : réentraînement du modèle, enregistrement du run et du modèle dans le Model Registry, résultats MLflow publiés comme artefact du workflow.
3. **Image Docker** : construction de l'image et vérification que l'application répond dans le conteneur.
4. **Déploiement continu** (branche principale) : publication de l'image sur GitHub Container Registry (`ghcr.io/shelder-sama/crm_churn`). La démo Streamlit Community Cloud se redéploie automatiquement à chaque mise à jour de la branche principale.

# 📡 Pilotage du Churn & Rétention Abonnés Télécoms

Application interactive de scoring d'attrition client (churn), de segmentation comportementale et de priorisation du revenu mensuel exposé, développée en Python et déployée sur Streamlit Community Cloud.

🔗 **Démo en ligne :** [Ouvrir l'application Streamlit](https://shelder-sama-crm-churn-app-vewzex.streamlit.app/)

---

## 🎯 Objectif métier

Dans le secteur des télécommunications, retenir un abonné coûte nettement moins cher que d'en acquérir un nouveau. Cet outil permet aux équipes CRM et Marketing de :
1. **Identifier les abonnés à haut risque de départ** à partir de leurs usages, contrats et facturation.
2. **Prioriser les actions selon l'enjeu financier** (*Revenu mensuel exposé = Facture mensuelle × Probabilité de churn*).
3. **Adapter le plan d'action rétention** selon le segment client et les facteurs explicatifs individuels.

---

## 🧠 Architecture & Méthodologie Data

Le pipeline complet (`src/pipeline.py`) repose sur le jeu de données *Telco Customer Churn* (7 043 abonnés) :

* **Préparation & Feature Engineering :** nettoyage des données (`TotalCharges`), calcul du nombre de services actifs (`Active_Services_Count`), ratios d'engagement et d'ancienneté.
* **Segmentation non supervisée (K-Means) :** regroupement de la base en profils homogènes (*Abonnés fidèles essentiels*, *Abonnés fidèles premium*, *Nouveaux gros payeurs*, *Nouveaux petits forfaits*).
* **Modélisation prédictive (XGBoost) :**
  * **ROC-AUC :** `0,8436`
  * **PR-AUC :** `0,6630`
* **Explicabilité & Recommandations CRM :** extraction des facteurs clés par client et attribution automatique d'une action de rétention ciblée.

---

## 🖥️ Fonctionnalités de l'application (`app.py`)

* **Filtres dynamiques & seuil ajustable :** sélection par segment K-Means, type de contrat, niveau de risque et seuil de probabilité de départ.
* **Vue direction :** indicateurs clés (abonnés ciblés, revenu mensuel exposé, risque moyen, panier moyen) et répartition du risque par segment et contrat.
* **Segments & contrats :** croisement ancienneté / facture mensuelle et tableau de synthèse par segment.
* **Fiches clients & actions :** inspection individuelle d'un abonné prioritaire, facteurs de risque observés et export CSV de la liste filtrée pour campagne CRM.

---

## ⚙️ Installation et exécution en local

```bash
# Cloner le dépôt
git clone [https://github.com/Shelder-Sama/CRM_churn.git](https://github.com/Shelder-Sama/CRM_churn.git)
cd CRM_churn

# Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate  # Windows

# Installer les dépendances
pip install -r requirements.txt

# Générer les scores et lancer l'application
python src/pipeline.py
streamlit run app.py
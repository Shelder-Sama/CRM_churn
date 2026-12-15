#  Pilotage du Churn & Rétention Abonnés Télécoms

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
  * **ROC-AUC :** `0,8436`
  * **PR-AUC :** `0,6630`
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

> **À propos des probabilités :** le modèle est entraîné avec rééquilibrage des classes (`scale_pos_weight`). Ses probabilités ne sont pas calibrées et surestiment le taux de départ réel ; elles servent à classer les abonnés par priorité.

---

##  Structure du dépôt

```
app.py                   tableau de bord Streamlit
src/pipeline.py          préparation, segmentation K-Means, modèle XGBoost, scoring
data/                    données sources et scores (scored_customers.csv)
assets/style.css         habillage de l'interface
.streamlit/config.toml   thème Streamlit
docs/apercu.png          capture d'écran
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

"""
build_notebook.py
------------------
Programmatically builds churn_analysis.ipynb (so the notebook content is
version-controlled as plain, readable Python rather than notebook JSON
authored by hand). Run this, then execute the notebook to bake in outputs:

    python build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace churn_analysis.ipynb
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


# ----------------------------------------------------------------------
md("""# Customer Churn Analysis

**Goal:** identify which customers are most likely to churn, what's driving
churn, and translate that into concrete retention recommendations.

**Dataset:** synthetic telecom-style customer data (3,000 customers) with
demographics, subscription details, billing information, and churn label.

**Approach:**
1. Exploratory data analysis — understand overall churn rate and how it
   varies by contract type, tenure, service usage, and billing
2. Predictive modeling — Logistic Regression (interpretable baseline) and
   Random Forest (stronger, non-linear model)
3. Feature importance — what actually drives churn
4. Business recommendations — what to do about it
""")

# ----------------------------------------------------------------------
code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 100
pd.set_option("display.max_columns", None)
""")

# ----------------------------------------------------------------------
md("## 1. Load & inspect the data")

code("""df = pd.read_csv("data/telecom_churn.csv")
print(f"Shape: {df.shape}")
df.head()
""")

code("""df.info()
""")

code("""# Check for missing values
df.isnull().sum()
""")

# ----------------------------------------------------------------------
md("""## 2. Overall churn rate

Before looking at drivers, establish the baseline: what fraction of
customers churn overall?""")

code("""churn_rate = (df["churn"] == "Yes").mean() * 100
print(f"Overall churn rate: {churn_rate:.1f}%")

plt.figure(figsize=(4, 4))
df["churn"].value_counts().plot.pie(autopct="%1.1f%%", colors=["#4C72B0", "#DD8452"], ylabel="")
plt.title("Customer Churn Distribution")
plt.tight_layout()
plt.show()
""")

# ----------------------------------------------------------------------
md("""## 3. Churn by contract type

Contract type is usually the single strongest churn driver in subscription
businesses — month-to-month customers have no switching cost.""")

code("""contract_churn = df.groupby("contract")["churn"].apply(lambda s: (s == "Yes").mean() * 100).sort_values(ascending=False)
print(contract_churn.round(1))

plt.figure(figsize=(6, 4))
contract_churn.plot(kind="bar", color="#C44E52")
plt.ylabel("Churn Rate (%)")
plt.xlabel("")
plt.title("Churn Rate by Contract Type")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
""")

# ----------------------------------------------------------------------
md("## 4. Churn by tenure\n\nDo newer customers churn more than long-tenured ones?")

code("""df["tenure_bucket"] = pd.cut(
    df["tenure_months"],
    bins=[-1, 6, 12, 24, 48, 100],
    labels=["0-6 mo", "7-12 mo", "13-24 mo", "25-48 mo", "48+ mo"]
)

tenure_churn = df.groupby("tenure_bucket", observed=True)["churn"].apply(lambda s: (s == "Yes").mean() * 100)
print(tenure_churn.round(1))

plt.figure(figsize=(6, 4))
tenure_churn.plot(kind="bar", color="#55A868")
plt.ylabel("Churn Rate (%)")
plt.xlabel("")
plt.title("Churn Rate by Tenure")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
""")

# ----------------------------------------------------------------------
md("""## 5. Churn by service usage

Do customers without tech support / online security churn more? This
matters because it's an actionable retention lever (upsell these
services), not just a static demographic.""")

code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for ax, col in zip(axes, ["tech_support", "online_security"]):
    rates = df[df[col] != "No internet"].groupby(col)["churn"].apply(lambda s: (s == "Yes").mean() * 100)
    rates.plot(kind="bar", ax=ax, color="#8172B2")
    ax.set_title(f"Churn Rate by {col.replace('_', ' ').title()}")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.show()
""")

# ----------------------------------------------------------------------
md("## 6. Monthly charges vs. churn\n\nAre customers paying more more likely to leave?")

code("""plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="churn", y="monthly_charges", hue="churn", palette=["#4C72B0", "#DD8452"], legend=False)
plt.title("Monthly Charges by Churn Status")
plt.xlabel("Churned")
plt.ylabel("Monthly Charges (₹)")
plt.tight_layout()
plt.show()

df.groupby("churn")["monthly_charges"].describe()[["mean", "50%", "std"]].round(1)
""")

# ----------------------------------------------------------------------
md("## 7. Payment method vs. churn")

code("""payment_churn = df.groupby("payment_method")["churn"].apply(lambda s: (s == "Yes").mean() * 100).sort_values(ascending=False)
print(payment_churn.round(1))

plt.figure(figsize=(7, 4))
payment_churn.plot(kind="barh", color="#CCB974")
plt.xlabel("Churn Rate (%)")
plt.title("Churn Rate by Payment Method")
plt.tight_layout()
plt.show()
""")

# ----------------------------------------------------------------------
md("""## 8. Predictive modeling

Move from "what happened" to "who is most likely to churn next", so
retention efforts can be targeted rather than blanket.

### 8.1 Feature preparation""")

code("""model_df = df.drop(columns=["customer_id", "tenure_bucket"]).copy()

# Encode target
model_df["churn"] = (model_df["churn"] == "Yes").astype(int)

# Encode categorical features
cat_cols = model_df.select_dtypes(include=["object", "string"]).columns.tolist()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    model_df[col] = le.fit_transform(model_df[col])
    encoders[col] = le

X = model_df.drop(columns=["churn"])
y = model_df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Train churn rate: {y_train.mean():.1%}  |  Test churn rate: {y_test.mean():.1%}")
""")

# ----------------------------------------------------------------------
md("### 8.2 Logistic Regression (interpretable baseline)")

code("""from sklearn.preprocessing import StandardScaler

# Logistic Regression benefits from scaled features (tree models below don't need this)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

y_pred_lr = log_reg.predict(X_test_scaled)
y_proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

print("Logistic Regression Performance")
print(f"  Accuracy:  {accuracy_score(y_test, y_pred_lr):.3f}")
print(f"  Precision: {precision_score(y_test, y_pred_lr):.3f}")
print(f"  Recall:    {recall_score(y_test, y_pred_lr):.3f}")
print(f"  F1 Score:  {f1_score(y_test, y_pred_lr):.3f}")
print(f"  ROC-AUC:   {roc_auc_score(y_test, y_proba_lr):.3f}")
""")

# ----------------------------------------------------------------------
md("### 8.3 Random Forest (stronger, non-linear model)")

code("""rf = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced")
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

print("Random Forest Performance")
print(f"  Accuracy:  {accuracy_score(y_test, y_pred_rf):.3f}")
print(f"  Precision: {precision_score(y_test, y_pred_rf):.3f}")
print(f"  Recall:    {recall_score(y_test, y_pred_rf):.3f}")
print(f"  F1 Score:  {f1_score(y_test, y_pred_rf):.3f}")
print(f"  ROC-AUC:   {roc_auc_score(y_test, y_proba_rf):.3f}")
""")

# ----------------------------------------------------------------------
md("### 8.4 Model comparison — ROC curves")

code("""fig, ax = plt.subplots(figsize=(6, 5))

for name, proba in [("Logistic Regression", y_proba_lr), ("Random Forest", y_proba_rf)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison")
ax.legend()
plt.tight_layout()
plt.show()
""")

# ----------------------------------------------------------------------
md("### 8.5 Confusion matrix (Random Forest)")

code("""cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.title("Confusion Matrix — Random Forest")
plt.tight_layout()
plt.show()

print(classification_report(y_test, y_pred_rf, target_names=["No Churn", "Churn"]))
""")

# ----------------------------------------------------------------------
md("""## 9. Feature importance

Which features actually drive the Random Forest's predictions? This is
what turns a black-box model into something a business team can act on.""")

code("""importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure(figsize=(7, 5))
importances.head(10).sort_values().plot(kind="barh", color="#4C72B0")
plt.title("Top 10 Feature Importances — Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

importances.head(10)
""")

# ----------------------------------------------------------------------
md("""## 10. Business Recommendations

Based on the EDA and model findings above:

1. **Target month-to-month customers for contract upgrades.** They churn
   at the highest rate by a wide margin — even moving a portion to
   1-year contracts (with a modest incentive) should meaningfully cut
   overall churn, since contract type is consistently among the top
   predictive features.

2. **Intervene early — the first 6-12 months are the highest-risk window.**
   Consider a structured onboarding/check-in program in this period
   rather than waiting for churn signals to appear later.

3. **Upsell tech support and online security to at-risk segments.**
   Customers without these services churn more; bundling them (even at a
   discount) is both a retention lever and incremental revenue.

4. **Review the electronic check payment experience.** It's associated
   with elevated churn — likely a proxy for a weaker digital relationship
   with the company. Nudging these customers toward autopay/card
   payments may help.

5. **Use the trained model to score the active customer base monthly**
   and route the top-risk decile to a retention team, rather than
   applying retention offers uniformly (inefficient) or reactively
   (too late).

**Caveat:** this analysis is built on a synthetic dataset designed to
mirror realistic telecom churn patterns. Directional insights (contract
type, tenure, service usage as key drivers) reflect well-known industry
patterns, but exact percentages should be re-validated on real
company data before being used to justify budget decisions.
""")

# ----------------------------------------------------------------------
nb["cells"] = cells

with open("churn_analysis.ipynb", "w") as f:
    nbf.write(nb, f)

print(f"Notebook written with {len(cells)} cells -> churn_analysis.ipynb")

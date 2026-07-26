"""
generate_data.py
-----------------
Generates a synthetic telecom-style customer churn dataset
(data/telecom_churn.csv) with realistic, non-random churn signal baked in
(short tenure, month-to-month contracts, high monthly charges, and no
tech support meaningfully increase churn probability) so the notebook's
analysis and model actually have real patterns to find.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000

CONTRACT_TYPES = ["Month-to-month", "One year", "Two year"]
CONTRACT_WEIGHTS = [0.55, 0.25, 0.20]

INTERNET_TYPES = ["DSL", "Fiber optic", "No internet"]
INTERNET_WEIGHTS = [0.35, 0.45, 0.20]

PAYMENT_METHODS = ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]

YES_NO = ["Yes", "No"]


def generate():
    tenure_months = np.random.exponential(scale=24, size=N).clip(0, 72).round().astype(int)
    contract = np.random.choice(CONTRACT_TYPES, size=N, p=CONTRACT_WEIGHTS)
    internet_service = np.random.choice(INTERNET_TYPES, size=N, p=INTERNET_WEIGHTS)
    payment_method = np.random.choice(PAYMENT_METHODS, size=N)

    tech_support = np.where(
        internet_service == "No internet", "No internet",
        np.random.choice(YES_NO, size=N, p=[0.35, 0.65])
    )
    online_security = np.where(
        internet_service == "No internet", "No internet",
        np.random.choice(YES_NO, size=N, p=[0.35, 0.65])
    )
    paperless_billing = np.random.choice(YES_NO, size=N, p=[0.6, 0.4])
    senior_citizen = np.random.choice([0, 1], size=N, p=[0.84, 0.16])
    partner = np.random.choice(YES_NO, size=N, p=[0.48, 0.52])
    dependents = np.random.choice(YES_NO, size=N, p=[0.3, 0.7])

    base_charge = {
        "DSL": np.random.uniform(35, 65, N),
        "Fiber optic": np.random.uniform(65, 110, N),
        "No internet": np.random.uniform(18, 25, N),
    }
    monthly_charges = np.array([base_charge[svc][i] for i, svc in enumerate(internet_service)]).round(2)
    total_charges = (monthly_charges * tenure_months + np.random.uniform(0, 50, N)).round(2)

    # ---- Build churn probability from realistic drivers ----
    churn_score = np.zeros(N)

    churn_score += np.where(contract == "Month-to-month", 0.35, 0)
    churn_score += np.where(contract == "One year", 0.10, 0)
    churn_score += np.where(contract == "Two year", -0.15, 0)

    churn_score += np.clip((24 - tenure_months) / 24, -0.3, 0.4) * 0.5

    churn_score += np.where(tech_support == "No", 0.15, 0)
    churn_score += np.where(online_security == "No", 0.10, 0)

    churn_score += np.where(internet_service == "Fiber optic", 0.12, 0)  # higher price -> more churn
    churn_score += np.where(payment_method == "Electronic check", 0.12, 0)

    churn_score += np.where(senior_citizen == 1, 0.08, 0)
    churn_score += np.where(partner == "No", 0.05, 0)
    churn_score += (monthly_charges - monthly_charges.mean()) / monthly_charges.std() * 0.06

    churn_score += np.random.normal(0, 0.15, N)  # noise

    churn_prob = 1 / (1 + np.exp(-4 * (churn_score - churn_score.mean() - 0.28)))
    churn = (np.random.uniform(0, 1, N) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{10000+i}" for i in range(N)],
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure_months": tenure_months,
            "contract": contract,
            "internet_service": internet_service,
            "online_security": online_security,
            "tech_support": tech_support,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "churn": churn_label,
        }
    )
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/telecom_churn.csv", index=False)
    print(f"Generated {len(df)} rows -> data/telecom_churn.csv")
    print(df.head())
    print("\nChurn rate: {:.1f}%".format((df["churn"] == "Yes").mean() * 100))
    print("\nChurn rate by contract type:")
    print(df.groupby("contract")["churn"].apply(lambda s: (s == "Yes").mean() * 100).round(1))

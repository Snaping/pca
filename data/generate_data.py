import numpy as np
import pandas as pd

np.random.seed(42)


def generate_customer_data(n_customers=500, n_months=12):
    customers = []
    for cid in range(1, n_customers + 1):
        base_spending = np.random.uniform(1000, 20000)
        base_frequency = np.random.uniform(1, 50)
        base_recency = np.random.uniform(1, 365)

        cluster_type = np.random.choice(["high", "medium", "low", "dormant"], p=[0.2, 0.3, 0.35, 0.15])
        if cluster_type == "high":
            base_spending = np.random.uniform(15000, 25000)
            base_frequency = np.random.uniform(30, 60)
            base_recency = np.random.uniform(1, 30)
        elif cluster_type == "medium":
            base_spending = np.random.uniform(8000, 16000)
            base_frequency = np.random.uniform(15, 35)
            base_recency = np.random.uniform(10, 90)
        elif cluster_type == "low":
            base_spending = np.random.uniform(2000, 9000)
            base_frequency = np.random.uniform(3, 18)
            base_recency = np.random.uniform(30, 180)
        else:
            base_spending = np.random.uniform(500, 3000)
            base_frequency = np.random.uniform(0, 4)
            base_recency = np.random.uniform(150, 365)

        spending_trend = np.random.uniform(0.95, 1.05)
        freq_trend = np.random.uniform(0.95, 1.05)

        for month in range(1, n_months + 1):
            spending_noise = np.random.normal(0, base_spending * 0.08)
            freq_noise = np.random.normal(0, base_frequency * 0.08)
            recency_noise = np.random.normal(0, 15)

            monthly_spending = max(0, base_spending * (spending_trend ** month) + spending_noise)
            monthly_freq = max(0, base_frequency * (freq_trend ** month) + freq_noise)
            monthly_recency = max(1, min(365, base_recency + recency_noise + (month - 1) * 5))

            customers.append({
                "CustomerID": cid,
                "Month": month,
                "AnnualSpending": round(monthly_spending, 2),
                "Frequency": round(max(0, monthly_freq), 1),
                "Recency": round(monthly_recency, 0),
            })

    df = pd.DataFrame(customers)
    return df


def add_anomalies(df, n_anomalies=20):
    n = len(df)
    anomaly_indices = np.random.choice(n, size=n_anomalies, replace=False)
    df.loc[anomaly_indices, "AnnualSpending"] *= np.random.uniform(3.0, 5.0, n_anomalies)
    df.loc[anomaly_indices, "Frequency"] *= np.random.uniform(2.0, 4.0, n_anomalies)
    df.loc[anomaly_indices, "Recency"] = np.random.uniform(300, 400, n_anomalies)
    return df


def load_or_generate_data():
    import os
    data_path = os.path.join(os.path.dirname(__file__), "customer_data.csv")
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        df = generate_customer_data(n_customers=500, n_months=12)
        df = add_anomalies(df, n_anomalies=20)
        df.to_csv(data_path, index=False)
    return df
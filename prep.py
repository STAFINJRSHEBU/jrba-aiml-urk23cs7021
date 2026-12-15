import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# AI-assisted (Gemini), checked by me.
def clean_customers(raw):
    df = raw.copy()
    df = df.apply(lambda column: column.map(lambda value: value.strip() if isinstance(value, str) else value))

    for column in ("plan", "area_type"):
        if column in df:
            df[column] = df[column].str.title()

    df["monthly_fee"] = (
        df["monthly_fee"].astype(str).str.replace(r"(?i)Rs", "", regex=True)
        .str.replace(",", "", regex=False).str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(df["monthly_fee"], errors="coerce").astype("Int64")

    if pd.api.types.is_numeric_dtype(df["churned"]):
        df["churned"] = pd.to_numeric(df["churned"], errors="coerce")
    else:
        df["churned"] = df["churned"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    df = df.dropna(subset=["churned"])
    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df = df[df["tenure_months"].notna() & (df["tenure_months"] >= 1)]
    df["tenure_months"] = df["tenure_months"].astype(int)

    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"].replace("", pd.NA), errors="coerce")

    for column in ("outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"):
        df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).astype(int)

    original_columns = [
        "customer_id", "area", "area_type", "plan", "monthly_fee", "tenure_months",
        "avg_speed_mbps", "outages_last_3m", "support_calls_last_3m",
        "late_payments_last_6m", "payment_mode", "final_bill_raised", "churned",
    ]
    df = df[original_columns].reset_index(drop=True)
    df["monthly_fee"] = df["monthly_fee"].astype(int)
    df["churned"] = df["churned"].astype(int)
    return df


def churn_rate_by(df, column):
    result = df.groupby(column)["churned"].mean().mul(100).round(1)
    if pd.api.types.is_numeric_dtype(result.index):
        return result.sort_index()
    return result.sort_index(key=lambda index: index.astype(str).str.lower())


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data/customers.csv"
    raw = load_raw(path)
    clean = clean_customers(raw)

    import os
    os.makedirs("out", exist_ok=True)
    clean.to_csv("out/customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    payment = churn_rate_by(clean, "payment_mode")
    payment.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Churn % by payment mode")
    axes[0].set_ylabel("Churn %")
    calls = churn_rate_by(clean, "support_calls_last_3m")
    calls.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Churn % by support calls")
    axes[1].set_ylabel("Churn %")
    plt.tight_layout()
    plt.savefig("out/eda.png")
    plt.close(fig)

    print("Raw rows:", len(raw))
    print("Clean rows:", len(clean))
    print("Churn rate: {:.1f}%".format(clean["churned"].mean() * 100))
    print("Missing avg_speed_mbps:", int(clean["avg_speed_mbps"].isna().sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

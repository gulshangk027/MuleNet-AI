"""
MuleNet AI - Synthetic Dataset Generator
Uses only numpy + pandas (no external dependencies)
"""
import pandas as pd
import numpy as np
import random, os

np.random.seed(42)
random.seed(42)

FIRST = ["Rahul","Priya","Amit","Sunita","Vikram","Neha","Rajesh","Pooja","Suresh","Kavita",
         "Mohit","Deepa","Arun","Sonia","Kapil","Meena","Dinesh","Rekha","Ashok","Nisha"]
LAST  = ["Kumar","Sharma","Singh","Verma","Gupta","Patel","Yadav","Jha","Mishra","Pandey",
         "Shah","Mehta","Joshi","Trivedi","Sinha","Tiwari","Dubey","Rao","Nair","Pillai"]

def fake_name():
    return f"{random.choice(FIRST)} {random.choice(LAST)}"

def generate_dataset(n_accounts=5000, mule_ratio=0.08):
    print(f"Generating {n_accounts} accounts ({int(n_accounts*mule_ratio)} mule accounts)...")
    records = []
    for i in range(n_accounts):
        is_mule = 1 if random.random() < mule_ratio else 0
        if is_mule:
            r = dict(
                account_age_days     = random.randint(5, 30),
                avg_txn_amount       = round(random.uniform(50000, 500000), 2),
                daily_txn_freq       = random.randint(15, 60),
                inbound_ratio        = round(random.uniform(0.70, 0.95), 3),
                unique_senders       = random.randint(10, 50),
                geo_diversity        = random.randint(4, 15),
                withdrawal_freq      = random.randint(5, 20),
                upi_ratio            = round(random.uniform(0.60, 1.00), 3),
                credit_debit_gap_hr  = round(random.uniform(0.1, 3.0), 2),
                night_txn_ratio      = round(random.uniform(0.40, 0.90), 3),
                dormancy_flag        = random.randint(0, 1),
                reversal_count       = random.randint(0, 8),
                device_count         = random.randint(3, 10),
                kyc_score            = round(random.uniform(0.10, 0.55), 3),
                network_flag         = random.randint(1, 5),
                lifestyle_ratio      = round(random.uniform(0.00, 0.08), 3),
                intl_flag            = random.randint(0, 1),
                balance_velocity     = round(random.uniform(0.70, 0.99), 3),
                round_amt_ratio      = round(random.uniform(0.60, 0.95), 3),
                new_counterparty_ratio = round(random.uniform(0.60, 0.95), 3),
                monthly_zscore       = round(random.uniform(2.5, 8.0), 3),
            )
        else:
            r = dict(
                account_age_days     = random.randint(90, 3650),
                avg_txn_amount       = round(random.uniform(500, 50000), 2),
                daily_txn_freq       = random.randint(1, 10),
                inbound_ratio        = round(random.uniform(0.30, 0.60), 3),
                unique_senders       = random.randint(1, 8),
                geo_diversity        = random.randint(1, 3),
                withdrawal_freq      = random.randint(0, 3),
                upi_ratio            = round(random.uniform(0.10, 0.50), 3),
                credit_debit_gap_hr  = round(random.uniform(12, 720), 2),
                night_txn_ratio      = round(random.uniform(0.00, 0.25), 3),
                dormancy_flag        = 0,
                reversal_count       = random.randint(0, 1),
                device_count         = random.randint(1, 2),
                kyc_score            = round(random.uniform(0.70, 1.00), 3),
                network_flag         = 0,
                lifestyle_ratio      = round(random.uniform(0.30, 0.85), 3),
                intl_flag            = random.randint(0, 1),
                balance_velocity     = round(random.uniform(0.05, 0.35), 3),
                round_amt_ratio      = round(random.uniform(0.05, 0.30), 3),
                new_counterparty_ratio = round(random.uniform(0.05, 0.25), 3),
                monthly_zscore       = round(random.uniform(0.0, 1.5), 3),
            )
        r['account_id']     = f"ACC{100000+i}"
        r['account_holder'] = fake_name()
        r['risk_score']     = 0
        r['is_mule']        = is_mule
        records.append(r)

    df = pd.DataFrame(records)
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/transactions.csv', index=False)
    print(f"Saved: data/transactions.csv  ({len(df)} rows, {df['is_mule'].sum()} mules)")
    return df

if __name__ == "__main__":
    df = generate_dataset(5000)
    print(df[['account_id','account_holder','is_mule','avg_txn_amount']].head(5))

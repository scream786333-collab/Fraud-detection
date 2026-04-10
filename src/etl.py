import sqlite3
import pandas as pd
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/transaction.csv")
df = df.ffill()

scaler = StandardScaler()
df["Amount"] = scaler.fit_transform(df[["Amount"]])

conn = sqlite3.connect("database/fraud_detection.db")
df.to_sql("transactions", conn, if_exists="replace", index=False)
conn.close()

print("ETL process completed.")
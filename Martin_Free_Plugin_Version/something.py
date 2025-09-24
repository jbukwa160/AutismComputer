import pandas as pd

# Load raw JSON
df_json = pd.read_json("log.json", lines=True)

# Load our parquet
df_parq = pd.read_parquet("tm_sessions.parquet")

print("JSON shape:", df_json.shape)
print("Parquet shape:", df_parq.shape)

# Compare first few rows
print("JSON sample:\n", df_json.head(3))
print("Parquet sample:\n", df_parq.head(3))

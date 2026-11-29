import pandas as pd
from sklearn.model_selection import train_test_split

# Load labeled data
df = pd.read_csv("../data/processed/train_labeled.csv")

# Split by unique engine_id to prevent time-series data leakage
engine_ids = df["engine_id"].unique()
train_engines, test_engines = train_test_split(
    engine_ids,
    test_size=0.2,
    random_state=42
)

train_df = df[df["engine_id"].isin(train_engines)]
test_df = df[df["engine_id"].isin(test_engines)]

# Drop engine_id, target (failure), and RUL (prevents target leakage)
cols_to_drop = ["engine_id", "failure", "RUL"]
X_train = train_df.drop(columns=cols_to_drop, errors="ignore")
y_train = train_df["failure"]

X_test = test_df.drop(columns=cols_to_drop, errors="ignore")
y_test = test_df["failure"]

# Save splits
X_train.to_csv("../data/processed/X_train.csv", index=False)
y_train.to_csv("../data/processed/y_train.csv", index=False)
X_test.to_csv("../data/processed/X_test.csv", index=False)
y_test.to_csv("../data/processed/y_test.csv", index=False)

print("Train shape:", X_train.shape, y_train.shape)
print("Test shape:", X_test.shape, y_test.shape)
print("Features used:", list(X_train.columns))
import pandas as pd
import json
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from datetime import datetime

# ---------------- LOAD DATA ---------------- #
df = pd.read_csv("cars.csv")

# Normalize column names
df.columns = df.columns.str.lower()

# ---------------- CREATE YEAR FROM VEHICLE AGE ---------------- #
current_year = datetime.now().year
df["year"] = current_year - df["vehicle_age"]

# ---------------- LOAD ENCODINGS ---------------- #
with open("encdata.json", "r") as f:
    enc = json.load(f)

# ---------------- FILTER VALID ROWS ---------------- #
df = df[
    df["brand"].isin(enc["Make"]) &
    df["model"].isin(enc["Model"]) &
    df["fuel_type"].isin(enc["Fuel"]) &
    df["transmission_type"].isin(enc["Transmission"])
]

# ---------------- ENCODE CATEGORICAL FEATURES ---------------- #
df["make_enc"] = df["brand"].map(enc["Make"])
df["model_enc"] = df["model"].map(enc["Model"])
df["fuel_enc"] = df["fuel_type"].map(enc["Fuel"])
df["trans_enc"] = df["transmission_type"].map(enc["Transmission"])

# ---------------- ASSUMED CONSTANT FEATURES ---------------- #
df["city_enc"] = 0        # Delhi
df["docs_enc"] = 1        # Original documents
df["assembly_enc"] = 1    # Local assembly

# ---------------- FEATURE MATRIX ---------------- #
X = df[[
    "year",
    "km_driven",
    "make_enc",
    "model_enc",
    "fuel_enc",
    "city_enc",
    "docs_enc",
    "assembly_enc",
    "trans_enc"
]]

# Target (already in INR)
y = df["selling_price"]

# ---------------- TRAIN / TEST SPLIT ---------------- #
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- TRAIN MODEL ---------------- #
model = LinearRegression()
model.fit(X_train, y_train)

print("Training R² score:", model.score(X_test, y_test))

# ---------------- SAVE MODEL ---------------- #
with open("model.pickle", "wb") as f:
    pickle.dump(model, f)

print("✅ model.pickle retrained successfully")

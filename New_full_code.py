import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

TRAIN_FILE = "train.csv"
TEST_FILE  = "test.csv"
INPUT_FILE = "housing.csv"   # we'll use test features as input for inference

def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

if not os.path.exists(MODEL_FILE):
    # TRAINING PHASE
    housing = pd.read_csv("housing.csv")

    # Stratify key (income category)
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_idx, test_idx in split.split(housing, housing["income_cat"]):
        train_set = housing.iloc[train_idx].drop("income_cat", axis=1).copy()
        test_set  = housing.iloc[test_idx].drop("income_cat", axis=1).copy()

    # Save train/test for checking
    train_set.to_csv(TRAIN_FILE, index=False)
    test_set.to_csv(TEST_FILE, index=False)

    # Save inference input (test features only, without label)
    test_features = test_set.drop("median_house_value", axis=1)
    test_features.to_csv(INPUT_FILE, index=False)

    # ✅ CHECKS
    print("Train rows:", len(train_set), " Test rows:", len(test_set))
    print("Train shape:", train_set.shape, " Test shape:", test_set.shape)
    print("\nMissing values in train:\n", train_set.isna().sum().sort_values(ascending=False).head(10))
    print("\nMissing values in test:\n", test_set.isna().sum().sort_values(ascending=False).head(10))

    # Compare stratification distribution roughly
    def income_cat_dist(df):
        temp = df.copy()
        temp["income_cat"] = pd.cut(
            temp["median_income"],
            bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
            labels=[1, 2, 3, 4, 5]
        )
        return temp["income_cat"].value_counts(normalize=True).sort_index()

    print("\nIncome_cat distribution (full):\n", income_cat_dist(housing.drop("income_cat", axis=1)))
    print("\nIncome_cat distribution (train):\n", income_cat_dist(train_set))
    print("\nIncome_cat distribution (test):\n", income_cat_dist(test_set))

    # Training
    housing_labels = train_set["median_house_value"].copy()
    housing_features = train_set.drop("median_house_value", axis=1)

    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("\n✅ Model trained and saved.")
    print(f"Saved: {TRAIN_FILE}, {TEST_FILE}, {INPUT_FILE}")

else:
    # INFERENCE PHASE
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv(INPUT_FILE)
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)

    output = input_data.copy()
    output["median_house_value"] = predictions
    output.to_csv("output.csv", index=False)

    print("✅ Inference complete. Results saved to output.csv")

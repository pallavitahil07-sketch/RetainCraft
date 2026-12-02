import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

MODEL_JOBLIB_PATH = Path("retaincraft_triage_model.joblib")
DL_WEIGHTS_PATH = Path("retaincraft_dl_head.pt")

URGENCY_TO_ID = {"Low Risk": 0, "At Risk": 1, "High Urgency": 2}
ID_TO_URGENCY = {0: "Low Risk", 1: "At Risk", 2: "High Urgency"}


class RetentionNeuralNet(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def build_training_dataset(csv_path: str | None = None) -> pd.DataFrame:
    if csv_path and Path(csv_path).exists():
        print(f"Loading training dataset from {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        print("Generating labeled retention & review training dataset...")
        samples = [
            ("Great product, fast delivery and works smoothly every day", 799.0, 2.0, "Electronics", "Bengaluru", "Low Risk"),
            ("Loved the quality, arrived right on time and fits nicely", 1299.0, 2.0, "Fashion", "Mumbai", "Low Risk"),
            ("Super helpful support team and authentic item", 2499.0, 3.0, "Beauty", "Delhi", "Low Risk"),
            ("Fresh items, neat packaging and smooth checkout experience", 649.0, 1.0, "Groceries", "Pune", "Low Risk"),
            ("Reliable build quality, very satisfied with this purchase", 1899.0, 3.0, "Electronics", "Hyderabad", "Low Risk"),
            ("Sizing runs a bit tight and delivery took an extra day", 1499.0, 5.0, "Fashion", "Bengaluru", "At Risk"),
            ("Could be improved, outer box had a minor dent on arrival", 1199.0, 4.0, "Home", "Chennai", "At Risk"),
            ("Average finish for the price, support took two days to reply", 1699.0, 6.0, "Electronics", "Jaipur", "At Risk"),
            ("Slightly flimsy strap but overall usable for casual wear", 899.0, 5.0, "Fashion", "Kolkata", "At Risk"),
            ("Tracking update was slow and delivery came four days late", 2199.0, 6.0, "Lifestyle", "Bengaluru", "At Risk"),
            ("Product arrived broken and leaking inside the parcel", 2999.0, 9.0, "Electronics", "Mumbai", "High Urgency"),
            ("Counterfeit item received, completely fake and want refund", 3499.0, 10.0, "Beauty", "Delhi", "High Urgency"),
            ("Burnt smell and heating issue on first use, very dangerous", 1999.0, 8.0, "Appliances", "Bengaluru", "High Urgency"),
            ("Worst experience ever, delivery delayed two weeks and refund refused", 4599.0, 14.0, "Electronics", "Pune", "High Urgency"),
            ("Missing main part in the box and customer care closed ticket", 2799.0, 9.0, "Home", "Hyderabad", "High Urgency"),
        ]
        rows = []
        rng = np.random.default_rng(42)
        for rep in range(18):
            for text, price, days, cat, city, label in samples:
                jitter_price = max(199.0, round(float(price) * float(rng.uniform(0.8, 1.25)), 1))
                jitter_days = max(1.0, round(float(days) + float(rng.integers(-1, 3)), 1))
                suffix = "" if rep % 2 == 0 else " Please check urgently."
                rows.append(
                    {
                        "review_text": f"{text}{suffix}",
                        "price_inr": jitter_price,
                        "days_since_delivery": jitter_days,
                        "category": cat,
                        "city": city,
                        "urgency_label": label,
                    }
                )
        df = pd.DataFrame(rows)

    if "urgency_label" not in df.columns:
        urgent_words = ("broken", "damaged", "fake", "counterfeit", "burnt", "worst", "leaking", "refused", "missing")
        risk_words = ("tight", "improved", "dent", "average", "flimsy", "late", "slow", "delay")
        labels = []
        for txt, d_val in zip(df["review_text"].astype(str).str.lower(), pd.to_numeric(df["days_since_delivery"], errors="coerce").fillna(3.0)):
            if any(w in txt for w in urgent_words) or d_val >= 8.0:
                labels.append("High Urgency")
            elif any(w in txt for w in risk_words) or d_val >= 4.0:
                labels.append("At Risk")
            else:
                labels.append("Low Risk")
        df["urgency_label"] = labels

    return df


def train_models(df: pd.DataFrame):
    torch.manual_seed(42)
    np.random.seed(42)

    features_df = pd.DataFrame(
        {
            "review_text": df["review_text"].fillna("").astype(str),
            "price_inr": pd.to_numeric(df["price_inr"], errors="coerce").fillna(1499.0),
            "days_since_delivery": pd.to_numeric(df["days_since_delivery"], errors="coerce").fillna(3.0),
            "category": df["category"].fillna("General").astype(str),
            "city": df["city"].fillna("Bengaluru").astype(str),
        }
    )
    y_str = df["urgency_label"].astype(str)
    y_int = y_str.map(URGENCY_TO_ID).fillna(1).astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        features_df, y_int, test_size=0.2, random_state=42, stratify=y_int
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", TfidfVectorizer(max_features=300, ngram_range=(1, 2)), "review_text"),
            ("num", StandardScaler(), ["price_inr", "days_since_delivery"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["category", "city"]),
        ]
    )

    ml_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", RandomForestClassifier(n_estimators=180, random_state=42, class_weight="balanced")),
        ]
    )

    print("Training scikit-learn RandomForest triage pipeline...")
    ml_pipeline.fit(X_train, y_train)
    ml_preds = ml_pipeline.predict(X_test)
    ml_acc = accuracy_score(y_test, ml_preds)
    ml_f1 = f1_score(y_test, ml_preds, average="weighted")
    print(f"ML Pipeline -> Test Accuracy: {ml_acc:.4f} | Weighted F1: {ml_f1:.4f}")

    joblib.dump(ml_pipeline, MODEL_JOBLIB_PATH)
    print(f"Saved ML model to {MODEL_JOBLIB_PATH}")

    X_train_dense = ml_pipeline.named_steps["prep"].transform(X_train)
    X_test_dense = ml_pipeline.named_steps["prep"].transform(X_test)
    if hasattr(X_train_dense, "toarray"):
        X_train_dense = X_train_dense.toarray()
    if hasattr(X_test_dense, "toarray"):
        X_test_dense = X_test_dense.toarray()

    input_dim = int(X_train_dense.shape[1])
    dl_model = RetentionNeuralNet(input_dim=input_dim, num_classes=3)
    optimizer = torch.optim.Adam(dl_model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(
        torch.tensor(X_train_dense, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=True)

    print("Training PyTorch Deep Learning retention neural network...")
    dl_model.train()
    for _ in range(35):
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = dl_model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    dl_model.eval()
    with torch.no_grad():
        test_logits = dl_model(torch.tensor(X_test_dense, dtype=torch.float32))
        dl_preds = torch.argmax(test_logits, dim=1).numpy()
    dl_acc = accuracy_score(y_test, dl_preds)
    dl_f1 = f1_score(y_test, dl_preds, average="weighted")
    print(f"DL Neural Net -> Test Accuracy: {dl_acc:.4f} | Weighted F1: {dl_f1:.4f}")

    torch.save(
        {
            "state_dict": dl_model.state_dict(),
            "input_dim": input_dim,
            "num_classes": 3,
            "metrics": {
                "ml_accuracy": round(float(ml_acc), 4),
                "ml_f1": round(float(ml_f1), 4),
                "dl_accuracy": round(float(dl_acc), 4),
                "dl_f1": round(float(dl_f1), 4),
            },
        },
        DL_WEIGHTS_PATH,
    )
    print(f"Saved PyTorch DL weights to {DL_WEIGHTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RetainCraft ML and DL models")
    parser.add_argument("--csv", type=str, default=None, help="Optional labeled CSV path")
    args = parser.parse_args()
    dataset_df = build_training_dataset(args.csv)
    train_models(dataset_df)
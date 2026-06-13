from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

def main():
    # 1. Load data
    data_path = os.path.join("data", "flood_dataset_classification.csv")
    df = pd.read_csv(data_path)
    print("Dataset loaded:", df.shape)
    print("Columns:", list(df.columns))

    # 2. AUTO-DETECT features (use all numeric columns except id and target)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove common non-feature columns
    exclude_cols = ['id']
    if 'FloodProbability' in numeric_cols:
        target_col = 'FloodProbability'
        exclude_cols.append('FloodProbability')
    else:
        target_col = numeric_cols[-1]  # Last numeric column as target
        print(f"Using '{target_col}' as target")
    
    feature_cols = [col for col in numeric_cols if col not in exclude_cols]
    print(f"Using {len(feature_cols)} features: {feature_cols[:5]}...")

    # Convert to binary classification (threshold 0.5)
    df['occurred'] = (df[target_col] > 0.5).astype(int)
    X = df[feature_cols]
    y = df['occurred']

    print("Features shape:", X.shape)
    print("Target distribution:\n", y.value_counts())

    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
    )

    # 4. Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train Random Forest
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        class_weight="balanced"
    )
    rf.fit(X_train_scaled, y_train)

    # 6. Evaluate
    y_pred = rf.predict(X_test_scaled)
    y_proba = rf.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Model Accuracy: {acc:.4f} ({acc*100:.2f}%)")

    # 7. Ensure folders exist
    os.makedirs("models", exist_ok=True)
    os.makedirs(os.path.join("static", "plots"), exist_ok=True)

    # 8. Save model, scaler, and feature names
    joblib.dump(rf, os.path.join("models", "flood_model.pkl"))
    joblib.dump(scaler, os.path.join("models", "scaler.pkl"))
    joblib.dump(feature_cols, os.path.join("models", "feature_cols.pkl"))
    print("✅ Model, scaler, and features saved!")

    # 9. Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Flood", "Flood"],
                yticklabels=["No Flood", "Flood"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix (Accuracy={acc:.2f})")
    cm_path = os.path.join("static", "plots", "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150, bbox_inches='tight')
    plt.close()

    # 10. ROC curve plot
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, linewidth=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    roc_path = os.path.join("static", "plots", "roc_curve.png")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=150, bbox_inches='tight')
    plt.close()

    # 11. Feature importance plot (top 10)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(indices)), importances[indices], align="center")
    plt.xticks(range(len(indices)), np.array(feature_cols)[indices], rotation=45, ha="right")
    plt.title("Top 10 Feature Importances (Random Forest)")
    plt.ylabel("Importance")
    plt.tight_layout()
    fi_path = os.path.join("static", "plots", "feature_importance.png")
    plt.savefig(fi_path, dpi=150, bbox_inches='tight')
    plt.close()

    print("✅ All plots saved!")
    print(f"📁 Files: {cm_path}, {roc_path}, {fi_path}")

if __name__ == "__main__":
    main()

from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

def save_classification_results(y_true, y_pred, class_names, label, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics = {"condition":label, "accuracy":accuracy_score(y_true,y_pred),
               "weighted_precision":p, "weighted_recall":r, "weighted_f1":f1}
    pd.DataFrame([metrics]).to_csv(out/f"{label}_metrics.csv", index=False)
    report = classification_report(y_true,y_pred,target_names=class_names,
                                   output_dict=True,zero_division=0)
    pd.DataFrame(report).transpose().to_csv(out/f"{label}_classification_report.csv")
    cm = confusion_matrix(y_true,y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix: {label}")
    plt.tight_layout(); plt.savefig(out/f"{label}_confusion_matrix.png", dpi=200); plt.close()
    return metrics

def save_history(history, out_dir):
    df = pd.DataFrame(history); df.to_csv(Path(out_dir)/"training_history.csv", index=False)
    for metric in ["loss","acc"]:
        plt.figure(figsize=(7,4))
        plt.plot(df.epoch, df[f"train_{metric}"], label=f"Train {metric}")
        plt.plot(df.epoch, df[f"val_{metric}"], label=f"Validation {metric}")
        plt.xlabel("Epoch"); plt.ylabel(metric); plt.legend(); plt.title("Fine-tuning history")
        plt.tight_layout(); plt.savefig(Path(out_dir)/f"training_{metric}.png", dpi=200); plt.close()

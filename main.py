from pathlib import Path
import json, torch, numpy as np, pandas as pd
from src.dataset import prepare_splits, make_loaders
from src.model import build_model, freeze_backbone, unfreeze_layer4_and_head
from src.train import fit_model
from src.feature_extraction import extract_features, evaluate_linear_probe
from src.evaluation import save_classification_results, save_history
from src.visualization import plot_embeddings

RAW_DIR = "dataset"
SPLIT_DIR = "data_split"
OUT_DIR = Path("results")

def main():
    OUT_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    prepare_splits(RAW_DIR, SPLIT_DIR)
    train_loader, val_loader, test_loader, classes, class_to_idx = make_loaders(
        SPLIT_DIR, batch_size=32
    )
    print("Classes:", classes)
    (OUT_DIR/"class_mapping.json").write_text(json.dumps(class_to_idx, indent=2))

    # CONDITION 1: original ImageNet weights, no backbone modification.
    model = build_model(len(classes), pretrained=True).to(device)
    # Extract train/test features from the original ImageNet model.
    before_train_x, before_train_y = extract_features(model, train_loader, device)
    before_test_x, before_test_y = extract_features(model, test_loader, device)
    _, before_acc, _, before_pred = evaluate_linear_probe(
        before_train_x, before_train_y, before_test_x, before_test_y, classes
    )
    before_metrics = save_classification_results(
        before_test_y, before_pred, classes, "before_finetuning", OUT_DIR
    )
    plot_embeddings(before_test_x, before_test_y, classes, "before", OUT_DIR)

    # CONDITION 2: train classifier head, then fine-tune deeper ResNet layer4 + head.
    model = build_model(len(classes), pretrained=True).to(device)
    freeze_backbone(model)
    model, _ = fit_model(model, train_loader, val_loader, device,
                         epochs=4, lr=1e-3, save_path=str(OUT_DIR/"head_best.pth"))
    unfreeze_layer4_and_head(model)
    model, history = fit_model(model, train_loader, val_loader, device,
                               epochs=12, lr=1e-4,
                               save_path=str(OUT_DIR/"best_finetuned_model.pth"))
    save_history(history, OUT_DIR)

    after_train_x, after_train_y = extract_features(model, train_loader, device)
    after_test_x, after_test_y = extract_features(model, test_loader, device)
    # Fine-tuned model's own classifier predictions.
    model.eval()
    all_preds = []
    with torch.no_grad():
        for x, _ in test_loader:
            all_preds.extend(model(x.to(device)).argmax(1).cpu().numpy())
    after_pred = np.asarray(all_preds)
    after_metrics = save_classification_results(
        after_test_y, after_pred, classes, "after_finetuning", OUT_DIR
    )
    plot_embeddings(after_test_x, after_test_y, classes, "after", OUT_DIR)

    # Quantitative feature compactness/separation proxy: silhouette score.
    from sklearn.metrics import silhouette_score
    def silhouette(x, y):
        if len(np.unique(y)) < 2 or len(y) < 3: return float("nan")
        sample = min(2000, len(y))
        return float(silhouette_score(x, y, sample_size=sample, random_state=42))
    summary = pd.DataFrame([
        {**before_metrics, "feature_silhouette":silhouette(before_test_x,before_test_y)},
        {**after_metrics, "feature_silhouette":silhouette(after_test_x,after_test_y)}
    ])
    summary.to_csv(OUT_DIR/"before_after_comparison.csv", index=False)
    print("\nBEFORE vs AFTER")
    print(summary.to_string(index=False))
    print(f"\nAll results saved in: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()

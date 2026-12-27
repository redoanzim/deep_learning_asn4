import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

@torch.no_grad()
def extract_features(model, loader, device):
    model.eval()
    features, labels = [], []
    def hook_fn(module, inputs, output):
        captured["feature"] = output.flatten(1).detach()
    captured = {}
    handle = model.avgpool.register_forward_hook(hook_fn)
    for x, y in loader:
        model(x.to(device))
        features.append(captured["feature"].cpu().numpy())
        labels.append(y.numpy())
    handle.remove()
    return np.concatenate(features), np.concatenate(labels)

def evaluate_linear_probe(train_x, train_y, test_x, test_y, class_names):
    """Train a simple classifier on frozen ImageNet embeddings (before fine-tuning)."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=42
    ))
    clf.fit(train_x, train_y)
    pred = clf.predict(test_x)
    return clf, accuracy_score(test_y, pred), classification_report(
        test_y, pred, target_names=class_names, output_dict=True, zero_division=0
    ), pred

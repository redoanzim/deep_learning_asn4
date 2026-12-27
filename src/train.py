import copy, torch
import torch.nn as nn
from tqdm import tqdm

def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    for x, y in tqdm(loader, leave=False):
        x, y = x.to(device), y.to(device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / max(total,1), correct / max(total,1)

def fit_model(model, train_loader, val_loader, device, epochs=12, lr=1e-3,
              save_path="outputs/best_model.pth"):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.3
    )
    best_acc, best_state, history = -1, None, []
    for epoch in range(epochs):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va_acc)
        history.append({"epoch":epoch+1, "train_loss":tr_loss, "train_acc":tr_acc,
                        "val_loss":va_loss, "val_acc":va_acc})
        print(f"Epoch {epoch+1}/{epochs} | train acc {tr_acc:.4f} | val acc {va_acc:.4f}")
        if va_acc > best_acc:
            best_acc, best_state = va_acc, copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)
    if best_state is not None: model.load_state_dict(best_state)
    return model, history

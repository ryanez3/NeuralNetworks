import copy
import json
import random
from pathlib import Path
import argparse

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="./experiments/exp0_baseline.json")
    args = parser.parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        return json.load(f)

CONFIG = load_config()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transforms(img_size, aug_preset):
    # imagenet mean/std, needed for resnet and fine for our cnn too
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tfms = [transforms.Resize((img_size, img_size))]

    if aug_preset == "light_traffic":
        # small changes only. No horizontal flip, it would swap left/right signs
        train_tfms.extend([
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        ])
    elif aug_preset != "none":
        raise ValueError(f"Unknown aug_preset: {aug_preset}")

    train_tfms.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    # val/test: resize + normalize only, no augmentation
    eval_tfms = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return transforms.Compose(train_tfms), eval_tfms


def compute_class_weights(train_dataset, device):
    counts = np.bincount(train_dataset.targets, minlength=len(train_dataset.classes))
    counts = np.maximum(counts, 1)  # avoid dividing by 0
    weights = len(train_dataset.targets) / (len(train_dataset.classes) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)

'''
def check_same_classes(train_ds, other_ds, name):
    # ImageFolder takes the classes from the folders, so if a class has no
    # samples in val/test the label indices shift and the metrics are wrong
    if train_ds.class_to_idx != other_ds.class_to_idx:
        missing = set(train_ds.classes) - set(other_ds.classes)
        raise RuntimeError(f"'{name}' is missing classes that train has: {sorted(missing)}")'''
class FixedImageFolder(datasets.ImageFolder):
    """ImageFolder que usa una lista fija de clases, aunque falten carpetas."""
    def __init__(self, root, classes, **kwargs):
        self._fixed_classes = classes
        super().__init__(root, allow_empty=True, **kwargs)

    def find_classes(self, directory):
        return self._fixed_classes, {c: i for i, c in enumerate(self._fixed_classes)}


class SimpleSignCNN(nn.Module):
    def __init__(self, num_classes, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),  # fixed 2x2 output, so img_size can change
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128 * 2 * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(cfg, num_classes, device):
    name = cfg["model_name"]
    if name == "simple_cnn":
        model = SimpleSignCNN(num_classes=num_classes, dropout=cfg["dropout"])
    elif name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if cfg["pretrained"] else None
        model = models.resnet18(weights=weights)
        # replace the last layer, ours has a different number of classes
        model.fc = nn.Sequential(
            nn.Dropout(cfg["dropout"]),
            nn.Linear(model.fc.in_features, num_classes),
        )
    else:
        raise ValueError(f"Unsupported model_name: {name}")

    return model.to(device)


def build_optimizer(cfg, model):
    opt_name = cfg["optimizer"].lower()
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if opt_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=cfg["lr"],
            momentum=cfg["momentum"],
            weight_decay=cfg["weight_decay"],
        )
    raise ValueError(f"Unsupported optimizer: {cfg['optimizer']}")


# trains if an optimizer is passed, otherwise just evaluates
def run_epoch(model, loader, criterion, device, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds = []
    all_targets = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)  # undo the batch mean
            all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = accuracy_score(all_targets, all_preds)
    # macro F1 because the classes are very imbalanced, accuracy alone hides that
    macro_f1 = f1_score(all_targets, all_preds, average="macro",
                    labels=np.unique(all_targets), zero_division=0)
    return avg_loss, acc, macro_f1


def main():
    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Experiment: {CONFIG['experiment_name']}")

    data_root = Path(CONFIG["data_dir"])
    train_tfms, eval_tfms = get_transforms(CONFIG["img_size"], CONFIG["aug_preset"])

    # folders made by preparer.py
    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tfms)
    val_ds = FixedImageFolder(data_root / "val", train_ds.classes, transform=eval_tfms)
    test_ds = FixedImageFolder(data_root / "test", train_ds.classes, transform=eval_tfms)
    #this will work with read_v2
    '''
    val_ds = datasets.ImageFolder(data_root / "val", transform=eval_tfms)
    test_ds = datasets.ImageFolder(data_root / "test", transform=eval_tfms)
    '''
    #check_same_classes(train_ds, val_ds, "val")
    #check_same_classes(train_ds, test_ds, "test")

    num_classes = len(train_ds.classes)
    print(f"Samples -> train: {len(train_ds)} | val: {len(val_ds)} | test: {len(test_ds)} | classes: {num_classes}")

    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True,
                              num_workers=CONFIG["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False,
                            num_workers=CONFIG["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=CONFIG["batch_size"], shuffle=False,
                             num_workers=CONFIG["num_workers"])

    model = build_model(CONFIG, num_classes=num_classes, device=device)

    if CONFIG["use_class_weights"]:
        criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_ds, device))
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(CONFIG, model)

    best_val_f1 = -1.0
    best_weights = copy.deepcopy(model.state_dict())
    history = []

    for epoch in range(1, CONFIG["epochs"] + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion, device)

        history.append({
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "train_macro_f1": tr_f1,
            "val_loss": va_loss,
            "val_acc": va_acc,
            "val_macro_f1": va_f1,
        })

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']:02d} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.3f} F1: {tr_f1:.3f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.3f} F1: {va_f1:.3f}"
        )

        # keep the best epoch on val, not the last one
        if va_f1 > best_val_f1:
            best_val_f1 = va_f1
            best_weights = copy.deepcopy(model.state_dict())

    exp_dir = Path(CONFIG["output_dir"]) / CONFIG["experiment_name"]
    exp_dir.mkdir(parents=True, exist_ok=True)

    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), exp_dir / "best_model.pt")

    # test is only used here, once, after picking the model on val
    test_loss, test_acc, test_f1 = run_epoch(model, test_loader, criterion, device)
    print(f"\n[TEST - best model on val] Loss: {test_loss:.4f} | Acc: {test_acc:.3f} | Macro-F1: {test_f1:.3f}")

    summary = {
        "config": CONFIG,
        "best_val_macro_f1": best_val_f1,
        "test_metrics": {
            "loss": test_loss,
            "accuracy": test_acc,
            "macro_f1": test_f1,
        },
        "history": history,
    }
    with open(exp_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Results saved to: {exp_dir / 'results.json'}")


if __name__ == "__main__":
    main()
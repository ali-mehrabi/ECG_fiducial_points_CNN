import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib

# Use 'Agg' backend to avoid PyCharm/GUI errors
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ================= CONFIGURATION =================
DATASET_FILE = "ludb_lead_i_dataset.npz"
BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(filepath):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}. Please run create_ecg_dataset.py first.")
    data = np.load(filepath)
    X_train = torch.FloatTensor(data['X_train']).transpose(1, 2)
    y_train = torch.LongTensor(data['y_train'])
    X_test = torch.FloatTensor(data['X_test']).transpose(1, 2)
    y_test = torch.LongTensor(data['y_test'])
    return X_train, y_train, X_test, y_test


# --- 1. Advanced Loss Functions ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=alpha, reduction='none')

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class DiceLoss(nn.Module):
    def __init__(self, num_classes=4):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 2, 1).float()

        dims = (0, 2)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs + targets_one_hot, dims)

        dice_score = (2. * intersection + 1e-6) / (cardinality + 1e-6)
        return 1 - torch.mean(dice_score)


class CombinedLoss(nn.Module):
    def __init__(self, weight=None):
        super(CombinedLoss, self).__init__()
        self.focal = FocalLoss(alpha=weight, gamma=2.0)
        self.dice = DiceLoss(num_classes=4)

    def forward(self, logits, targets):
        # Weighted sum: Focus more on Dice for shape, Focal for hard pixels
        return 0.6 * self.focal(logits, targets) + 0.4 * self.dice(logits, targets)


# --- 2. Architecture Modules ---
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1, dropout=0.2):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=9, padding=4 * dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=9, padding=4 * dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class ASPP(nn.Module):
    """
    Atrous Spatial Pyramid Pooling: Captures multi-scale context.
    """

    def __init__(self, in_channels, out_channels):
        super(ASPP, self).__init__()
        modules = []
        # 1x1 conv
        modules.append(nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()))

        # Dilated convolutions with different rates
        rates = [6, 12, 18]
        for rate in rates:
            modules.append(nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU()))

        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv1d(len(modules) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.5))

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)


class AdvancedUNet1D(nn.Module):
    def __init__(self, num_classes=4):
        super(AdvancedUNet1D, self).__init__()

        # Encoder
        self.enc1 = ResidualBlock(1, 64)
        self.enc2 = ResidualBlock(64, 128, dilation=2)
        self.enc3 = ResidualBlock(128, 256, dilation=4)

        # ASPP Bridge
        self.aspp = ASPP(256, 512)

        # Decoder
        self.dec3 = ResidualBlock(512 + 256, 256)
        self.dec2 = ResidualBlock(256 + 128, 128)
        self.dec1 = ResidualBlock(128 + 64, 64)

        self.final = nn.Conv1d(64, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        b = self.aspp(e3)

        d3 = self.dec3(torch.cat([b, e3], dim=1))
        d2 = self.dec2(torch.cat([d3, e2], dim=1))
        d1 = self.dec1(torch.cat([d2, e1], dim=1))

        return self.final(d1)


def plot_prediction(model, X_test, y_test, index=0):
    model.eval()
    with torch.no_grad():
        sample_signal = X_test[index:index + 1].to(DEVICE)
        output = model(sample_signal)
        pred_labels = torch.argmax(output, dim=1).cpu().numpy()[0]

    true_labels = y_test[index].numpy()
    signal = X_test[index, 0, :].numpy()

    plt.figure(figsize=(15, 7))
    plt.subplot(3, 1, 1)
    plt.plot(signal, color='black', lw=1)
    plt.title(f"ECG Signal - Patient {index}")

    plt.subplot(3, 1, 2)
    plt.fill_between(range(len(true_labels)), true_labels, color='orange', alpha=0.5)
    plt.yticks([0, 1, 2, 3], ['None', 'P', 'QRS', 'T'])
    plt.title("Ground Truth")

    plt.subplot(3, 1, 3)
    plt.fill_between(range(len(pred_labels)), pred_labels, color='blue', alpha=0.5)
    plt.yticks([0, 1, 2, 3], ['None', 'P', 'QRS', 'T'])
    plt.title("Advanced Model Prediction")

    plt.tight_layout()
    # Save instead of show to prevent backend errors
    plt.savefig("prediction_result.png")
    print("\nVisualization saved to 'prediction_result.png'")
    plt.close()


# --- 3. Enhanced Augmentation ---
def apply_augmentation(x):
    # Amplitude scaling (0.8x to 1.2x)
    if np.random.rand() > 0.5:
        scale = torch.rand(x.shape[0], 1, 1).to(x.device) * 0.4 + 0.8
        x = x * scale

    # Gaussian Noise - Reduced intensity for stability
    if np.random.rand() > 0.5:
        x += torch.randn_like(x) * 0.005  # Reduced from 0.02

    return x


if __name__ == "__main__":
    X_train_t, y_train_t, X_test_t, y_test_t = load_data(DATASET_FILE)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE)

    model = AdvancedUNet1D(num_classes=4).to(DEVICE)

    # Adjusted Weights for Focal Loss (Class 0 is easy, others are hard)
    # Background, P, QRS, T
    weights = torch.tensor([0.2, 2.0, 1.0, 1.5]).to(DEVICE)
    criterion = CombinedLoss(weight=weights)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    # Switched to CosineAnnealingWarmRestarts for better convergence
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)

    print(f"Training Advanced U-Net (with ASPP & Focal Loss) on {DEVICE}...")
    best_acc = 0
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)

            # Apply Augmentation
            batch_x = apply_augmentation(batch_x)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                out = model(bx)
                val_loss += criterion(out, by).item()
                pred = torch.argmax(out, dim=1)
                correct += (pred == by).sum().item()
                total += by.numel()

        acc = 100 * correct / total
        avg_v_loss = val_loss / len(test_loader)

        # Step the scheduler at end of epoch
        scheduler.step()

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_ecg_unet.pth")
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 2 == 0:
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch + 1:02d} | Loss: {train_loss / len(train_loader):.4f} | Val Loss: {avg_v_loss:.4f} | Acc: {acc:.2f}% | LR: {current_lr:.6f}")

        if patience_counter > 25:
            print("Early stopping triggered.")
            break

    print(f"\nBest Test Accuracy Achieved: {best_acc:.2f}%")

    # Safe load with weights_only=True
    model.load_state_dict(torch.load("best_ecg_unet.pth", weights_only=True))
    plot_prediction(model, X_test_t, y_test_t, index=5)
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import os

# ================= CONFIGURATION =================
DATASET_FILE = "ludb_lead_i_dataset.npz"
BATCH_SIZE = 32  # Increased for better gradient stability
EPOCHS = 100  # Increased for U-Net convergence
LEARNING_RATE = 0.0005  # Smaller learning rate for stability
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


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3 * dilation, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=7, padding=3 * dilation, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.shortcut = nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return self.relu(out)


class UNet1D(nn.Module):
    """
    Improved U-Net Architecture for 1D Signal Segmentation.
    Uses skip connections to preserve high-resolution features.
    """

    def __init__(self, num_classes=4):
        super(UNet1D, self).__init__()

        # Encoder
        self.enc1 = ResidualBlock(1, 32)
        self.enc2 = ResidualBlock(32, 64, dilation=2)
        self.enc3 = ResidualBlock(64, 128, dilation=4)

        # Bridge
        self.bridge = ResidualBlock(128, 256, dilation=8)

        # Decoder
        self.dec3 = ResidualBlock(256 + 128, 128)
        self.dec2 = ResidualBlock(128 + 64, 64)
        self.dec1 = ResidualBlock(64 + 32, 32)

        self.final = nn.Conv1d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)

        # Bridge
        b = self.bridge(e3)

        # Decoder with Skip Connections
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
    plt.title("Ground Truth (Fiducial Zones)")

    plt.subplot(3, 1, 3)
    plt.fill_between(range(len(pred_labels)), pred_labels, color='blue', alpha=0.5)
    plt.yticks([0, 1, 2, 3], ['None', 'P', 'QRS', 'T'])
    plt.title("Model Prediction")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    X_train_t, y_train_t, X_test_t, y_test_t = load_data(DATASET_FILE)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE)

    model = UNet1D(num_classes=4).to(DEVICE)

    # CALCULATE CLASS WEIGHTS to handle imbalance
    # Class 0 (background) is much more frequent than P, QRS, T.
    weights = torch.tensor([1.0, 4.0, 2.0, 3.0]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=3, factor=0.5)

    print(f"Training Improved U-Net on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                val_loss += criterion(model(bx), by).item()

        avg_v_loss = val_loss / len(test_loader)
        scheduler.step(avg_v_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | Train Loss: {train_loss / len(train_loader):.4f} | Val Loss: {avg_v_loss:.4f}")

    # Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for bx, by in test_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            outputs = model(bx)
            predicted = torch.argmax(outputs, dim=1)
            total += by.numel()
            correct += (predicted == by).sum().item()

    print(f"\nFinal Test Accuracy: {100 * correct / total:.2f}%")
    plot_prediction(model, X_test_t, y_test_t, index=5)
    torch.save(model.state_dict(), "improved_ecg_unet.pth")
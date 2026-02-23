import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import os

# ================= CONFIGURATION =================
DATASET_FILE = "ludb_lead_i_dataset.npz"
BATCH_SIZE = 16
EPOCHS = 100
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_data(filepath):
    """
    Loads the training and testing data from the npz file and converts to torch tensors.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}. Please run create_ecg_dataset.py first.")

    data = np.load(filepath)
    # PyTorch expects (Batch, Channels, Length) for Conv1D
    X_train = torch.FloatTensor(data['X_train']).transpose(1, 2)
    y_train = torch.LongTensor(data['y_train'])
    X_test = torch.FloatTensor(data['X_test']).transpose(1, 2)
    y_test = torch.LongTensor(data['y_test'])

    print(f"Loaded Data:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")

    return X_train, y_train, X_test, y_test


class ECGSegmentationModel(nn.Module):
    """
    1D CNN (FCN) for ECG segmentation using Dilated Convolutions.
    """

    def __init__(self, num_classes=4):
        super(ECGSegmentationModel, self).__init__()

        # In PyTorch, we define layers in __init__
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Conv1d(32, 64, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 64, kernel_size=5, padding=8, dilation=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Conv1d(64, 128, kernel_size=5, padding=16, dilation=8),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

        # 1x1 convolution to get class scores
        self.classifier = nn.Conv1d(128, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x


def plot_prediction(model, X_test, y_test, index=0):
    """
    Plots the true signal, true labels, and predicted labels using PyTorch model.
    """
    model.eval()
    with torch.no_grad():
        sample_signal = X_test[index:index + 1].to(DEVICE)
        output = model(sample_signal)  # (1, 4, 5000)
        pred_labels = torch.argmax(output, dim=1).cpu().numpy()[0]

    true_labels = y_test[index].numpy()
    signal = X_test[index, 0, :].numpy()

    plt.figure(figsize=(12, 6))

    plt.subplot(3, 1, 1)
    plt.plot(signal, 'k', label='Lead I Signal')
    plt.title(f'Test Patient #{index} - Input Signal')
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(true_labels, 'g', label='Ground Truth')
    plt.yticks([0, 1, 2, 3], ['Back', 'P', 'QRS', 'T'])
    plt.title('True Annotations')
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 3)
    plt.plot(pred_labels, 'b', label='Prediction')
    plt.yticks([0, 1, 2, 3], ['Back', 'P', 'QRS', 'T'])
    plt.title('Model Predictions')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # 1. Load Data
    X_train_t, y_train_t, X_test_t, y_test_t = load_data(DATASET_FILE)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test_t, y_test_t), batch_size=BATCH_SIZE)

    # 2. Build Model
    model = ECGSegmentationModel(num_classes=4).to(DEVICE)

    # 3. Optimizer and Loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    print(f"\nStarting Training on {DEVICE}...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {running_loss / len(train_loader):.4f}")

    # 5. Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            outputs = model(batch_x)
            predicted = torch.argmax(outputs, dim=1)
            total += batch_y.numel()
            correct += (predicted == batch_y).sum().item()

    print(f"\nTest Accuracy: {100 * correct / total:.2f}%")

    # 6. Visualize Result
    plot_prediction(model, X_test_t, y_test_t, index=0)

    # Save model
    torch.save(model.state_dict(), "ecg_segmentation_model.pth")
    print("Model weights saved to ecg_segmentation_model.pth")
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import matplotlib.pyplot as plt

# --- Configuration ---
CSV_FILE_PATH = r"../Database/game_logs.csv"

MODEL_DIR = r"../Model/behavioral_cloning_model.pth"
MODEL_SAVE_PATH = r"../Model/behavioral_cloning_model.pth"
SCALER_SAVE_PATH = r"../Model/scaler.joblib"

# Hyperparameters
INPUT_SIZE = 50   # Must match number of features in CSV
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 128
OUTPUT_SIZE = 5   # Number of possible actions
LEARNING_RATE = 0.001
BATCH_SIZE = 64
NUM_EPOCHS = 400

# --- 1. Data Loading and Preprocessing ---
class GameLogDataset(Dataset):
    """Custom PyTorch Dataset for loading and vectorizing the game logs."""
    def __init__(self, dataframe, scaler=None):
        self.labels = torch.tensor(dataframe['action'].values, dtype=torch.long)
        features_df = dataframe.drop(columns=['episode_id', 'log_id', 'action', 'score', 'cost'])
        features_np = features_df.values.astype(np.float32)

        if scaler is None:
            self.scaler = StandardScaler()
            self.features = torch.tensor(self.scaler.fit_transform(features_np), dtype=torch.float32)
        else:
            self.scaler = scaler
            self.features = torch.tensor(self.scaler.transform(features_np), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

def load_data(file_path):
    """Loads the CSV and splits it into training and validation sets."""
    if not os.path.exists(file_path):
        print(f"Error: Dataset file not found at '{file_path}'")
        return None, None, None

    print("Loading data from CSV...")
    df = pd.read_csv(file_path)
    
    actual_input_size = len(df.columns) - 5
    if actual_input_size != INPUT_SIZE:
        print(f"FATAL: Mismatch between expected input size ({INPUT_SIZE}) and actual size ({actual_input_size})")
        return None, None, None

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['action'])
    print(f"Data loaded successfully. {len(train_df)} training samples, {len(val_df)} validation samples.")
    return train_df, val_df, df

# --- 2. Neural Network Definition ---
class BehavioralCloningModel(nn.Module):
    def __init__(self, input_size, hidden_size_1, hidden_size_2, output_size):
        super(BehavioralCloningModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size_1),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size_1, hidden_size_2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size_2, output_size)
        )

    def forward(self, x):
        return self.network(x)

# --- 3. Training Loop ---
def train_model():
    train_df, val_df, _ = load_data(CSV_FILE_PATH)
    if train_df is None:
        return

    train_dataset = GameLogDataset(train_df)
    
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        print(f"Created directory: {MODEL_DIR}")

    joblib.dump(train_dataset.scaler, SCALER_SAVE_PATH)
    print(f"Scaler saved to '{SCALER_SAVE_PATH}'")

    val_dataset = GameLogDataset(val_df, scaler=train_dataset.scaler)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    model = BehavioralCloningModel(INPUT_SIZE, HIDDEN_SIZE_1, HIDDEN_SIZE_2, OUTPUT_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("--- Starting Training ---")
    best_val_accuracy = 0.0
    train_loss_history, val_loss_history, val_accuracy_history = [], [], []

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_train_loss = 0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
        avg_train_loss = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss = 0
        correct_predictions, total_samples = 0, 0
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                outputs = model(features)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_samples += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_accuracy = (correct_predictions / total_samples) * 100

        train_loss_history.append(avg_train_loss)
        val_loss_history.append(avg_val_loss)
        val_accuracy_history.append(val_accuracy)

        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}], Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"-> New best model saved to '{MODEL_SAVE_PATH}' with accuracy: {best_val_accuracy:.2f}%")

    print("\n--- Training Complete ---")
    print(f"Final best model saved at '{MODEL_SAVE_PATH}'")

    # --- Plotting ---
    epochs = range(1, NUM_EPOCHS + 1)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss_history, 'b-', label='Training Loss')
    plt.plot(epochs, val_loss_history, 'r-', label='Validation Loss')
    plt.title('BC Model Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_accuracy_history, 'g-', label='Validation Accuracy')
    plt.title('BC Model Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('bc_training_history.png')
    print("Training history plot saved as 'bc_training_history.png'")

# --- Main ---
if __name__ == '__main__':
    train_model()

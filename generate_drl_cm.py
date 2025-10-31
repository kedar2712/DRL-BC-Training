import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Configuration ---
# Make sure these paths point to your files
CSV_FILE_PATH = 'Phase 2\Database\game_logs.csv'
SCALER_PATH = 'Phase 2\Model\scaler.joblib' 
PRETRAINED_DRL_MODEL_PATH = 'drl_pretrained_model.pth'
RANDOM_DRL_MODEL_PATH = 'drl_random_model.pth'

# Model architecture (must match your trained models)
INPUT_SIZE = 50   
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 128
OUTPUT_SIZE = 5   
BATCH_SIZE = 64

# --- Class Definitions (Copied from your scripts) ---

class NeuralNetwork(nn.Module):
    """Feedforward Neural Network (Must match your trained models)."""
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(NeuralNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.ReLU(),
            nn.Dropout(0.3),  
            nn.Linear(hidden_size1, hidden_size2),
            nn.ReLU(),
            nn.Dropout(0.3),  
            nn.Linear(hidden_size2, output_size)
        )
    
    def forward(self, x):
        return self.network(x)

class GameLogDataset(Dataset):
    """Custom PyTorch Dataset for loading game logs."""
    def __init__(self, dataframe, scaler):
        self.labels = torch.tensor(dataframe['action'].values, dtype=torch.long)
        
        # Drop non-state columns to isolate features
        # Ensure this list matches the columns in your CSV
        features_df = dataframe.drop(columns=['episode_id', 'log_id', 'action', 'score', 'cost'], errors='ignore')
        
        # Ensure we have 50 features
        if features_df.shape[1] != INPUT_SIZE:
            # Try to find 50 feature columns if drop list was wrong
            potential_feature_cols = [col for col in dataframe.columns if col not in ['episode_id', 'log_id', 'action', 'score', 'cost']]
            if len(potential_feature_cols) == INPUT_SIZE:
                 features_df = dataframe[potential_feature_cols]
            else:
                raise ValueError(f"Data has {features_df.shape[1]} features, but INPUT_SIZE is {INPUT_SIZE}")
            
        features_np = features_df.values.astype(np.float32)
        
        # We ONLY transform using the pre-fitted scaler
        self.scaler = scaler
        try:
            self.features = torch.tensor(self.scaler.transform(features_np), dtype=torch.float32)
        except ValueError as e:
            print(f"Error applying scaler: {e}")
            print(f"Scaler expected {scaler.n_features_in_} features, but data has {features_np.shape[1]} features.")
            raise e

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

# --- Helper Function to Generate Matrix ---

def generate_confusion_matrix(model_path, val_loader, device, output_filename, title):
    """Loads a model, gets predictions, and plots a confusion matrix."""
    
    print(f"\n--- Generating Confusion Matrix for: {title} ---")
    
    # Load model
    model = NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE_1, HIDDEN_SIZE_2, OUTPUT_SIZE).to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Successfully loaded model from '{model_path}'")
    except FileNotFoundError:
        print(f"Error: Model file not found at '{model_path}'.")
        print("Please run the modified 'train_drl_with_plots.py' first.")
        return
    except Exception as e:
        print(f"Error loading model {model_path}: {e}")
        return
    
    model.eval() # Set model to evaluation mode
    
    # Get all predictions
    all_labels = [] # Human actions
    all_preds = []  # Agent actions
    with torch.no_grad():
        for features, labels in val_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            
            # Get the agent's action (highest logit)
            _, predicted = torch.max(outputs.data, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

    # Plot the confusion matrix
    try:
        cm = confusion_matrix(all_labels, all_preds)
        
        plt.figure(figsize=(10, 8))
        
        action_labels = ['Up (0)', 'Down (1)', 'Left (2)', 'Right (3)', 'Stay (4)']
        
        # Get unique labels present in the data to avoid errors
        unique_labels = sorted(list(set(all_labels) | set(all_preds)))
        tick_labels = [action_labels[i] for i in unique_labels if i < len(action_labels)]
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=tick_labels, 
                    yticklabels=tick_labels)
        
        plt.xlabel('Predicted Action (by DRL Agent)', fontsize=12)
        plt.ylabel('True Action (by Human)', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"Successfully generated '{output_filename}'")
        plt.close() # Close the figure to free memory

    except Exception as e:
        print(f"Error creating plot: {e}")

# --- Main Execution ---

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Scaler
    try:
        scaler = joblib.load(SCALER_PATH)
        print(f"Scaler loaded from '{SCALER_PATH}' (expects {scaler.n_features_in_} features)")
    except FileNotFoundError:
        print(f"Error: Scaler file not found at '{SCALER_PATH}'.")
        print("Please run 'main.py' first to create the scaler.")
        return
    
    # 2. Load Validation Data
    try:
        dataframe = pd.read_csv(CSV_FILE_PATH)
        print(f"Data loaded from '{CSV_FILE_PATH}'")
    except FileNotFoundError:
        print(f"Error: Data file not found at '{CSV_FILE_PATH}'.")
        return
    
    # Re-create the exact same validation split
    # We don't need the training data, just the validation data
    _ , val_df = train_test_split(dataframe, test_size=0.2, random_state=42)
    print(f"Using {len(val_df)} samples for validation.")
    
    try:
        val_dataset = GameLogDataset(val_df, scaler)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    except ValueError as e:
        print(f"Error creating dataset: {e}")
        print("This may be due to a mismatch between 'game_logs.csv' and 'scaler.joblib'.")
        return
    
    # 3. Generate CM for Pre-trained DRL Agent
    generate_confusion_matrix(
        model_path=PRETRAINED_DRL_MODEL_PATH, 
        val_loader=val_loader, 
        device=device,
        output_filename='drl_pretrained_cm.png',
        title='Policy Comparison: DRL (Pre-trained) vs. Human'
    )
    
    # 4. Generate CM for Random DRL Agent
    generate_confusion_matrix(
        model_path=RANDOM_DRL_MODEL_PATH, 
        val_loader=val_loader, 
        device=device,
        output_filename='drl_random_cm.png',
        title='Policy Comparison: DRL (Random Init) vs. Human'
    )

if __name__ == "__main__":
    main()
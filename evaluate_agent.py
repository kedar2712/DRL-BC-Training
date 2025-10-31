import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler
import random
import joblib

# --- Configuration ---
LOG_FILE_PATH = 'Database/game_logs.csv'
MODEL_FILE_PATH = 'Model/behavioral_cloning_model.pth'

# --- 1. Class Definitions (Copied from main.py) ---
# 
# Hyperparameters for the neural network
INPUT_SIZE = 50   # This must match the number of features in the state vector
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 128
OUTPUT_SIZE = 5   # 5 possible actions (0-4)

class NeuralNetwork(nn.Module):
    """Feedforward Neural Network for Behavioral Cloning."""
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super(NeuralNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size1),
            nn.ReLU(),
            nn.Dropout(0.3),  # Added dropout for regularization
            nn.Linear(hidden_size1, hidden_size2),
            nn.ReLU(),
            nn.Dropout(0.3),  # Added dropout for regularization
            nn.Linear(hidden_size2, output_size)
            # No Softmax here, as CrossEntropyLoss computes it internally
        )

    def forward(self, x):
        return self.network(x)

class GameLogDataset(Dataset):
    """
    Custom PyTorch Dataset for loading and vectorizing the game logs.
    This is used *only* to fit the scaler, to ensure an identical
    data distribution to the one used in training.
    """
    def __init__(self, dataframe, scaler=None):
        # The 'action' column is our label (what we want to predict)
        self.labels = torch.tensor(dataframe['action'].values, dtype=torch.long)
        
        # Drop non-state columns to isolate features
        # We must replicate the exact feature set from training.
        features_df = dataframe.drop(columns=['episode_id', 'log_id', 'action', 'score', 'cost'])
        
        # Store features as a numpy array
        self.features = features_df.values
        
        # Apply scaling if a scaler is provided
        if scaler:
            self.features = scaler.transform(self.features)
            
        self.features = torch.tensor(self.features, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
# [End of cited code from main.py]


# --- 2. Helper Functions for Evaluation ---

def create_scaler(csv_path):
    """
    Loads the original training data to fit a StandardScaler,
    exactly replicating the scaling used to train the model.
    """
    print(f"Loading data from '{csv_path}' to fit scaler...")
    try:
        # Load the full dataset 
        full_dataframe = pd.read_csv(csv_path)
        
        # Instantiate the dataset object 
        # This runs the feature extraction logic from main.py
        temp_dataset = GameLogDataset(full_dataframe)
        
        # Create and fit the scaler on the *exact* training features 
        scaler = StandardScaler()
        scaler.fit(temp_dataset.features)
        
        print("Scaler fitted successfully.")
        return scaler
        
    except FileNotFoundError:
        print(f"Error: Log file not found at '{csv_path}'")
        print("Please make sure 'game_logs.csv' is in the same directory.")
        return None
    except Exception as e:
        print(f"Error creating scaler: {e}")
        return None

def load_model(model_path, device):
    """
    Loads the pre-trained .pth model file.
    """
    print(f"Loading model from '{model_path}'...")
    try:
        # Instantiate the model architecture 
        model = NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE_1, HIDDEN_SIZE_2, OUTPUT_SIZE)
        
        # Load the saved weights 
        model.load_state_dict(torch.load(model_path, map_location=device))
        
        # Set model to evaluation mode (disables dropout, etc.) 
        model.eval()
        model.to(device)
        
        print("Model loaded successfully.")
        return model
        
    except FileNotFoundError:
        print(f"Error: Model file not found at '{model_path}'")
        print("Please make sure 'behavioral_cloning_model.pth' is in the same directory.")
        return None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None


# --- 3. Python-based Game Environment ---

class GameEnvironment:
    """
    A Python simulation of the 10x10 resource gathering game.
    The state vectorization *must* match the 50-feature CSV layout.
    """
    def __init__(self, grid_size=10):
        self.grid_size = grid_size
        self.max_steps = 0
        self.current_step = 0
        
        # Game element positions
        self.agent_pos = [0, 0]
        self.base_pos = [0, 0]
        self.resources_pos = []  # List of [x, y]
        self.gold_resource_pos = [0, 0]
        self.mud_pos = []        # List of [x, y]
        
        # Game state
        self.holding_resource = 0  # 0 for False, 1 for True
        self.score = 0

    def _spawn_random_pos(self, existing_positions):
        """Helper to get a unique random position."""
        while True:
            pos = [random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1)]
            if pos not in existing_positions:
                return pos

    def _spawn_resource(self):
        """Adds one new resource to the grid."""
        if len(self.resources_pos) < 6:
            # Collect all current positions to avoid overlap
            all_pos = [self.agent_pos, self.base_pos, self.gold_resource_pos] + self.resources_pos + self.mud_pos
            new_res_pos = self._spawn_random_pos(all_pos)
            self.resources_pos.append(new_res_pos)

    def reset(self, max_steps):
        """Resets the game to a new random initial state."""
        self.max_steps = max_steps
        self.current_step = 0
        self.score = 0
        self.holding_resource = 0
        
        # Place agent and base (can be same spot, as per game logs)
        self.agent_pos = [random.randint(0, 9), random.randint(0, 9)]
        self.base_pos = [random.randint(0, 9), random.randint(0, 9)]
        
        # Collect all positions for uniqueness checks
        all_pos = [self.agent_pos, self.base_pos]
        
        # Spawn 6 resources
        self.resources_pos = []
        for _ in range(6):
            new_pos = self._spawn_random_pos(all_pos)
            self.resources_pos.append(new_pos)
            all_pos.append(new_pos)
            
        # Spawn 1 gold resource
        self.gold_resource_pos = self._spawn_random_pos(all_pos)
        all_pos.append(self.gold_resource_pos)
        
        # Spawn 15 mud pits
        self.mud_pos = []
        for _ in range(15):
            new_pos = self._spawn_random_pos(all_pos)
            self.mud_pos.append(new_pos)
            all_pos.append(new_pos)
            
        return self.get_state_vector()

    def get_state_vector(self):
        """
        Generates the 50-element state vector matching the CSV format. 
        Order:
        - agent_x, agent_y (2)
        - holding (1)
        - base_x, base_y (2)
        - norm_res_x * 6 (6)
        - norm_res_y * 6 (6)
        - gold_res_x, gold_res_y (2)
        - mud_x * 15 (15)
        - mud_y * 15 (15)
        - remaining_cost (1)
        TOTAL = 50 features
        """
        
        # 1. Agent, Holding, Base
        state = [
            self.agent_pos[0],
            self.agent_pos[1],
            self.holding_resource,
            self.base_pos[0],
            self.base_pos[1]
        ]
        
        # 2. Resources (padded to 6 with [-1, -1])
        res_x = []
        res_y = []
        for i in range(6):
            if i < len(self.resources_pos):
                res_x.append(self.resources_pos[i][0])
                res_y.append(self.resources_pos[i][1])
            else:
                res_x.append(-1)
                res_y.append(-1)
        state.extend(res_x)
        state.extend(res_y)
        
        # 3. Gold Resource
        state.extend(self.gold_resource_pos)
        
        # 4. Mud (padded to 15 with [-1, -1])
        mud_x = []
        mud_y = []
        for i in range(15):
            if i < len(self.mud_pos):
                mud_x.append(self.mud_pos[i][0])
                mud_y.append(self.mud_pos[i][1])
            else:
                mud_x.append(-1)
                mud_y.append(-1)
        state.extend(mud_x)
        state.extend(mud_y)
        
        # 5. Remaining Cost
        state.append(self.max_steps - self.current_step)
        
        return np.array(state, dtype=np.float32)

    def step(self, action):
        """
        Executes one step in the environment.
        Actions: 0: Up, 1: Down, 2: Left, 3: Right, 4: Stay
        """
        self.current_step += 1
        reward = -1 # Step penalty
        
        # Move agent
        if action == 0:  # Up
            self.agent_pos[1] = max(0, self.agent_pos[1] - 1)
        elif action == 1:  # Down
            self.agent_pos[1] = min(self.grid_size - 1, self.agent_pos[1] + 1)
        elif action == 2:  # Left
            self.agent_pos[0] = max(0, self.agent_pos[0] - 1)
        elif action == 3:  # Right
            self.agent_pos[0] = min(self.grid_size - 1, self.agent_pos[0] + 1)
        # Action 4: Stay (do nothing)
        
        # Check for resource pickup
        if self.holding_resource == 0:
            for i, res_pos in enumerate(self.resources_pos):
                if self.agent_pos == res_pos:
                    self.holding_resource = 1
                    self.resources_pos.pop(i)  # Remove resource
                    reward = 10
                    break
        
        # Check for resource delivery
        if self.holding_resource == 1 and self.agent_pos == self.base_pos:
            self.holding_resource = 0
            self.score += 1
            reward = 50
            self._spawn_resource() # Spawn a new one
            
        # Check for game end
        done = self.current_step >= self.max_steps
        
        return self.get_state_vector(), reward, done, self.score


# --- 4. Main Evaluation Loop ---

if __name__ == "__main__":

    NUM_EPISODES = 10
    MAX_STEPS = 200

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # --- 1. Load Scaler ---
    scaler = None # Initialize as None
    try:
        scaler = joblib.load('Model/scaler.joblib')
        print("Scaler loaded successfully from 'Model/scaler.joblib'")
    except FileNotFoundError:
        print("Error: 'Model/scaler.joblib' not found.")
        print("Please re-run main.py to create and save the scaler.")
    except Exception as e:
        print(f"An error occurred loading scaler: {e}")

    # --- 2. Load Model ---
    model = load_model(MODEL_FILE_PATH, device)

    # --- 3. Run Evaluation ---
    if scaler is not None and model is not None:
        # Only proceed if both loaded correctly

        # Initialize the game environment
        env = GameEnvironment()

        print(f"\n--- Starting Evaluation ({NUM_EPISODES} episodes) ---")

        total_scores = []
        total_rewards = []

        for i in range(NUM_EPISODES):
            # Reset env and get initial state
            state = env.reset(max_steps=MAX_STEPS)
            episode_reward = 0
            done = False

            while not done:
                # 1. Prepare state for model
                state_np = state.reshape(1, -1) 
                state_scaled = scaler.transform(state_np)
                state_tensor = torch.tensor(state_scaled, dtype=torch.float32).to(device)

                # 2. Get action from model
                with torch.no_grad():
                    action_logits = model(state_tensor)
                    action = torch.argmax(action_logits).item() # Get best action

                # 3. Take step in environment
                new_state, reward, done, score = env.step(action)

                # 4. Update for next loop
                state = new_state
                episode_reward += reward

            # Episode finished
            print(f"Episode {i+1:02d} | Score: {env.score:2d} | Total Reward: {episode_reward:5d}")
            total_scores.append(env.score)
            total_rewards.append(episode_reward)

        # --- Final Summary ---
        print("\n--- Evaluation Finished ---")
        print(f"Average Score: {np.mean(total_scores):.2f}")
        print(f"Average Reward: {np.mean(total_rewards):.2f}")
        print(f"Max Score: {np.max(total_scores)}")
        print(f"Min Score: {np.min(total_scores)}")

    else:
        # This is the message you were seeing
        print("\nExiting due to file loading errors. Scaler or Model was None.")
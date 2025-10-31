import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
import random
import joblib
import collections
import matplotlib.pyplot as plt 

# Hyperparameters for the neural network
INPUT_SIZE = 50   
HIDDEN_SIZE_1 = 128
HIDDEN_SIZE_2 = 128
OUTPUT_SIZE = 5   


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
    
# --- Python-based Game Environment ---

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
    
# A simple Replay Buffer
Transition = collections.namedtuple('Transition', 
                                    ('state', 'action', 'reward', 'next_state', 'done'))

class ReplayBuffer:
    def __init__(self, capacity):
        # A deque is a memory-efficient list-like object
        self.memory = collections.deque([], maxlen=capacity)

    def push(self, *args):
        """Saves a transition."""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        """Selects a random batch of transitions."""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
    

class DQNAgent:
    def __init__(self, scaler, pretrained_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # --- Q-Networks ---
        # 1. Policy Network: This is the network we actively train
        self.policy_net = NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE_1, HIDDEN_SIZE_2, OUTPUT_SIZE).to(self.device)
        
        # 2. Target Network: This network provides stable targets for learning.
        # Its weights are frozen and only updated periodically.
        self.target_net = NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE_1, HIDDEN_SIZE_2, OUTPUT_SIZE).to(self.device)
        
        # --- Initialization ---
        if pretrained_path:
            print(f"Loading pre-trained weights from: {pretrained_path}")
            self.policy_net.load_state_dict(torch.load(pretrained_path, map_location=self.device))
        else:
            print("Initializing agent with random weights.")
            # Weights are already randomly initialized by PyTorch
        
        # Copy the policy network's weights to the target network
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval() # Target network is only for inference

        # --- Learning Components ---
        self.scaler = scaler # The scaler MUST be passed in
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.0001) # Use a smaller LR for fine-tuning
        self.loss_fn = nn.SmoothL1Loss() # A common loss fn for DQN

    def select_action(self, state, epsilon):
        """Implements the Epsilon-Greedy action selection policy."""
        if random.random() < epsilon:
            # --- Exploration ---
            # Choose a random action
            return random.randint(0, OUTPUT_SIZE - 1)
        else:
            # --- Exploitation ---
            # Choose the best action based on the policy network
            with torch.no_grad():
                # 1. Prepare state (scale and tensorize)
                state_np = state.reshape(1, -1)
                state_scaled = self.scaler.transform(state_np)
                state_tensor = torch.tensor(state_scaled, dtype=torch.float32).to(self.device)
                
                # 2. Get Q-values from the policy network
                q_values = self.policy_net(state_tensor)
                
                # 3. Select the action with the highest Q-value
                return q_values.argmax().item()

    def learn(self, memory, batch_size, gamma):
        """Performs one step of learning from a batch of transitions."""
        if len(memory) < batch_size:
            return # Not enough samples in memory to learn

        # 1. Sample a batch from memory
        transitions = memory.sample(batch_size)
        # This converts a batch of Transitions into a Transition of batches
        batch = Transition(*zip(*transitions))

        # 2. Unpack the batch
        state_batch = torch.tensor(np.array([s for s in batch.state]), dtype=torch.float32).to(self.device)
        action_batch = torch.tensor(batch.action, dtype=torch.long).unsqueeze(-1).to(self.device)
        reward_batch = torch.tensor(batch.reward, dtype=torch.float32).to(self.device)
        next_state_batch = torch.tensor(np.array([s for s in batch.next_state]), dtype=torch.float32).to(self.device)
        done_batch = torch.tensor(batch.done, dtype=torch.float32).to(self.device) # 1.0 if done, 0.0 otherwise

        # --- Scale the states ---
        # This is a critical step you MUST not forget
        state_batch_scaled = self.scaler.transform(state_batch.cpu().numpy())
        next_state_batch_scaled = self.scaler.transform(next_state_batch.cpu().numpy())
        
        state_batch = torch.tensor(state_batch_scaled, dtype=torch.float32).to(self.device)
        next_state_batch = torch.tensor(next_state_batch_scaled, dtype=torch.float32).to(self.device)

        # 3. Calculate Q(s, a)
        # These are the Q-values the policy_net *thought* it should get.
        # We use .gather() to select the Q-value for the specific action taken.
        q_values = self.policy_net(state_batch).gather(1, action_batch)

        # 4. Calculate V(s') = max(Q(s', a'))
        # These are the *target* values, calculated by the stable target_net.
        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch).max(1)[0]
        
        # 5. Calculate Expected Q(s, a)
        # This is the core Bellman equation: Q = reward + gamma * max(Q')
        # If the episode was 'done', the future value (max(Q')) is 0.
        expected_q_values = reward_batch + (gamma * next_q_values * (1.0 - done_batch))

        # 6. Calculate Loss (e.g., SmoothL1Loss or MSELoss)
        loss = self.loss_fn(q_values, expected_q_values.unsqueeze(1))

        # 7. Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        # torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100) # Optional: gradient clipping
        self.optimizer.step()

    def update_target_network(self):
        """Copies the weights from the policy_net to the target_net."""
        self.target_net.load_state_dict(self.policy_net.state_dict())


if __name__ == "__main__":
    
    # --- Hyperparameters ---
    NUM_EPISODES = 2000     # Total episodes to train
    MAX_STEPS = 200         # Max steps per episode
    REPLAY_CAPACITY = 10000 # Max transitions to store
    BATCH_SIZE = 128        # Batch size for learning
    GAMMA = 0.99            # Discount factor for future rewards
    EPSILON_START = 1.0     # 100% random actions at the start
    EPSILON_END = 0.05      # 5% random actions at the end
    EPSILON_DECAY = 1000    # How fast to decay epsilon
    TARGET_UPDATE = 10      # Update target network every 10 episodes
    
    # Change these lines to point to your Phase 2 folder
    PRETRAINED_MODEL_PATH = r'Phase 2\Model\behavioral_cloning_model.pth'
    SCALER_PATH = r'Phase 2\Model\scaler.joblib'

    # --- Initialization ---
    print("Loading scaler...")
    scaler = joblib.load(SCALER_PATH)
    if scaler is None:
        print("Error loading scaler. Exiting.")
        exit()
        
    env = GameEnvironment()
    
    # --- Helper function for the training loop ---
    def train_agent(agent):
        print(f"--- Training Agent: {'Pre-trained' if agent.policy_net.state_dict().keys() == torch.load(PRETRAINED_MODEL_PATH, map_location=agent.device).keys() else 'Randomly Initialized'} ---")
        memory = ReplayBuffer(REPLAY_CAPACITY)
        episode_scores = [] # To log scores for plotting
        
        epsilon = EPSILON_START
        
        for i_episode in range(NUM_EPISODES):
            state = env.reset(max_steps=MAX_STEPS)
            episode_score = 0
            
            for t in range(MAX_STEPS):
                # Calculate decayed epsilon
                epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * \
                          np.exp(-1. * i_episode / EPSILON_DECAY)
                
                # Select and perform an action
                action = agent.select_action(state, epsilon)
                next_state, reward, done, score = env.step(action)
                
                # Store the transition
                # Note: 'score' is cumulative, 'reward' is for this step
                memory.push(state, action, reward, next_state, done)
                
                # Move to the next state
                state = next_state
                
                # Perform one step of optimization
                agent.learn(memory, BATCH_SIZE, GAMMA)
                
                if done:
                    episode_score = score
                    break
            
            episode_scores.append(episode_score)
            
            # Update the target network
            if i_episode % TARGET_UPDATE == 0:
                agent.update_target_network()
                print(f"Episode {i_episode}/{NUM_EPISODES} | Score: {episode_score} | Epsilon: {epsilon:.2f}")
        
        return episode_scores

    # --- 1. Train the Pre-trained Agent ---
    agent_pretrained = DQNAgent(scaler=scaler, pretrained_path=PRETRAINED_MODEL_PATH)
    scores_pretrained = train_agent(agent_pretrained)
    
    # --- 2. Train the Randomly Initialized Agent ---
    agent_random = DQNAgent(scaler=scaler, pretrained_path=None)
    scores_random = train_agent(agent_random)
    
    # --- 5. Plot the Results ---
    print("Training complete. Plotting results...")
    
    # Helper to calculate moving average for a smoother plot
    def moving_average(data, window_size=50):
        return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

    smooth_scores_pretrained = moving_average(scores_pretrained)
    smooth_scores_random = moving_average(scores_random)
    
    plt.figure(figsize=(12, 6))
    plt.plot(smooth_scores_pretrained, label='Pre-trained (Imitation + DRL)')
    plt.plot(smooth_scores_random, label='Randomly Initialized (DRL only)')
    plt.title('Agent Performance Comparison')
    plt.xlabel('Episodes (Smoothed)')
    plt.ylabel('Average Score (Moving Window)')
    plt.legend()
    plt.grid(True)
    plt.savefig('drl_training_comparison.png')
    print("Plot saved as 'drl_training_comparison.png'")
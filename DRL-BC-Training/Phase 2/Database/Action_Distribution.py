import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
try:
    df = pd.read_csv(r'Phase 2\Database\game_logs.csv')
    print(f"✅ Successfully loaded game_logs.csv. Total rows: {len(df)}")
except FileNotFoundError:
    print("❌ Error: game_logs.csv not found.")
    exit()

sns.set(style="whitegrid")

# --- ACTION DISTRIBUTION ---
plt.figure(figsize=(10, 6))
ax = sns.countplot(x='action', hue='action', data=df, palette='viridis', legend=False)

ax.set_title('Distribution of Human Player Actions', fontsize=16, fontweight='bold')
ax.set_xlabel('Action', fontsize=12)
ax.set_ylabel('Count', fontsize=12)

action_labels = ['Up (0)', 'Down (1)', 'Left (2)', 'Right (3)', 'Stay (4)']
unique_actions = sorted(df['action'].unique())

if len(unique_actions) == 5:
    ax.set_xticks(range(5))
    ax.set_xticklabels(action_labels)
else:
    print(f"⚠️ Warning: Expected 5 unique actions (0-4), but found {unique_actions}. Using default labels.")

for container in ax.containers:
    ax.bar_label(container, fmt='%d', label_type='edge', fontsize=10)

plt.tight_layout()
plt.savefig('action_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("✅ Successfully generated 'action_distribution.png'")

# --- POSITION HEATMAP ---
df = pd.read_csv(r'Phase 2\Database\game_logs.csv')

heatmap_data = df.pivot_table(index='agent_y', columns='agent_x', aggfunc='size', fill_value=0)
heatmap_data = heatmap_data.reindex(index=range(10), columns=range(10), fill_value=0)

ax_heatmap = sns.heatmap(heatmap_data)

try:
    # Ensure integer coordinates
    df['agent_x'] = df['agent_x'].astype(int)
    df['agent_y'] = df['agent_y'].astype(int)

    heatmap_data = df.pivot_table(index='agent_y', columns='agent_x', aggfunc='size', fill_value=0)
    heatmap_data = heatmap_data.reindex(index=range(10), columns=range(10), fill_value=0)

    plt.figure(figsize=(8, 6))
    ax_heatmap = sns.heatmap(
        heatmap_data,
        cmap='YlOrRd',
        linewidths=.4,
        linecolor='gray',
        annot=True,
        fmt='d',
        square=True,
        cbar_kws={'label': 'Frequency (Number of Visits)'}
    )

    ax_heatmap.set_title('Heatmap of Human Agent Positions', fontsize=16, fontweight='bold')
    ax_heatmap.set_xlabel('Agent X-Coordinate', fontsize=12)
    ax_heatmap.set_ylabel('Agent Y-Coordinate', fontsize=12)
    ax_heatmap.invert_yaxis()  # remove if (0,0) is bottom-left

    plt.tight_layout()
    plt.savefig('agent_position_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ Successfully generated 'agent_position_heatmap.png'")

except KeyError as e:
    print(f"❌ Error creating heatmap: Missing column {e}. Make sure 'agent_x' and 'agent_y' exist.")
except Exception as e:
    print(f"❌ An unexpected error occurred while generating the heatmap: {e}")


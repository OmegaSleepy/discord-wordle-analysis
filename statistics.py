import json
import os

import matplotlib.pyplot as plt
import pandas as pd

# Create the directory if it doesn't exist
os.makedirs('statistics', exist_ok=True)

# Load the data
with open('wordle_results.json', 'r') as f:
    data = json.load(f)

players_meta = data['players']
days_data = data['days']

# 1. Parse results
results = []
for day, entries in days_data.items():
    for entry in entries:
        username = entry['username']
        grid = entry['grid']

        score = 0
        solved = False
        for i, row in enumerate(grid):
            if row != "EEEEE":
                score += 1
                if row == "GGGGG":
                    solved = True
            else:
                break

        final_score = score if solved else 7
        results.append({
            'Day': int(day),
            'Player': username,
            'Score': final_score,
            'Solved': solved
        })

df = pd.DataFrame(results)

# 2. Advanced Statistics Calculation
stats = df.groupby('Player')['Score'].agg(['mean', 'median', 'std', 'min', 'max', 'count']).reset_index()
stats.columns = ['Player', 'Average', 'Median', 'Std Dev', 'Best', 'Worst', 'Games Played']

# Success Rate
success_rate = df.groupby('Player')['Solved'].mean().reset_index()
success_rate.columns = ['Player', 'Success Rate']
stats = stats.merge(success_rate, on='Player')

# Distribution counts (1s to 7s)
distribution = df.groupby(['Player', 'Score']).size().unstack(fill_value=0)
distribution.columns = [f'Score_{c}' if c < 7 else 'Fails' for c in distribution.columns]
stats = stats.merge(distribution, on='Player', how='left').fillna(0)

# Efficiency (% games <= 3)
efficiency = df.groupby('Player').apply(lambda x: (x['Score'] <= 3).mean()).reset_index()
efficiency.columns = ['Player', 'Efficiency (<=3)']
stats = stats.merge(efficiency, on='Player')

# Sort by Average
stats = stats.sort_values('Average')

# Save to CSV in the new folder
stats.to_csv('statistics/wordle_statistics.csv', index=False)

# 3. Visualization with Constant Colors
# Prepare color map
player_colors = {name: meta.get('color', '#808080') for name, meta in players_meta.items()}


# Function to get color list for a sorted dataframe/series
def get_colors(player_list):
    return [player_colors.get(p, '#808080') for p in player_list]


# Plot 1: Average Score
plt.figure(figsize=(10, 6))
sorted_avg = stats.sort_values('Average')
plt.bar(sorted_avg['Player'], sorted_avg['Average'], color=get_colors(sorted_avg['Player']))
plt.ylabel('Average Score (Lower is better)')
plt.title('Average Wordle Score')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('statistics/average_scores.png')

# Plot 2: Success Rate
plt.figure(figsize=(10, 6))
sorted_success = stats.sort_values('Success Rate', ascending=False)
plt.bar(sorted_success['Player'], sorted_success['Success Rate'], color=get_colors(sorted_success['Player']))
plt.ylabel('Success Rate (0-1)')
plt.title('Player Success Rate')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('statistics/success_rate.png')

# Plot 3: Score Distribution (Stacked)
plt.figure(figsize=(12, 6))
score_cols = [c for c in stats.columns if 'Score_' in c or 'Fails' in c]
dist_plot_data = stats.set_index('Player')[score_cols]
dist_plot_data.plot(kind='bar', stacked=True, figsize=(12, 6), colormap='viridis')
plt.title('Score Distribution per Player')
plt.ylabel('Number of Games')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig('statistics/score_distribution_stacked.png')

# Plot 4: Performance Over Time (Rolling Average)
plt.figure(figsize=(12, 6))
for player in df['Player'].unique():
    p_data = df[df['Player'] == player].sort_values('Day')
    rolling = p_data['Score'].rolling(window=3, min_periods=1).mean()
    plt.plot(p_data['Day'], rolling, label=player, color=player_colors.get(player, '#808080'), linewidth=2, marker='o',
             markersize=4)
plt.title('3-Day Rolling Average Performance')
plt.xlabel('Day')
plt.ylabel('Score')
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('statistics/performance_over_time.png')

print(stats.head())
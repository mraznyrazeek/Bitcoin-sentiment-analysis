import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('csv/Bitcoin_news.csv')

# Convert to datetime and set as index
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# get monthly counts
monthly_counts = df.resample('M').size()

# Seaborn style
sns.set(style='whitegrid', context='talk', palette='muted')

plt.figure(figsize=(15, 8))
plt.plot(monthly_counts.index, monthly_counts, color='dodgerblue', marker='o', markersize=7, linewidth=2)
plt.fill_between(monthly_counts.index, monthly_counts, color='skyblue', alpha=0.3)
sns.despine(offset=10, trim=True)
plt.title('Monthly Bitcoin News Articles', fontsize=20, fontweight='bold', color='navy')
plt.xlabel('Date', fontsize=16, fontstyle='italic')
plt.ylabel('Number of Articles', fontsize=16, fontstyle='italic')
plt.xticks(rotation=45, fontsize=14, ha='right')
plt.yticks(fontsize=14)
plt.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

plt.subplots_adjust(bottom=0.15)

# Annotating points
max_count = monthly_counts.max()
plt.annotate(f'Peak ({max_count})', xy=(monthly_counts.idxmax(), max_count), xytext=(monthly_counts.idxmax(), max_count+10), 
             arrowprops=dict(facecolor='black', shrink=0.05), fontsize=14)

plt.show()

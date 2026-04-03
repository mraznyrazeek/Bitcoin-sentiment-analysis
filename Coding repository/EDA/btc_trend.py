import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('csv/Bitcoin_data.csv')

# Convert to datetime and set as index
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# 30-day moving average
df['30_day_MA'] = df['Close'].rolling(window=30).mean()

# Seaborn style
sns.set(style='whitegrid', context='talk', palette='muted')

# Plotting
plt.figure(figsize=(15, 8))
plt.plot(df.index, df['Close'], color='dodgerblue', label='Daily Close')
plt.plot(df.index, df['30_day_MA'], color='crimson', label='30-Day Moving Average')

sns.despine(offset=10, trim=True)
plt.title('Bitcoin Price Trend', fontsize=20, fontweight='bold', color='navy')
plt.xlabel('Date', fontsize=16, fontstyle='italic')
plt.ylabel('Price in USD', fontsize=16, fontstyle='italic')
plt.xticks(rotation=45, fontsize=14, ha='right')
plt.yticks(fontsize=14)
plt.legend()
plt.tight_layout()
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read the CSV 
df = pd.read_csv('modifed_csv/monthlyavgBTC_newsVADERscore.csv')

# Convert to datetime format
df['date'] = pd.to_datetime(df['date'])

# Set date column as the index
df.set_index('date', inplace=True)

# Create subplots
fig, ax1 = plt.subplots(figsize=(12, 6))

# Resample the data to a daily frequency
df_resampled = df.resample('D').interpolate(method='cubic')

# Plot Bitcoin price on the first y-axis 
ax1.set_xlabel('Date', fontsize=14, fontweight='bold')
ax1.set_ylabel('Bitcoin Price', color='red', fontsize=12, fontweight='bold')
ax1.plot(df_resampled.index, df_resampled['Bitcoin_Price'], color='red', linewidth=2)
ax1.tick_params(axis='y', labelcolor='red')

# Plot BERT sentiment scores on the seccond y-axis 
ax2 = ax1.twinx()
ax2.set_ylabel('News Sentiment Score', color='green', fontsize=12, fontweight='bold')
ax2.plot(df_resampled.index, df_resampled['VADER_Score'], color='green', linewidth=2)
ax2.tick_params(axis='y', labelcolor='green')

ax1.grid()
ax1.legend(['Bitcoin Price'], loc='upper left', fontsize=12)
ax2.legend(['VADER Sentiment Score'], loc='upper right', fontsize=12)

# Set the title
plt.title('Bitcoin Price vs. VADER Sentiment Score Over Time (News)', fontsize=16, fontweight='bold')
plt.show()

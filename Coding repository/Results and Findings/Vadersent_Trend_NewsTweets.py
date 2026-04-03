import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read CSV 
df = pd.read_csv('modifed_csv/monthly_avg_tweets_score_news.csv')

# Convert to datetime format
df['date'] = pd.to_datetime(df['date'])

# Set date column as the index
df.set_index('date', inplace=True)

# Create subplots
fig, ax1 = plt.subplots(figsize=(12, 6))

# Resample the data to a daily frequency
df_resampled = df.resample('D').interpolate(method='cubic')

# Plot Bitcoin price on the first y-axis e
ax1.set_xlabel('Date', fontsize=14, fontweight='bold')
ax1.set_ylabel('VADER score (News)', color='green', fontsize=12, fontweight='bold')
ax1.plot(df_resampled.index, df_resampled['News_polarity_score'], color='green', linewidth=2)
ax1.tick_params(axis='y', labelcolor='green')

# Plot VADER sentiment scores on the seccond y-axis 
ax2 = ax1.twinx()
ax2.set_ylabel('VADER score (Tweets)', color='blue', fontsize=12, fontweight='bold')
ax2.plot(df_resampled.index, df_resampled['Tweets_polarity_score'], color='blue', linewidth=2)
ax2.tick_params(axis='y', labelcolor='blue')

ax1.grid()
ax1.legend(['VADER score (News)'], loc='upper left', fontsize=12)
ax2.legend(['VADER score (Tweets)'], loc='upper right', fontsize=12)

# Set the title
plt.title('News vs. Tweets VADER Sentiment Score Over Time', fontsize=16, fontweight='bold')
plt.show()
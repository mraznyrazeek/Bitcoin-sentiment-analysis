import pandas as pd
import matplotlib.pyplot as plt

# Raed CSV
df = pd.read_csv('modifed_csv/Tweetssentiment_average.csv')

# Convert the year and month columns to a datetime format
# Create a new column for the date
df['date'] = pd.to_datetime(df[['year', 'month']].assign(day=1))

# Create a figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Plot the Vader Sentiment trend 
ax.plot(df['date'], df['vader_sentiment_numeric'], label='Vader Sentiment')

# Plot the BERT Sentiment trend 
ax.plot(df['date'], df['bert_sentiment_numeric'], label='BERT Sentiment')
ax.set_xlabel('Year')
ax.set_ylabel('Sentiment Score')

# Set the title
ax.set_title('VADER vs BERT Tweets Sentiment Trends Over Time')
ax.legend()
plt.xticks(rotation=45)
ax.grid(True, linestyle='--', alpha=0.7)

# Show the plot
plt.tight_layout()
plt.show()
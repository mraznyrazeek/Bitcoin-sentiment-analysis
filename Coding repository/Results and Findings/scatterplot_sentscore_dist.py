import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read CSV
df = pd.read_csv("sentimental_csv/vaderbased_news.csv", parse_dates=["date"])

# Sort the DataFrame by date
df.sort_values(by="date", inplace=True)

# Group data by date and calculate the mean sentiment score 
daily_sentiment = df.groupby(df["date"].dt.date)["polarity_score"].mean()
colors = sns.color_palette("flare", as_cmap=True)

# Normalize sentiment values
normalized_sentiment = (daily_sentiment - daily_sentiment.min()) / (daily_sentiment.max() - daily_sentiment.min())

# Create a scatter plot 
plt.figure(figsize=(12, 6))
plt.scatter(daily_sentiment.index, daily_sentiment.values, c=normalized_sentiment, cmap=colors, s=100)
plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8)

# Set title and labels
plt.title("Average Sentiment Trends Over Time", fontsize=16)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Average Sentiment", fontsize=12)
plt.xticks(rotation=45)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
cbar = plt.colorbar()
cbar.set_label("Normalized Sentiment")

plt.tight_layout()

# Display the plot
plt.show()

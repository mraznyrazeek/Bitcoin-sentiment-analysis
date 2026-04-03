import pandas as pd
import matplotlib.pyplot as plt

# Read CSV
df = pd.read_csv('sentimental_csv/bert_vader_based_tweets.csv')

# Calculate the counts of vader_sentiment and bert_sentiment
vader_sentiment_counts = df['vader_sentiment'].value_counts()
bert_sentiment_counts = df['bert_sentiment'].value_counts()
indices = ['Negative', 'Neutral', 'Positive']

# Create  bar graph 
plt.figure(figsize=(12, 6))

bar_width = 0.35
bar_positions = range(len(indices))

plt.bar(bar_positions, vader_sentiment_counts[indices], bar_width, label='Vader Sentiment', alpha=0.7, color='skyblue')
plt.bar([pos + bar_width for pos in bar_positions], bert_sentiment_counts[indices], bar_width, label='BERT Sentiment', alpha=0.7, color='lightcoral')

plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.title('Comparison of Vader Tweets Sentiment vs. BERT Tweets Sentiment')
plt.xticks([pos + bar_width / 2 for pos in bar_positions], indices)
plt.legend()

# Annotate the bars with count values
for i, count in enumerate(vader_sentiment_counts[indices]):
    plt.text(i, count + 20, str(count), ha='center', va='bottom', fontsize=12, color='black', fontweight='bold')

for i, count in enumerate(bert_sentiment_counts[indices]):
    plt.text(i + bar_width, count + 20, str(count), ha='center', va='bottom', fontsize=12, color='black', fontweight='bold')

plt.tight_layout()
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Raed CSV
df = pd.read_csv('modifed_csv/Newssentiment_average.csv')

# Calculate the correlation 
correlation = df['vader_sentiment_numeric'].corr(df['bert_sentiment_numeric'])

# Create a scatter plot 
plt.figure(figsize=(10, 8))
sns.set(style="whitegrid")
sns.scatterplot(x='vader_sentiment_numeric', y='bert_sentiment_numeric', data=df, alpha=1.0, palette="viridis", s=50)  # Increase alpha and s (marker size)
sns.regplot(x='vader_sentiment_numeric', y='bert_sentiment_numeric', data=df, scatter=False, color='red', label='Regression Line')

# Add Titles
plt.title('Vader vs. Bert News Sentiment Correlation', fontsize=16, fontweight='bold')
plt.xlabel('Vader Sentiment', fontsize=14, fontweight='bold')
plt.ylabel('Bert Sentiment', fontsize=14, fontweight='bold')

plt.legend(loc='best')
plt.tight_layout()
plt.show()

# Print the correlation
print(f'Correlation between Vader Sentiment and BERT Sentiment: {correlation:.2f}')

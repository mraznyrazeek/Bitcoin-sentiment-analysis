import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Read csv
df = pd.read_csv('modifed_csv/monthlyavgBTC_tweetsBERTscore.csv')

# Calculate the correlation 
correlation_matrix = df[['Bitcoin_Price', 'BERT_Score']].corr()

# Creating the heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', annot_kws={"size": 14})  # Increase font size for annotations

# Set font size 
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

# Title and labels
plt.title('Correlation between Bitcoin price movements and BERT Tweets sentiment', fontsize=16)
plt.xlabel('Metrics', fontsize=16)
plt.ylabel('Metrics', fontsize=16)

# Show heatmap
plt.show()



import pandas as pd

# Raed
df = pd.read_csv('sentimental_csv/bert_vader_based_news.csv')

# Map sentiment labels to numeric values
def map_sentiment_to_numeric(sentiment):
    if sentiment == 'Negative':
        return -1
    elif sentiment == 'Neutral':
        return 0
    elif sentiment == 'Positive':
        return 1
    else:
        return None

# Map Vader Sentiment and BERT Sentiment to numeric values
df['vader_sentiment_numeric'] = df['vader_sentiment'].apply(map_sentiment_to_numeric)
df['bert_sentiment_numeric'] = df['bert_sentiment'].apply(map_sentiment_to_numeric)

# Convert to datetime format
df['date'] = pd.to_datetime(df['date'])

# Extract target column
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month

# Group the data by year, month, and calculate the monthly averages
vader_monthly_avg = df.groupby(['year', 'month'])['vader_sentiment_numeric'].mean().reset_index()
bert_monthly_avg = df.groupby(['year', 'month'])['bert_sentiment_numeric'].mean().reset_index()

# Merge the two DataFrames on 'year' and 'month'
merged_df = pd.merge(vader_monthly_avg, bert_monthly_avg, on=['year', 'month'], suffixes=('_vader', '_bert'))
merged_df.to_csv('Newssentiment_average.csv', index=False)

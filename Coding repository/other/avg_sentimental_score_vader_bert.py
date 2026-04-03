import pandas as pd

# Raed Both CSV
bitcoin_df = pd.read_csv('sentimental_csv/Vaderbased_news.csv')
bert_df = pd.read_csv('sentimental_csv/Vaderbased_tweets.csv')

# Convert to datetime format
bitcoin_df['date'] = pd.to_datetime(bitcoin_df['date'])
bert_df['date'] = pd.to_datetime(bert_df['date'])

# Filter records 
start_date = pd.to_datetime('2021-02-05') 
bitcoin_df = bitcoin_df[bitcoin_df['date'] >= start_date]
bert_df = bert_df[bert_df['date'] >= start_date]

# Set the date column as the index for both DataFrames
bitcoin_df.set_index('date', inplace=True)
bert_df.set_index('date', inplace=True)

# Resample the data to monthly frequency and calculate the mean
monthly_avg_bitcoin = bitcoin_df['polarity_score'].resample('M').mean()
monthly_avg_bert = bert_df['polarity_score'].resample('M').mean()

# Create a new DataFrame with the merged data
merged_df = pd.DataFrame({'News_polarity_score': monthly_avg_bitcoin, 'Tweets_polarity_score': monthly_avg_bert})

# Reset the index
merged_df.reset_index(inplace=True)
merged_df.to_csv('monthly_avg_tweets_score_news.csv', index=False)

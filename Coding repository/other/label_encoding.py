import pandas as pd

# Read the csv
df = pd.read_csv('csv/bertbased_tweets.csv')

# Convert the values to sentiment labels
def map_bert_score_to_sentiment(score):
    if score == 0:
        return 'Negative'
    elif score == 1:
        return 'Neutral'
    elif score == 2:
        return 'Positive'
    else:
        return 'Unknown'

# Create new sentimental column
df['bert_sentiment'] = df['bert_score'].apply(map_bert_score_to_sentiment)

# Arrange the columns
column_order = ['date', 'tweet', 'cleaned_text', 'vader_polarity_score', 'vader_sentiment', 'bert_score', 'bert_sentiment']
df = df[column_order]

df.to_csv('bert_vader_based_tweets.csv', index=False)

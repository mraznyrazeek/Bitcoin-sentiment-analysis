import numpy as np
import pandas as pd
import preprocessor as p
from gensim.parsing.preprocessing import remove_stopwords

# Read CSV file
df = pd.read_csv('csv/tweets.csv')

# Preprocess the tweet text
def preprocess_tweet(row):
    text = row['tweet']
    # Check the value is a string or not
    if isinstance(text, str):  
        text = p.clean(text)
    return text

# Apply the preprocessing function to the column
df['text'] = df.apply(preprocess_tweet, axis=1)

# Remove stopwords
def stopword_removal(row):
    text = row['tweet']
    if isinstance(text, str): 
        text = remove_stopwords(text)
    return text

# Apply the stopword removal function
df['text'] = df.apply(stopword_removal, axis=1)

# Convert text to lowercase 
# Remove non-alphanumeric characters
df['text'] = df['text'].str.lower().str.replace('[^\w\s]', ' ').str.replace('\s\s+', ' ')

# Save the DataFrame to CSV
df.to_csv('preprocessed_tweets.csv', index=False)

print(df.head())

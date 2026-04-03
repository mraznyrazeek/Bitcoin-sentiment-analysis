import pandas as pd
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Exception Handling: Handle missing values in the text data gracefully
def handle_missing_text(text):
    if pd.isna(text):
        return ""
    return text

# Download the VADER lexicon
try:
    nltk.download('vader_lexicon')
except nltk.exceptions.HTTPError as e:
    print(f"Error downloading VADER lexicon: {e}")

# Install VADER
sia = SentimentIntensityAnalyzer()

# Raed the CSV
try:
    df = pd.read_csv("postcovid_tweets.csv", encoding="utf-8")
except FileNotFoundError as e:
    print(f"Error loading data: {e}")
    df = pd.DataFrame()

# Raeding chunk Data 
chunk_size = 1000  
for i in range(0, len(df), chunk_size):
    chunk = df.iloc[i:i + chunk_size]
    
    # Sentimental clasification
    def classify_vader_sentiment(text):
        scores = sia.polarity_scores(text)
        compound_score = scores['compound']
        if compound_score >= 0.05:
            sentiment_label = 'Positive'
        elif compound_score <= -0.05:
            sentiment_label = 'Negative'
        else:
            sentiment_label = 'Neutral'
        return sentiment_label, compound_score

    # Apply the function to DataFrame
    #chunk[['vader_sentiment_label', 'vader_polarity_score']] = chunk['heading'].apply(lambda x: pd.Series(classify_vader_sentiment(x)))
    chunk[['vader_sentiment_label', 'vader_polarity_score']] = chunk['cleaned_text'].apply(lambda x: pd.Series(classify_vader_sentiment(x)))
   
    # Save to new CSV
    chunk.to_csv("vaderbased.csv", mode='a', header=(i == 0), index=False)

# Handling Neutral Sentiment
neutral_threshold = 0.1 

# Calculate record count and memory usage
record_count = len(df)
memory_usage = df.memory_usage().sum() / (1024 * 1024) 

# Print summary information
print(f"Records Count: {record_count}")
print(f"Memory Usage: {memory_usage:.2f} MB")
print("VADER Sentiment Analysis Successful")

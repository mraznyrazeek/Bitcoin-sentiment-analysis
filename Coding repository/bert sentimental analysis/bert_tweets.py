import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Loading the trained model
model_dir = r'C:\Users\Razny Razeek\project\bert_sentiment_model'
model = AutoModelForSequenceClassification.from_pretrained(model_dir)

# Read the CSV 
csv_file = 'csv/vaderbased_tweets.csv'
df = pd.read_csv(csv_file)
text_column = 'cleaned_text'

# Convert the data to strings
df[text_column] = df[text_column].fillna('').astype(str)

# Tokeing
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Store sentiment result 
sentiments = []

# Batch process
batch_size = 32  
batch_texts = [] 

for index, text in enumerate(df[text_column]):
    if text.strip():
        batch_texts.append(text)

        # Perform sentiment analysis to the batch size
        if len(batch_texts) == batch_size or index == len(df) - 1:
            tokens = tokenizer(batch_texts, truncation=True, padding=True, return_tensors='pt', max_length=128)
            inputs = {key: value.to('cuda' if torch.cuda.is_available() else 'cpu') for key, value in tokens.items()}
            outputs = model(**inputs)
            logits = outputs.logits
            batch_sentiments = torch.argmax(logits, dim=1).tolist()
            sentiments.extend(batch_sentiments)
            batch_texts = [] 

    if (index + 1) % 10 == 0:
        print(f"Processed {index + 1}/{len(df)} records.")

if len(sentiments) < len(df):
    sentiments.extend([-1] * (len(df) - len(sentiments)))

# Apply result to Dataframe
df['bert_sentiment'] = sentiments

# Save to CSV
output_csv = 'bertbased_tweets.csv'  

print(f"Sentiment analysis results saved to {output_csv}")


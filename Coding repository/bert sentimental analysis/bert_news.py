import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Loading the trained model
model_dir = r'C:\Users\Razny Razeek\project\bert_sentiment_model'
model = AutoModelForSequenceClassification.from_pretrained(model_dir)

# Raed the CSV
csv_file = 'vaderbased_news.csv'  # Replace with the path to your CSV file
df = pd.read_csv(csv_file)
text_column = 'cleaned_text'  # Replace with the name of the text column in your CSV

# Tokenizing and Choose te BERT model varient
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
sentiments = []

# conduct sentimental analysis
for text in df[text_column]:
    tokens = tokenizer([text], truncation=True, padding=True, return_tensors='pt', max_length=128)
    inputs = {key: value.to('cuda' if torch.cuda.is_available() else 'cpu') for key, value in tokens.items()}
    outputs = model(**inputs)
    logits = outputs.logits
    sentiment = torch.argmax(logits, dim=1).item()
    sentiments.append(sentiment)


# Create a dataframe with sentiment prediction
df['bert_sentiment'] = sentiments

# Save to new CSV file
output_csv = 'bertbased-tweets.csv'
df.to_csv(output_csv, index=False)

print(f"Sentiment prediction result saved to {output_csv}")

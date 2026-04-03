import pandas as pd

# Read clean_01 csv
df = pd.read_csv('cleaned_dataset.csv')

# Drop null values
df = df.dropna()

# Filter rows based on keywords in the 'heading' column
keywords = ['bitcoin', 'btc', 'crypto', 'cryptocurrency']
df = df[df['heading'].str.lower().str.contains('|'.join(keywords))]
df = df.reset_index(drop=True)

# Save to new CSV file
df.to_csv('cleaned_dataset_2.csv', index=False)
print("Cleaning and saving to CSV complete.")

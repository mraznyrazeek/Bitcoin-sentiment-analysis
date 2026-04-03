import pandas as pd

# Read csv
df = pd.read_csv('cleaned_dataset_2.csv')

# Drop duplicates
df = df.drop_duplicates(subset=['heading'])

# Reset index
df = df.reset_index(drop=True)

# Save to a new CSV 
df.to_csv('Bitcoin_news.csv', index=False)

print("Removing duplicates and saving to CSV complete.")

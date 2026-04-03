import pandas as pd

# Raed the csv
df = pd.read_csv('gdelt_news.csv')

# Filter records 
df = df[df['language'].str.lower() == 'english']

# Convert datetime format
df['seendate'] = pd.to_datetime(df['seendate'], format='%Y%m%dT%H%M%SZ')

# Drop column 
df = df.drop(['url', 'url_mobile', 'socialimage', 'language'], axis=1)

# Generate a new column
df['news_id'] = range(1, len(df) + 1)

# Convert to lowercase
df['title'] = df['title'].str.lower()

# Rename column name
df = df.rename(columns={'title': 'heading', 'seendate': 'date'})

# order the column
df = df[['news_id','date','domain','heading', 'sourcecountry']]

# Save the cleaned dataset to a new CSV 
df.to_csv('cleaned_dataset.csv', index=False)

print("Cleaning and saving to CSV complete.")

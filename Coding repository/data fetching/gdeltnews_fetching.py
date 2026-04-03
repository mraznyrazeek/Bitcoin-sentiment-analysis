import requests
import json
import csv
from datetime import datetime, timedelta

# Fetch news articles from GDELT API
def fetch_gdelt_news(query, start_date, end_date):
    base_url = "https://api.gdeltproject.org/api/v2/doc/doc"
    all_news = []

    date_format = "%Y%m%d%H%M%S"
    start_str = start_date.strftime(date_format)
    end_str = end_date.strftime(date_format)

    params = {
        "query": query,
        "mode": "ArtList",
        "maxrecords": 250,
        "format": "json",
        "startdatetime": start_str,
        "enddatetime": end_str,
        "sort": "hybridrel"
    }

    # Send request to the GDELT API
    response = requests.get(base_url, params=params)
    if response.status_code == 200:
        try:
            data = json.loads(response.text, strict=False)
            if 'articles' in data:
                news_items = data['articles']
                all_news.extend(news_items)
            else:
                print(f"'articles' key not found in the returned data for date range: {start_date} to {end_date}")
        except json.JSONDecodeError:
            print(f"Failed to parse JSON for date range: {start_date} to {end_date}")

    return all_news

# Save the records to CSV file
def save_to_csv(records, filename):
    keys = records[0].keys()
    with open(filename, 'w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)

# Main function
def main():
    # Date range of Fetching records
    start_date = datetime(2017, 1, 1)
    end_date = datetime(2023, 11, 25)
    all_records = []

    delta = timedelta(days=1)
    while start_date <= end_date:
        print(f"Fetching news for date: {start_date}")
        next_date = start_date + delta
        # Requesting news articles related to "Bitcoin" 
        all_records.extend(fetch_gdelt_news("Bitcoin", start_date, next_date))
        start_date = next_date

    print(f"Total records fetched: {len(all_records)}")
    
    # Save the fetched records to a CSV file
    save_to_csv(all_records, 'gdelt_news.csv')
    print("Records saved to 'gdelt_new.csv'.")

if __name__ == "__main__":
    main()


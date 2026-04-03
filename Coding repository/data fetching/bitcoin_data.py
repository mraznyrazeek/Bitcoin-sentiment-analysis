import yfinance as yf
import datetime

# Set the currency mark
bitcoin_ticker = 'BTC-USD'

# Calculate the previous 10 years data from present
ten_years_ago = datetime.date.today() - datetime.timedelta(days=365*10)

# Fetch the bitcoin historical price data
bitcoin_data = yf.download(bitcoin_ticker, start=ten_years_ago, end=datetime.date.today())

# Round all numeric columns to two decimal places
bitcoin_data = bitcoin_data.round(2)

# Save to a CSV file
csv_file_path = 'bitcoin_historical_data.csv'
bitcoin_data.to_csv(csv_file_path)

print(f"Data saved to {csv_file_path}")



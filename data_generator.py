"""
Stock Data Generator Module

This module generates simulated historical stock data for testing the recommendation system.
It creates realistic stock price movements with various market conditions.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random


class StockDataGenerator:
    """Generates realistic simulated stock data for multiple companies."""
    
    def __init__(self, seed=42):
        """
        Initialize the data generator.
        
        Args:
            seed (int): Random seed for reproducible results
        """
        np.random.seed(seed)
        random.seed(seed)
        
        # Sample stock symbols and company types
        self.stock_symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NFLX', 'NVDA',
            'BABA', 'V', 'JNJ', 'WMT', 'PG', 'HD', 'UNH', 'DIS', 'MA', 'PYPl',
            'ADBE', 'CRM', 'INTC', 'CSCO', 'VZ', 'T', 'XOM', 'CVX', 'KO', 'PEP'
        ]
        
        # Company characteristics for realistic simulation
        self.company_profiles = {
            'tech_growth': {'volatility': 0.3, 'growth_rate': 0.15, 'symbols': ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NFLX', 'NVDA']},
            'tech_stable': {'volatility': 0.2, 'growth_rate': 0.08, 'symbols': ['ADBE', 'CRM', 'INTC', 'CSCO']},
            'finance': {'volatility': 0.25, 'growth_rate': 0.06, 'symbols': ['V', 'MA', 'PYPL']},
            'healthcare': {'volatility': 0.15, 'growth_rate': 0.05, 'symbols': ['JNJ', 'UNH']},
            'consumer': {'volatility': 0.18, 'growth_rate': 0.04, 'symbols': ['WMT', 'PG', 'HD', 'DIS', 'KO', 'PEP']},
            'telecom': {'volatility': 0.20, 'growth_rate': 0.02, 'symbols': ['VZ', 'T']},
            'energy': {'volatility': 0.35, 'growth_rate': 0.03, 'symbols': ['XOM', 'CVX']},
            'international': {'volatility': 0.28, 'growth_rate': 0.10, 'symbols': ['BABA']}
        }
    
    def generate_stock_data(self, symbol, start_date='2020-01-01', end_date='2023-12-31', initial_price=100):
        """
        Generate historical stock data for a single symbol.
        
        Args:
            symbol (str): Stock symbol
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            initial_price (float): Starting stock price
            
        Returns:
            pandas.DataFrame: Historical stock data with OHLCV columns
        """
        # Find company profile
        profile_name = 'tech_stable'  # default
        for profile, data in self.company_profiles.items():
            if symbol in data['symbols']:
                profile_name = profile
                break
        
        profile = self.company_profiles[profile_name]
        
        # Generate date range
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        dates = pd.date_range(start=start_dt, end=end_dt, freq='D')
        dates = [d for d in dates if d.weekday() < 5]  # Only weekdays
        
        # Generate price movements
        n_days = len(dates)
        daily_returns = np.random.normal(
            profile['growth_rate'] / 252,  # Convert annual to daily
            profile['volatility'] / np.sqrt(252),  # Convert annual volatility to daily
            n_days
        )
        
        # Add some momentum and mean reversion patterns
        for i in range(1, n_days):
            # Add momentum (trending behavior)
            momentum = 0.1 * daily_returns[i-1]
            # Add some mean reversion
            if i > 10:
                recent_returns = daily_returns[i-10:i]
                if np.mean(recent_returns) > 0.02:  # If too positive, add negative pressure
                    momentum -= 0.05
                elif np.mean(recent_returns) < -0.02:  # If too negative, add positive pressure
                    momentum += 0.05
            
            daily_returns[i] += momentum
        
        # Calculate prices
        prices = [initial_price]
        for ret in daily_returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        # Generate OHLC data
        data = []
        for i, (date, close_price) in enumerate(zip(dates, prices)):
            # Generate realistic OHLC from close price
            volatility_factor = np.random.uniform(0.5, 1.5)
            daily_range = close_price * profile['volatility'] / np.sqrt(252) * volatility_factor
            
            high = close_price + np.random.uniform(0, daily_range)
            low = close_price - np.random.uniform(0, daily_range)
            open_price = low + np.random.uniform(0, high - low)
            
            # Ensure OHLC logic is maintained
            high = max(high, open_price, close_price)
            low = min(low, open_price, close_price)
            
            # Generate volume
            base_volume = np.random.uniform(1000000, 5000000)
            volume_multiplier = 1 + abs(daily_returns[i]) * 5  # Higher volume on big moves
            volume = int(base_volume * volume_multiplier)
            
            data.append({
                'Date': date,
                'Symbol': symbol,
                'Open': round(open_price, 2),
                'High': round(high, 2),
                'Low': round(low, 2),
                'Close': round(close_price, 2),
                'Volume': volume
            })
        
        return pd.DataFrame(data)
    
    def generate_market_data(self, symbols=None, start_date='2020-01-01', end_date='2023-12-31'):
        """
        Generate market data for multiple stocks.
        
        Args:
            symbols (list): List of stock symbols. If None, uses default symbols
            start_date (str): Start date in YYYY-MM-DD format
            end_date (str): End date in YYYY-MM-DD format
            
        Returns:
            pandas.DataFrame: Combined historical data for all stocks
        """
        if symbols is None:
            symbols = self.stock_symbols[:20]  # Use first 20 symbols
        
        all_data = []
        
        for symbol in symbols:
            # Random initial price between $20 and $200
            initial_price = np.random.uniform(20, 200)
            stock_data = self.generate_stock_data(symbol, start_date, end_date, initial_price)
            all_data.append(stock_data)
        
        return pd.concat(all_data, ignore_index=True)
    
    def save_market_data(self, filepath, symbols=None, start_date='2020-01-01', end_date='2023-12-31'):
        """
        Generate and save market data to CSV file.
        
        Args:
            filepath (str): Path to save CSV file
            symbols (list): List of stock symbols
            start_date (str): Start date
            end_date (str): End date
        """
        data = self.generate_market_data(symbols, start_date, end_date)
        data.to_csv(filepath, index=False)
        print(f"Market data saved to {filepath}")
        return data


if __name__ == "__main__":
    # Example usage
    generator = StockDataGenerator()
    
    # Generate data for a few stocks
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN']
    market_data = generator.generate_market_data(symbols, '2022-01-01', '2023-12-31')
    
    print("Sample market data:")
    print(market_data.head())
    print(f"\nGenerated data for {len(symbols)} stocks")
    print(f"Total records: {len(market_data)}")
    print(f"Date range: {market_data['Date'].min()} to {market_data['Date'].max()}")
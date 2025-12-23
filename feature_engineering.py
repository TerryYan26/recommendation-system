"""
Feature Engineering Module

This module calculates technical indicators and financial metrics used for stock recommendations.
Includes volatility, momentum, and performance indicators.
"""

import pandas as pd
import numpy as np
from typing import Dict, List


class TechnicalIndicators:
    """Calculate technical indicators and financial metrics for stock analysis."""
    
    @staticmethod
    def calculate_returns(prices: pd.Series, periods: int = 1) -> pd.Series:
        """
        Calculate percentage returns over specified periods.
        
        Args:
            prices (pd.Series): Stock prices
            periods (int): Number of periods for return calculation
            
        Returns:
            pd.Series: Percentage returns
        """
        return prices.pct_change(periods=periods)
    
    @staticmethod
    def calculate_volatility(returns: pd.Series, window: int = 30) -> pd.Series:
        """
        Calculate rolling volatility (standard deviation of returns).
        
        Args:
            returns (pd.Series): Daily returns
            window (int): Rolling window size
            
        Returns:
            pd.Series: Rolling volatility
        """
        return returns.rolling(window=window).std() * np.sqrt(252)  # Annualized
    
    @staticmethod
    def calculate_momentum(prices: pd.Series, window: int = 20) -> pd.Series:
        """
        Calculate price momentum (rate of change).
        
        Args:
            prices (pd.Series): Stock prices
            window (int): Lookback window
            
        Returns:
            pd.Series: Momentum indicator
        """
        return (prices / prices.shift(window) - 1) * 100
    
    @staticmethod
    def calculate_moving_average(prices: pd.Series, window: int = 50) -> pd.Series:
        """
        Calculate simple moving average.
        
        Args:
            prices (pd.Series): Stock prices
            window (int): Moving average window
            
        Returns:
            pd.Series: Moving average
        """
        return prices.rolling(window=window).mean()
    
    @staticmethod
    def calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
        """
        Calculate Relative Strength Index (RSI).
        
        Args:
            prices (pd.Series): Stock prices
            window (int): RSI window
            
        Returns:
            pd.Series: RSI values
        """
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def calculate_bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2) -> Dict[str, pd.Series]:
        """
        Calculate Bollinger Bands.
        
        Args:
            prices (pd.Series): Stock prices
            window (int): Moving average window
            num_std (float): Number of standard deviations for bands
            
        Returns:
            Dict with upper_band, lower_band, and middle_band
        """
        middle_band = prices.rolling(window=window).mean()
        std_dev = prices.rolling(window=window).std()
        upper_band = middle_band + (std_dev * num_std)
        lower_band = middle_band - (std_dev * num_std)
        
        return {
            'upper_band': upper_band,
            'middle_band': middle_band,
            'lower_band': lower_band
        }
    
    @staticmethod
    def calculate_sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns (pd.Series): Daily returns
            risk_free_rate (float): Annual risk-free rate
            
        Returns:
            float: Sharpe ratio
        """
        excess_returns = returns - risk_free_rate / 252  # Convert to daily
        return np.sqrt(252) * excess_returns.mean() / returns.std()
    
    @staticmethod
    def calculate_max_drawdown(prices: pd.Series) -> float:
        """
        Calculate maximum drawdown.
        
        Args:
            prices (pd.Series): Stock prices
            
        Returns:
            float: Maximum drawdown percentage
        """
        rolling_max = prices.expanding().max()
        drawdown = (prices / rolling_max - 1) * 100
        return drawdown.min()


class FeatureEngineer:
    """Main class for generating stock features for recommendation system."""
    
    def __init__(self):
        self.indicators = TechnicalIndicators()
    
    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate comprehensive features for each stock.
        
        Args:
            data (pd.DataFrame): Stock market data with OHLCV columns
            
        Returns:
            pd.DataFrame: Engineered features for each stock
        """
        features_list = []
        
        for symbol in data['Symbol'].unique():
            stock_data = data[data['Symbol'] == symbol].copy()
            stock_data = stock_data.sort_values('Date')
            
            # Calculate basic returns
            stock_data['returns'] = self.indicators.calculate_returns(stock_data['Close'])
            
            # Calculate technical indicators
            stock_data['volatility_30'] = self.indicators.calculate_volatility(stock_data['returns'], 30)
            stock_data['momentum_20'] = self.indicators.calculate_momentum(stock_data['Close'], 20)
            stock_data['sma_50'] = self.indicators.calculate_moving_average(stock_data['Close'], 50)
            stock_data['sma_200'] = self.indicators.calculate_moving_average(stock_data['Close'], 200)
            stock_data['rsi'] = self.indicators.calculate_rsi(stock_data['Close'])
            
            # Bollinger Bands
            bb = self.indicators.calculate_bollinger_bands(stock_data['Close'])
            stock_data['bb_upper'] = bb['upper_band']
            stock_data['bb_middle'] = bb['middle_band']
            stock_data['bb_lower'] = bb['lower_band']
            
            # Price position relative to moving averages
            stock_data['price_to_sma50'] = (stock_data['Close'] / stock_data['sma_50'] - 1) * 100
            stock_data['price_to_sma200'] = (stock_data['Close'] / stock_data['sma_200'] - 1) * 100
            
            # Recent performance metrics
            stock_data['return_1d'] = stock_data['returns']
            stock_data['return_5d'] = self.indicators.calculate_returns(stock_data['Close'], 5)
            stock_data['return_20d'] = self.indicators.calculate_returns(stock_data['Close'], 20)
            stock_data['return_60d'] = self.indicators.calculate_returns(stock_data['Close'], 60)
            
            # Volume indicators
            stock_data['volume_sma'] = stock_data['Volume'].rolling(20).mean()
            stock_data['volume_ratio'] = stock_data['Volume'] / stock_data['volume_sma']
            
            features_list.append(stock_data)
        
        return pd.concat(features_list, ignore_index=True)
    
    def create_stock_profile(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create aggregated profile for each stock based on recent performance.
        
        Args:
            data (pd.DataFrame): Engineered stock data
            
        Returns:
            pd.DataFrame: Stock profiles with key metrics
        """
        profiles = []
        
        for symbol in data['Symbol'].unique():
            stock_data = data[data['Symbol'] == symbol].copy()
            stock_data = stock_data.dropna()
            
            if len(stock_data) < 50:  # Skip if insufficient data
                continue
            
            # Get recent data (last 60 trading days)
            recent_data = stock_data.tail(60)
            
            # Calculate profile metrics
            profile = {
                'Symbol': symbol,
                'current_price': recent_data['Close'].iloc[-1],
                'avg_volatility': recent_data['volatility_30'].mean(),
                'avg_momentum': recent_data['momentum_20'].mean(),
                'recent_return_20d': recent_data['return_20d'].iloc[-1],
                'recent_return_60d': recent_data['return_60d'].iloc[-1],
                'avg_rsi': recent_data['rsi'].mean(),
                'price_to_sma50': recent_data['price_to_sma50'].iloc[-1],
                'price_to_sma200': recent_data['price_to_sma200'].iloc[-1],
                'avg_volume_ratio': recent_data['volume_ratio'].mean(),
                'sharpe_ratio': self.indicators.calculate_sharpe_ratio(recent_data['returns']),
                'max_drawdown': self.indicators.calculate_max_drawdown(recent_data['Close']),
                'trend_strength': recent_data['momentum_20'].iloc[-5:].mean(),  # Recent trend
                'volatility_trend': recent_data['volatility_30'].iloc[-10:].mean() / recent_data['volatility_30'].iloc[-20:-10].mean() if len(recent_data) >= 20 else 1,
                'last_updated': recent_data['Date'].iloc[-1]
            }
            
            profiles.append(profile)
        
        return pd.DataFrame(profiles)
    
    def classify_stock_type(self, profile: pd.Series) -> str:
        """
        Classify stock type based on its characteristics.
        
        Args:
            profile (pd.Series): Stock profile
            
        Returns:
            str: Stock classification
        """
        volatility = profile['avg_volatility']
        momentum = profile['avg_momentum']
        rsi = profile['avg_rsi']
        
        if volatility > 0.3:
            if momentum > 5:
                return 'high_growth'
            else:
                return 'high_risk'
        elif volatility < 0.15:
            if momentum > 0:
                return 'stable_growth'
            else:
                return 'defensive'
        else:
            if momentum > 2:
                return 'growth'
            elif rsi < 30:
                return 'value'
            else:
                return 'balanced'


if __name__ == "__main__":
    # Example usage
    from data_generator import StockDataGenerator
    
    # Generate sample data
    generator = StockDataGenerator()
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA']
    market_data = generator.generate_market_data(symbols, '2023-01-01', '2023-12-31')
    
    # Engineer features
    engineer = FeatureEngineer()
    features = engineer.engineer_features(market_data)
    profiles = engineer.create_stock_profile(features)
    
    print("Stock Profiles:")
    print(profiles[['Symbol', 'avg_volatility', 'avg_momentum', 'recent_return_20d', 'sharpe_ratio']].round(4))
    
    # Classify stocks
    profiles['stock_type'] = profiles.apply(engineer.classify_stock_type, axis=1)
    print("\nStock Classifications:")
    print(profiles[['Symbol', 'stock_type']])
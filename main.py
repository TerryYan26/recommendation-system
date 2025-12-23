"""
Stock Recommendation System - Main Application

This is the main application that combines data generation, feature engineering,
and recommendation algorithms to provide stock investment recommendations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import argparse
import os

from data_generator import StockDataGenerator
from feature_engineering import FeatureEngineer
from recommendation_engine import StockRecommendationEngine


class StockRecommendationSystem:
    """Complete stock recommendation system."""
    
    def __init__(self, data_file=None):
        """
        Initialize the recommendation system.
        
        Args:
            data_file (str): Path to existing data file, if None will generate new data
        """
        self.data_generator = StockDataGenerator()
        self.feature_engineer = FeatureEngineer()
        self.recommendation_engine = StockRecommendationEngine()
        
        self.market_data = None
        self.stock_features = None
        self.stock_profiles = None
        self.data_file = data_file
        
        # Default stock universe
        self.default_symbols = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'META', 'NFLX', 'NVDA',
            'V', 'MA', 'JNJ', 'UNH', 'WMT', 'HD', 'PG', 'KO', 'PEP', 'DIS',
            'ADBE', 'CRM', 'INTC', 'CSCO', 'VZ', 'T', 'XOM', 'CVX', 'BABA'
        ]
    
    def load_or_generate_data(self, symbols=None, start_date='2022-01-01', end_date='2023-12-31', force_generate=False):
        """
        Load existing data or generate new market data.
        
        Args:
            symbols (list): List of stock symbols
            start_date (str): Start date for data
            end_date (str): End date for data
            force_generate (bool): Force generation of new data
        """
        if symbols is None:
            symbols = self.default_symbols[:20]  # Use first 20 symbols
        
        # Try to load existing data
        if self.data_file and os.path.exists(self.data_file) and not force_generate:
            print(f"Loading existing data from {self.data_file}")
            self.market_data = pd.read_csv(self.data_file)
            self.market_data['Date'] = pd.to_datetime(self.market_data['Date'])
        else:
            print(f"Generating new market data for {len(symbols)} stocks...")
            self.market_data = self.data_generator.generate_market_data(symbols, start_date, end_date)
            
            # Save generated data
            if self.data_file:
                self.market_data.to_csv(self.data_file, index=False)
                print(f"Market data saved to {self.data_file}")
        
        print(f"Loaded market data: {len(self.market_data)} records for {self.market_data['Symbol'].nunique()} stocks")
        print(f"Date range: {self.market_data['Date'].min().date()} to {self.market_data['Date'].max().date()}")
    
    def prepare_features(self):
        """Engineer features and create stock profiles."""
        print("Engineering technical features...")
        self.stock_features = self.feature_engineer.engineer_features(self.market_data)
        
        print("Creating stock profiles...")
        self.stock_profiles = self.feature_engineer.create_stock_profile(self.stock_features)
        
        # Add stock classifications
        self.stock_profiles['stock_type'] = self.stock_profiles.apply(
            self.feature_engineer.classify_stock_type, axis=1
        )
        
        print(f"Created profiles for {len(self.stock_profiles)} stocks")
    
    def train_recommendation_engine(self):
        """Train the recommendation engine with stock profiles."""
        print("Training recommendation engine...")
        self.recommendation_engine.fit(self.stock_profiles)
        print("Recommendation engine trained successfully!")
    
    def get_stock_recommendations(self, target_symbol, n_recommendations=5):
        """Get recommendations similar to a target stock."""
        try:
            similar_stocks = self.recommendation_engine.get_similar_stocks(target_symbol, n_recommendations)
            
            print(f"\nStocks similar to {target_symbol}:")
            print("-" * 50)
            
            recommendations = []
            for symbol, similarity in similar_stocks:
                stock_info = self.stock_profiles[self.stock_profiles['Symbol'] == symbol].iloc[0]
                recommendations.append({
                    'Symbol': symbol,
                    'Similarity': f"{similarity:.3f}",
                    'Current_Price': f"${stock_info['current_price']:.2f}",
                    'Return_20d': f"{stock_info['recent_return_20d']:.1%}",
                    'Volatility': f"{stock_info['avg_volatility']:.1%}",
                    'Sharpe_Ratio': f"{stock_info['sharpe_ratio']:.2f}",
                    'Stock_Type': stock_info['stock_type']
                })
                
            return pd.DataFrame(recommendations)
            
        except ValueError as e:
            print(f"Error: {e}")
            return pd.DataFrame()
    
    def get_criteria_recommendations(self, criteria=None):
        """Get recommendations based on specific criteria."""
        if criteria is None:
            criteria = {'min_return': 0.02, 'max_volatility': 0.25, 'min_sharpe': 0.3}
        
        recommendations = self.recommendation_engine.recommend_by_criteria(**criteria)
        
        if len(recommendations) == 0:
            print("No stocks meet the specified criteria.")
            return pd.DataFrame()
        
        print(f"\nTop recommendations based on criteria:")
        print("-" * 60)
        
        # Format for display
        display_df = recommendations.copy()
        display_df['current_price'] = display_df['current_price'].apply(lambda x: f"${x:.2f}")
        display_df['recent_return_20d'] = display_df['recent_return_20d'].apply(lambda x: f"{x:.1%}")
        display_df['avg_volatility'] = display_df['avg_volatility'].apply(lambda x: f"{x:.1%}")
        display_df['sharpe_ratio'] = display_df['sharpe_ratio'].apply(lambda x: f"{x:.2f}")
        display_df['avg_momentum'] = display_df['avg_momentum'].apply(lambda x: f"{x:.1f}")
        display_df['composite_score'] = display_df['composite_score'].apply(lambda x: f"{x:.3f}")
        
        return display_df
    
    def create_portfolio(self, investment_amount, risk_tolerance='moderate', n_stocks=5):
        """Create a diversified portfolio recommendation."""
        portfolio = self.recommendation_engine.get_portfolio_recommendations(
            investment_amount, risk_tolerance, n_stocks
        )
        
        if 'error' in portfolio:
            print(f"Portfolio Error: {portfolio['error']}")
            return None
        
        print(f"\n📊 PORTFOLIO RECOMMENDATION")
        print("=" * 60)
        print(f"Investment Amount: ${investment_amount:,.2f}")
        print(f"Risk Profile: {portfolio['risk_profile'].title()}")
        print(f"Number of Stocks: {portfolio['number_of_stocks']}")
        print(f"Total Allocated: {portfolio['total_investment']}")
        print()
        
        print("Individual Holdings:")
        print("-" * 60)
        print(f"{'Symbol':<8} {'Allocation':<12} {'Investment':<12} {'Price':<10} {'Return':<10} {'Volatility':<12}")
        print("-" * 60)
        
        for stock in portfolio['portfolio']:
            print(f"{stock['Symbol']:<8} {stock['Allocation']:<12} {stock['Investment']:<12} "
                  f"{stock['Current_Price']:<10} {stock['Expected_Return']:<10} {stock['Volatility']:<12}")
        
        return portfolio
    
    def plot_stock_analysis(self, symbol):
        """Create visualizations for stock analysis."""
        if symbol not in self.stock_profiles['Symbol'].values:
            print(f"Stock {symbol} not found in dataset")
            return
        
        # Get stock data
        stock_data = self.stock_features[self.stock_features['Symbol'] == symbol].copy()
        stock_data = stock_data.sort_values('Date')
        
        # Create subplot figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Stock Analysis: {symbol}', fontsize=16)
        
        # Price chart with moving averages
        axes[0, 0].plot(stock_data['Date'], stock_data['Close'], label='Close Price', linewidth=2)
        if 'sma_50' in stock_data.columns:
            axes[0, 0].plot(stock_data['Date'], stock_data['sma_50'], label='SMA 50', alpha=0.7)
        if 'sma_200' in stock_data.columns:
            axes[0, 0].plot(stock_data['Date'], stock_data['sma_200'], label='SMA 200', alpha=0.7)
        axes[0, 0].set_title('Price and Moving Averages')
        axes[0, 0].set_ylabel('Price ($)')
        axes[0, 0].legend()
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Volatility
        if 'volatility_30' in stock_data.columns:
            axes[0, 1].plot(stock_data['Date'], stock_data['volatility_30'] * 100, color='red')
            axes[0, 1].set_title('30-Day Volatility (%)')
            axes[0, 1].set_ylabel('Volatility (%)')
            axes[0, 1].tick_params(axis='x', rotation=45)
        
        # RSI
        if 'rsi' in stock_data.columns:
            axes[1, 0].plot(stock_data['Date'], stock_data['rsi'], color='purple')
            axes[1, 0].axhline(y=70, color='r', linestyle='--', alpha=0.7)
            axes[1, 0].axhline(y=30, color='g', linestyle='--', alpha=0.7)
            axes[1, 0].set_title('RSI')
            axes[1, 0].set_ylabel('RSI')
            axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Returns distribution
        if 'returns' in stock_data.columns:
            returns = stock_data['returns'].dropna() * 100
            axes[1, 1].hist(returns, bins=30, alpha=0.7, color='green')
            axes[1, 1].set_title('Daily Returns Distribution')
            axes[1, 1].set_xlabel('Daily Return (%)')
            axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.show()
    
    def show_market_overview(self):
        """Display market overview and statistics."""
        print("\n📈 MARKET OVERVIEW")
        print("=" * 60)
        
        # Stock type distribution
        type_counts = self.stock_profiles['stock_type'].value_counts()
        print("Stock Type Distribution:")
        for stock_type, count in type_counts.items():
            print(f"  {stock_type.replace('_', ' ').title()}: {count}")
        
        print()
        
        # Top performers
        top_performers = self.stock_profiles.nlargest(5, 'recent_return_20d')
        print("Top 5 Performers (20-day return):")
        for _, stock in top_performers.iterrows():
            print(f"  {stock['Symbol']}: {stock['recent_return_20d']:.1%}")
        
        print()
        
        # High Sharpe ratio stocks
        high_sharpe = self.stock_profiles.nlargest(5, 'sharpe_ratio')
        print("Best Risk-Adjusted Returns (Sharpe Ratio):")
        for _, stock in high_sharpe.iterrows():
            print(f"  {stock['Symbol']}: {stock['sharpe_ratio']:.2f}")
        
        # Basic statistics
        print(f"\nMarket Statistics:")
        print(f"  Average Volatility: {self.stock_profiles['avg_volatility'].mean():.1%}")
        print(f"  Average Return (20d): {self.stock_profiles['recent_return_20d'].mean():.1%}")
        print(f"  Average Sharpe Ratio: {self.stock_profiles['sharpe_ratio'].mean():.2f}")


def main():
    """Main function to run the stock recommendation system."""
    parser = argparse.ArgumentParser(description='Stock Recommendation System')
    parser.add_argument('--generate-data', action='store_true', help='Generate new market data')
    parser.add_argument('--symbols', nargs='+', help='List of stock symbols to analyze')
    parser.add_argument('--investment', type=float, default=10000, help='Investment amount for portfolio')
    parser.add_argument('--risk', choices=['conservative', 'moderate', 'aggressive'], default='moderate', help='Risk tolerance')
    parser.add_argument('--similar-to', type=str, help='Find stocks similar to this symbol')
    parser.add_argument('--plot', type=str, help='Create analysis plot for this symbol')
    
    args = parser.parse_args()
    
    # Initialize system
    system = StockRecommendationSystem(data_file='market_data.csv')
    
    # Load or generate data
    symbols = args.symbols if args.symbols else None
    system.load_or_generate_data(symbols=symbols, force_generate=args.generate_data)
    
    # Prepare features and train engine
    system.prepare_features()
    system.train_recommendation_engine()
    
    # Show market overview
    system.show_market_overview()
    
    # Handle specific requests
    if args.similar_to:
        recommendations = system.get_stock_recommendations(args.similar_to.upper())
        if not recommendations.empty:
            print(recommendations.to_string(index=False))
    
    if args.plot:
        system.plot_stock_analysis(args.plot.upper())
    
    # Create portfolio recommendation
    portfolio = system.create_portfolio(args.investment, args.risk)
    
    # Interactive mode if no specific arguments
    if not any([args.similar_to, args.plot]):
        print("\n" + "="*60)
        print("INTERACTIVE RECOMMENDATIONS")
        print("="*60)
        
        # Show criteria-based recommendations
        criteria_recs = system.get_criteria_recommendations()
        if not criteria_recs.empty:
            print("\nTop stocks based on balanced criteria:")
            print(criteria_recs.to_string(index=False))
        
        print(f"\n💡 Try running with specific options:")
        print(f"   --similar-to AAPL    (find stocks similar to Apple)")
        print(f"   --plot TSLA          (create analysis charts for Tesla)")
        print(f"   --investment 5000    (create portfolio with $5000)")
        print(f"   --risk aggressive    (use aggressive risk profile)")


if __name__ == "__main__":
    main()
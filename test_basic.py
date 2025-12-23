"""
Simple test script to verify the recommendation system works without complex dependencies
"""

import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_generator import StockDataGenerator
from feature_engineering import FeatureEngineer

def test_basic_functionality():
    """Test basic data generation and feature engineering"""
    print("Testing Stock Recommendation System...")
    print("=" * 50)
    
    # Test data generation
    print("1. Testing data generation...")
    generator = StockDataGenerator()
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN']
    market_data = generator.generate_market_data(symbols, '2023-01-01', '2023-12-31')
    print(f"✓ Generated data for {len(symbols)} stocks")
    print(f"✓ Total records: {len(market_data)}")
    print(f"✓ Date range: {market_data['Date'].min()} to {market_data['Date'].max()}")
    
    # Test feature engineering
    print("\n2. Testing feature engineering...")
    engineer = FeatureEngineer()
    features = engineer.engineer_features(market_data)
    profiles = engineer.create_stock_profile(features)
    print(f"✓ Calculated features for {len(profiles)} stocks")
    print(f"✓ Available features: {features.columns.tolist()}")
    
    # Test stock classification
    print("\n3. Testing stock classification...")
    profiles['stock_type'] = profiles.apply(engineer.classify_stock_type, axis=1)
    type_counts = profiles['stock_type'].value_counts()
    print("✓ Stock type distribution:")
    for stock_type, count in type_counts.items():
        print(f"   {stock_type}: {count}")
    
    # Display sample results
    print("\n4. Sample stock profiles:")
    print("-" * 50)
    display_cols = ['Symbol', 'current_price', 'avg_volatility', 'avg_momentum', 'recent_return_20d', 'stock_type']
    sample_profiles = profiles[display_cols].head()
    
    for _, stock in sample_profiles.iterrows():
        print(f"{stock['Symbol']}: ${stock['current_price']:.2f} | "
              f"Vol: {stock['avg_volatility']:.1%} | "
              f"Mom: {stock['avg_momentum']:.1f} | "
              f"Ret: {stock['recent_return_20d']:.1%} | "
              f"Type: {stock['stock_type']}")
    
    print("\n✓ Basic functionality test completed successfully!")
    print("\nNote: Full recommendation engine requires sklearn dependencies.")
    print("To test recommendations, install all requirements and run main.py")

if __name__ == "__main__":
    test_basic_functionality()
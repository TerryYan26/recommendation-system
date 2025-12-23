"""
Stock Recommendation Engine

Content-based filtering recommendation system that suggests stocks based on 
similarity of technical indicators, risk profile, and performance characteristics.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class StockRecommendationEngine:
    """Content-based recommendation engine for stocks."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.stock_profiles = None
        self.similarity_matrix = None
        self.pca = None
        self.is_fitted = False
    
    def prepare_features(self, profiles: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare and clean features for recommendation algorithm.
        
        Args:
            profiles (pd.DataFrame): Stock profiles with calculated features
            
        Returns:
            pd.DataFrame: Cleaned and prepared features
        """
        # Select numerical features for similarity calculation
        feature_columns = [
            'avg_volatility', 'avg_momentum', 'recent_return_20d', 'recent_return_60d',
            'avg_rsi', 'price_to_sma50', 'price_to_sma200', 'avg_volume_ratio',
            'sharpe_ratio', 'max_drawdown', 'trend_strength', 'volatility_trend'
        ]
        
        # Filter available columns
        available_columns = [col for col in feature_columns if col in profiles.columns]
        self.feature_columns = available_columns
        
        # Create features dataframe
        features_df = profiles[['Symbol'] + available_columns].copy()
        
        # Handle missing values
        features_df = features_df.fillna(features_df.median())
        
        # Remove any infinite values
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.fillna(0)
        
        return features_df
    
    def fit(self, profiles: pd.DataFrame):
        """
        Fit the recommendation engine with stock profiles.
        
        Args:
            profiles (pd.DataFrame): Stock profiles
        """
        self.stock_profiles = profiles.copy()
        
        # Prepare features
        features_df = self.prepare_features(profiles)
        
        # Scale features
        feature_matrix = features_df[self.feature_columns].values
        scaled_features = self.scaler.fit_transform(feature_matrix)
        
        # Optional: Apply PCA for dimensionality reduction if many features
        if len(self.feature_columns) > 8:
            self.pca = PCA(n_components=min(8, len(self.feature_columns)))
            scaled_features = self.pca.fit_transform(scaled_features)
        
        # Calculate similarity matrix
        self.similarity_matrix = cosine_similarity(scaled_features)
        
        # Create mapping from symbol to index
        self.symbol_to_index = {symbol: idx for idx, symbol in enumerate(features_df['Symbol'])}
        self.index_to_symbol = {idx: symbol for symbol, idx in self.symbol_to_index.items()}
        
        self.is_fitted = True
    
    def get_similar_stocks(self, target_symbol: str, n_recommendations: int = 5) -> List[Tuple[str, float]]:
        """
        Get stocks similar to target stock based on technical indicators.
        
        Args:
            target_symbol (str): Symbol of target stock
            n_recommendations (int): Number of recommendations to return
            
        Returns:
            List of tuples (symbol, similarity_score)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making recommendations")
        
        if target_symbol not in self.symbol_to_index:
            raise ValueError(f"Stock {target_symbol} not found in the dataset")
        
        target_idx = self.symbol_to_index[target_symbol]
        similarities = self.similarity_matrix[target_idx]
        
        # Get indices of most similar stocks (excluding the target itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_recommendations+1]
        
        recommendations = []
        for idx in similar_indices:
            symbol = self.index_to_symbol[idx]
            similarity_score = similarities[idx]
            recommendations.append((symbol, similarity_score))
        
        return recommendations
    
    def recommend_by_criteria(self, 
                            min_return: float = None, 
                            max_volatility: float = None,
                            min_sharpe: float = None,
                            stock_type: str = None,
                            n_recommendations: int = 10) -> pd.DataFrame:
        """
        Recommend stocks based on specific criteria.
        
        Args:
            min_return (float): Minimum recent return (20d)
            max_volatility (float): Maximum volatility
            min_sharpe (float): Minimum Sharpe ratio
            stock_type (str): Preferred stock type
            n_recommendations (int): Number of recommendations
            
        Returns:
            pd.DataFrame: Filtered and ranked recommendations
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making recommendations")
        
        filtered_stocks = self.stock_profiles.copy()
        
        # Apply filters
        if min_return is not None:
            filtered_stocks = filtered_stocks[filtered_stocks['recent_return_20d'] >= min_return]
        
        if max_volatility is not None:
            filtered_stocks = filtered_stocks[filtered_stocks['avg_volatility'] <= max_volatility]
        
        if min_sharpe is not None:
            filtered_stocks = filtered_stocks[filtered_stocks['sharpe_ratio'] >= min_sharpe]
        
        if stock_type is not None and 'stock_type' in filtered_stocks.columns:
            filtered_stocks = filtered_stocks[filtered_stocks['stock_type'] == stock_type]
        
        if len(filtered_stocks) == 0:
            return pd.DataFrame()
        
        # Calculate composite score
        filtered_stocks = self._calculate_composite_score(filtered_stocks)
        
        # Sort by composite score and return top recommendations
        recommendations = filtered_stocks.nlargest(n_recommendations, 'composite_score')
        
        return recommendations[['Symbol', 'current_price', 'recent_return_20d', 'avg_volatility', 
                              'sharpe_ratio', 'avg_momentum', 'composite_score']]
    
    def _calculate_composite_score(self, stocks: pd.DataFrame) -> pd.DataFrame:
        """Calculate composite investment score for stocks."""
        stocks = stocks.copy()
        
        # Normalize metrics to 0-1 scale for scoring
        metrics = ['recent_return_20d', 'sharpe_ratio', 'avg_momentum']
        negative_metrics = ['avg_volatility', 'max_drawdown']
        
        # Positive metrics (higher is better)
        for metric in metrics:
            if metric in stocks.columns:
                min_val = stocks[metric].min()
                max_val = stocks[metric].max()
                if max_val != min_val:
                    stocks[f'{metric}_score'] = (stocks[metric] - min_val) / (max_val - min_val)
                else:
                    stocks[f'{metric}_score'] = 0.5
        
        # Negative metrics (lower is better)
        for metric in negative_metrics:
            if metric in stocks.columns:
                min_val = stocks[metric].min()
                max_val = stocks[metric].max()
                if max_val != min_val:
                    stocks[f'{metric}_score'] = 1 - (stocks[metric] - min_val) / (max_val - min_val)
                else:
                    stocks[f'{metric}_score'] = 0.5
        
        # Calculate composite score (weighted average)
        weights = {
            'recent_return_20d_score': 0.25,
            'sharpe_ratio_score': 0.25,
            'avg_momentum_score': 0.20,
            'avg_volatility_score': 0.15,
            'max_drawdown_score': 0.15
        }
        
        stocks['composite_score'] = 0
        for metric, weight in weights.items():
            if metric in stocks.columns:
                stocks['composite_score'] += stocks[metric] * weight
        
        return stocks
    
    def get_portfolio_recommendations(self, 
                                    investment_amount: float,
                                    risk_tolerance: str = 'moderate',
                                    n_stocks: int = 5) -> Dict:
        """
        Generate diversified portfolio recommendations.
        
        Args:
            investment_amount (float): Total investment amount
            risk_tolerance (str): 'conservative', 'moderate', or 'aggressive'
            n_stocks (int): Number of stocks in portfolio
            
        Returns:
            Dict: Portfolio recommendations with allocations
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making recommendations")
        
        # Define criteria based on risk tolerance
        criteria = {
            'conservative': {'max_volatility': 0.2, 'min_sharpe': 0.5},
            'moderate': {'max_volatility': 0.3, 'min_sharpe': 0.3},
            'aggressive': {'max_volatility': 0.5, 'min_sharpe': 0.0}
        }
        
        if risk_tolerance not in criteria:
            risk_tolerance = 'moderate'
        
        # Get recommendations based on criteria
        recommendations = self.recommend_by_criteria(
            max_volatility=criteria[risk_tolerance]['max_volatility'],
            min_sharpe=criteria[risk_tolerance]['min_sharpe'],
            n_recommendations=n_stocks * 2  # Get more to allow for diversification
        )
        
        if len(recommendations) == 0:
            return {'error': 'No stocks meet the specified criteria'}
        
        # Select diverse stocks (avoid too similar stocks)
        portfolio_stocks = self._select_diverse_portfolio(recommendations, n_stocks)
        
        # Calculate allocations (equal weight with small adjustments for score)
        base_allocation = 1.0 / len(portfolio_stocks)
        allocations = []
        
        for _, stock in portfolio_stocks.iterrows():
            # Adjust allocation slightly based on composite score
            score_adjustment = (stock['composite_score'] - 0.5) * 0.1  # Max 5% adjustment
            allocation = base_allocation + score_adjustment
            allocations.append(max(0.05, min(0.5, allocation)))  # Keep between 5% and 50%
        
        # Normalize allocations to sum to 1
        total_allocation = sum(allocations)
        allocations = [alloc / total_allocation for alloc in allocations]
        
        # Create portfolio
        portfolio = []
        for i, (_, stock) in enumerate(portfolio_stocks.iterrows()):
            allocation = allocations[i]
            investment = investment_amount * allocation
            shares = int(investment / stock['current_price'])
            actual_investment = shares * stock['current_price']
            
            portfolio.append({
                'Symbol': stock['Symbol'],
                'Allocation': f"{allocation:.1%}",
                'Shares': shares,
                'Investment': f"${actual_investment:,.2f}",
                'Current_Price': f"${stock['current_price']:.2f}",
                'Expected_Return': f"{stock['recent_return_20d']:.1%}",
                'Volatility': f"{stock['avg_volatility']:.1%}",
                'Sharpe_Ratio': f"{stock['sharpe_ratio']:.2f}",
                'Score': f"{stock['composite_score']:.3f}"
            })
        
        return {
            'portfolio': portfolio,
            'total_investment': f"${sum(float(p['Investment'].replace('$', '').replace(',', '')) for p in portfolio):,.2f}",
            'risk_profile': risk_tolerance,
            'number_of_stocks': len(portfolio)
        }
    
    def _select_diverse_portfolio(self, recommendations: pd.DataFrame, n_stocks: int) -> pd.DataFrame:
        """Select diverse stocks to avoid too much correlation."""
        if len(recommendations) <= n_stocks:
            return recommendations
        
        # Start with highest-scored stock
        selected = [recommendations.iloc[0]]
        remaining = recommendations.iloc[1:].copy()
        
        for _ in range(n_stocks - 1):
            if len(remaining) == 0:
                break
            
            # For each remaining stock, find the one least similar to already selected
            min_similarity = float('inf')
            best_idx = 0
            
            for idx, candidate in remaining.iterrows():
                avg_similarity = 0
                for selected_stock in selected:
                    if candidate['Symbol'] in self.symbol_to_index and selected_stock['Symbol'] in self.symbol_to_index:
                        candidate_idx = self.symbol_to_index[candidate['Symbol']]
                        selected_idx = self.symbol_to_index[selected_stock['Symbol']]
                        similarity = self.similarity_matrix[candidate_idx][selected_idx]
                        avg_similarity += similarity
                
                avg_similarity /= len(selected)
                
                if avg_similarity < min_similarity:
                    min_similarity = avg_similarity
                    best_idx = idx
            
            selected.append(remaining.loc[best_idx])
            remaining = remaining.drop(best_idx)
        
        return pd.DataFrame(selected)


if __name__ == "__main__":
    # Example usage
    from data_generator import StockDataGenerator
    from feature_engineering import FeatureEngineer
    
    # Generate sample data and features
    generator = StockDataGenerator()
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN', 'META', 'NFLX', 'V']
    market_data = generator.generate_market_data(symbols, '2023-01-01', '2023-12-31')
    
    engineer = FeatureEngineer()
    features = engineer.engineer_features(market_data)
    profiles = engineer.create_stock_profile(features)
    profiles['stock_type'] = profiles.apply(engineer.classify_stock_type, axis=1)
    
    # Create recommendation engine
    recommender = StockRecommendationEngine()
    recommender.fit(profiles)
    
    # Example 1: Find stocks similar to AAPL
    similar_to_aapl = recommender.get_similar_stocks('AAPL', 3)
    print("Stocks similar to AAPL:")
    for symbol, similarity in similar_to_aapl:
        print(f"  {symbol}: {similarity:.3f}")
    
    # Example 2: Recommend based on criteria
    growth_stocks = recommender.recommend_by_criteria(min_return=0.05, max_volatility=0.3, n_recommendations=5)
    print("\nGrowth stock recommendations:")
    print(growth_stocks[['Symbol', 'recent_return_20d', 'avg_volatility', 'composite_score']].round(3))
    
    # Example 3: Portfolio recommendation
    portfolio = recommender.get_portfolio_recommendations(10000, 'moderate', 4)
    print(f"\nPortfolio Recommendations for $10,000 ({portfolio['risk_profile']} risk):")
    for stock in portfolio['portfolio']:
        print(f"  {stock['Symbol']}: {stock['Allocation']} - {stock['Investment']}")
    print(f"Total: {portfolio['total_investment']}")
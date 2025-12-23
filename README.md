# Stock Recommendation System

A comprehensive stock recommendation system that uses content-based filtering to suggest stocks based on historical performance, volatility, momentum, and other technical indicators.

## Features

- **Data Generation**: Simulates realistic historical stock data with various market conditions
- **Technical Analysis**: Calculates 15+ technical indicators including volatility, momentum, RSI, moving averages
- **Content-Based Filtering**: Recommends stocks based on similarity of technical characteristics
- **Portfolio Optimization**: Creates diversified portfolios based on risk tolerance
- **Risk Assessment**: Classifies stocks by type (growth, value, defensive, etc.)
- **Visualization**: Provides charts and analysis for individual stocks

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the system with default settings:
```bash
python main.py
```

### Command Line Options

- `--generate-data`: Generate new market data (otherwise uses cached data)
- `--symbols AAPL MSFT GOOGL`: Specify stocks to analyze
- `--investment 10000`: Set investment amount for portfolio recommendations
- `--risk moderate`: Set risk tolerance (conservative, moderate, aggressive)
- `--similar-to AAPL`: Find stocks similar to Apple
- `--plot TSLA`: Create analysis charts for Tesla

### Examples

1. **Find stocks similar to Apple:**
```bash
python main.py --similar-to AAPL
```

2. **Create an aggressive portfolio with $5000:**
```bash
python main.py --investment 5000 --risk aggressive
```

3. **Analyze Tesla with charts:**
```bash
python main.py --plot TSLA
```

4. **Generate new data for specific stocks:**
```bash
python main.py --generate-data --symbols AAPL MSFT GOOGL AMZN TSLA
```

## System Architecture

### 1. Data Generation (`data_generator.py`)
- Simulates realistic stock price movements
- Models different company profiles (tech, finance, healthcare, etc.)
- Generates OHLCV data with volume patterns
- Includes momentum and mean-reversion effects

### 2. Feature Engineering (`feature_engineering.py`)
- **Technical Indicators**: RSI, Bollinger Bands, Moving Averages
- **Risk Metrics**: Volatility, Sharpe Ratio, Maximum Drawdown
- **Performance Metrics**: Returns over multiple timeframes
- **Momentum Indicators**: Price momentum and trend strength

### 3. Recommendation Engine (`recommendation_engine.py`)
- **Content-Based Filtering**: Uses cosine similarity on technical features
- **Criteria Filtering**: Filter stocks by return, volatility, Sharpe ratio
- **Portfolio Construction**: Builds diversified portfolios with risk constraints
- **Stock Classification**: Categorizes stocks by investment style

### 4. Main Application (`main.py`)
- Orchestrates the entire pipeline
- Provides command-line interface
- Generates reports and visualizations
- Interactive recommendation system

## Technical Indicators Calculated

| Indicator | Purpose | Window |
|-----------|---------|---------|
| Volatility | Risk measurement | 30 days |
| Momentum | Price trend strength | 20 days |
| RSI | Overbought/oversold | 14 days |
| Moving Averages | Trend identification | 50, 200 days |
| Bollinger Bands | Price channels | 20 days |
| Sharpe Ratio | Risk-adjusted returns | Full period |
| Max Drawdown | Worst loss period | Full period |

## Stock Classifications

- **High Growth**: High volatility, strong momentum
- **Growth**: Moderate volatility, positive momentum
- **Stable Growth**: Low volatility, positive momentum
- **Value**: Moderate volatility, low RSI (undervalued)
- **Defensive**: Low volatility, stable returns
- **High Risk**: High volatility, negative momentum
- **Balanced**: Moderate characteristics across metrics

## Risk Profiles

### Conservative
- Maximum volatility: 20%
- Minimum Sharpe ratio: 0.5
- Focus on stable, dividend-paying stocks

### Moderate
- Maximum volatility: 30%
- Minimum Sharpe ratio: 0.3
- Balance of growth and stability

### Aggressive
- Maximum volatility: 50%
- Minimum Sharpe ratio: 0.0
- High-growth potential stocks

## Example Output

### Portfolio Recommendation
```
📊 PORTFOLIO RECOMMENDATION
============================================================
Investment Amount: $10,000.00
Risk Profile: Moderate
Number of Stocks: 5
Total Allocated: $9,847.50

Individual Holdings:
------------------------------------------------------------
Symbol   Allocation   Investment   Price      Return     Volatility  
------------------------------------------------------------
AAPL     22.3%        $2,198.40    $145.20    8.5%       18.2%       
MSFT     20.1%        $1,981.25    $312.50    6.2%       16.8%       
GOOGL    19.8%        $1,950.75    $108.93    12.1%      22.4%       
V        18.9%        $1,862.50    $241.50    4.3%       14.6%       
JNJ      18.9%        $1,854.60    $167.69    2.1%       12.1%       
```

### Similar Stocks
```
Stocks similar to AAPL:
--------------------------------------------------
Symbol    Similarity    Current_Price    Return_20d    Volatility    Sharpe_Ratio    Stock_Type
MSFT      0.847        $312.50          6.2%          16.8%         0.74           growth
GOOGL     0.789        $108.93          12.1%         22.4%         0.68           high_growth
META      0.756        $198.45          15.3%         28.1%         0.71           high_growth
```

## Performance Metrics

The system evaluates stocks using:
- **Return Metrics**: 1-day, 5-day, 20-day, 60-day returns
- **Risk Metrics**: Volatility, maximum drawdown
- **Efficiency Metrics**: Sharpe ratio, risk-adjusted returns
- **Technical Metrics**: RSI, momentum, moving average ratios
- **Composite Score**: Weighted combination of all metrics

## Customization

### Adding New Indicators
Extend `TechnicalIndicators` class in `feature_engineering.py`:

```python
@staticmethod
def calculate_new_indicator(prices: pd.Series) -> pd.Series:
    # Your calculation here
    return indicator_values
```

### Custom Stock Filtering
Modify criteria in `recommend_by_criteria()`:

```python
custom_criteria = {
    'min_return': 0.10,  # 10% minimum return
    'max_volatility': 0.25,  # 25% maximum volatility
    'min_sharpe': 0.5  # Minimum Sharpe ratio of 0.5
}
recommendations = engine.recommend_by_criteria(**custom_criteria)
```

## Limitations

1. **Simulated Data**: Uses generated data, not real market data
2. **No Fundamental Analysis**: Focuses only on technical indicators
3. **No Market Conditions**: Doesn't account for market cycles or external factors
4. **Historical Bias**: Based on past performance patterns
5. **No Transaction Costs**: Doesn't include fees or slippage

## Future Enhancements

- Integration with real market data APIs (Yahoo Finance, Alpha Vantage)
- Fundamental analysis integration (P/E ratios, earnings growth)
- Sector and industry analysis
- Market sentiment indicators
- Machine learning models for return prediction
- Backtesting framework
- Real-time recommendation updates

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

This project is for educational purposes. Not intended for actual investment decisions.
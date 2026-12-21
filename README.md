# Transportation cost analysis

Analyze transportation costs in Python, compare optimization scenarios, and explore results in the dashboard or through the API.

## Quick Start

### Installation
```bash
# Basic installation (required)
pip install pandas numpy matplotlib seaborn

# Full installation (all features)
pip install -r requirements.txt
```

### Usage
```bash
# Basic analysis (works with core dependencies)
python main.py --basic

# Advanced features (requires full installation)
python main.py --ml          # Machine Learning
python main.py --dashboard   # Streamlit Dashboard
python main.py --frontend    # Streamlit Frontend
python main.py               # Run all features
```

## Features

### Core Features (Always Available)
- **Cost Analysis**: Comprehensive cost breakdown by service level
- **Route Optimization**: Identifies savings opportunities up to 66.7%
- **Performance Tracking**: Company ranking and delay analysis
- **Visualizations**: 17 professional charts and graphs
- **Reports**: Detailed analysis and executive insights

### Advanced Features (Optional)
- **Machine Learning**: Cost prediction with multiple ML algorithms
- **Streamlit Dashboard**: Beautiful, interactive web interface
- **Real-time Monitoring**: Live alerts and performance tracking
- **Security**: Authentication and role-based access control
- **3D Visualization**: Geographic maps and network analysis

## Project Structure

```
Transportation Cost Analysis and Optimization/
├── src/                    # All source code (8 files)
│   ├── analyzer.py         # Core analysis engine
│   ├── visualizer.py       # Basic visualizations
│   ├── data_generation.py  # Data generation
│   ├── cost_predictor.py   # Machine Learning
│   ├── advanced_analytics.py  # Advanced Analytics
│   ├── streamlit_app.py    # Streamlit Dashboard & Frontend
│   ├── real_time_monitor.py  # Real-time Monitoring
│   ├── auth.py             # Authentication
│   └── advanced_visualizer.py  # Advanced Visualizations
├── data/                   # Data files (3 CSV files)
├── output/                 # Generated outputs
│   ├── reports/            # Analysis reports
│   └── visualizations/     # 17 charts and graphs
├── app.py                  # Streamlit application (root folder)
├── main.py                 # Main execution script
├── requirements.txt        # Dependencies
└── README.md              # This file
```

## Output

### Reports
- `output/reports/analysis_report.txt` - Comprehensive cost analysis
- `output/reports/executive_insights_report.txt` - Strategic recommendations

### Visualizations (17 charts)
- Service level costs and distributions
- Savings opportunities and summaries
- Company performance and rankings
- Route efficiency and analysis
- Cost vs delay relationships

## Dependencies

### Core (Required)
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `matplotlib` - Basic plotting
- `seaborn` - Statistical visualization

### Optional (Advanced Features)
- `scikit-learn`, `xgboost`, `lightgbm` - Machine Learning
- `streamlit`, `plotly` - Interactive Dashboard & Frontend
- `folium` - Geographic Visualization
- `python-jose`, `passlib` - Security

## Key Benefits

- **Immediate Use**: Works with basic dependencies
- **Scalable**: Add advanced features as needed
- **Enterprise-Ready**: Production-grade architecture
- **Cost Optimization**: Identifies significant savings
- **Real-time Insights**: Live monitoring and alerts
- **Easy Integration**: REST API for external systems

## Support

- **API Documentation**: Available at `/docs` when running API server
- **Interactive Dashboard**: Full-featured web interface
- **Comprehensive Logging**: Detailed system logs
- **Error Handling**: Graceful fallbacks and clear messages

---

**Advanced Transportation Analytics Platform - Where AI meets Logistics!**

## Optional authentication

Before using the Python authentication module, generate a fresh deployment key
with Python's `secrets.token_hex(32)` and supply it as `SECRET_KEY` through your
secret store. Keep it out of source control. Restart with a new key when upgrading.
Users will need to sign in again. Only the latest sign-in per user is valid, and
the session registry is local to one process.

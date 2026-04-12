# -*- coding: utf-8 -*-
"""
Advanced Transportation Analytics Platform - Main Entry Point
Comprehensive transportation cost analysis with AI, ML, and real-time monitoring
"""

import os
import sys
import argparse
import threading
import time
from datetime import datetime

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from analyzer import TransportationCostOptimizer
from visualizer import TransportationVisualizer

# Optional advanced features (require additional dependencies)
ML_AVAILABLE = False
ANALYTICS_AVAILABLE = False
MONITORING_AVAILABLE = False
SECURITY_AVAILABLE = False

# Import advanced features only when needed to avoid startup errors

def run_basic_analysis():
    """Run basic transportation cost analysis"""
    print("Running Basic Transportation Cost Analysis...")
    print("=" * 60)
    
    # Initialize optimizer
    optimizer = TransportationCostOptimizer()
    
    # Load data
    print("Loading data...")
    if not optimizer.load_data():
        print("ERROR: Failed to load data. Please ensure data files exist in the data/ directory.")
        return False
    
    # Generate optimization report
    print("Analyzing transportation costs...")
    report = optimizer.generate_optimization_report()
    print(report)
    
    # Save report
    os.makedirs("output/reports", exist_ok=True)
    with open("output/reports/analysis_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    
    # Generate visualizations
    print("\nCreating visualizations...")
    try:
        visualizer = TransportationVisualizer()
        
        # Get data for visualizations
        recommendations = optimizer.get_route_optimization_recommendations()
        performance_df = optimizer.get_company_performance_analysis()
        
        # Create all visualizations
        visualization_files = visualizer.generate_all_visualizations(
            optimizer.analysis_df, recommendations, performance_df
        )
        
        if visualization_files:
            print(f"\nVisualizations created:")
            for file in visualization_files:
                print(f"  - {file}")
        else:
            print("No visualizations were created.")
        
        # Generate executive insights report
        print("\nGenerating executive insights report...")
        try:
            insights_report = visualizer.generate_insights_report(
                optimizer.analysis_df, recommendations, performance_df
            )
            print(f"Executive insights report: {insights_report}")
        except Exception as e:
            print(f"Warning: Could not generate insights report: {e}")
            
    except Exception as e:
        print(f"Warning: Could not create visualizations: {e}")
    
    print("\nBasic analysis complete!")
    print("Reports saved to: output/reports/")
    print("  - analysis_report.txt (detailed analysis)")
    print("  - executive_insights_report.txt (strategic insights)")
    print("Visualizations saved to: output/visualizations/")
    print("  - 17 individual charts for detailed analysis")
    
    return True

def run_ml_analysis():
    """Run machine learning analysis and predictions"""
    print("\nRunning Machine Learning Analysis...")
    print("=" * 60)
    
    try:
        # Try to import ML modules
        from cost_predictor import AdvancedCostPredictor
        
        # Initialize ML predictor
        ml_predictor = AdvancedCostPredictor()
        
        # Load data
        optimizer = TransportationCostOptimizer()
        if not optimizer.load_data():
            print("ERROR: Could not load data for ML analysis")
            return False
        
        print("Training ML models...")
        training_results = ml_predictor.train_models(optimizer.analysis_df)
        
        print("ML Model Performance:")
        for model_name, results in training_results.items():
            if 'error' not in results:
                print(f"  {model_name}: R2 = {results['r2']:.4f}, RMSE = ${results['rmse']:.2f}")
        
        # Example prediction
        print("\nMaking sample predictions...")
        sample_features = {
            'Origin': 'China',
            'Destination': 'India',
            'Service Level': 'Business Class',
            'Mode of Transportation': 'Air',
            'Distance btw': 3000
        }
        
        prediction = ml_predictor.predict_cost(sample_features)
        print(f"Sample prediction: ${prediction['predicted_cost']:.2f} (confidence: {prediction['confidence']:.2f})")
        
        return True
        
    except ImportError as e:
        print("ML features not available. Please install required dependencies:")
        print("   pip install scikit-learn xgboost lightgbm")
        print(f"   Error: {e}")
        return False
    except Exception as e:
        print(f"Error in ML analysis: {e}")
        return False

def start_dashboard():
    """Start Streamlit dashboard"""
    print("\nStarting Streamlit Dashboard...")
    print("=" * 60)
    
    try:
        import streamlit
        import subprocess
        import os
        
        print("Streamlit Dashboard will be available at: http://localhost:8501")
        print("Features:")
        print("  - Interactive cost analysis")
        print("  - Real-time filtering")
        print("  - Route optimization")
        print("  - Data visualization")
        print("  - Export capabilities")
        print("\nPress Ctrl+C to stop the dashboard")
        
        # Run Streamlit
        streamlit_path = os.path.join(os.path.dirname(__file__), 'app.py')
        subprocess.run([sys.executable, "-m", "streamlit", "run", streamlit_path, "--server.port", "8501"])
        
        return True
        
    except ImportError:
        print("Streamlit not available. Please install required dependencies:")
        print("   pip install streamlit plotly")
        return False
    except KeyboardInterrupt:
        print("\nDashboard stopped by user")
        return True
    except Exception as e:
        print(f"Error in dashboard: {e}")
        return False

def start_frontend():
    """Start Streamlit frontend (same as dashboard)"""
    print("\nStarting Streamlit Frontend...")
    print("=" * 60)
    print("Note: Frontend and Dashboard are now the same Streamlit application")
    return start_dashboard()

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(
        description="Advanced Transportation Analytics Platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Run complete analysis
  python main.py --basic                  # Run basic analysis only
  python main.py --ml                     # Run ML analysis only
  python main.py --dashboard              # Start Streamlit dashboard
  python main.py --frontend               # Start Streamlit frontend
        """
    )
    
    parser.add_argument('--basic', action='store_true', help='Run basic analysis only')
    parser.add_argument('--ml', action='store_true', help='Run ML analysis only')
    parser.add_argument('--dashboard', action='store_true', help='Start Streamlit dashboard')
    parser.add_argument('--frontend', action='store_true', help='Start Streamlit frontend (same as dashboard)')
    parser.add_argument('--all', action='store_true', help='Run all features (default)')
    
    args = parser.parse_args()
    
    # If no specific option is chosen, run all
    if not any([args.basic, args.ml, args.dashboard, args.frontend]):
        args.all = True
    
    print("ADVANCED TRANSPORTATION ANALYTICS PLATFORM")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    success_count = 0
    total_count = 0
    
    # Run selected features
    if args.all or args.basic:
        total_count += 1
        if run_basic_analysis():
            success_count += 1
    
    if args.all or args.ml:
        total_count += 1
        if run_ml_analysis():
            success_count += 1
    
    # Interactive services (run indefinitely)
    if args.dashboard:
        start_dashboard()
    elif args.frontend:
        start_frontend()
    
    # Summary
    if total_count > 0:
        print(f"\nSUMMARY")
        print("=" * 60)
        print(f"Completed: {success_count}/{total_count} features")
        print(f"Success rate: {(success_count/total_count)*100:.1f}%")
        
        if success_count == total_count:
            print("All features completed successfully!")
            return 0
        else:
            print("Some features encountered issues")
            return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
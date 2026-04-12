"""
Cost optimization analysis module
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Configuration values
SERVICE_COSTS = {"First_Class": 0.15, "Business Class": 0.10, "Economy Class": 0.05}
COST_OPTIMIZATION_THRESHOLD = 0.1


class TransportationCostOptimizer:
    """
    Main class for transportation cost analysis and optimization
    """
    
    def __init__(self, data_dir: str = "data/"):
        self.data_dir = data_dir
        self.routes_df = None
        self.service_df = None
        self.trip_df = None
        self.analysis_df = None
        
    def load_data(self):
        """Load all required data files"""
        try:
            self.routes_df = pd.read_csv(f"{self.data_dir}routes.csv")
            self.service_df = pd.read_csv(f"{self.data_dir}services.csv")
            self.trip_df = pd.read_csv(f"{self.data_dir}trips.csv")
            
            # Create comprehensive analysis dataframe
            self.analysis_df = self._create_analysis_dataframe()
            print("SUCCESS: Data loaded successfully")
            return True
        except Exception as e:
            print(f"ERROR: Error loading data: {e}")
            return False
    
    def _create_analysis_dataframe(self):
        """Create comprehensive analysis dataframe by joining all tables"""
        if any(df is None for df in [self.routes_df, self.service_df, self.trip_df]):
            raise ValueError("All data files must be loaded first")
        
        # Join routes with services
        analysis_df = self.routes_df.merge(self.service_df, on='Route ID', how='inner')
        
        # Join with trip data (use Company ID from service table)
        analysis_df = analysis_df.merge(self.trip_df, on='Route ID', how='inner')
        
        # Clean up duplicate Company ID columns
        if 'Company ID_x' in analysis_df.columns and 'Company ID_y' in analysis_df.columns:
            analysis_df['Company ID'] = analysis_df['Company ID_x']
            analysis_df = analysis_df.drop(['Company ID_x', 'Company ID_y'], axis=1)
        
        # Calculate total cost
        analysis_df['Total_Cost'] = analysis_df['Distance btw'] * analysis_df['Cost per km ($)']
        
        # Calculate actual duration with delays
        analysis_df['Actual_Duration'] = analysis_df['Estimated Time'] + analysis_df['Delays']
        
        # Calculate potential savings for each route
        analysis_df['Potential_Savings'] = 0.0
        analysis_df['Average_Delay'] = analysis_df['Delays']
        
        # Calculate savings for each route
        for route_group in analysis_df.groupby(['Origin', 'Destination']):
            route_data = analysis_df[
                (analysis_df['Origin'] == route_group[0][0]) & 
                (analysis_df['Destination'] == route_group[0][1])
            ]
            min_cost = route_data['Total_Cost'].min()
            max_cost = route_data['Total_Cost'].max()
            savings = max_cost - min_cost
            
            # Update potential savings for all entries in this route
            analysis_df.loc[
                (analysis_df['Origin'] == route_group[0][0]) & 
                (analysis_df['Destination'] == route_group[0][1]),
                'Potential_Savings'
            ] = savings
        
        return analysis_df
    
    def get_cost_analysis_by_service_level(self) -> pd.DataFrame:
        """Analyze costs by service level"""
        if self.analysis_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        return self.analysis_df.groupby('Service Level')['Total_Cost'].agg([
            'count', 'mean', 'min', 'max', 'std'
        ]).round(2)
    
    def get_route_optimization_recommendations(self) -> Dict[str, pd.DataFrame]:
        """Get optimization recommendations for routes"""
        if self.analysis_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        # Find cheapest options for each route
        cheapest_routes = self.analysis_df.loc[
            self.analysis_df.groupby(['Origin', 'Destination'])['Total_Cost'].idxmin()
        ]
        
        # Find most expensive options for each route
        expensive_routes = self.analysis_df.loc[
            self.analysis_df.groupby(['Origin', 'Destination'])['Total_Cost'].idxmax()
        ]
        
        # Calculate potential savings
        route_savings = []
        for route in self.analysis_df.groupby(['Origin', 'Destination']):
            route_data = route[1]
            min_cost = route_data['Total_Cost'].min()
            max_cost = route_data['Total_Cost'].max()
            savings = max_cost - min_cost
            savings_pct = (savings / max_cost) * 100
            
            if savings > COST_OPTIMIZATION_THRESHOLD:
                route_savings.append({
                    'Origin': route[0][0],
                    'Destination': route[0][1],
                    'Min_Cost': min_cost,
                    'Max_Cost': max_cost,
                    'Potential_Savings': savings,
                    'Savings_Percentage': savings_pct
                })
        
        savings_df = pd.DataFrame(route_savings).sort_values('Potential_Savings', ascending=False)
        
        return {
            'cheapest_options': cheapest_routes,
            'expensive_options': expensive_routes,
            'savings_opportunities': savings_df
        }
    
    def get_company_performance_analysis(self) -> pd.DataFrame:
        """Analyze company performance based on delays and costs"""
        if self.analysis_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        performance = self.analysis_df.groupby('Company ID').agg({
            'Total_Cost': ['mean', 'std'],
            'Delays': ['mean', 'min', 'max', 'std'],
            'Actual_Duration': 'mean'
        }).round(2)
        
        performance.columns = ['Avg_Cost', 'Cost_Std', 'Avg_Delay', 'Min_Delay', 'Max_Delay', 'Delay_Std', 'Avg_Duration']
        
        # Add performance score (lower is better)
        performance['Performance_Score'] = (
            performance['Avg_Cost'].rank() + 
            performance['Avg_Delay'].rank() + 
            performance['Delay_Std'].rank()
        )
        
        return performance.sort_values('Performance_Score')
    
    def generate_optimization_report(self) -> str:
        """Generate comprehensive optimization report"""
        if self.analysis_df is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        report = []
        report.append("=" * 60)
        report.append("TRANSPORTATION COST OPTIMIZATION REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Service level analysis
        cost_analysis = self.get_cost_analysis_by_service_level()
        report.append("COST ANALYSIS BY SERVICE LEVEL:")
        report.append(str(cost_analysis))
        report.append("")
        
        # Optimization recommendations
        recommendations = self.get_route_optimization_recommendations()
        report.append("TOP 5 SAVINGS OPPORTUNITIES:")
        top_savings = recommendations['savings_opportunities'].head()
        for _, row in top_savings.iterrows():
            report.append(f"{row['Origin']} -> {row['Destination']}: "
                         f"Save ${row['Potential_Savings']:.2f} ({row['Savings_Percentage']:.1f}%)")
        report.append("")
        
        # Company performance
        performance = self.get_company_performance_analysis()
        report.append("COMPANY PERFORMANCE RANKING:")
        for company_id, row in performance.head().iterrows():
            report.append(f"Company {company_id}: Avg Cost ${row['Avg_Cost']:.2f}, "
                         f"Avg Delay {row['Avg_Delay']:.1f}min, Score: {row['Performance_Score']:.1f}")
        
        return "\n".join(report)


def main():
    """Example usage of the TransportationCostOptimizer"""
    optimizer = TransportationCostOptimizer()
    
    if optimizer.load_data():
        # Generate and print optimization report
        report = optimizer.generate_optimization_report()
        print(report)
        
        # Save report to file
        with open("output/reports/analysis_report.txt", "w") as f:
            f.write(report)
        print("\nReport saved to output/reports/analysis_report.txt")


if __name__ == "__main__":
    main()

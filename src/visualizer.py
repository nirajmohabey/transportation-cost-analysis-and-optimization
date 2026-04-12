"""
Clean, minimal visualization module for Transportation Cost Analysis
Focus on data clarity and professional appearance
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from typing import Dict, List

# Set clean, minimal styling
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

class InsightGenerator:
    """Class to generate meaningful insights from transportation data"""
    
    @staticmethod
    def analyze_cost_efficiency(analysis_df: pd.DataFrame) -> Dict:
        """Analyze cost efficiency and generate insights"""
        insights = {}
        
        # Service level efficiency analysis
        service_stats = analysis_df.groupby('Service Level')['Total_Cost'].agg(['mean', 'std', 'min', 'max'])
        insights['service_cost_summary'] = service_stats.to_dict('index')
        
        # Calculate cost difference between First Class and Economy
        first_class_mean = service_stats.loc['First_Class', 'mean']
        economy_class_mean = service_stats.loc['Economy Class', 'mean']
        if first_class_mean > 0:
            insights['economy_vs_first_class_saving_percentage'] = ((first_class_mean - economy_class_mean) / first_class_mean) * 100
        else:
            insights['economy_vs_first_class_saving_percentage'] = 0

        # Identify most expensive routes
        route_costs = analysis_df.groupby(['Origin', 'Destination'])['Total_Cost'].mean().reset_index()
        most_expensive_route = route_costs.nlargest(1, 'Total_Cost')
        if not most_expensive_route.empty:
            insights['most_expensive_route'] = most_expensive_route.iloc[0].to_dict()
        
        # Identify service level with highest variability
        max_std_service = service_stats['std'].idxmax()
        max_std_value = service_stats['std'].max()
        insights['highest_variability_service'] = {'service_level': max_std_service, 'std_dev': max_std_value}

        return insights

    @staticmethod
    def analyze_savings_potential(recommendations: Dict) -> Dict:
        """Analyze savings potential and generate insights"""
        insights = {}
        savings_df = recommendations['savings_opportunities']
        
        if not savings_df.empty:
            insights['total_potential_savings'] = savings_df['Potential_Savings'].sum()
            insights['max_potential_savings_per_route'] = savings_df['Potential_Savings'].max()
            insights['mean_savings_percentage'] = savings_df['Savings_Percentage'].mean()
            insights['routes_with_high_savings'] = (savings_df['Savings_Percentage'] > 50).sum()
            
            # Correlation between cost range and savings
            savings_df['Cost_Range'] = savings_df['Max_Cost'] - savings_df['Min_Cost']
            correlation = savings_df['Cost_Range'].corr(savings_df['Potential_Savings'])
            insights['cost_range_savings_correlation'] = correlation
            
        return insights

    @staticmethod
    def analyze_company_performance(analysis_df: pd.DataFrame, performance_df: pd.DataFrame) -> Dict:
        """Analyze company performance and generate insights"""
        insights = {}
        
        if not performance_df.empty:
            # Best performing company (lowest average delay)
            best_company = performance_df.loc[performance_df['Average Delay (minutes)'].idxmin()]
            insights['best_performing_company'] = best_company.to_dict()
            
            # Worst performing company (highest average delay)
            worst_company = performance_df.loc[performance_df['Average Delay (minutes)'].idxmax()]
            insights['worst_performing_company'] = worst_company.to_dict()
            
            # Overall average delay
            insights['overall_average_delay'] = performance_df['Average Delay (minutes)'].mean()
            
        return insights

    @staticmethod
    def analyze_route_efficiency(analysis_df: pd.DataFrame) -> Dict:
        """Analyze route efficiency and generate insights"""
        insights = {}
        
        # Average cost per km per route
        analysis_df['Cost_Per_Km'] = analysis_df['Total_Cost'] / analysis_df['Distance_km']
        route_efficiency = analysis_df.groupby(['Origin', 'Destination'])['Cost_Per_Km'].mean().reset_index()
        
        if not route_efficiency.empty:
            # Most efficient route (lowest cost per km)
            most_efficient_route = route_efficiency.loc[route_efficiency['Cost_Per_Km'].idxmin()]
            insights['most_efficient_route'] = most_efficient_route.to_dict()
            
            # Least efficient route (highest cost per km)
            least_efficient_route = route_efficiency.loc[route_efficiency['Cost_Per_Km'].idxmax()]
            insights['least_efficient_route'] = least_efficient_route.to_dict()
            
        return insights


class TransportationVisualizer:
    """
    Class for creating clean, professional visualizations of transportation cost analysis
    """
    
    def __init__(self, output_dir: str = "output/visualizations/"):
        self.output_dir = output_dir
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        
    def create_service_level_costs(self, analysis_df: pd.DataFrame) -> str:
        """Create service level costs chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Average Cost by Service Level', fontsize=16, fontweight='bold')
        
        service_costs = analysis_df.groupby('Service Level')['Total_Cost'].mean()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        bars = ax.bar(service_costs.index, service_costs.values, color=colors, alpha=0.8)
        
        ax.set_ylabel('Cost ($)')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'${height:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'service_level_costs.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_cost_distribution(self, analysis_df: pd.DataFrame) -> str:
        """Create cost distribution chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Cost Distribution by Service Level', fontsize=16, fontweight='bold')
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        for i, service in enumerate(['Economy Class', 'Business Class', 'First_Class']):
            data = analysis_df[analysis_df['Service Level'] == service]['Total_Cost']
            ax.hist(data, alpha=0.7, label=service, bins=20, color=colors[i])
        
        ax.set_xlabel('Cost ($)')
        ax.set_ylabel('Frequency')
        ax.legend()
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'cost_distribution.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_expensive_routes(self, analysis_df: pd.DataFrame) -> str:
        """Create expensive routes chart"""
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.suptitle('Most Expensive Routes', fontsize=16, fontweight='bold')
        
        route_costs = analysis_df.groupby(['Origin', 'Destination'])['Total_Cost'].mean().reset_index()
        route_costs['Route'] = route_costs['Origin'] + ' → ' + route_costs['Destination']
        top_routes = route_costs.nlargest(10, 'Total_Cost')
        
        bars = ax.barh(range(len(top_routes)), top_routes['Total_Cost'], color='#ff7f0e', alpha=0.8)
        ax.set_yticks(range(len(top_routes)))
        ax.set_yticklabels(top_routes['Route'])
        ax.set_xlabel('Average Cost ($)')
        
        # Add value labels
        for i, v in enumerate(top_routes['Total_Cost']):
            ax.text(v + 5, i, f'${v:.0f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'expensive_routes.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_cost_statistics(self, analysis_df: pd.DataFrame) -> str:
        """Create cost statistics chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Cost Statistics by Service Level', fontsize=16, fontweight='bold')
        
        service_stats = analysis_df.groupby('Service Level')['Total_Cost'].agg(['mean', 'std'])
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        x_pos = range(len(service_stats))
        bars = ax.bar(x_pos, service_stats['mean'], yerr=service_stats['std'], 
                      capsize=5, color=colors, alpha=0.8)
        
        ax.set_xticks(x_pos)
        ax.set_xticklabels(service_stats.index, rotation=45)
        ax.set_ylabel('Cost ($)')
        
        # Add value labels
        for i, (bar, mean_val) in enumerate(zip(bars, service_stats['mean'])):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 10,
                    f'${mean_val:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'cost_statistics.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_top_savings_opportunities(self, recommendations: Dict) -> str:
        """Create top savings opportunities chart"""
        savings_df = recommendations['savings_opportunities']
        if len(savings_df) == 0:
            return None
            
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.suptitle('Top Savings Opportunities', fontsize=16, fontweight='bold')
        
        top_savings = savings_df.head(10).copy()
        top_savings['Route'] = top_savings['Origin'] + ' → ' + top_savings['Destination']
        
        bars = ax.barh(range(len(top_savings)), top_savings['Potential_Savings'], 
                      color='#ff7f0e', alpha=0.8)
        ax.set_yticks(range(len(top_savings)))
        ax.set_yticklabels(top_savings['Route'])
        ax.set_xlabel('Potential Savings ($)')
        
        # Add value labels
        for i, v in enumerate(top_savings['Potential_Savings']):
            ax.text(v + 5, i, f'${v:.0f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'top_savings_opportunities.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_savings_distribution(self, recommendations: Dict) -> str:
        """Create savings distribution chart"""
        savings_df = recommendations['savings_opportunities']
        if len(savings_df) == 0:
            return None
            
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Savings Percentage Distribution', fontsize=16, fontweight='bold')
        
        ax.hist(savings_df['Savings_Percentage'], bins=15, color='#2ca02c', alpha=0.8)
        ax.set_xlabel('Savings Percentage (%)')
        ax.set_ylabel('Number of Routes')
        
        mean_savings = savings_df['Savings_Percentage'].mean()
        ax.axvline(mean_savings, color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {mean_savings:.1f}%')
        ax.legend()
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'savings_distribution.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_cost_range_vs_savings(self, recommendations: Dict) -> str:
        """Create cost range vs savings scatter plot"""
        savings_df = recommendations['savings_opportunities']
        if len(savings_df) == 0:
            return None
            
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Cost Range vs Potential Savings', fontsize=16, fontweight='bold')
        
        savings_df['Cost_Range'] = savings_df['Max_Cost'] - savings_df['Min_Cost']
        ax.scatter(savings_df['Cost_Range'], savings_df['Potential_Savings'], 
                  alpha=0.7, s=60, color='#d62728')
        ax.set_xlabel('Cost Range ($)')
        ax.set_ylabel('Potential Savings ($)')
        
        # Add trend line
        z = np.polyfit(savings_df['Cost_Range'], savings_df['Potential_Savings'], 1)
        p = np.poly1d(z)
        ax.plot(savings_df['Cost_Range'], p(savings_df['Cost_Range']), 
                "r--", alpha=0.8, linewidth=2)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'cost_range_vs_savings.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_savings_summary(self, recommendations: Dict) -> str:
        """Create savings summary chart"""
        savings_df = recommendations['savings_opportunities']
        if len(savings_df) == 0:
            return None
            
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Savings Summary Statistics', fontsize=16, fontweight='bold')
        
        total_savings = savings_df['Potential_Savings'].sum()
        avg_savings = savings_df['Potential_Savings'].mean()
        avg_percentage = savings_df['Savings_Percentage'].mean()
        max_savings = savings_df['Potential_Savings'].max()
        
        summary_data = ['Total Potential', 'Average Savings', 'Average %', 'Max per Route']
        summary_values = [total_savings, avg_savings, avg_percentage, max_savings]
        
        bars = ax.bar(summary_data, summary_values, color='#9467bd', alpha=0.8)
        ax.set_ylabel('Value')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if i == 2:  # Average % is at index 2
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{height:.1f}%', ha='center', va='bottom', fontweight='bold')
            else:
                ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                        f'${height:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'savings_summary.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_company_costs(self, analysis_df: pd.DataFrame) -> str:
        """Create company costs chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Average Cost by Company', fontsize=16, fontweight='bold')
        
        company_costs = analysis_df.groupby('Company ID')['Total_Cost'].mean()
        bars = ax.bar(company_costs.index, company_costs.values, color='#1f77b4', alpha=0.8)
        ax.set_xlabel('Company ID')
        ax.set_ylabel('Average Cost ($)')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'${height:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'company_costs.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_company_delays(self, analysis_df: pd.DataFrame) -> str:
        """Create company delays chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Average Delays by Company', fontsize=16, fontweight='bold')
        
        delay_stats = analysis_df.groupby('Company ID')['Delays'].agg(['mean', 'std'])
        bars = ax.bar(delay_stats.index, delay_stats['mean'], 
                     yerr=delay_stats['std'], capsize=5, color='#ff7f0e', alpha=0.8)
        ax.set_xlabel('Company ID')
        ax.set_ylabel('Average Delay (minutes)')
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        # Add value labels
        for i, (bar, mean_val) in enumerate(zip(bars, delay_stats['mean'])):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                    f'{mean_val:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'company_delays.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_performance_ranking(self, performance_df: pd.DataFrame) -> str:
        """Create performance ranking chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Performance Score Ranking', fontsize=16, fontweight='bold')
        
        performance_sorted = performance_df.sort_values('Performance_Score', ascending=False)
        bars = ax.barh(range(len(performance_sorted)), performance_sorted['Performance_Score'], 
                      color='#2ca02c', alpha=0.8)
        ax.set_yticks(range(len(performance_sorted)))
        ax.set_yticklabels([f'Company {i}' for i in performance_sorted.index])
        ax.set_xlabel('Performance Score')
        
        # Add value labels
        for i, v in enumerate(performance_sorted['Performance_Score']):
            ax.text(v + 0.5, i, f'{v:.1f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'performance_ranking.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_cost_vs_delay(self, analysis_df: pd.DataFrame) -> str:
        """Create cost vs delay scatter plot"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Cost vs Delay Performance', fontsize=16, fontweight='bold')
        
        company_metrics = analysis_df.groupby('Company ID').agg({
            'Total_Cost': 'mean',
            'Delays': 'mean'
        }).reset_index()
        
        ax.scatter(company_metrics['Delays'], company_metrics['Total_Cost'], 
                  s=200, alpha=0.8, c='#d62728')
        ax.set_xlabel('Average Delay (minutes)')
        ax.set_ylabel('Average Cost ($)')
        
        # Add company labels
        for i, row in company_metrics.iterrows():
            ax.annotate(f'C{row["Company ID"]}', 
                       (row['Delays'], row['Total_Cost']), 
                       xytext=(5, 5), textcoords='offset points', fontsize=10)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'cost_vs_delay.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_transportation_mode_costs(self, analysis_df: pd.DataFrame) -> str:
        """Create transportation mode costs chart"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Average Cost by Transportation Mode', fontsize=16, fontweight='bold')
        
        mode_costs = analysis_df.groupby('Mode of Transportation')['Total_Cost'].mean()
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        bars = ax.bar(mode_costs.index, mode_costs.values, 
                     color=colors[:len(mode_costs)], alpha=0.8)
        ax.set_ylabel('Average Cost ($)')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'${height:.0f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'transportation_mode_costs.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_distance_vs_cost(self, analysis_df: pd.DataFrame) -> str:
        """Create distance vs cost scatter plot"""
        fig, ax = plt.subplots(figsize=(10, 6))
        fig.suptitle('Distance vs Cost Relationship', fontsize=16, fontweight='bold')
        
        ax.scatter(analysis_df['Distance btw'], analysis_df['Total_Cost'], 
                  alpha=0.6, s=50, color='#ff7f0e')
        ax.set_xlabel('Distance (km)')
        ax.set_ylabel('Total Cost ($)')
        
        # Add trend line
        z = np.polyfit(analysis_df['Distance btw'], analysis_df['Total_Cost'], 1)
        p = np.poly1d(z)
        ax.plot(analysis_df['Distance btw'], p(analysis_df['Distance btw']), 
                "r--", alpha=0.8, linewidth=2)
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'distance_vs_cost.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_service_availability(self, analysis_df: pd.DataFrame) -> str:
        """Create service availability chart"""
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.suptitle('Routes by Service Availability', fontsize=16, fontweight='bold')
        
        route_counts = analysis_df.groupby(['Origin', 'Destination']).size().reset_index(name='Service_Count')
        route_counts['Route'] = route_counts['Origin'] + ' → ' + route_counts['Destination']
        top_routes = route_counts.nlargest(10, 'Service_Count')
        
        bars = ax.barh(range(len(top_routes)), top_routes['Service_Count'], 
                      color='#2ca02c', alpha=0.8)
        ax.set_yticks(range(len(top_routes)))
        ax.set_yticklabels(top_routes['Route'])
        ax.set_xlabel('Number of Service Options')
        
        # Add value labels
        for i, v in enumerate(top_routes['Service_Count']):
            ax.text(v + 0.5, i, f'{v}', va='center', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'service_availability.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_route_efficiency(self, analysis_df: pd.DataFrame) -> str:
        """Create route efficiency chart"""
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.suptitle('Most Cost-Efficient Routes', fontsize=16, fontweight='bold')
        
        route_efficiency = analysis_df.groupby(['Origin', 'Destination']).agg({
            'Total_Cost': 'mean',
            'Distance btw': 'first'
        }).reset_index()
        route_efficiency['Cost_per_km'] = route_efficiency['Total_Cost'] / route_efficiency['Distance btw']
        route_efficiency['Route'] = route_efficiency['Origin'] + ' → ' + route_efficiency['Destination']
        
        efficient_routes = route_efficiency.nsmallest(10, 'Cost_per_km')
        bars = ax.barh(range(len(efficient_routes)), efficient_routes['Cost_per_km'], 
                      color='#d62728', alpha=0.8)
        ax.set_yticks(range(len(efficient_routes)))
        ax.set_yticklabels(efficient_routes['Route'])
        ax.set_xlabel('Cost per Kilometer ($/km)')
        
        # Add value labels
        for i, v in enumerate(efficient_routes['Cost_per_km']):
            ax.text(v + 0.002, i, f'${v:.3f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'route_efficiency.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_summary_dashboard(self, analysis_df: pd.DataFrame) -> str:
        """Create a simple summary dashboard"""
        
        # Create single figure with key metrics
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.suptitle('Transportation Analysis Summary', fontsize=18, fontweight='bold', y=0.95)
        
        # Calculate key metrics
        total_routes = len(analysis_df['Route ID'].unique())
        total_companies = len(analysis_df['Company ID'].unique())
        avg_cost = analysis_df['Total_Cost'].mean()
        cost_range = analysis_df['Total_Cost'].max() - analysis_df['Total_Cost'].min()
        
        service_costs = analysis_df.groupby('Service Level')['Total_Cost'].mean()
        
        # Create summary text
        summary_text = f"""
KEY METRICS:
• Total Routes Analyzed: {total_routes}
• Total Companies: {total_companies}
• Average Cost: ${avg_cost:.0f}
• Cost Range: ${cost_range:.0f}

SERVICE LEVEL COSTS:
• Economy Class: ${service_costs.get('Economy Class', 0):.0f}
• Business Class: ${service_costs.get('Business Class', 0):.0f}
• First Class: ${service_costs.get('First_Class', 0):.0f}

RECOMMENDATIONS:
• Use Economy Class for cost-sensitive shipments
• Reserve First Class for time-critical deliveries
• Focus optimization on expensive routes
        """
        
        ax.text(0.1, 0.9, summary_text, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f0f0", 
                         edgecolor="#333333", linewidth=1))
        
        ax.axis('off')
        
        plt.tight_layout()
        filename = os.path.join(self.output_dir, 'summary_dashboard.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def generate_all_visualizations(self, analysis_df: pd.DataFrame, recommendations: Dict,
                                    performance_df: pd.DataFrame) -> List[str]:
        """Generate all individual visualization charts"""
        created_files = []
        
        # Cost Analysis Charts
        print("  - Creating Service Level Costs Chart...")
        file = self.create_service_level_costs(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Cost Distribution Chart...")
        file = self.create_cost_distribution(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Expensive Routes Chart...")
        file = self.create_expensive_routes(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Cost Statistics Chart...")
        file = self.create_cost_statistics(analysis_df)
        if file: created_files.append(file)
        
        # Savings Charts
        print("  - Creating Top Savings Opportunities Chart...")
        file = self.create_top_savings_opportunities(recommendations)
        if file: created_files.append(file)
        
        print("  - Creating Savings Distribution Chart...")
        file = self.create_savings_distribution(recommendations)
        if file: created_files.append(file)
        
        print("  - Creating Cost Range vs Savings Chart...")
        file = self.create_cost_range_vs_savings(recommendations)
        if file: created_files.append(file)
        
        print("  - Creating Savings Summary Chart...")
        file = self.create_savings_summary(recommendations)
        if file: created_files.append(file)
        
        # Performance Charts
        print("  - Creating Company Costs Chart...")
        file = self.create_company_costs(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Company Delays Chart...")
        file = self.create_company_delays(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Performance Ranking Chart...")
        file = self.create_performance_ranking(performance_df)
        if file: created_files.append(file)
        
        print("  - Creating Cost vs Delay Chart...")
        file = self.create_cost_vs_delay(analysis_df)
        if file: created_files.append(file)
        
        # Route Analysis Charts
        print("  - Creating Transportation Mode Costs Chart...")
        file = self.create_transportation_mode_costs(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Distance vs Cost Chart...")
        file = self.create_distance_vs_cost(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Service Availability Chart...")
        file = self.create_service_availability(analysis_df)
        if file: created_files.append(file)
        
        print("  - Creating Route Efficiency Chart...")
        file = self.create_route_efficiency(analysis_df)
        if file: created_files.append(file)
        
        # Summary
        print("  - Creating Summary Dashboard Chart...")
        file = self.create_summary_dashboard(analysis_df)
        if file: created_files.append(file)
        
        return created_files
    
    def generate_insights_report(self, analysis_df: pd.DataFrame, recommendations: Dict, 
                               performance_df: pd.DataFrame) -> str:
        """Generate a comprehensive insights report"""
        
        # Generate all insights
        cost_insights = InsightGenerator.analyze_cost_efficiency(analysis_df)
        savings_insights = InsightGenerator.analyze_savings_potential(recommendations)
        performance_insights = InsightGenerator.analyze_company_performance(analysis_df, performance_df)
        route_insights = InsightGenerator.analyze_route_efficiency(analysis_df)

        insights_report = []

        # Executive Summary
        insights_report.append("EXECUTIVE SUMMARY")
        insights_report.append("-" * 40)
        insights_report.append("This report provides a comprehensive analysis of transportation costs, savings opportunities, and company performance. Key findings indicate significant potential for cost reduction through strategic service level selection and route optimization.")
        if 'total_potential_savings' in savings_insights:
            insights_report.append(f"Total potential savings identified: ${savings_insights['total_potential_savings']:.0f}.")
        insights_report.append("\n")

        # Key Findings
        insights_report.append("KEY FINDINGS")
        insights_report.append("-" * 40)
        if 'economy_vs_first_class_saving_percentage' in cost_insights:
            insights_report.append(f"- **Cost Efficiency**: Economy Class is approximately {cost_insights['economy_vs_first_class_saving_percentage']:.0f}% cheaper than First Class, highlighting clear cost tiers.")
        if 'total_potential_savings' in savings_insights:
            insights_report.append(f"- **Top Savings**: Up to ${savings_insights['max_potential_savings_per_route']:.0f} in potential savings per route, with a consistent average of {savings_insights['mean_savings_percentage']:.1f}% across routes.")
        if 'best_performing_company' in performance_insights:
            insights_report.append(f"- **Performance**: {performance_insights['best_performing_company']['Company Name']} is the best performer with an average delay of {performance_insights['best_performing_company']['Average Delay (minutes)']:.1f} minutes.")
        insights_report.append("\n")

        # Strategic Recommendations
        insights_report.append("STRATEGIC RECOMMENDATIONS")
        insights_report.append("-" * 40)
        insights_report.append("- **Service Level Optimization**: Utilize Economy Class for cost-sensitive shipments and reserve First Class for time-critical deliveries to maximize cost efficiency.")
        insights_report.append("- **Route-Specific Optimization**: Focus immediate optimization efforts on the top 10 most expensive routes, which offer the highest potential savings.")
        if 'best_performing_company' in performance_insights:
            insights_report.append(f"- **Performance-Based Carrier Selection**: Prioritize carriers like {performance_insights['best_performing_company']['Company Name']} known for lower delays and higher efficiency.")
        insights_report.append("- **Distance Agnostic Optimization**: Implement optimization strategies across all routes, as potential savings are not limited by distance.")
        insights_report.append("\n")

        # Financial Impact
        insights_report.append("PROJECTED FINANCIAL IMPACT")
        insights_report.append("-" * 40)
        if 'total_potential_savings' in savings_insights:
            insights_report.append(f"Implementing these recommendations could lead to total annual savings of approximately **${savings_insights['total_potential_savings']:.0f}** based on current data. Further analysis on high-variability routes and least efficient routes could unlock additional savings.")
        insights_report.append("\n")

        # Risk Assessment
        insights_report.append("RISK ASSESSMENT")
        insights_report.append("-" * 40)
        insights_report.append("- **Data Accuracy**: Recommendations are based on current data; inaccuracies could affect projected savings.")
        insights_report.append("- **Operational Changes**: Implementing new strategies may require adjustments in logistics and operations.")
        insights_report.append("- **Carrier Relations**: Shifting volumes to preferred carriers might impact relationships with others.")
        insights_report.append("\n")

        report_content = "\n".join(insights_report)
        
        file_path = os.path.join(self.output_dir, 'executive_insights_report.txt')
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        return file_path

def main():
    """Example usage of the TransportationVisualizer"""
    print("Clean visualization module loaded successfully!")
    print("Use TransportationVisualizer class to create professional charts.")


if __name__ == "__main__":
    main()
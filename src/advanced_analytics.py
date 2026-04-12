"""
Advanced Analytics Module
Statistical analysis, forecasting, and advanced data insights
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.proportion import proportions_ztest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class AdvancedAnalytics:
    """
    Advanced statistical analysis and forecasting for transportation data
    """
    
    def __init__(self):
        self.results = {}
        self.models = {}
        self.scalers = {}
    
    def time_series_analysis(self, df: pd.DataFrame, date_col: str, value_col: str) -> Dict:
        """Advanced time series analysis with seasonal decomposition"""
        
        # Prepare data
        df_ts = df.copy()
        df_ts[date_col] = pd.to_datetime(df_ts[date_col])
        df_ts = df_ts.set_index(date_col).sort_index()
        
        # Resample to daily frequency
        ts_data = df_ts[value_col].resample('D').mean().fillna(method='ffill')
        
        # Seasonal decomposition
        decomposition = seasonal_decompose(ts_data, model='additive', period=30)
        
        # ARIMA forecasting
        model = ARIMA(ts_data, order=(1, 1, 1))
        fitted_model = model.fit()
        forecast = fitted_model.forecast(steps=30)
        
        # Calculate statistics
        trend_slope = np.polyfit(range(len(decomposition.trend.dropna())), 
                                decomposition.trend.dropna(), 1)[0]
        seasonal_strength = np.var(decomposition.seasonal) / np.var(ts_data)
        trend_strength = np.var(decomposition.trend.dropna()) / np.var(ts_data)
        
        return {
            'decomposition': decomposition,
            'forecast': forecast,
            'trend_slope': trend_slope,
            'seasonal_strength': seasonal_strength,
            'trend_strength': trend_strength,
            'model_summary': fitted_model.summary(),
            'aic': fitted_model.aic,
            'bic': fitted_model.bic
        }
    
    def statistical_significance_testing(self, df: pd.DataFrame, 
                                       group_col: str, value_col: str) -> Dict:
        """Comprehensive statistical significance testing"""
        
        groups = df[group_col].unique()
        results = {}
        
        # ANOVA test
        group_data = [df[df[group_col] == group][value_col].values for group in groups]
        f_stat, p_value = stats.f_oneway(*group_data)
        
        results['anova'] = {
            'f_statistic': f_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'interpretation': 'Groups have significantly different means' if p_value < 0.05 
                            else 'No significant difference between groups'
        }
        
        # Pairwise t-tests
        pairwise_results = {}
        for i, group1 in enumerate(groups):
            for j, group2 in enumerate(groups[i+1:], i+1):
                data1 = df[df[group_col] == group1][value_col]
                data2 = df[df[group_col] == group2][value_col]
                
                t_stat, p_val = stats.ttest_ind(data1, data2)
                pairwise_results[f"{group1}_vs_{group2}"] = {
                    't_statistic': t_stat,
                    'p_value': p_val,
                    'significant': p_val < 0.05,
                    'effect_size': (data1.mean() - data2.mean()) / np.sqrt(
                        (data1.var() + data2.var()) / 2
                    )
                }
        
        results['pairwise_tests'] = pairwise_results
        
        # Correlation analysis
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        correlation_matrix = df[numeric_cols].corr()
        
        results['correlation_analysis'] = {
            'matrix': correlation_matrix,
            'strong_correlations': correlation_matrix[
                (correlation_matrix.abs() > 0.7) & (correlation_matrix != 1)
            ].stack().to_dict()
        }
        
        return results
    
    def monte_carlo_simulation(self, df: pd.DataFrame, 
                             cost_col: str, iterations: int = 10000) -> Dict:
        """Monte Carlo simulation for risk assessment"""
        
        # Fit distributions to cost data
        costs = df[cost_col].values
        
        # Normal distribution parameters
        mu, sigma = stats.norm.fit(costs)
        
        # Generate simulations
        simulations = np.random.normal(mu, sigma, iterations)
        
        # Calculate risk metrics
        var_95 = np.percentile(simulations, 5)  # Value at Risk (95% confidence)
        var_99 = np.percentile(simulations, 1)  # Value at Risk (99% confidence)
        expected_shortfall_95 = simulations[simulations <= var_95].mean()
        expected_shortfall_99 = simulations[simulations <= var_99].mean()
        
        # Scenario analysis
        scenarios = {
            'optimistic': np.percentile(simulations, 25),
            'most_likely': np.percentile(simulations, 50),
            'pessimistic': np.percentile(simulations, 75),
            'worst_case': np.percentile(simulations, 5)
        }
        
        return {
            'simulations': simulations,
            'distribution_params': {'mean': mu, 'std': sigma},
            'var_95': var_95,
            'var_99': var_99,
            'expected_shortfall_95': expected_shortfall_95,
            'expected_shortfall_99': expected_shortfall_99,
            'scenarios': scenarios,
            'confidence_intervals': {
                '95%': (np.percentile(simulations, 2.5), np.percentile(simulations, 97.5)),
                '99%': (np.percentile(simulations, 0.5), np.percentile(simulations, 99.5))
            }
        }
    
    def clustering_analysis(self, df: pd.DataFrame, 
                          features: List[str], n_clusters: int = None) -> Dict:
        """Advanced clustering analysis for route/company segmentation"""
        
        # Prepare data
        X = df[features].fillna(0)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['clustering'] = scaler
        
        # Determine optimal number of clusters
        if n_clusters is None:
            silhouette_scores = []
            K_range = range(2, min(11, len(df) // 2))
            
            for k in K_range:
                kmeans = KMeans(n_clusters=k, random_state=42)
                cluster_labels = kmeans.fit_predict(X_scaled)
                silhouette_avg = silhouette_score(X_scaled, cluster_labels)
                silhouette_scores.append(silhouette_avg)
            
            optimal_k = K_range[np.argmax(silhouette_scores)]
        else:
            optimal_k = n_clusters
        
        # Perform clustering
        kmeans = KMeans(n_clusters=optimal_k, random_state=42)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Add cluster labels to dataframe
        df_clustered = df.copy()
        df_clustered['cluster'] = cluster_labels
        
        # Analyze clusters
        cluster_analysis = {}
        for cluster_id in range(optimal_k):
            cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
            cluster_analysis[f'cluster_{cluster_id}'] = {
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df) * 100,
                'characteristics': cluster_data[features].mean().to_dict(),
                'cost_stats': {
                    'mean': cluster_data['Total_Cost'].mean() if 'Total_Cost' in cluster_data.columns else 0,
                    'std': cluster_data['Total_Cost'].std() if 'Total_Cost' in cluster_data.columns else 0
                }
            }
        
        self.models['kmeans'] = kmeans
        
        return {
            'n_clusters': optimal_k,
            'silhouette_score': silhouette_score(X_scaled, cluster_labels),
            'cluster_labels': cluster_labels,
            'cluster_analysis': cluster_analysis,
            'clustered_data': df_clustered,
            'cluster_centers': kmeans.cluster_centers_
        }
    
    def principal_component_analysis(self, df: pd.DataFrame, 
                                   features: List[str], n_components: int = None) -> Dict:
        """Principal Component Analysis for dimensionality reduction"""
        
        # Prepare data
        X = df[features].fillna(0)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['pca'] = scaler
        
        # Determine number of components
        if n_components is None:
            pca_full = PCA()
            pca_full.fit(X_scaled)
            explained_variance_ratio = pca_full.explained_variance_ratio_
            n_components = len(explained_variance_ratio[
                np.cumsum(explained_variance_ratio) <= 0.95
            ]) + 1
        
        # Perform PCA
        pca = PCA(n_components=n_components)
        X_pca = pca.fit_transform(X_scaled)
        
        # Create PCA dataframe
        pca_df = pd.DataFrame(X_pca, columns=[f'PC{i+1}' for i in range(n_components)])
        pca_df.index = df.index
        
        return {
            'n_components': n_components,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'cumulative_variance_ratio': np.cumsum(pca.explained_variance_ratio_),
            'pca_data': pca_df,
            'components': pca.components_,
            'feature_names': features,
            'loadings': pd.DataFrame(
                pca.components_.T,
                columns=[f'PC{i+1}' for i in range(n_components)],
                index=features
            )
        }
    
    def anomaly_detection(self, df: pd.DataFrame, 
                         features: List[str], method: str = 'isolation_forest') -> Dict:
        """Advanced anomaly detection for cost optimization"""
        
        from sklearn.ensemble import IsolationForest
        from sklearn.covariance import EllipticEnvelope
        
        # Prepare data
        X = df[features].fillna(0)
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        if method == 'isolation_forest':
            detector = IsolationForest(contamination=0.1, random_state=42)
        elif method == 'elliptic_envelope':
            detector = EllipticEnvelope(contamination=0.1, random_state=42)
        else:
            raise ValueError("Method must be 'isolation_forest' or 'elliptic_envelope'")
        
        # Detect anomalies
        anomaly_labels = detector.fit_predict(X_scaled)
        anomaly_scores = detector.decision_function(X_scaled)
        
        # Create results
        df_anomaly = df.copy()
        df_anomaly['anomaly'] = anomaly_labels == -1
        df_anomaly['anomaly_score'] = anomaly_scores
        
        anomalies = df_anomaly[df_anomaly['anomaly']]
        
        return {
            'anomaly_labels': anomaly_labels,
            'anomaly_scores': anomaly_scores,
            'n_anomalies': len(anomalies),
            'anomaly_percentage': len(anomalies) / len(df) * 100,
            'anomalies_data': anomalies,
            'detector': detector
        }
    
    def scenario_analysis(self, df: pd.DataFrame, 
                         base_scenario: Dict, 
                         alternative_scenarios: List[Dict]) -> Dict:
        """What-if scenario analysis for cost optimization"""
        
        results = {}
        
        # Base scenario
        base_cost = self._calculate_scenario_cost(df, base_scenario)
        results['base_scenario'] = {
            'parameters': base_scenario,
            'total_cost': base_cost,
            'cost_per_unit': base_cost / len(df) if len(df) > 0 else 0
        }
        
        # Alternative scenarios
        for i, scenario in enumerate(alternative_scenarios):
            scenario_cost = self._calculate_scenario_cost(df, scenario)
            cost_difference = scenario_cost - base_cost
            cost_reduction_percentage = (cost_difference / base_cost * 100) if base_cost > 0 else 0
            
            results[f'scenario_{i+1}'] = {
                'parameters': scenario,
                'total_cost': scenario_cost,
                'cost_per_unit': scenario_cost / len(df) if len(df) > 0 else 0,
                'cost_difference': cost_difference,
                'cost_reduction_percentage': cost_reduction_percentage,
                'savings': abs(cost_difference) if cost_difference < 0 else 0
            }
        
        # Find best scenario
        best_scenario = min(results.keys(), 
                          key=lambda k: results[k]['total_cost'] if k != 'base_scenario' else float('inf'))
        
        results['best_scenario'] = best_scenario
        results['max_savings'] = results['base_scenario']['total_cost'] - results[best_scenario]['total_cost']
        
        return results
    
    def _calculate_scenario_cost(self, df: pd.DataFrame, scenario: Dict) -> float:
        """Calculate total cost for a given scenario"""
        
        # Apply scenario parameters to calculate costs
        cost_multipliers = scenario.get('cost_multipliers', {})
        base_costs = df['Total_Cost'].values if 'Total_Cost' in df.columns else np.ones(len(df))
        
        # Apply multipliers based on scenario parameters
        total_cost = 0
        for idx, base_cost in enumerate(base_costs):
            multiplier = 1.0
            
            # Apply service level multipliers
            if 'Service Level' in df.columns:
                service = df.iloc[idx]['Service Level']
                if service in cost_multipliers.get('service_levels', {}):
                    multiplier *= cost_multipliers['service_levels'][service]
            
            # Apply mode multipliers
            if 'Mode of Transportation' in df.columns:
                mode = df.iloc[idx]['Mode of Transportation']
                if mode in cost_multipliers.get('transportation_modes', {}):
                    multiplier *= cost_multipliers['transportation_modes'][mode]
            
            total_cost += base_cost * multiplier
        
        return total_cost
    
    def generate_advanced_insights(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive advanced insights"""
        
        insights = {}
        
        # Time series insights (if date column exists)
        if 'Date' in df.columns:
            ts_results = self.time_series_analysis(df, 'Date', 'Total_Cost')
            insights['time_series'] = {
                'trend_direction': 'increasing' if ts_results['trend_slope'] > 0 else 'decreasing',
                'trend_strength': ts_results['trend_strength'],
                'seasonality_strength': ts_results['seasonal_strength'],
                'forecast_next_month': ts_results['forecast'][-1]
            }
        
        # Statistical significance insights
        if 'Service Level' in df.columns and 'Total_Cost' in df.columns:
            stats_results = self.statistical_significance_testing(df, 'Service Level', 'Total_Cost')
            insights['statistical_analysis'] = {
                'service_levels_significantly_different': stats_results['anova']['significant'],
                'p_value': stats_results['anova']['p_value'],
                'strong_correlations': len(stats_results['correlation_analysis']['strong_correlations'])
            }
        
        # Risk analysis
        if 'Total_Cost' in df.columns:
            risk_results = self.monte_carlo_simulation(df, 'Total_Cost')
            insights['risk_analysis'] = {
                'var_95': risk_results['var_95'],
                'expected_shortfall_95': risk_results['expected_shortfall_95'],
                'worst_case_scenario': risk_results['scenarios']['worst_case'],
                'confidence_interval_95': risk_results['confidence_intervals']['95%']
            }
        
        # Clustering insights
        clustering_features = ['Total_Cost', 'Distance btw', 'Delays'] if all(col in df.columns for col in ['Total_Cost', 'Distance btw', 'Delays']) else []
        if clustering_features:
            cluster_results = self.clustering_analysis(df, clustering_features)
            insights['clustering'] = {
                'optimal_clusters': cluster_results['n_clusters'],
                'silhouette_score': cluster_results['silhouette_score'],
                'cluster_distribution': {k: v['percentage'] for k, v in cluster_results['cluster_analysis'].items()}
            }
        
        return insights

def main():
    """Example usage of Advanced Analytics"""
    print("Advanced Analytics Module")
    print("=" * 50)
    print("Features available:")
    print("- Time Series Analysis & Forecasting")
    print("- Statistical Significance Testing")
    print("- Monte Carlo Risk Simulation")
    print("- Clustering Analysis")
    print("- Principal Component Analysis")
    print("- Anomaly Detection")
    print("- Scenario Analysis")
    print("- Comprehensive Insights Generation")

if __name__ == "__main__":
    main()

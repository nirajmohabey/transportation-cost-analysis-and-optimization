"""
Advanced Analytics Module
Statistical analysis, forecasting, and advanced data insights
"""

from typing import Dict, List

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class AdvancedAnalytics:
    """
    Advanced statistical analysis and forecasting for transportation data
    """
    
    def __init__(self):
        self.results = {}
        self.models = {}
        self.scalers = {}
    
    def time_series_analysis(self, df: pd.DataFrame, date_col: str, value_col: str) -> Dict:
        """Fit daily observations with two or more complete 30-day cycles."""
        
        # Prepare data
        df_ts = df.copy()
        df_ts[date_col] = pd.to_datetime(df_ts[date_col])
        if df_ts[date_col].isna().any() or not np.isfinite(df_ts[value_col]).all():
            raise ValueError("Forecasting requires valid dates and finite observations")
        df_ts = df_ts.set_index(date_col).sort_index()
        
        # Resample to daily frequency
        ts_data = df_ts[value_col].resample('D').mean()
        if len(ts_data) < 60 or ts_data.isna().any() or ts_data.nunique() < 2:
            raise ValueError("Forecasting requires at least 60 consecutive days of varying observations")
        
        # Seasonal decomposition
        decomposition = seasonal_decompose(ts_data, model='additive', period=30)
        
        # ARIMA forecasting
        model = ARIMA(ts_data, order=(1, 1, 1))
        fitted_model = model.fit()
        forecast = fitted_model.forecast(steps=30)
        
        # Calculate statistics
        trend_slope = np.polyfit(range(len(decomposition.trend.dropna())),
                                decomposition.trend.dropna(), 1)[0]
        residual = decomposition.resid.dropna()

        def strength(component):
            variance = (residual + component.loc[residual.index]).var()
            return max(0.0, 1 - residual.var() / variance) if variance else 0.0
        
        return {
            'decomposition': decomposition,
            'forecast': forecast,
            'trend_slope': trend_slope,
            'seasonal_strength': strength(decomposition.seasonal),
            'trend_strength': strength(decomposition.trend),
            'model_summary': fitted_model.summary(),
            'aic': fitted_model.aic,
            'bic': fitted_model.bic
        }
    
    def statistical_significance_testing(self, df: pd.DataFrame, 
                                       group_col: str, value_col: str) -> Dict:
        """Comprehensive statistical significance testing"""
        
        groups = df[group_col].unique()
        if (len(groups) < 2 or df[group_col].isna().any() or not np.isfinite(df[value_col]).all()
                or (df.groupby(group_col, observed=True)[value_col].nunique() < 2).any()):
            raise ValueError("Testing requires at least two groups with varying, finite observations")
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
            for group2 in groups[i+1:]:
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
        numeric = df.select_dtypes(include=[np.number]).drop(columns=['Route ID', 'Company ID'], errors='ignore')
        correlation_matrix = numeric.corr()
        upper = np.triu(np.ones(correlation_matrix.shape, dtype=bool), k=1)
        
        results['correlation_analysis'] = {
            'matrix': correlation_matrix,
            'strong_correlations': correlation_matrix.where(
                (correlation_matrix.abs() > 0.7) & upper
            ).stack().dropna().to_dict()
        }
        
        return results
    
    def monte_carlo_simulation(self, df: pd.DataFrame, 
                             cost_col: str, iterations: int = 10000) -> Dict:
        """Resample equally weighted costs. Intervals describe individual draws.

        The legacy worst_case scenario is a high-cost (95th percentile) draw.
        """
        costs = df[cost_col].to_numpy(dtype=float)
        if not len(costs) or not np.isfinite(costs).all() or (costs < 0).any() or iterations < 1:
            raise ValueError("Simulation requires finite, nonnegative costs and positive iterations")
        simulations = np.random.default_rng(42).choice(costs, size=iterations)
        var_95, var_99 = np.percentile(simulations, [95, 99])
        ranked = np.sort(simulations)[::-1]

        def expected_shortfall(tail_percent):
            # Include only the required share of draws tied at the cutoff.
            count = len(ranked) * tail_percent / 100
            whole = int(count)
            return (ranked[:whole].sum() + (count - whole) * ranked[whole]) / count
        
        # Scenario analysis
        scenarios = {
            'optimistic': np.percentile(simulations, 25),
            'most_likely': np.percentile(simulations, 50),
            'pessimistic': np.percentile(simulations, 75),
            'worst_case': var_95
        }
        
        return {
            'simulations': simulations,
            'distribution_params': {'mean': costs.mean(), 'std': costs.std()},
            'var_95': var_95,
            'var_99': var_99,
            'expected_shortfall_95': expected_shortfall(5),
            'expected_shortfall_99': expected_shortfall(1),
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
        X = df[features]
        max_k = min(len(X) - 1, len(X.drop_duplicates()))
        if max_k < 2 or (n_clusters is not None and not 2 <= n_clusters <= max_k):
            raise ValueError("Clustering requires at least two distinct points and fewer clusters than rows")
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['clustering'] = scaler
        
        # Determine optimal number of clusters
        if n_clusters is None:
            silhouette_scores = []
            K_range = range(2, min(10, max_k, max(2, len(df) // 2)) + 1)
            
            for k in K_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(X_scaled)
                silhouette_avg = silhouette_score(X_scaled, cluster_labels)
                silhouette_scores.append(silhouette_avg)
            
            optimal_k = K_range[np.argmax(silhouette_scores)]
        else:
            optimal_k = n_clusters
        
        # Perform clustering
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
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
                    'mean': cluster_data['Total_Cost'].mean() if 'Total_Cost' in cluster_data.columns else None,
                    'std': cluster_data['Total_Cost'].std() if 'Total_Cost' in cluster_data.columns else None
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
        X = df[features]
        if not X.nunique().gt(1).any():
            raise ValueError("PCA requires at least one varying feature")
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['pca'] = scaler
        
        pca = PCA(n_components=0.95 if n_components is None else n_components, svd_solver='full')
        X_pca = pca.fit_transform(X_scaled)
        n_components = pca.n_components_
        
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
        X = df[features]
        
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
        """Compare hypothetical baskets with one unit of every input row.

        For a quote catalog these differences assume every quote is purchased.
        Actual shipment volumes and realized savings cannot be inferred.
        """
        if df.empty or 'Total_Cost' not in df:
            raise ValueError("Scenarios require a nonempty Total_Cost column")
        if not np.isfinite(df['Total_Cost']).all() or df['Total_Cost'].lt(0).any():
            raise ValueError("Scenarios require finite, nonnegative costs")
        
        results = {}
        
        # Base scenario
        base_cost = self._calculate_scenario_cost(df, base_scenario)
        results['base_scenario'] = {
            'parameters': base_scenario,
            'total_cost': base_cost,
            'cost_per_unit': base_cost / len(df)
        }
        
        # Alternative scenarios
        for i, scenario in enumerate(alternative_scenarios):
            scenario_cost = self._calculate_scenario_cost(df, scenario)
            cost_difference = scenario_cost - base_cost
            cost_reduction_percentage = -cost_difference / base_cost * 100 if base_cost else None
            
            results[f'scenario_{i+1}'] = {
                'parameters': scenario,
                'total_cost': scenario_cost,
                'cost_per_unit': scenario_cost / len(df),
                'cost_difference': cost_difference,
                'cost_reduction_percentage': cost_reduction_percentage,
                'savings': abs(cost_difference) if cost_difference < 0 else 0
            }
        
        # Find best scenario
        best_scenario = min(results, key=lambda k: results[k]['total_cost'])
        
        results['best_scenario'] = best_scenario
        results['max_savings'] = results['base_scenario']['total_cost'] - results[best_scenario]['total_cost']
        
        return results
    
    def _calculate_scenario_cost(self, df: pd.DataFrame, scenario: Dict) -> float:
        """Calculate total cost for a given scenario"""
        
        # Apply scenario parameters to calculate costs
        cost_multipliers = scenario.get('cost_multipliers', {})
        costs = df['Total_Cost']
        for key, column in [('service_levels', 'Service Level'),
                            ('transportation_modes', 'Mode of Transportation')]:
            factors = cost_multipliers.get(key, {})
            if factors:
                if column not in df or any(not np.isfinite(f) or f < 0 for f in factors.values()):
                    raise ValueError(f"Expected {column} and finite, nonnegative multipliers")
                costs = costs * df[column].map(factors).fillna(1.0)
        return costs.sum()
    
    def generate_advanced_insights(self, df: pd.DataFrame) -> Dict:
        """Summarize offers separately from dated cost observations."""
        if df.empty or 'Total_Cost' not in df:
            return {}
        if {'Route ID', 'Company ID', 'Service Level', 'Cost per km ($)'}.issubset(df.columns):
            # Repeated quotes on the same route are neither independent shipments
            # nor a historical sample of incurred costs.
            return {'quote_summary': {
                'route_count': df['Route ID'].nunique(),
                'offer_count': len(df),
                'mean_quote_by_service': df.groupby('Service Level')['Total_Cost'].mean().round(2).to_dict()
            }}

        insights = {}
        
        # Time series insights (if date column exists)
        if 'Date' in df.columns:
            ts_results = self.time_series_analysis(df, 'Date', 'Total_Cost')
            insights['time_series'] = {
                'trend_direction': 'increasing' if ts_results['trend_slope'] > 0 else 'decreasing',
                'trend_strength': ts_results['trend_strength'],
                'seasonality_strength': ts_results['seasonal_strength'],
                'forecast_next_month': ts_results['forecast'].iloc[-1]
            }
        
        # Statistical significance insights
        if ('Service Level' in df and df['Service Level'].nunique() > 1
                and df.groupby('Service Level', observed=True)['Total_Cost'].nunique().min() >= 2):
            stats_results = self.statistical_significance_testing(df, 'Service Level', 'Total_Cost')
            insights['statistical_analysis'] = {
                'service_levels_significantly_different': stats_results['anova']['significant'],
                'p_value': stats_results['anova']['p_value'],
                'strong_correlations': len(stats_results['correlation_analysis']['strong_correlations'])
            }
        
        # Risk analysis
        risk_results = self.monte_carlo_simulation(df, 'Total_Cost')
        insights['risk_analysis'] = {
            'var_95': risk_results['var_95'],
            'expected_shortfall_95': risk_results['expected_shortfall_95'],
            'worst_case_scenario': risk_results['scenarios']['worst_case'],
            'confidence_interval_95': risk_results['confidence_intervals']['95%']
        }
        
        # Clustering insights
        clustering_features = ['Total_Cost', 'Distance btw', 'Delays']
        if (set(clustering_features).issubset(df.columns) and len(df) >= 3
                and len(df[clustering_features].drop_duplicates()) > 1):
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

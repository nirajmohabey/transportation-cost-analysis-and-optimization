"""
Advanced Visualization Module
3D mapping, geographic visualization, and network analysis
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import folium
from folium import plugins
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os
import json

class AdvancedVisualizer:
    """
    Advanced visualization capabilities including 3D mapping, geographic analysis, and network visualization
    """
    
    def __init__(self, output_dir: str = "output/advanced_visualizations/"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Geographic coordinates for major cities/countries
        self.geo_coordinates = {
            'United States': {'lat': 39.8283, 'lon': -98.5795, 'name': 'United States'},
            'China': {'lat': 35.8617, 'lon': 104.1954, 'name': 'China'},
            'India': {'lat': 20.5937, 'lon': 78.9629, 'name': 'India'},
            'Brazil': {'lat': -14.2350, 'lon': -51.9253, 'name': 'Brazil'},
            'Russia': {'lat': 61.5240, 'lon': 105.3188, 'name': 'Russia'},
            'Germany': {'lat': 51.1657, 'lon': 10.4515, 'name': 'Germany'},
            'Japan': {'lat': 36.2048, 'lon': 138.2529, 'name': 'Japan'},
            'United Kingdom': {'lat': 55.3781, 'lon': -3.4360, 'name': 'United Kingdom'},
            'France': {'lat': 46.2276, 'lon': 2.2137, 'name': 'France'},
            'Canada': {'lat': 56.1304, 'lon': -106.3468, 'name': 'Canada'}
        }
    
    def create_3d_cost_heatmap(self, analysis_df: pd.DataFrame) -> str:
        """Create 3D cost heatmap visualization"""
        
        # Prepare data for 3D visualization
        route_costs = analysis_df.groupby(['Origin', 'Destination'])['Total_Cost'].mean().reset_index()
        
        # Add coordinates
        origins_data = []
        destinations_data = []
        costs_data = []
        
        for _, row in route_costs.iterrows():
            if row['Origin'] in self.geo_coordinates and row['Destination'] in self.geo_coordinates:
                origin_coords = self.geo_coordinates[row['Origin']]
                dest_coords = self.geo_coordinates[row['Destination']]
                
                origins_data.append([origin_coords['lat'], origin_coords['lon'], 0])
                destinations_data.append([dest_coords['lat'], dest_coords['lon'], row['Total_Cost']])
                costs_data.append(row['Total_Cost'])
        
        # Create 3D scatter plot
        fig = go.Figure()
        
        # Add origin points
        fig.add_trace(go.Scatter3d(
            x=[coord[1] for coord in origins_data],
            y=[coord[0] for coord in origins_data],
            z=[coord[2] for coord in origins_data],
            mode='markers',
            marker=dict(
                size=8,
                color='blue',
                opacity=0.7
            ),
            name='Origins',
            text=[f"Origin: {analysis_df['Origin'].iloc[i]}" for i in range(len(origins_data))],
            hovertemplate='<b>Origin</b><br>%{text}<br>Longitude: %{x}<br>Latitude: %{y}<extra></extra>'
        ))
        
        # Add destination points
        fig.add_trace(go.Scatter3d(
            x=[coord[1] for coord in destinations_data],
            y=[coord[0] for coord in destinations_data],
            z=[coord[2] for coord in destinations_data],
            mode='markers',
            marker=dict(
                size=8,
                color='red',
                opacity=0.7
            ),
            name='Destinations',
            text=[f"Destination: {analysis_df['Destination'].iloc[i]}" for i in range(len(destinations_data))],
            hovertemplate='<b>Destination</b><br>%{text}<br>Longitude: %{x}<br>Latitude: %{y}<br>Cost: $%{z}<extra></extra>'
        ))
        
        # Add connections
        for i, (origin, dest) in enumerate(zip(origins_data, destinations_data)):
            fig.add_trace(go.Scatter3d(
                x=[origin[1], dest[1]],
                y=[origin[0], dest[0]],
                z=[origin[2], dest[2]],
                mode='lines',
                line=dict(
                    color='gray',
                    width=2,
                    dash='dash'
                ),
                showlegend=False,
                hovertemplate=f'<b>Route {i+1}</b><br>Cost: ${costs_data[i]:.2f}<extra></extra>'
            ))
        
        fig.update_layout(
            title='3D Transportation Cost Heatmap',
            scene=dict(
                xaxis_title='Longitude',
                yaxis_title='Latitude',
                zaxis_title='Cost ($)',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            width=1000,
            height=800
        )
        
        filename = os.path.join(self.output_dir, '3d_cost_heatmap.html')
        fig.write_html(filename)
        return filename
    
    def create_geographic_cost_map(self, analysis_df: pd.DataFrame) -> str:
        """Create interactive geographic cost map"""
        
        # Calculate average costs by country
        country_costs = {}
        for country in self.geo_coordinates.keys():
            country_data = analysis_df[
                (analysis_df['Origin'] == country) | (analysis_df['Destination'] == country)
            ]
            if not country_data.empty:
                country_costs[country] = {
                    'avg_cost': country_data['Total_Cost'].mean(),
                    'total_routes': len(country_data),
                    'coords': self.geo_coordinates[country]
                }
        
        # Create base map
        center_lat = np.mean([coords['lat'] for coords in self.geo_coordinates.values()])
        center_lon = np.mean([coords['lon'] for coords in self.geo_coordinates.values()])
        
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=2,
            tiles='OpenStreetMap'
        )
        
        # Add cost heatmap layer
        heat_data = []
        for country, data in country_costs.items():
            heat_data.append([data['coords']['lat'], data['coords']['lon'], data['avg_cost']])
        
        plugins.HeatMap(
            heat_data,
            name='Cost Heatmap',
            min_opacity=0.2,
            max_zoom=18,
            radius=50,
            blur=15,
            gradient={0.4: 'blue', 0.6: 'cyan', 0.7: 'lime', 0.8: 'yellow', 1.0: 'red'}
        ).add_to(m)
        
        # Add markers for each country
        for country, data in country_costs.items():
            folium.CircleMarker(
                location=[data['coords']['lat'], data['coords']['lon']],
                radius=10,
                popup=f"""
                <b>{country}</b><br>
                Average Cost: ${data['avg_cost']:.2f}<br>
                Total Routes: {data['total_routes']}
                """,
                color='black',
                weight=2,
                fillColor='white',
                fillOpacity=0.8
            ).add_to(m)
        
        # Add route lines
        for _, row in analysis_df.iterrows():
            if (row['Origin'] in self.geo_coordinates and 
                row['Destination'] in self.geo_coordinates):
                
                origin_coords = self.geo_coordinates[row['Origin']]
                dest_coords = self.geo_coordinates[row['Destination']]
                
                # Create great circle line
                folium.PolyLine(
                    locations=[
                        [origin_coords['lat'], origin_coords['lon']],
                        [dest_coords['lat'], dest_coords['lon']]
                    ],
                    color='gray',
                    weight=1,
                    opacity=0.5,
                    popup=f"Route: {row['Origin']} → {row['Destination']}<br>Cost: ${row['Total_Cost']:.2f}"
                ).add_to(m)
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        filename = os.path.join(self.output_dir, 'geographic_cost_map.html')
        m.save(filename)
        return filename
    
    def create_network_analysis(self, analysis_df: pd.DataFrame) -> str:
        """Create network analysis visualization"""
        
        # Create network graph
        G = nx.Graph()
        
        # Add nodes (countries)
        countries = set(analysis_df['Origin'].unique()) | set(analysis_df['Destination'].unique())
        for country in countries:
            if country in self.geo_coordinates:
                G.add_node(country, pos=(self.geo_coordinates[country]['lon'], 
                                       self.geo_coordinates[country]['lat']))
        
        # Add edges (routes)
        route_stats = analysis_df.groupby(['Origin', 'Destination']).agg({
            'Total_Cost': ['mean', 'count'],
            'Delays': 'mean'
        }).round(2)
        
        for (origin, dest), stats in route_stats.iterrows():
            if origin in G.nodes and dest in G.nodes:
                avg_cost = stats[('Total_Cost', 'mean')]
                route_count = stats[('Total_Cost', 'count')]
                avg_delay = stats[('Delays', 'mean')]
                
                G.add_edge(origin, dest, 
                          weight=avg_cost,
                          routes=route_count,
                          delay=avg_delay)
        
        # Calculate network metrics
        centrality = nx.degree_centrality(G)
        betweenness = nx.betweenness_centrality(G)
        closeness = nx.closeness_centrality(G)
        
        # Create network visualization
        pos = nx.get_node_attributes(G, 'pos')
        
        fig, ax = plt.subplots(figsize=(15, 10))
        
        # Draw nodes with size based on centrality
        node_sizes = [centrality[node] * 1000 + 200 for node in G.nodes()]
        node_colors = [betweenness[node] for node in G.nodes()]
        
        nx.draw_networkx_nodes(G, pos, 
                              node_size=node_sizes,
                              node_color=node_colors,
                              cmap=plt.cm.viridis,
                              alpha=0.8)
        
        # Draw edges with width based on route frequency
        edge_widths = [G[u][v]['routes'] * 0.5 for u, v in G.edges()]
        edge_colors = [G[u][v]['weight'] for u, v in G.edges()]
        
        edges = nx.draw_networkx_edges(G, pos,
                                     width=edge_widths,
                                     edge_color=edge_colors,
                                     edge_cmap=plt.cm.Reds,
                                     alpha=0.6)
        
        # Add labels
        nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')
        
        # Add colorbar for edges
        if edges:
            plt.colorbar(edges, label='Average Cost ($)', shrink=0.8)
        
        plt.title('Transportation Network Analysis\n(Node size = Centrality, Edge width = Route frequency, Edge color = Cost)', 
                 fontsize=14, fontweight='bold')
        plt.axis('off')
        
        filename = os.path.join(self.output_dir, 'network_analysis.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        # Create network metrics table
        network_metrics = pd.DataFrame({
            'Country': list(G.nodes()),
            'Degree_Centrality': [centrality[node] for node in G.nodes()],
            'Betweenness_Centrality': [betweenness[node] for node in G.nodes()],
            'Closeness_Centrality': [closeness[node] for node in G.nodes()]
        }).sort_values('Degree_Centrality', ascending=False)
        
        metrics_filename = os.path.join(self.output_dir, 'network_metrics.csv')
        network_metrics.to_csv(metrics_filename, index=False)
        
        return filename
    
    def create_cost_surface_plot(self, analysis_df: pd.DataFrame) -> str:
        """Create 3D cost surface plot"""
        
        # Create cost matrix
        countries = sorted(list(set(analysis_df['Origin'].unique()) | set(analysis_df['Destination'].unique())))
        cost_matrix = np.zeros((len(countries), len(countries)))
        
        for _, row in analysis_df.iterrows():
            origin_idx = countries.index(row['Origin'])
            dest_idx = countries.index(row['Destination'])
            cost_matrix[origin_idx][dest_idx] = row['Total_Cost']
        
        # Create 3D surface plot
        fig = go.Figure(data=[go.Surface(
            z=cost_matrix,
            x=countries,
            y=countries,
            colorscale='Viridis',
            name='Cost Surface'
        )])
        
        fig.update_layout(
            title='3D Cost Surface Plot',
            scene=dict(
                xaxis_title='Origin Country',
                yaxis_title='Destination Country',
                zaxis_title='Transportation Cost ($)',
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            width=1000,
            height=800
        )
        
        filename = os.path.join(self.output_dir, 'cost_surface_plot.html')
        fig.write_html(filename)
        return filename
    
    def create_route_flow_diagram(self, analysis_df: pd.DataFrame) -> str:
        """Create Sankey diagram for route flows"""
        
        # Calculate route flows
        route_flows = analysis_df.groupby(['Origin', 'Destination']).size().reset_index(name='flow')
        
        # Create Sankey diagram
        fig = go.Figure(data=[go.Sankey(
            node=dict(
                pad=15,
                thickness=20,
                line=dict(color="black", width=0.5),
                label=list(set(route_flows['Origin'].unique()) | set(route_flows['Destination'].unique())),
                color="blue"
            ),
            link=dict(
                source=[list(set(route_flows['Origin'].unique()) | set(route_flows['Destination'].unique())).index(origin) 
                       for origin in route_flows['Origin']],
                target=[list(set(route_flows['Origin'].unique()) | set(route_flows['Destination'].unique())).index(dest) 
                       for dest in route_flows['Destination']],
                value=route_flows['flow'],
                color="rgba(0,100,80,0.2)"
            )
        )])
        
        fig.update_layout(
            title_text="Transportation Route Flow Diagram",
            font_size=10,
            width=1200,
            height=600
        )
        
        filename = os.path.join(self.output_dir, 'route_flow_diagram.html')
        fig.write_html(filename)
        return filename
    
    def create_cost_geographic_heatmap(self, analysis_df: pd.DataFrame) -> str:
        """Create geographic heatmap with cost intensity"""
        
        # Create subplot with map
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Cost Distribution by Origin', 'Cost Distribution by Destination'),
            specs=[[{"type": "geo"}, {"type": "geo"}]]
        )
        
        # Origin cost heatmap
        origin_costs = analysis_df.groupby('Origin')['Total_Cost'].mean()
        origin_data = []
        for country, cost in origin_costs.items():
            if country in self.geo_coordinates:
                coords = self.geo_coordinates[country]
                origin_data.append({
                    'lat': coords['lat'],
                    'lon': coords['lon'],
                    'cost': cost,
                    'country': country
                })
        
        fig.add_trace(
            go.Scattergeo(
                lat=[d['lat'] for d in origin_data],
                lon=[d['lon'] for d in origin_data],
                text=[f"{d['country']}<br>Avg Cost: ${d['cost']:.2f}" for d in origin_data],
                mode='markers',
                marker=dict(
                    size=[d['cost']/10 for d in origin_data],
                    color=[d['cost'] for d in origin_data],
                    colorscale='Reds',
                    showscale=True,
                    colorbar=dict(title="Average Cost ($)")
                ),
                name='Origin Costs'
            ),
            row=1, col=1
        )
        
        # Destination cost heatmap
        dest_costs = analysis_df.groupby('Destination')['Total_Cost'].mean()
        dest_data = []
        for country, cost in dest_costs.items():
            if country in self.geo_coordinates:
                coords = self.geo_coordinates[country]
                dest_data.append({
                    'lat': coords['lat'],
                    'lon': coords['lon'],
                    'cost': cost,
                    'country': country
                })
        
        fig.add_trace(
            go.Scattergeo(
                lat=[d['lat'] for d in dest_data],
                lon=[d['lon'] for d in dest_data],
                text=[f"{d['country']}<br>Avg Cost: ${d['cost']:.2f}" for d in dest_data],
                mode='markers',
                marker=dict(
                    size=[d['cost']/10 for d in dest_data],
                    color=[d['cost'] for d in dest_data],
                    colorscale='Blues',
                    showscale=True,
                    colorbar=dict(title="Average Cost ($)")
                ),
                name='Destination Costs'
            ),
            row=1, col=2
        )
        
        fig.update_geos(
            showcoastlines=True,
            coastlinecolor="RebeccaPurple",
            showland=True,
            landcolor="LightGray",
            showocean=True,
            oceancolor="LightBlue",
            projection_type="equirectangular"
        )
        
        fig.update_layout(
            title_text="Geographic Cost Distribution Analysis",
            width=1400,
            height=600
        )
        
        filename = os.path.join(self.output_dir, 'geographic_cost_heatmap.html')
        fig.write_html(filename)
        return filename
    
    def create_advanced_correlation_matrix(self, analysis_df: pd.DataFrame) -> str:
        """Create advanced correlation matrix with annotations"""
        
        # Select numeric columns
        numeric_cols = analysis_df.select_dtypes(include=[np.number]).columns
        correlation_matrix = analysis_df[numeric_cols].corr()
        
        # Create annotated heatmap
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        
        # Create heatmap
        sns.heatmap(correlation_matrix, 
                   mask=mask,
                   annot=True, 
                   cmap='RdBu_r', 
                   center=0,
                   square=True,
                   fmt='.2f',
                   cbar_kws={"shrink": .8},
                   ax=ax)
        
        plt.title('Advanced Correlation Matrix Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        filename = os.path.join(self.output_dir, 'advanced_correlation_matrix.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return filename
    
    def create_interactive_dashboard(self, analysis_df: pd.DataFrame) -> str:
        """Create comprehensive interactive dashboard"""
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Cost Distribution', 'Route Performance', 
                          'Service Level Analysis', 'Company Performance',
                          'Distance vs Cost', 'Delay Analysis'),
            specs=[[{"type": "box"}, {"type": "bar"}],
                   [{"type": "pie"}, {"type": "scatter"}],
                   [{"type": "scatter"}, {"type": "histogram"}]]
        )
        
        # Cost distribution box plot
        service_levels = analysis_df['Service Level'].unique()
        for service in service_levels:
            data = analysis_df[analysis_df['Service Level'] == service]['Total_Cost']
            fig.add_trace(
                go.Box(y=data, name=service, showlegend=False),
                row=1, col=1
            )
        
        # Route performance bar chart
        route_performance = analysis_df.groupby(['Origin', 'Destination'])['Total_Cost'].mean().reset_index()
        route_performance['Route'] = route_performance['Origin'] + ' → ' + route_performance['Destination']
        top_routes = route_performance.nlargest(10, 'Total_Cost')
        
        fig.add_trace(
            go.Bar(x=top_routes['Route'], y=top_routes['Total_Cost'], 
                  name='Route Costs', showlegend=False),
            row=1, col=2
        )
        
        # Service level pie chart
        service_counts = analysis_df['Service Level'].value_counts()
        fig.add_trace(
            go.Pie(labels=service_counts.index, values=service_counts.values, 
                  name='Service Distribution', showlegend=False),
            row=2, col=1
        )
        
        # Company performance scatter
        company_performance = analysis_df.groupby('Company ID').agg({
            'Total_Cost': 'mean',
            'Delays': 'mean'
        }).reset_index()
        
        fig.add_trace(
            go.Scatter(x=company_performance['Delays'], 
                      y=company_performance['Total_Cost'],
                      mode='markers+text',
                      text=company_performance['Company ID'],
                      name='Company Performance', showlegend=False),
            row=2, col=2
        )
        
        # Distance vs Cost scatter
        fig.add_trace(
            go.Scatter(x=analysis_df['Distance btw'], 
                      y=analysis_df['Total_Cost'],
                      mode='markers',
                      name='Distance vs Cost', showlegend=False),
            row=3, col=1
        )
        
        # Delay histogram
        fig.add_trace(
            go.Histogram(x=analysis_df['Delays'], name='Delay Distribution', showlegend=False),
            row=3, col=2
        )
        
        fig.update_layout(
            title_text="Comprehensive Transportation Analytics Dashboard",
            height=1200,
            showlegend=False
        )
        
        filename = os.path.join(self.output_dir, 'interactive_dashboard.html')
        fig.write_html(filename)
        return filename
    
    def generate_all_advanced_visualizations(self, analysis_df: pd.DataFrame) -> List[str]:
        """Generate all advanced visualizations"""
        created_files = []
        
        print("Creating advanced visualizations...")
        
        try:
            print("  - Creating 3D Cost Heatmap...")
            file = self.create_3d_cost_heatmap(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating 3D heatmap: {e}")
        
        try:
            print("  - Creating Geographic Cost Map...")
            file = self.create_geographic_cost_map(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating geographic map: {e}")
        
        try:
            print("  - Creating Network Analysis...")
            file = self.create_network_analysis(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating network analysis: {e}")
        
        try:
            print("  - Creating Cost Surface Plot...")
            file = self.create_cost_surface_plot(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating surface plot: {e}")
        
        try:
            print("  - Creating Route Flow Diagram...")
            file = self.create_route_flow_diagram(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating flow diagram: {e}")
        
        try:
            print("  - Creating Geographic Cost Heatmap...")
            file = self.create_cost_geographic_heatmap(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating geographic heatmap: {e}")
        
        try:
            print("  - Creating Advanced Correlation Matrix...")
            file = self.create_advanced_correlation_matrix(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating correlation matrix: {e}")
        
        try:
            print("  - Creating Interactive Dashboard...")
            file = self.create_interactive_dashboard(analysis_df)
            created_files.append(file)
        except Exception as e:
            print(f"    Error creating interactive dashboard: {e}")
        
        return created_files

def main():
    """Example usage of Advanced Visualizer"""
    print("Advanced Visualization Module")
    print("=" * 50)
    print("Features available:")
    print("- 3D Cost Heatmap")
    print("- Geographic Cost Maps")
    print("- Network Analysis")
    print("- Cost Surface Plots")
    print("- Route Flow Diagrams")
    print("- Advanced Correlation Analysis")
    print("- Interactive Dashboards")

if __name__ == "__main__":
    main()

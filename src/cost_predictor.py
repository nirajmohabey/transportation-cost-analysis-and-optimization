"""
Advanced Machine Learning Cost Prediction Module
Uses multiple ML algorithms for accurate cost forecasting and optimization
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class AdvancedCostPredictor:
    """
    Advanced ML-based cost prediction system with multiple algorithms
    """
    
    def __init__(self, model_dir: str = "models/ml/"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
        self.models = {}
        self.scalers = {}
        self.encoders = {}
        self.feature_importance = {}
        self.model_scores = {}
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize multiple ML models for ensemble prediction"""
        self.models = {
            'random_forest': RandomForestRegressor(
                n_estimators=100, 
                max_depth=10, 
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            ),
            'xgboost': xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1
            ),
            'lightgbm': lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            ),
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=0.1),
            'svr': SVR(kernel='rbf', C=1.0, gamma='scale')
        }
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Advanced feature engineering for cost prediction"""
        feature_df = df.copy()
        
        # Distance-based features
        feature_df['distance_log'] = np.log1p(feature_df['Distance btw'])
        feature_df['distance_squared'] = feature_df['Distance btw'] ** 2
        
        # Service level encoding
        if 'Service Level' in feature_df.columns:
            service_encoder = LabelEncoder()
            feature_df['service_encoded'] = service_encoder.fit_transform(feature_df['Service Level'])
            self.encoders['service'] = service_encoder
        
        # Transportation mode encoding
        if 'Mode of Transportation' in feature_df.columns:
            mode_encoder = LabelEncoder()
            feature_df['mode_encoded'] = mode_encoder.fit_transform(feature_df['Mode of Transportation'])
            self.encoders['mode'] = mode_encoder
        
        # Route complexity features
        if 'Origin' in feature_df.columns and 'Destination' in feature_df.columns:
            feature_df['route_complexity'] = feature_df['Origin'].apply(len) + feature_df['Destination'].apply(len)
            feature_df['is_international'] = (feature_df['Origin'] != feature_df['Destination']).astype(int)
        
        # Time-based features (if date columns exist)
        if 'Date' in feature_df.columns:
            feature_df['Date'] = pd.to_datetime(feature_df['Date'])
            feature_df['day_of_week'] = feature_df['Date'].dt.dayofweek
            feature_df['month'] = feature_df['Date'].dt.month
            feature_df['quarter'] = feature_df['Date'].dt.quarter
            feature_df['is_weekend'] = (feature_df['day_of_week'] >= 5).astype(int)
        
        # Company-based features
        if 'Company ID' in feature_df.columns:
            company_stats = feature_df.groupby('Company ID')['Total_Cost'].agg(['mean', 'std', 'count'])
            feature_df = feature_df.merge(company_stats, on='Company ID', suffixes=('', '_company'))
        
        return feature_df
    
    def train_models(self, df: pd.DataFrame, target_col: str = 'Total_Cost') -> Dict:
        """Train all ML models with advanced optimization"""
        
        # Prepare features
        feature_df = self.prepare_features(df)
        
        # Select features for training
        feature_columns = [col for col in feature_df.columns 
                          if col not in [target_col, 'Origin', 'Destination', 'Date', 'Service Level', 'Mode of Transportation']]
        
        X = feature_df[feature_columns].fillna(0)
        y = feature_df[target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['main'] = scaler
        
        results = {}
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            
            try:
                # Use scaled features for models that benefit from scaling
                if name in ['ridge', 'lasso', 'svr']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                
                # Calculate metrics
                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                rmse = np.sqrt(mse)
                
                results[name] = {
                    'mae': mae,
                    'mse': mse,
                    'r2': r2,
                    'rmse': rmse,
                    'predictions': y_pred
                }
                
                self.model_scores[name] = r2
                
                # Feature importance (for tree-based models)
                if hasattr(model, 'feature_importances_'):
                    self.feature_importance[name] = dict(zip(
                        feature_columns, model.feature_importances_
                    ))
                
                # Save model
                model_path = os.path.join(self.model_dir, f"{name}_model.pkl")
                joblib.dump(model, model_path)
                
                print(f"{name} - R²: {r2:.4f}, RMSE: ${rmse:.2f}")
                
            except Exception as e:
                print(f"Error training {name}: {e}")
                results[name] = {'error': str(e)}
        
        # Save scalers and encoders
        joblib.dump(self.scalers, os.path.join(self.model_dir, 'scalers.pkl'))
        joblib.dump(self.encoders, os.path.join(self.model_dir, 'encoders.pkl'))
        
        return results
    
    def predict_cost(self, features: Dict, model_name: str = 'best') -> Dict:
        """Predict cost using trained models"""
        
        if model_name == 'best':
            model_name = max(self.model_scores, key=self.model_scores.get)
        
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        # Load model if not in memory
        model_path = os.path.join(self.model_dir, f"{model_name}_model.pkl")
        if os.path.exists(model_path):
            model = joblib.load(model_path)
        else:
            model = self.models[model_name]
        
        # Prepare features
        feature_df = pd.DataFrame([features])
        feature_df = self.prepare_features(feature_df)
        
        # Select same features as training
        feature_columns = [col for col in feature_df.columns 
                          if col not in ['Origin', 'Destination', 'Date', 'Service Level', 'Mode of Transportation']]
        
        X = feature_df[feature_columns].fillna(0)
        
        # Scale features if needed
        if model_name in ['ridge', 'lasso', 'svr']:
            scaler_path = os.path.join(self.model_dir, 'scalers.pkl')
            if os.path.exists(scaler_path):
                scalers = joblib.load(scaler_path)
                X = scalers['main'].transform(X)
        
        # Make prediction
        prediction = model.predict(X)[0]
        
        return {
            'predicted_cost': prediction,
            'model_used': model_name,
            'confidence': self.model_scores.get(model_name, 0),
            'features_used': len(feature_columns)
        }
    
    def optimize_route(self, origin: str, destination: str, 
                      available_modes: List[str], 
                      available_services: List[str]) -> Dict:
        """Route optimization using ML predictions"""
        
        # Generate all possible combinations
        combinations = []
        for mode in available_modes:
            for service in available_services:
                combinations.append({
                    'Origin': origin,
                    'Destination': destination,
                    'Mode of Transportation': mode,
                    'Service Level': service,
                    'Distance btw': np.random.randint(500, 5000)  # Mock distance
                })
        
        # Predict costs for all combinations
        predictions = []
        for combo in combinations:
            pred = self.predict_cost(combo)
            combo['predicted_cost'] = pred['predicted_cost']
            combo['confidence'] = pred['confidence']
            predictions.append(combo)
        
        # Sort by cost and confidence
        predictions.sort(key=lambda x: (x['predicted_cost'], -x['confidence']))
        
        return {
            'best_option': predictions[0],
            'all_options': predictions,
            'cost_savings': predictions[-1]['predicted_cost'] - predictions[0]['predicted_cost'],
            'recommendations': predictions[:3]
        }
    
    def get_feature_importance(self, model_name: str = 'random_forest') -> Dict:
        """Get feature importance for model interpretability"""
        if model_name in self.feature_importance:
            return dict(sorted(
                self.feature_importance[model_name].items(),
                key=lambda x: x[1], reverse=True
            ))
        return {}
    
    def get_model_performance(self) -> Dict:
        """Get performance metrics for all models"""
        return self.model_scores
    
    def load_trained_models(self):
        """Load pre-trained models from disk"""
        for name in self.models.keys():
            model_path = os.path.join(self.model_dir, f"{name}_model.pkl")
            if os.path.exists(model_path):
                self.models[name] = joblib.load(model_path)
        
        # Load scalers and encoders
        scaler_path = os.path.join(self.model_dir, 'scalers.pkl')
        encoder_path = os.path.join(self.model_dir, 'encoders.pkl')
        
        if os.path.exists(scaler_path):
            self.scalers = joblib.load(scaler_path)
        if os.path.exists(encoder_path):
            self.encoders = joblib.load(encoder_path)

def main():
    """Example usage of the Advanced Cost Predictor"""
    print("Advanced Machine Learning Cost Predictor")
    print("=" * 50)
    
    # This would typically load real data
    print("ML module loaded successfully!")
    print("Use AdvancedCostPredictor class for cost prediction and optimization.")

if __name__ == "__main__":
    main()

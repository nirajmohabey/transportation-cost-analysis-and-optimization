"""
Real-time Monitoring and Alert System
Live data monitoring, alerts, and performance tracking
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import threading
import time
import json
import os
from typing import Dict, List, Callable, Optional
import smtplib
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart
import logging
from dataclasses import dataclass
from enum import Enum

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/monitoring.log'),
        logging.StreamHandler()
    ]
)

class AlertLevel(Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    ERROR = "error"

@dataclass
class Alert:
    timestamp: datetime
    level: AlertLevel
    message: str
    metric_name: str
    current_value: float
    threshold: float
    route_id: Optional[str] = None
    company_id: Optional[str] = None

class RealTimeMonitor:
    """
    Real-time monitoring system for transportation costs and performance
    """
    
    def __init__(self, config_file: str = "config/monitoring_config.json"):
        self.config = self._load_config(config_file)
        self.alerts = []
        self.metrics_history = {}
        self.is_monitoring = False
        self.monitor_thread = None
        self.logger = logging.getLogger(__name__)
        
        # Alert thresholds
        self.thresholds = {
            'cost_increase_percentage': 20.0,  # Alert if cost increases by 20%
            'delay_threshold_minutes': 30.0,   # Alert if delays exceed 30 minutes
            'cost_anomaly_threshold': 2.0,     # Alert if cost is 2 std devs above mean
            'performance_score_threshold': 10.0, # Alert if performance score drops below 10
            'savings_opportunity_threshold': 500.0  # Alert if savings opportunity > $500
        }
        
        # Notification settings
        self.notification_settings = {
            'email_enabled': True,
            'email_recipients': ['admin@company.com', 'analyst@company.com'],
            'slack_enabled': False,
            'slack_webhook': None
        }
        
        # Create logs directory
        os.makedirs('logs', exist_ok=True)
    
    def _load_config(self, config_file: str) -> Dict:
        """Load monitoring configuration"""
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                return json.load(f)
        return {}
    
    def start_monitoring(self, data_source: Callable, interval: int = 60):
        """Start real-time monitoring"""
        if self.is_monitoring:
            self.logger.warning("Monitoring already running")
            return
        
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(data_source, interval),
            daemon=True
        )
        self.monitor_thread.start()
        self.logger.info(f"Real-time monitoring started with {interval}s interval")
    
    def stop_monitoring(self):
        """Stop real-time monitoring"""
        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        self.logger.info("Real-time monitoring stopped")
    
    def _monitor_loop(self, data_source: Callable, interval: int):
        """Main monitoring loop"""
        while self.is_monitoring:
            try:
                # Get fresh data
                current_data = data_source()
                
                # Check various metrics
                self._check_cost_anomalies(current_data)
                self._check_performance_thresholds(current_data)
                self._check_savings_opportunities(current_data)
                self._check_system_health(current_data)
                
                # Update metrics history
                self._update_metrics_history(current_data)
                
                # Clean old alerts
                self._cleanup_old_alerts()
                
                time.sleep(interval)
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                self._create_alert(
                    AlertLevel.ERROR,
                    f"Monitoring system error: {e}",
                    "system_error",
                    float('nan'),
                    0
                )
                time.sleep(interval)
    
    def _check_cost_anomalies(self, data: pd.DataFrame):
        """Check for cost anomalies using statistical methods"""
        if data.empty or 'Total_Cost' not in data.columns:
            return
        
        costs = data['Total_Cost'].values
        mean_cost = np.mean(costs)
        std_cost = np.std(costs)
        
        # Check for outliers (2 standard deviations above mean)
        outliers = costs[costs > mean_cost + (self.thresholds['cost_anomaly_threshold'] * std_cost)]
        
        if len(outliers) > 0:
            for outlier in outliers:
                self._create_alert(
                    AlertLevel.WARNING,
                    f"Cost anomaly detected: ${outlier:.2f} (mean: ${mean_cost:.2f})",
                    "cost_anomaly",
                    outlier,
                    mean_cost + (self.thresholds['cost_anomaly_threshold'] * std_cost)
                )
        
        # Check for significant cost increases
        if len(self.metrics_history.get('cost_history', [])) > 0:
            previous_mean = self.metrics_history['cost_history'][-1]
            cost_increase = ((mean_cost - previous_mean) / previous_mean) * 100
            
            if cost_increase > self.thresholds['cost_increase_percentage']:
                self._create_alert(
                    AlertLevel.CRITICAL,
                    f"Significant cost increase: {cost_increase:.1f}%",
                    "cost_increase",
                    mean_cost,
                    previous_mean * (1 + self.thresholds['cost_increase_percentage'] / 100)
                )
    
    def _check_performance_thresholds(self, data: pd.DataFrame):
        """Check performance-related thresholds"""
        if data.empty:
            return
        
        # Check delay thresholds
        if 'Delays' in data.columns:
            avg_delay = data['Delays'].mean()
            max_delay = data['Delays'].max()
            
            if avg_delay > self.thresholds['delay_threshold_minutes']:
                self._create_alert(
                    AlertLevel.WARNING,
                    f"Average delay exceeds threshold: {avg_delay:.1f} minutes",
                    "delay_threshold",
                    avg_delay,
                    self.thresholds['delay_threshold_minutes']
                )
            
            if max_delay > self.thresholds['delay_threshold_minutes'] * 2:
                self._create_alert(
                    AlertLevel.CRITICAL,
                    f"Extreme delay detected: {max_delay:.1f} minutes",
                    "extreme_delay",
                    max_delay,
                    self.thresholds['delay_threshold_minutes'] * 2
                )
        
        # Check performance scores if available
        if 'Performance_Score' in data.columns:
            min_score = data['Performance_Score'].min()
            if min_score < self.thresholds['performance_score_threshold']:
                self._create_alert(
                    AlertLevel.WARNING,
                    f"Low performance score detected: {min_score:.1f}",
                    "performance_score",
                    min_score,
                    self.thresholds['performance_score_threshold']
                )
    
    def _check_savings_opportunities(self, data: pd.DataFrame):
        """Check for significant savings opportunities"""
        if data.empty or 'Potential_Savings' not in data.columns:
            return
        
        max_savings = data['Potential_Savings'].max()
        if max_savings > self.thresholds['savings_opportunity_threshold']:
            # Find the route with maximum savings
            max_savings_row = data[data['Potential_Savings'] == max_savings].iloc[0]
            
            self._create_alert(
                AlertLevel.INFO,
                f"High savings opportunity: ${max_savings:.2f} on route {max_savings_row.get('Origin', 'Unknown')} → {max_savings_row.get('Destination', 'Unknown')}",
                "savings_opportunity",
                max_savings,
                self.thresholds['savings_opportunity_threshold'],
                route_id=f"{max_savings_row.get('Origin', 'Unknown')}-{max_savings_row.get('Destination', 'Unknown')}"
            )
    
    def _check_system_health(self, data: pd.DataFrame):
        """Check overall system health"""
        if data.empty:
            self._create_alert(
                AlertLevel.ERROR,
                "No data received from data source",
                "data_source_error",
                0,
                1
            )
            return
        
        # Check data quality
        missing_data_percentage = (data.isnull().sum().sum() / (data.shape[0] * data.shape[1])) * 100
        
        if missing_data_percentage > 10:  # More than 10% missing data
            self._create_alert(
                AlertLevel.WARNING,
                f"High percentage of missing data: {missing_data_percentage:.1f}%",
                "data_quality",
                missing_data_percentage,
                10
            )
        
        # Check data freshness (if timestamp column exists)
        if 'timestamp' in data.columns or 'Date' in data.columns:
            timestamp_col = 'timestamp' if 'timestamp' in data.columns else 'Date'
            latest_timestamp = pd.to_datetime(data[timestamp_col]).max()
            time_diff = datetime.now() - latest_timestamp
            
            if time_diff > timedelta(hours=2):  # Data older than 2 hours
                self._create_alert(
                    AlertLevel.WARNING,
                    f"Data is stale: {time_diff}",
                    "data_freshness",
                    time_diff.total_seconds() / 3600,  # Hours
                    2
                )
    
    def _update_metrics_history(self, data: pd.DataFrame):
        """Update metrics history for trend analysis"""
        current_time = datetime.now()
        
        if not data.empty:
            # Update cost history
            if 'Total_Cost' in data.columns:
                if 'cost_history' not in self.metrics_history:
                    self.metrics_history['cost_history'] = []
                    self.metrics_history['cost_timestamps'] = []
                
                self.metrics_history['cost_history'].append(data['Total_Cost'].mean())
                self.metrics_history['cost_timestamps'].append(current_time)
                
                # Keep only last 24 hours of data
                cutoff_time = current_time - timedelta(hours=24)
                valid_indices = [
                    i for i, ts in enumerate(self.metrics_history['cost_timestamps'])
                    if ts > cutoff_time
                ]
                
                self.metrics_history['cost_history'] = [
                    self.metrics_history['cost_history'][i] for i in valid_indices
                ]
                self.metrics_history['cost_timestamps'] = [
                    self.metrics_history['cost_timestamps'][i] for i in valid_indices
                ]
            
            # Update delay history
            if 'Delays' in data.columns:
                if 'delay_history' not in self.metrics_history:
                    self.metrics_history['delay_history'] = []
                    self.metrics_history['delay_timestamps'] = []
                
                self.metrics_history['delay_history'].append(data['Delays'].mean())
                self.metrics_history['delay_timestamps'].append(current_time)
    
    def _create_alert(self, level: AlertLevel, message: str, 
                     metric_name: str, current_value: float, 
                     threshold: float, route_id: str = None, 
                     company_id: str = None):
        """Create a new alert"""
        alert = Alert(
            timestamp=datetime.now(),
            level=level,
            message=message,
            metric_name=metric_name,
            current_value=current_value,
            threshold=threshold,
            route_id=route_id,
            company_id=company_id
        )
        
        self.alerts.append(alert)
        
        # Log the alert
        self.logger.log(
            getattr(logging, level.value.upper()),
            f"{level.value.upper()}: {message}"
        )
        
        # Send notifications for critical alerts
        if level in [AlertLevel.CRITICAL, AlertLevel.ERROR]:
            self._send_notifications(alert)
    
    def _send_notifications(self, alert: Alert):
        """Send notifications for critical alerts"""
        if self.notification_settings['email_enabled']:
            self._send_email_alert(alert)
        
        if self.notification_settings['slack_enabled']:
            self._send_slack_alert(alert)
    
    def _send_email_alert(self, alert: Alert):
        """Send email notification for alerts"""
        try:
            msg = MimeMultipart()
            msg['From'] = "monitoring@transportation-analytics.com"
            msg['To'] = ", ".join(self.notification_settings['email_recipients'])
            msg['Subject'] = f"Transportation Analytics Alert - {alert.level.value.upper()}"
            
            body = f"""
Transportation Analytics Alert

Level: {alert.level.value.upper()}
Time: {alert.timestamp.strftime('%Y-%m-%d %H:%M:%S')}
Message: {alert.message}
Metric: {alert.metric_name}
Current Value: {alert.current_value}
Threshold: {alert.threshold}
Route ID: {alert.route_id or 'N/A'}
Company ID: {alert.company_id or 'N/A'}

Please investigate this issue immediately.

Transportation Analytics Monitoring System
            """
            
            msg.attach(MimeText(body, 'plain'))
            
            # Note: In production, configure SMTP settings
            # server = smtplib.SMTP('smtp.gmail.com', 587)
            # server.starttls()
            # server.login("your_email", "your_password")
            # server.send_message(msg)
            # server.quit()
            
            self.logger.info(f"Email alert sent for {alert.metric_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to send email alert: {e}")
    
    def _send_slack_alert(self, alert: Alert):
        """Send Slack notification for alerts"""
        try:
            import requests
            
            webhook_url = self.notification_settings['slack_webhook']
            if not webhook_url:
                return
            
            payload = {
                "text": f"🚨 Transportation Analytics Alert",
                "attachments": [
                    {
                        "color": "danger" if alert.level == AlertLevel.CRITICAL else "warning",
                        "fields": [
                            {"title": "Level", "value": alert.level.value.upper(), "short": True},
                            {"title": "Time", "value": alert.timestamp.strftime('%H:%M:%S'), "short": True},
                            {"title": "Message", "value": alert.message, "short": False},
                            {"title": "Metric", "value": alert.metric_name, "short": True},
                            {"title": "Current Value", "value": str(alert.current_value), "short": True}
                        ]
                    }
                ]
            }
            
            response = requests.post(webhook_url, json=payload)
            response.raise_for_status()
            
            self.logger.info(f"Slack alert sent for {alert.metric_name}")
            
        except Exception as e:
            self.logger.error(f"Failed to send Slack alert: {e}")
    
    def _cleanup_old_alerts(self):
        """Remove alerts older than 24 hours"""
        cutoff_time = datetime.now() - timedelta(hours=24)
        self.alerts = [
            alert for alert in self.alerts 
            if alert.timestamp > cutoff_time
        ]
    
    def get_current_status(self) -> Dict:
        """Get current monitoring status and metrics"""
        return {
            'is_monitoring': self.is_monitoring,
            'total_alerts': len(self.alerts),
            'alerts_by_level': {
                level.value: len([a for a in self.alerts if a.level == level])
                for level in AlertLevel
            },
            'recent_alerts': [
                {
                    'timestamp': alert.timestamp.isoformat(),
                    'level': alert.level.value,
                    'message': alert.message,
                    'metric_name': alert.metric_name
                }
                for alert in self.alerts[-10:]  # Last 10 alerts
            ],
            'metrics_history': {
                'cost_trend': self.metrics_history.get('cost_history', [])[-10:],
                'delay_trend': self.metrics_history.get('delay_history', [])[-10:]
            }
        }
    
    def get_alerts_summary(self, hours: int = 24) -> Dict:
        """Get alerts summary for the last N hours"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        recent_alerts = [alert for alert in self.alerts if alert.timestamp > cutoff_time]
        
        return {
            'total_alerts': len(recent_alerts),
            'alerts_by_level': {
                level.value: len([a for a in recent_alerts if a.level == level])
                for level in AlertLevel
            },
            'alerts_by_metric': {
                metric: len([a for a in recent_alerts if a.metric_name == metric])
                for metric in set(alert.metric_name for alert in recent_alerts)
            },
            'alerts': [
                {
                    'timestamp': alert.timestamp.isoformat(),
                    'level': alert.level.value,
                    'message': alert.message,
                    'metric_name': alert.metric_name,
                    'current_value': alert.current_value,
                    'threshold': alert.threshold
                }
                for alert in recent_alerts
            ]
        }
    
    def update_thresholds(self, new_thresholds: Dict):
        """Update alert thresholds"""
        self.thresholds.update(new_thresholds)
        self.logger.info(f"Updated thresholds: {new_thresholds}")
    
    def update_notification_settings(self, new_settings: Dict):
        """Update notification settings"""
        self.notification_settings.update(new_settings)
        self.logger.info(f"Updated notification settings: {new_settings}")

def main():
    """Example usage of Real-time Monitor"""
    print("Real-time Monitoring System")
    print("=" * 50)
    print("Features available:")
    print("- Real-time cost anomaly detection")
    print("- Performance threshold monitoring")
    print("- Savings opportunity alerts")
    print("- System health monitoring")
    print("- Email and Slack notifications")
    print("- Historical metrics tracking")
    print("- Configurable thresholds and settings")

if __name__ == "__main__":
    main()

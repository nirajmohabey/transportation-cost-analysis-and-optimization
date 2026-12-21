"""
Security and Authentication Module
JWT tokens, password hashing, and role-based access control
"""

import jwt
import bcrypt
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Union
import os
import secrets
import json
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class UserRole(Enum):
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"
    API_USER = "api_user"

@dataclass
class User:
    user_id: str
    username: str
    email: str
    role: UserRole
    created_at: datetime
    last_login: Optional[datetime] = None
    is_active: bool = True

class SecurityManager:
    """
    Comprehensive security management system
    """
    
    def __init__(self, secret_key: str = None, token_expiry_hours: int = 24):
        self.secret_key = os.getenv('SECRET_KEY') if secret_key is None else secret_key
        if (not isinstance(self.secret_key, str) or len(self.secret_key) != 64
                or any(c not in '0123456789abcdefABCDEF' for c in self.secret_key)
                or len(set(self.secret_key.lower())) == 1):
            raise ValueError("Set SECRET_KEY to a new 32-byte random key encoded as 64 hex characters.")
        self.token_expiry_hours = token_expiry_hours
        self.users_db = {}
        self.sessions = {}
        
        # Load users from file if exists
        self._load_users()
    
    def _load_users(self):
        """Load users from persistent storage"""
        users_file = "config/users.json"
        if os.path.exists(users_file):
            try:
                with open(users_file, 'r') as f:
                    users_data = json.load(f)
                    for user_id, user_data in users_data.items():
                        self.users_db[user_id] = User(
                            user_id=user_data['user_id'],
                            username=user_data['username'],
                            email=user_data['email'],
                            role=UserRole(user_data['role']),
                            created_at=datetime.fromisoformat(user_data['created_at']),
                            last_login=datetime.fromisoformat(user_data['last_login']) if user_data.get('last_login') else None,
                            is_active=user_data.get('is_active', True)
                        )
                logger.info(f"Loaded {len(self.users_db)} users from storage")
            except Exception as e:
                logger.error(f"Error loading users: {e}")
    
    def _save_users(self):
        """Save users to persistent storage"""
        users_file = "config/users.json"
        os.makedirs(os.path.dirname(users_file), exist_ok=True)
        
        try:
            users_data = {}
            for user_id, user in self.users_db.items():
                users_data[user_id] = {
                    'user_id': user.user_id,
                    'username': user.username,
                    'email': user.email,
                    'role': user.role.value,
                    'created_at': user.created_at.isoformat(),
                    'last_login': user.last_login.isoformat() if user.last_login else None,
                    'is_active': user.is_active
                }
            
            with open(users_file, 'w') as f:
                json.dump(users_data, f, indent=2)
            logger.info("Users saved to storage")
        except Exception as e:
            logger.error(f"Error saving users: {e}")
    
    def hash_password(self, password: str) -> str:
        """Hash password using bcrypt"""
        salt = bcrypt.gensalt()
        hashed = bcrypt.hashpw(password.encode('utf-8'), salt)
        return hashed.decode('utf-8')
    
    def verify_password(self, password: str, hashed_password: str) -> bool:
        """Verify password against hash"""
        return bcrypt.checkpw(password.encode('utf-8'), hashed_password.encode('utf-8'))
    
    def create_user(self, username: str, email: str, password: str, role: UserRole) -> User:
        """Create a new user"""
        user_id = f"user_{len(self.users_db) + 1}"
        
        if username in [user.username for user in self.users_db.values()]:
            raise ValueError("Username already exists")
        
        if email in [user.email for user in self.users_db.values()]:
            raise ValueError("Email already exists")
        
        hashed_password = self.hash_password(password)
        
        user = User(
            user_id=user_id,
            username=username,
            email=email,
            role=role,
            created_at=datetime.now()
        )
        
        self.users_db[user_id] = user
        
        # Save password hash separately (in production, use proper database)
        self._save_password_hash(user_id, hashed_password)
        
        self._save_users()
        logger.info(f"Created user: {username} with role: {role.value}")
        
        return user
    
    def _save_password_hash(self, user_id: str, hashed_password: str):
        """Save password hash (in production, use secure database)"""
        passwords_file = "config/passwords.json"
        os.makedirs(os.path.dirname(passwords_file), exist_ok=True)
        
        try:
            passwords = {}
            if os.path.exists(passwords_file):
                with open(passwords_file, 'r') as f:
                    passwords = json.load(f)
            
            passwords[user_id] = hashed_password
            
            with open(passwords_file, 'w') as f:
                json.dump(passwords, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving password: {e}")
    
    def _get_password_hash(self, user_id: str) -> Optional[str]:
        """Get password hash"""
        passwords_file = "config/passwords.json"
        if not os.path.exists(passwords_file):
            return None
        
        try:
            with open(passwords_file, 'r') as f:
                passwords = json.load(f)
            return passwords.get(user_id)
        except Exception as e:
            logger.error(f"Error loading password: {e}")
            return None
    
    def authenticate_user(self, username: str, password: str) -> Optional[User]:
        """Authenticate user with username and password"""
        user = None
        for u in self.users_db.values():
            if u.username == username:
                user = u
                break
        
        if not user or not user.is_active:
            return None
        
        password_hash = self._get_password_hash(user.user_id)
        if not password_hash or not self.verify_password(password, password_hash):
            return None
        
        # Update last login
        user.last_login = datetime.now()
        self._save_users()
        
        logger.info(f"User authenticated: {username}")
        return user
    
    def generate_token(self, user: User) -> str:
        """Generate JWT token for user"""
        now = datetime.now(timezone.utc)
        payload = {
            'jti': secrets.token_urlsafe(32),
            'user_id': user.user_id,
            'username': user.username,
            'role': user.role.value,
            'exp': now + timedelta(hours=self.token_expiry_hours),
            'iat': now
        }
        
        token = jwt.encode(payload, self.secret_key, algorithm='HS256')
        
        # Store session
        self.sessions[user.user_id] = {
            'jti': payload['jti'],
            'user': user,
            'created_at': datetime.now()
        }
        
        logger.info(f"Token generated for user: {user.username}")
        return token
    
    def _current_user_id(self, token: str) -> Optional[str]:
        claims = jwt.decode(token, self.secret_key, algorithms=['HS256'],
                            options={'require': ['user_id', 'jti', 'iat', 'exp']})
        session = self.sessions.get(claims['user_id'])
        if session and secrets.compare_digest(session['jti'], claims['jti']):
            return claims['user_id']
        return None

    def verify_token(self, token: str) -> Optional[User]:
        """Verify JWT token and return user"""
        try:
            user_id = self._current_user_id(token)
            if user_id is None:
                return None
            
            # Check if user still exists and is active
            user = self.users_db.get(user_id)
            if not user or not user.is_active:
                # Clean up invalid session
                del self.sessions[user_id]
                return None
            
            return user
            
        except jwt.ExpiredSignatureError:
            logger.warning("Token expired")
            return None
        except jwt.InvalidTokenError:
            logger.warning("Invalid token")
            return None
        except Exception as e:
            logger.error(f"Token verification error: {e}")
            return None
    
    def revoke_token(self, token: str) -> bool:
        """Revoke a token"""
        try:
            user_id = self._current_user_id(token)
            if user_id is not None:
                del self.sessions[user_id]
                logger.info(f"Token revoked for user: {user_id}")
                return True
            return False
            
        except Exception as e:
            logger.error(f"Token revocation error: {e}")
            return False
    
    def check_permission(self, user: User, required_role: UserRole) -> bool:
        """Check if user has required permission level"""
        role_hierarchy = {
            UserRole.VIEWER: 1,
            UserRole.API_USER: 2,
            UserRole.ANALYST: 3,
            UserRole.ADMIN: 4
        }
        
        user_level = role_hierarchy.get(user.role, 0)
        required_level = role_hierarchy.get(required_role, 0)
        
        return user_level >= required_level
    
    def get_user_by_id(self, user_id: str) -> Optional[User]:
        """Get user by ID"""
        return self.users_db.get(user_id)
    
    def get_user_by_username(self, username: str) -> Optional[User]:
        """Get user by username"""
        for user in self.users_db.values():
            if user.username == username:
                return user
        return None
    
    def update_user_role(self, user_id: str, new_role: UserRole) -> bool:
        """Update user role"""
        user = self.users_db.get(user_id)
        if user:
            user.role = new_role
            self._save_users()
            logger.info(f"Updated role for user {user.username} to {new_role.value}")
            return True
        return False
    
    def deactivate_user(self, user_id: str) -> bool:
        """Deactivate user account"""
        user = self.users_db.get(user_id)
        if user:
            user.is_active = False
            self._save_users()
            
            # Revoke all sessions for this user
            if user_id in self.sessions:
                del self.sessions[user_id]
            
            logger.info(f"Deactivated user: {user.username}")
            return True
        return False
    
    def activate_user(self, user_id: str) -> bool:
        """Activate user account"""
        user = self.users_db.get(user_id)
        if user:
            user.is_active = True
            self._save_users()
            logger.info(f"Activated user: {user.username}")
            return True
        return False
    
    def get_all_users(self) -> List[User]:
        """Get all users (admin only)"""
        return list(self.users_db.values())
    
    def cleanup_expired_sessions(self):
        """Clean up expired sessions"""
        current_time = datetime.now()
        expired_sessions = []
        
        for user_id, session in self.sessions.items():
            if current_time - session['created_at'] > timedelta(hours=self.token_expiry_hours):
                expired_sessions.append(user_id)
        
        for user_id in expired_sessions:
            del self.sessions[user_id]
        
        if expired_sessions:
            logger.info(f"Cleaned up {len(expired_sessions)} expired sessions")
    
    def get_session_stats(self) -> Dict:
        """Get session statistics"""
        return {
            'total_users': len(self.users_db),
            'active_sessions': len(self.sessions),
            'active_users': len([u for u in self.users_db.values() if u.is_active]),
            'roles_distribution': {
                role.value: len([u for u in self.users_db.values() if u.role == role])
                for role in UserRole
            }
        }

# Role-based access control decorator
def require_role(required_role: UserRole):
    """Decorator for role-based access control"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            # In a real FastAPI app, you'd get the current user from the request
            # This is a simplified version
            return func(*args, **kwargs)
        return wrapper
    return decorator

# API Key management
class APIKeyManager:
    """API Key management system"""
    
    def __init__(self):
        self.api_keys = {}
        self.load_api_keys()
    
    def load_api_keys(self):
        """Load API keys from storage"""
        keys_file = "config/api_keys.json"
        if os.path.exists(keys_file):
            try:
                with open(keys_file, 'r') as f:
                    self.api_keys = json.load(f)
            except Exception as e:
                logger.error(f"Error loading API keys: {e}")
    
    def save_api_keys(self):
        """Save API keys to storage"""
        keys_file = "config/api_keys.json"
        os.makedirs(os.path.dirname(keys_file), exist_ok=True)
        
        try:
            with open(keys_file, 'w') as f:
                json.dump(self.api_keys, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving API keys: {e}")
    
    def generate_api_key(self, user_id: str, permissions: List[str] = None) -> str:
        """Generate new API key"""
        import secrets
        api_key = f"ta_{secrets.token_urlsafe(32)}"  # ta = transportation analytics
        
        self.api_keys[api_key] = {
            'user_id': user_id,
            'created_at': datetime.now().isoformat(),
            'permissions': permissions or ['read'],
            'is_active': True
        }
        
        self.save_api_keys()
        logger.info(f"Generated API key for user: {user_id}")
        return api_key
    
    def verify_api_key(self, api_key: str) -> Optional[Dict]:
        """Verify API key"""
        key_data = self.api_keys.get(api_key)
        if key_data and key_data['is_active']:
            return key_data
        return None
    
    def revoke_api_key(self, api_key: str) -> bool:
        """Revoke API key"""
        if api_key in self.api_keys:
            self.api_keys[api_key]['is_active'] = False
            self.save_api_keys()
            logger.info(f"Revoked API key: {api_key[:10]}...")
            return True
        return False

def main():
    """Example usage of Security Manager"""
    print("Security and Authentication Module")
    print("=" * 50)
    
    # Initialize security manager
    security = SecurityManager()
    
    # Create demo users
    try:
        admin_user = security.create_user(
            username="admin",
            email="admin@company.com",
            password="admin123",
            role=UserRole.ADMIN
        )
        print(f"Created admin user: {admin_user.username}")
        
        analyst_user = security.create_user(
            username="analyst",
            email="analyst@company.com",
            password="analyst123",
            role=UserRole.ANALYST
        )
        print(f"Created analyst user: {analyst_user.username}")
        
        viewer_user = security.create_user(
            username="viewer",
            email="viewer@company.com",
            password="viewer123",
            role=UserRole.VIEWER
        )
        print(f"Created viewer user: {viewer_user.username}")
        
        # Test authentication
        authenticated_user = security.authenticate_user("admin", "admin123")
        if authenticated_user:
            token = security.generate_token(authenticated_user)
            print(f"Generated token for {authenticated_user.username}")
            
            # Test token verification
            verified_user = security.verify_token(token)
            if verified_user:
                print(f"Token verified for user: {verified_user.username}")
        
        # API Key management
        api_manager = APIKeyManager()
        api_key = api_manager.generate_api_key(admin_user.user_id, ['read', 'write'])
        print(f"Generated API key: {api_key[:20]}...")
        
        # Session stats
        stats = security.get_session_stats()
        print(f"Session stats: {stats}")
        
    except Exception as e:
        print(f"Error in demo: {e}")
    
    print("\nFeatures available:")
    print("- User authentication and authorization")
    print("- JWT token management")
    print("- Role-based access control")
    print("- API key management")
    print("- Password hashing and verification")
    print("- Session management")

if __name__ == "__main__":
    main()

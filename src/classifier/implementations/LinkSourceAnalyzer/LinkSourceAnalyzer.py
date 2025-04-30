import re
import urllib.parse
import os
from typing import Any, Dict, List, Self
from collections import Counter

import numpy as np
from numpy import float64, int_
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

from src.classifier.base import AbstractClassifier
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log

class LinkSourceAnalyzer(AbstractClassifier):
    """
    A classifier that analyzes URLs in emails to detect spam.
    Extracts URLs, analyzes their domains, and creates features
    based on URL characteristics.
    """
    
    def __init__(self, random_state=99, n_estimators=100, max_depth=10) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.url_regex = re.compile(r'https?://[^\s<>"\']+')
        self.suspicious_tlds = ['.xyz', '.info', '.top', '.club', '.biz', '.ru', '.cn', '.tk', '.buzz', '.cf']
        self.shorteners = ['bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'is.gd', 'ow.ly', 'buff.ly']
        self.feature_keys = None
    
    def fit(self, X, y=None) -> Self:
        """
        Override the default fit method to bypass check_X_y validation.
        This allows handling non-array inputs like raw email strings.
        
        Args:
            X: Input features (not used as we load data directly from DB)
            y: Input labels (not used as we load labels from DB)
            
        Returns:
            Self: Trained instance of this classifier
        """
        # Make sure to only initialize once if fit is called multiple times
        if getattr(self, "_initialized", False) is False:
            self._fit_universal_init()
            self._fit_init()
            self._initialized = True
        
        # Call _fit_train directly, bypassing check_X_y validation
        return self._fit_train(X, y)
    
    def predict(self, X) -> NDArray[int_]:
        """
        Override predict to handle string inputs directly, avoiding reshape errors.
        """
        # If input is a list of strings (raw emails), process them directly
        if isinstance(X, list) and len(X) > 0 and isinstance(X[0], str):
            feature_vectors = self._process_emails_for_features(X, is_training=False)
            return self.model_.predict(feature_vectors)
        # If input is a single string (raw email), wrap it in a list first
        elif isinstance(X, str):
            feature_vectors = self._process_emails_for_features([X], is_training=False)
            return self.model_.predict(feature_vectors)
        # Otherwise, delegate to parent class implementation
        return super().predict(X)
    
    def predict_proba(self, X) -> NDArray[float64]:
        """
        Override predict_proba to handle string inputs directly, avoiding reshape errors.
        """
        # If input is a list of strings (raw emails), process them directly
        if isinstance(X, list) and len(X) > 0 and isinstance(X[0], str):
            feature_vectors = self._process_emails_for_features(X, is_training=False)
            return self.model_.predict_proba(feature_vectors)
        # If input is a single string (raw email), wrap it in a list first
        elif isinstance(X, str):
            feature_vectors = self._process_emails_for_features([X], is_training=False)
            return self.model_.predict_proba(feature_vectors)
        # Otherwise, delegate to parent class implementation
        return super().predict_proba(X)
    
    def _predict(self, X: NDArray[Any]) -> NDArray[int_]:
        # If input is SBERT vectors, we need to transform them to URL features
        if hasattr(self, 'feature_keys') and X.shape[1] != len(self.feature_keys):
            # X contains raw email texts in SBERT embedding format
            # We need to extract features from the texts
            db = EmbeddingsDatabaseConnection()
            emails, _ = db.get_strings_labels_in_range(lower_bound=1, upper_bound=X.shape[0])
            feature_vectors = self._process_emails_for_features(emails, is_training=False)
            return self.model_.predict(feature_vectors)
        return self.model_.predict(X)
        
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        # If input is SBERT vectors, we need to transform them to URL features
        if hasattr(self, 'feature_keys') and X.shape[1] != len(self.feature_keys):
            # X contains raw email texts in SBERT embedding format
            # We need to extract features from the texts
            db = EmbeddingsDatabaseConnection()
            emails, _ = db.get_strings_labels_in_range(lower_bound=1, upper_bound=X.shape[0])
            feature_vectors = self._process_emails_for_features(emails, is_training=False)
            return self.model_.predict_proba(feature_vectors)
        return self.model_.predict_proba(X)
    
    def _fit_init(self) -> None:
        # Initialize model
        self.model_ = RandomForestClassifier(
            random_state=self.random_state,
            n_estimators=self.n_estimators,
            max_depth=self.max_depth
        )
        
    def _set_params(self: Any, **params) -> Any:
        # Set model parameters
        if getattr(self, "model_", None) is not None:
            self.model_.set_params(**params)
        return self
    
    def _fit_train(self, X, y) -> Self:
        # Load raw email data
        db = EmbeddingsDatabaseConnection()
        raw_emails, labels = db.get_all_strings_labels()
        
        # Extract features from raw emails
        feature_vectors = self._process_emails_for_features(raw_emails, is_training=True)
        
        # Train model using the feature vectors
        self.model_.fit(feature_vectors, labels)
        
        Log().info(f"Trained LinkSourceAnalyzer with {len(feature_vectors)} samples and {len(self.feature_keys)} features", self)
        
        return self
    
    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        # Handle the case when X is a list of raw email strings
        if isinstance(X, list) and isinstance(X[0], str):
            feature_vectors = self._process_emails_for_features(X, is_training=False)
            return float(self.model_.score(feature_vectors, y))
        # Handle the case when X is a NumPy array but with different dimensions than our feature vectors
        elif hasattr(self, 'feature_keys') and isinstance(X, np.ndarray) and X.shape[1] != len(self.feature_keys):
            db = EmbeddingsDatabaseConnection()
            emails, _ = db.get_strings_labels_in_range(lower_bound=1, upper_bound=X.shape[0])
            feature_vectors = self._process_emails_for_features(emails, is_training=False)
            return float(self.model_.score(feature_vectors, y))
        # Default case: X is already in the correct format
        return float(self.model_.score(X, y))
    
    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None
    
    def extract_urls(self, text: str) -> List[str]:
        """Extract URLs from text using regex."""
        try:
            return self.url_regex.findall(text)
        except Exception as e:
            Log().warning(f"Error extracting URLs: {e}")
            return []
    
    def extract_domain(self, url: str) -> str:
        """Extract domain from URL."""
        try:
            # Skip IPv6 URLs
            if "[" in url:  # likely an IPv6 literal
                raise ValueError("IPv6 URLs not supported")
                
            parsed = urllib.parse.urlparse(url)
            domain = parsed.netloc.split(':')[0]  # Remove port if present
            if domain.startswith('www.'):
                domain = domain[4:]
            return domain.lower()
        except Exception as e:
            Log().warning(f"Error extracting domain: {e}")
            return ""
    
    def get_tld(self, domain: str) -> str:
        """Get top-level domain."""
        try:
            parts = domain.split('.')
            if len(parts) >= 2:
                return f".{parts[-1]}"
            return ""
        except Exception as e:
            Log().warning(f"Error extracting TLD: {e}")
            return ""
    
    def extract_features(self, email_text: str) -> Dict[str, float]:
        """Extract features from email text."""
        features = {}
        
        # Extract URLs
        urls = self.extract_urls(email_text)
        
        # Count URLs
        features['url_count'] = len(urls)
        
        # Initialize other features
        features['has_suspicious_tld'] = 0
        features['has_url_shortener'] = 0
        features['unique_domains_count'] = 0
        features['ip_in_url'] = 0
        features['long_url_count'] = 0
        features['param_count'] = 0
        features['fragment_count'] = 0
        
        if not urls:
            return features
            
        # Extract domains
        domains = []
        tlds = []
        
        for url in urls:
            try:
                # Check URL length
                if len(url) > 100:
                    features['long_url_count'] += 1
                    
                # Check for parameters
                if '?' in url:
                    features['param_count'] += 1
                    
                # Check for fragments
                if '#' in url:
                    features['fragment_count'] += 1
                
                # Get domain
                domain = self.extract_domain(url)
                if domain:
                    domains.append(domain)
                    
                    # Check for IP address in domain
                    if re.match(r'\d+\.\d+\.\d+\.\d+', domain):
                        features['ip_in_url'] = 1
                    
                    # Check for URL shorteners
                    if any(shortener in domain for shortener in self.shorteners):
                        features['has_url_shortener'] = 1
                    
                    # Get TLD
                    tld = self.get_tld(domain)
                    if tld:
                        tlds.append(tld)
                        
                        # Check for suspicious TLDs
                        if tld in self.suspicious_tlds:
                            features['has_suspicious_tld'] = 1
            except Exception as e:
                Log().warning(f"Error processing URL {url}: {e}")
                continue
        
        # Count unique domains
        features['unique_domains_count'] = len(set(domains))
        
        # TLD distribution
        tld_counter = Counter(tlds)
        for tld, count in tld_counter.items():
            feature_name = f'tld_{tld.replace(".", "")}'
            features[feature_name] = count
        
        return features
    
    def _process_emails_for_features(self, emails: List[str], is_training: bool = False) -> NDArray[Any]:
        """Process all emails and extract features."""
        all_features = []
        
        # First pass: extract features from all emails
        Log().info(f"Processing {len(emails)} emails for feature extraction", self)
        for email in emails:
            features = self.extract_features(email)
            all_features.append(features)
        
        # Only generate feature keys during training
        if is_training:
            all_feature_keys = set()
            # Gather all possible feature keys
            for features in all_features:
                all_feature_keys.update(features.keys())
            
            # Fix the order of feature keys
            self.feature_keys = sorted(list(all_feature_keys))
            Log().info(f"Extracted {len(self.feature_keys)} features during training", self)
        else:
            # Make sure we have feature keys defined
            if not self.feature_keys:
                Log().error("No feature keys defined. Model must be trained first.", self)
                raise ValueError("Model must be trained before inference. No feature keys defined.")
            Log().info(f"Using {len(self.feature_keys)} pre-defined features for inference", self)
        
        # Create vectors with consistent features
        feature_vectors = []
        for features in all_features:
            feature_vector = [features.get(key, 0) for key in self.feature_keys]
            feature_vectors.append(feature_vector)
        
        return np.array(feature_vectors)
    
    def _get_state_hook(self, state) -> None:
        """Remove non-pickleable objects from state."""
        if 'raw_emails' in state:
            del state['raw_emails']
        if 'url_regex' in state:
            # Regex patterns aren't pickleable
            del state['url_regex']
    
    def _set_state_hook(self, state) -> None:
        """Restore non-pickleable objects after loading."""
        self.url_regex = re.compile(r'https?://[^\s<>"\']+')
        

if __name__ == "__main__":
    # Import here to avoid circular import issues
    from src.classifier.trainer.pipeline import TextTrainerPipeline
    
    # Create classifier instance
    classifier = LinkSourceAnalyzer(random_state=99)
    
    # Train using the TextTrainerPipeline without optimization
    # This will properly load the text data and automatically save the model
    TextTrainerPipeline(classifier=classifier).train()
    
    # Print simple summary
    print(f"Training complete! Created a LinkSourceAnalyzer with {len(classifier.feature_keys)} URL-based features.") 
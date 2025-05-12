import re
import email
from email.parser import HeaderParser
from email import policy
from typing import Any, Dict, List, Self, Optional, Tuple
from collections import Counter
import datetime

import numpy as np
from numpy import float64, int_
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from src.classifier.base import AbstractClassifier
from src.database.embeddings_db_connection import EmbeddingsDatabaseConnection
from src.util.debug import Log

class EmailHeaderAnalyzer(AbstractClassifier):
    """
    A classifier that analyzes email headers to detect spam.
    Extracts features from email headers like sender domain, auth results,
    received paths, timing, etc.
    """
    
    def __init__(self, random_state=42, n_estimators=100, max_depth=10, 
                 min_samples_split=2, class_weight='balanced', threshold=0.5) -> None:
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.class_weight = class_weight
        self.threshold = threshold
        
        # Common spam-related keywords in headers
        self.suspicious_header_keywords = [
            'viagra', 'cialis', 'medicine', 'pharmacy', 'pills', 
            'meds', 'loan', 'debt', 'mortgage', 'credit', 'free', 
            'weight', 'diet', 'slim', 'casino', 'poker', 'gambling',
            'winner', 'buy', 'cheap', 'discount', 'price', 'offer', 
            'sale', 'promo', 'click', 'subscribe'
        ]
        
        # Suspicious domains often used in spam
        self.suspicious_domains = [
            'example.com', 'test.com', 'domain.com', '126.com', '163.com',
            'yeah.net', 'qq.com', 'sohu.com', 'btamail.net.cn', 'sina.com'
        ]
        
        # Common header fields we want to extract features from
        self.important_headers = [
            'From', 'Return-Path', 'Reply-To', 'Sender', 'X-Sender',
            'Received', 'X-Mailer', 'X-Originating-IP', 'User-Agent',
            'X-Spam-Status', 'X-Spam-Score', 'Authentication-Results',
            'DKIM-Signature', 'SPF', 'Date', 'Subject'
        ]
        
        self.feature_keys = None
        self.header_parser = HeaderParser()
        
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
        Uses the threshold parameter to adjust decision boundary.
        """
        # If input is a list of strings (raw emails), process them directly
        if isinstance(X, list) and len(X) > 0 and isinstance(X[0], str):
            feature_vectors = self._process_emails_for_features(X, is_training=False)
            probs = self.model_.predict_proba(feature_vectors)[:, 1]
            return (probs >= self.threshold).astype(int)
        # If input is a single string (raw email), wrap it in a list first
        elif isinstance(X, str):
            feature_vectors = self._process_emails_for_features([X], is_training=False)
            probs = self.model_.predict_proba(feature_vectors)[:, 1]
            return (probs >= self.threshold).astype(int)
        # Otherwise, use probabilities with threshold
        probs = self.model_.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)
    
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
        # If input is SBERT vectors, we need to transform them to header features
        if hasattr(self, 'feature_keys') and X.shape[1] != len(self.feature_keys):
            # X contains raw email texts in SBERT embedding format
            # We need to extract features from the texts
            db = EmbeddingsDatabaseConnection()
            emails, _ = db.get_strings_labels_in_range(lower_bound=1, upper_bound=X.shape[0])
            feature_vectors = self._process_emails_for_features(emails, is_training=False)
            probs = self.model_.predict_proba(feature_vectors)[:, 1]
            return (probs >= self.threshold).astype(int)
        probs = self.model_.predict_proba(X)[:, 1]
        return (probs >= self.threshold).astype(int)
        
    def _predict_proba(self, X: NDArray[Any]) -> NDArray[float64]:
        # If input is SBERT vectors, we need to transform them to header features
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
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            class_weight=self.class_weight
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
        
        Log().info(f"Trained EmailHeaderAnalyzer with {len(feature_vectors)} samples and {len(self.feature_keys)} features", self)
        
        return self
    
    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        # Handle the case when X is a list of raw email strings
        if isinstance(X, list) and isinstance(X[0], str):
            feature_vectors = self._process_emails_for_features(X, is_training=False)
            y_pred = (self.model_.predict_proba(feature_vectors)[:, 1] >= self.threshold).astype(int)
            return float(accuracy_score(y, y_pred))
        # Handle the case when X is a NumPy array but with different dimensions than our feature vectors
        elif hasattr(self, 'feature_keys') and isinstance(X, np.ndarray) and X.shape[1] != len(self.feature_keys):
            db = EmbeddingsDatabaseConnection()
            emails, _ = db.get_strings_labels_in_range(lower_bound=1, upper_bound=X.shape[0])
            feature_vectors = self._process_emails_for_features(emails, is_training=False)
            y_pred = (self.model_.predict_proba(feature_vectors)[:, 1] >= self.threshold).astype(int)
            return float(accuracy_score(y, y_pred))
        # Default case: X is already in the correct format
        y_pred = (self.model_.predict_proba(X)[:, 1] >= self.threshold).astype(int)
        return float(accuracy_score(y, y_pred))
    
    def _optimizer(self, hyperparameters: dict[str, Any]) -> float | None:
        return None
    
    def _parse_email_headers(self, email_text: str) -> Dict[str, Any]:
        """Parse email headers from raw email text."""
        try:
            # Find where headers end (blank line separates headers from body)
            header_end = email_text.find("\n\n")
            if header_end == -1:
                header_end = email_text.find("\r\n\r\n")
                if header_end == -1:
                    # If we can't find header/body separator, use the first 50 lines max
                    lines = email_text.splitlines()[:50]
                    headers_text = "\n".join(lines)
                else:
                    headers_text = email_text[:header_end]
            else:
                headers_text = email_text[:header_end]
            
            # Parse headers
            headers = self.header_parser.parsestr(headers_text)
            return headers
        except Exception as e:
            Log().warning(f"Error parsing email headers: {e}")
            return {}
    
    def _extract_domain_from_address(self, address: str) -> str:
        """Extract domain from email address."""
        try:
            if not address:
                return ""
            
            # Handle cases like "Name <email@domain.com>"
            if "<" in address and ">" in address:
                start = address.find("<") + 1
                end = address.find(">", start)
                if start > 0 and end > start:
                    address = address[start:end]
            
            # Extract domain from email address
            at_pos = address.rfind("@")
            if at_pos > 0:
                domain = address[at_pos + 1:].lower().strip()
                return domain
            
            return ""
        except Exception as e:
            Log().warning(f"Error extracting domain from address: {e}")
            return ""
    
    def _count_received_headers(self, headers: Dict[str, Any]) -> int:
        """Count how many Received headers are present."""
        try:
            received = headers.get_all("Received", [])
            return len(received)
        except Exception as e:
            Log().warning(f"Error counting Received headers: {e}")
            return 0
    
    def _parse_date(self, headers: Dict[str, Any]) -> Optional[datetime.datetime]:
        """Parse Date header to datetime object."""
        try:
            date_str = headers.get("Date", "")
            if not date_str:
                return None
            
            # Convert email date to datetime
            date_tuple = email.utils.parsedate_tz(date_str)
            if date_tuple:
                timestamp = email.utils.mktime_tz(date_tuple)
                return datetime.datetime.fromtimestamp(timestamp)
            
            return None
        except Exception as e:
            Log().warning(f"Error parsing date: {e}")
            return None
    
    def _check_weekend_night_time(self, date: Optional[datetime.datetime]) -> Tuple[bool, bool]:
        """Check if email was sent on weekend or at night time."""
        try:
            if date is None:
                return False, False
            
            # Check if weekend (5 = Saturday, 6 = Sunday)
            is_weekend = date.weekday() >= 5
            
            # Check if night time (between 10 PM and 6 AM)
            is_night = date.hour < 6 or date.hour >= 22
            
            return is_weekend, is_night
        except Exception as e:
            Log().warning(f"Error checking weekend/night time: {e}")
            return False, False
    
    def _check_auth_results(self, headers: Dict[str, Any]) -> Dict[str, int]:
        """Check authentication results (SPF, DKIM, DMARC)."""
        try:
            auth_headers = {
                "auth_spf_pass": 0,
                "auth_dkim_pass": 0,
                "auth_dmarc_pass": 0
            }
            
            # Check Authentication-Results header
            auth_results = headers.get("Authentication-Results", "")
            
            # Check SPF
            if "spf=pass" in auth_results.lower():
                auth_headers["auth_spf_pass"] = 1
            
            # Check DKIM
            if "dkim=pass" in auth_results.lower():
                auth_headers["auth_dkim_pass"] = 1
            
            # Check DMARC
            if "dmarc=pass" in auth_results.lower():
                auth_headers["auth_dmarc_pass"] = 1
            
            return auth_headers
        except Exception as e:
            Log().warning(f"Error checking auth results: {e}")
            return {"auth_spf_pass": 0, "auth_dkim_pass": 0, "auth_dmarc_pass": 0}
    
    def _check_header_mismatch(self, headers: Dict[str, Any]) -> int:
        """Check if From and Return-Path domains match."""
        try:
            from_domain = self._extract_domain_from_address(headers.get("From", ""))
            return_path_domain = self._extract_domain_from_address(headers.get("Return-Path", ""))
            reply_to_domain = self._extract_domain_from_address(headers.get("Reply-To", ""))
            
            # Check if domains match
            if from_domain and return_path_domain and from_domain != return_path_domain:
                return 1
            
            # Check if From and Reply-To mismatch
            if from_domain and reply_to_domain and from_domain != reply_to_domain:
                return 1
            
            return 0
        except Exception as e:
            Log().warning(f"Error checking header mismatch: {e}")
            return 0
    
    def _check_suspicious_headers(self, headers: Dict[str, Any]) -> Dict[str, int]:
        """Check for suspicious patterns in headers."""
        try:
            suspicious_patterns = {
                "has_suspicious_domain": 0,
                "has_suspicious_keywords": 0,
                "has_bulk_mail_header": 0,
                "has_list_unsubscribe": 0,
                "has_precedence_bulk": 0,
                "has_x_mailer": 0
            }
            
            # Check From domain against suspicious domains
            from_domain = self._extract_domain_from_address(headers.get("From", ""))
            if from_domain in self.suspicious_domains:
                suspicious_patterns["has_suspicious_domain"] = 1
            
            # Check for suspicious keywords in Subject
            subject = headers.get("Subject", "").lower()
            if any(keyword in subject for keyword in self.suspicious_keywords):
                suspicious_patterns["has_suspicious_keywords"] = 1
            
            # Check for bulk mail headers
            if headers.get("Precedence", "").lower() == "bulk":
                suspicious_patterns["has_precedence_bulk"] = 1
            
            # Check for list-unsubscribe header (common in newsletters/marketing)
            if "List-Unsubscribe" in headers:
                suspicious_patterns["has_list_unsubscribe"] = 1
            
            # Check X-Mailer
            if "X-Mailer" in headers:
                suspicious_patterns["has_x_mailer"] = 1
            
            # Check for bulk mail indicators in other headers
            all_headers_str = str(headers).lower()
            if any(term in all_headers_str for term in ["bulk", "mass", "newsletter", "marketing", "campaign"]):
                suspicious_patterns["has_bulk_mail_header"] = 1
            
            return suspicious_patterns
        except Exception as e:
            Log().warning(f"Error checking suspicious headers: {e}")
            return {key: 0 for key in ["has_suspicious_domain", "has_suspicious_keywords", 
                                        "has_bulk_mail_header", "has_list_unsubscribe", 
                                        "has_precedence_bulk", "has_x_mailer"]}
    
    def _count_ip_addresses(self, headers: Dict[str, Any]) -> int:
        """Count IP addresses in headers."""
        try:
            # Join all header values
            header_str = str(headers)
            
            # Find all IP addresses using regex
            ipv4_pattern = r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
            ipv4_matches = re.findall(ipv4_pattern, header_str)
            
            return len(ipv4_matches)
        except Exception as e:
            Log().warning(f"Error counting IP addresses: {e}")
            return 0
    
    def extract_features(self, email_text: str) -> Dict[str, float]:
        """Extract features from email headers."""
        features = {}
        
        # Parse headers
        headers = self._parse_email_headers(email_text)
        if not headers:
            # Return default features if headers couldn't be parsed
            return {
                "received_count": 0,
                "header_count": 0,
                "weekend_send": 0,
                "night_send": 0,
                "domain_mismatch": 0,
                "has_suspicious_domain": 0,
                "has_suspicious_keywords": 0,
                "has_bulk_mail_header": 0,
                "has_list_unsubscribe": 0,
                "has_precedence_bulk": 0,
                "has_x_mailer": 0,
                "auth_spf_pass": 0,
                "auth_dkim_pass": 0,
                "auth_dmarc_pass": 0,
                "ip_address_count": 0
            }
        
        # Count Received headers (proxy for hop count)
        features["received_count"] = self._count_received_headers(headers)
        
        # Count total headers
        features["header_count"] = len(headers.keys())
        
        # Check if sent on weekend or at night
        date = self._parse_date(headers)
        is_weekend, is_night = self._check_weekend_night_time(date)
        features["weekend_send"] = int(is_weekend)
        features["night_send"] = int(is_night)
        
        # Check for domain mismatches between headers
        features["domain_mismatch"] = self._check_header_mismatch(headers)
        
        # Check authentication results
        auth_features = self._check_auth_results(headers)
        features.update(auth_features)
        
        # Check for suspicious patterns
        suspicious_features = self._check_suspicious_headers(headers)
        features.update(suspicious_features)
        
        # Count IP addresses in headers
        features["ip_address_count"] = self._count_ip_addresses(headers)
        
        return features
    
    def _process_emails_for_features(self, emails: List[str], is_training: bool = False) -> NDArray[Any]:
        """Process all emails and extract features."""
        all_features = []
        
        # First pass: extract features from all emails
        Log().info(f"Processing {len(emails)} emails for header feature extraction", self)
        for email_text in emails:
            features = self.extract_features(email_text)
            all_features.append(features)
        
        # Only generate feature keys during training
        if is_training:
            all_feature_keys = set()
            # Gather all possible feature keys
            for features in all_features:
                all_feature_keys.update(features.keys())
            
            # Fix the order of feature keys
            self.feature_keys = sorted(list(all_feature_keys))
            Log().info(f"Extracted {len(self.feature_keys)} header features during training", self)
        else:
            # Make sure we have feature keys defined
            if not self.feature_keys:
                Log().error("No feature keys defined. Model must be trained first.", self)
                raise ValueError("Model must be trained before inference. No feature keys defined.")
            Log().info(f"Using {len(self.feature_keys)} pre-defined header features for inference", self)
        
        # Create vectors with consistent features
        feature_vectors = []
        for features in all_features:
            feature_vector = [features.get(key, 0) for key in self.feature_keys]
            feature_vectors.append(feature_vector)
        
        return np.array(feature_vectors)


if __name__ == "__main__":
    # Import here to avoid circular import issues
    from src.classifier.trainer.pipeline import TextTrainerPipeline
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, precision_recall_curve
    from sklearn.model_selection import train_test_split
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    
    # Create classifier instance
    classifier = EmailHeaderAnalyzer(random_state=42)
    
    # Get data for evaluation
    db = EmbeddingsDatabaseConnection()
    emails, labels = db.get_all_strings_labels()
    
    # Split data for training and evaluation
    train_emails, test_emails, train_labels, test_labels = train_test_split(
        emails, labels, test_size=0.2, random_state=42
    )
    
    # Train using the TextTrainerPipeline without optimization
    TextTrainerPipeline(classifier=classifier).train()
    
    # Evaluate on test set
    print("\n===== EmailHeaderAnalyzer Performance Metrics =====")
    feature_vectors = classifier._process_emails_for_features(test_emails, is_training=False)
    
    # Get probabilities for PR curve
    y_probs = classifier.model_.predict_proba(feature_vectors)[:, 1]
    y_pred = (y_probs >= classifier.threshold).astype(int)
    
    # Calculate metrics with optimized threshold
    accuracy = accuracy_score(test_labels, y_pred)
    precision = precision_score(test_labels, y_pred)
    recall = recall_score(test_labels, y_pred)
    f1 = f1_score(test_labels, y_pred)
    
    # Print metrics
    print(f"Test set size: {len(test_labels)} emails")
    print(f"Threshold:  {classifier.threshold:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    # Calculate Precision-Recall curve
    precision_curve, recall_curve, thresholds = precision_recall_curve(test_labels, y_probs)
    
    # Find threshold with best F1 score
    f1_scores = [2 * p * r / (p + r) if p + r > 0 else 0 for p, r in zip(precision_curve, recall_curve)]
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else thresholds[-1]
    best_f1 = f1_scores[best_idx]
    
    print(f"Best threshold from PR curve: {best_threshold:.4f} (F1: {best_f1:.4f})")
    
    # Try different thresholds to show trade-offs
    print("\n===== Threshold Analysis =====")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        y_pred = (y_probs >= threshold).astype(int)
        acc = accuracy_score(test_labels, y_pred)
        prec = precision_score(test_labels, y_pred)
        rec = recall_score(test_labels, y_pred)
        f1 = f1_score(test_labels, y_pred)
        print(f"Threshold {threshold:.1f}: Acc={acc:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, F1={f1:.4f}")
    
    # Check feature importance
    print("\n===== Top 15 Important Features =====")
    importances = classifier.model_.feature_importances_
    indices = np.argsort(importances)[::-1]
    for i in range(min(15, len(classifier.feature_keys))):
        print(f"{i+1}. {classifier.feature_keys[indices[i]]}: {importances[indices[i]]:.4f}")
    
    print("================================================\n")
    
    # Print simple summary
    print(f"Training complete! Created EmailHeaderAnalyzer with {len(classifier.feature_keys)} header features.") 
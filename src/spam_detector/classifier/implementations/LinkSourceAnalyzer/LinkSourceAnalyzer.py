from typing import Any, Dict, Self
from typing import Any, Dict, Self
import numpy as np
from numpy.typing import NDArray
import re
import math
from collections import Counter
from urllib.parse import urlparse
from email import message_from_string
from email.policy import default
import re
import math
from collections import Counter
from urllib.parse import urlparse
from email import message_from_string
from email.policy import default
from spam_detector.classifier.base import AbstractClassifier
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_array, check_is_fitted

PREDICTION_THRESHOLD = 0.2

SUSPICIOUS_TLDS = {"uno", "sbs", "best", "beauty", "zip", "review", "click", "xyz", "top",
    "info", "tk", "ml", "ga", "cf", "gq", "cn", "ru", "cc", "ws", "biz", "su",
    "download", "loan", "gdn", "win", "bid", "stream", "pw", "icu", "club",
    "online", "site", "desi", "fun", "monster", "tech", "cam"
}

TRUSTED_DOMAINS = {
    "google.com", "microsoft.com", "apple.com", "amazon.com", "github.com",
    "redhat.com", "linux.org", "apache.org", "python.org", "kernel.org",
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "wikipedia.org", "mozilla.org", "w3.org", "gnu.org", "sourceforge.net",
    "github.io", "linkedin.com", "stackoverflow.com", "facebook.com"
}

SUSPICIOUS_KEYWORDS = {
    "login", "verify", "account", "secure", "bank", "update", "confirm",
    "password", "wallet", "amazon", "paypal", "apple", "microsoft", "google",
    "docusign", "dropbox", "netflix", "security", "unusual", "activity",
    "suspension", "blocked", "access", "validate", "click", "urgent", "crypto",
    "bitcoin", "eth", "payment", "alert", "notification", "unauthorised",
    "limited", "expire", "invoice", "wire", "transfer", "tax", "refund"
}

SAFE_KEYWORDS = {"unsubscribe", "newsletter", "mailing list", "subscription", "listinfo"}

SUSPICIOUS_URL_PATTERNS = [
    r'\d+\.\d+\.\d+\.\d+', r'url=https?', r'data=', r'(?<![a-zA-Z0-9])bit\\.ly',
    r'(?<![a-zA-Z0-9])t\\.co', r'(?<![a-zA-Z0-9])goo\\.gl',
    r'(?<![a-zA-Z0-9])tinyurl\\.com', r'(?<![a-zA-Z0-9])is\\.gd', r'redirect=',
    r'redir\\.aspx', r'return_url=', r'return=', r'goto=', r'cgi-bin',
    r'account.*login', r'login.*account', r'password.*reset',
    r'banking.*secure', r'security.*alert'
]

URL_REGEX = re.compile(r'(?:http[s]?://[^\s"\'<>]+|www\.[^\s"\'<>]+)', re.IGNORECASE)
DOMAIN_ONLY_URL_REGEX = re.compile(r'(?<![a-zA-Z0-9@])([a-zA-Z0-9][-a-zA-Z0-9]*\\.[a-zA-Z0-9][-a-zA-Z0-9]*\\.[a-zA-Z]{2,}(?:/\\S*)?)', re.IGNORECASE)
IP_REGEX = re.compile(r'\\b(?:\\d{1,3}\\.){3}\\d{1,3}\\b')

class RuleBasedLinkClassifier(AbstractClassifier):
    def __init__(self, threshold: float = PREDICTION_THRESHOLD) -> None:
        self.threshold = threshold

    def _fit_init(self) -> None:
        self.fitted_ = False 
        pass

    def _fit_train(self, X, y) -> Self:
        self.fitted_ = True
        self.model_ = True
        return self

    def _predict(self, X: NDArray[Any]) -> NDArray[np.int_]:
        return np.array([1 if self._score_email(email) >= self.threshold else 0 for email in X], dtype=np.int_)

    def _predict_proba(self, X: NDArray[Any]) -> NDArray[np.float64]:
        return np.array([
            [1.0 - score, score] for score in (self._score_email(email) for email in X)
        ], dtype=np.float64)

    def _score_email(self, raw_email: Any) -> float:
        if isinstance(raw_email, np.ndarray):
            raw_email = str(raw_email.flatten()[0])
        elif not isinstance(raw_email, str):
            raw_email = str(raw_email)
        try:
            msg = message_from_string(raw_email, policy=default)
            headers = dict(msg.items())
            body = msg.get_body(preferencelist=('plain', 'html'))
            content = body.get_content() if body else raw_email
        except Exception:
            headers = None
            content = raw_email

        urls = self._extract_urls(content)
        if headers:
            urls += self._extract_urls("\n".join(f"{k}: {v}" for k, v in headers.items()))
        urls = list(set(urls))
        url_scores = sorted([self._score_url(url) for url in urls], reverse=True)[:3]
        url_score = sum(url_scores) / len(url_scores) if url_scores else 0.0
        header_score = self._score_headers(headers) if headers else 0.0
        return max(0.0, min(1.0, url_score * 0.7 + header_score * 0.3))

    def _extract_urls(self, text: str) -> list[str]:
        urls = []
        for u in URL_REGEX.findall(text):
            u = u.strip().lower().rstrip('.,;:)?!\'\"|>')
            if u.startswith('www.'):
                u = 'http://' + u
            elif not u.startswith('http'):
                u = 'http://' + u
            if any(c in u for c in [' ', '\\', '\n', '\r']):
                continue
            urls.append(u)
        for domain in DOMAIN_ONLY_URL_REGEX.findall(text):
            if not any(domain.startswith(p) for p in ('http://', 'https://', 'www.')):
                domain = 'http://' + domain.lower().strip().rstrip('.,;:)?!\'\"|>')
                if not any(c in domain for c in [' ', '\\', '\n', '\r']):
                    urls.append(domain)
        for ip in IP_REGEX.findall(text):
            if not any(ip in u for u in urls):
                urls.append('http://' + ip)
        return urls
    
    def predict(self, X) -> NDArray[np.int_]:
        check_is_fitted(self)
        #X = self._preprocess_input(X)
        return self._predict(X)
    
    def predict_proba(self, X) -> np.ndarray:
        check_is_fitted(self)
        #X = self._preprocess_input(X)
        return self._predict_proba(X)
    
    def fit(self, X, y) -> Self:
        """Method to train the classifier on passed in data and labels
        
        Args:
            X (NDArray[Any]): array of training data (email vectors)
            y (NDArray[Any]): array of training data labels (true (spam) and false (ham) values) 
            
        Returns:
            Self : Trained instance of this concrete classifier
        """
        # Make sure to only initialize once if fit is called multiple times
        if getattr(self, "_initialized", False) is False:
            self._fit_universal_init()
            self._fit_init()
            self._initialized = True
        
        # Discover unique class labels for DESLib
        self.classes_ = unique_labels(y)
        
        # Call fit training implementation delegated to concrete classifier
        return self._fit_train(X, y)

    def _score_url(self, url: str) -> float:
        score = 0.0

        if url.count("[") != url.count("]"):
            return 0.0
        try:
            parsed = urlparse(url)
        except ValueError:
            return 0.0

        domain = parsed.netloc.split(':')[0].strip('[]') if parsed.netloc else ""
        tld = domain.split('.')[-1] if '.' in domain else domain

        if re.match(r'^\d+\.\d+\.\d+\.\d+$', domain):
            score += 0.8
        elif tld in SUSPICIOUS_TLDS:
            score += 0.7

        if domain in TRUSTED_DOMAINS or any(domain.endswith('.' + d) for d in TRUSTED_DOMAINS):
            score -= 0.4
        else:
            clean_domain = domain.replace('.', '')
            if clean_domain:
                entropy = -sum((cnt / len(clean_domain)) * math.log2(cnt / len(clean_domain)) for cnt in Counter(clean_domain).values())
                if entropy > 4.0:
                    score += 0.7
            if len(domain) > 30:
                score += 0.5
            if sum(1 for c in domain if c.isdigit()) > 5:
                score += 0.6
            if domain.count('.') > 3:
                score += 0.5

        kcnt = sum(1 for w in SUSPICIOUS_KEYWORDS if w in url)
        if kcnt >= 2:
            score += min(0.8, 0.2 * kcnt)

        pcnt = sum(1 for p in SUSPICIOUS_URL_PATTERNS if re.search(p, url))
        if pcnt:
            score += min(0.8, 0.3 * pcnt)

        if len(re.findall(r'[^a-zA-Z0-9\./:]', url)) > 10:
            score += 0.6

        if url.startswith('https://'):
            score -= 0.05

        return max(0.0, min(1.0, score))

    def _score_headers(self, headers: Dict[str, str]) -> float:
        score = 0.0
        suspicious_headers = {
            "X-Mailer": ["PHPMailer", "WebMail", "Mass", "Bulk"],
            "X-Priority": ["1", "High"],
            "Importance": ["high"],
            "Precedence": ["bulk", "junk"],
            "X-MS-Exchange-Organization-SCL": ["5", "6", "7", "8", "9"],
            "X-Spam-Status": ["Yes", "Probable"],
            "Return-Path": [r'<.*?>.*?@.*?\\..*?']
        }
        for h, vals in suspicious_headers.items():
            if h in headers and any(re.search(p, headers[h], re.IGNORECASE) for p in vals):
                score += 0.3

        if "From" in headers:
            from_val = headers["From"].lower()
            if any(dom in from_val for dom in [
                "mail-delivery.info", "email-checker.info", "mail-analyzer.com",
                "notification-service.org", "mail-support.services"]):
                score += 0.4
            if re.search(r'[^a-zA-Z0-9.@_-]', from_val.split('@')[0]):
                score += 0.2
        
        if "From" in headers and "Return-Path" in headers:
            from_d = headers["From"].split('@')[-1].split('>')[0].lower()
            ret_d = headers["Return-Path"].split('@')[-1].split('>')[0].lower()
            if from_d and ret_d and from_d != ret_d:
                score += 0.5

        if "Received" in headers and headers["Received"].count("Received: from") > 6:
            score += 0.2

        return min(0.8, score)

    def score(self, X: NDArray[Any], y: NDArray[Any]) -> float:
        return float(np.mean(self._predict(X) == y))

    def _optimizer(self, hyperparameters: Dict[str, Any]) -> float | None:
        return None

    def _set_params(self, **params) -> Self:
        for k, v in params.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self

if __name__ == "__main__":
    from spam_detector.classifier.trainer.pipeline import TextTrainerPipeline
    
    classifier = RuleBasedLinkClassifier(threshold=0.7)
    
    TextTrainerPipeline(classifier=classifier).train()
    
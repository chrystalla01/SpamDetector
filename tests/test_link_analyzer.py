import unittest
from spam_detector.classifier.implementations.LinkSourceAnalyzer.LinkSourceAnalyzer import LinkSourceAnalyzer

class TestLinkSourceAnalyzer(unittest.TestCase):
    
    def setUp(self):
        self.analyzer = LinkSourceAnalyzer()
    
    def test_extract_urls(self):
        """Test URL extraction from text."""
        # Test with single URL
        text1 = "Check out our website at http://example.com for more info."
        urls1 = self.analyzer.extract_urls(text1)
        self.assertEqual(len(urls1), 1)
        self.assertEqual(urls1[0], "http://example.com")
        
        # Test with multiple URLs
        text2 = "Visit http://example.com and https://test.org/page?id=123 for more information."
        urls2 = self.analyzer.extract_urls(text2)
        self.assertEqual(len(urls2), 2)
        self.assertIn("http://example.com", urls2)
        self.assertIn("https://test.org/page?id=123", urls2)
        
        # Test with no URLs
        text3 = "This text doesn't contain any URLs."
        urls3 = self.analyzer.extract_urls(text3)
        self.assertEqual(len(urls3), 0)
        
        # Test with complex URLs
        text4 = "Click here: https://example.com/path/to/page.html?param1=value&param2=value#section"
        urls4 = self.analyzer.extract_urls(text4)
        self.assertEqual(len(urls4), 1)
        self.assertEqual(urls4[0], "https://example.com/path/to/page.html?param1=value&param2=value#section")
    
    def test_extract_domain(self):
        """Test domain extraction from URLs."""
        # Basic domain
        url1 = "http://example.com"
        self.assertEqual(self.analyzer.extract_domain(url1), "example.com")
        
        # Domain with www prefix
        url2 = "https://www.example.com/page"
        self.assertEqual(self.analyzer.extract_domain(url2), "example.com")
        
        # Domain with subdomain
        url3 = "https://blog.example.com/post"
        self.assertEqual(self.analyzer.extract_domain(url3), "blog.example.com")
        
        # Domain with port
        url4 = "http://example.com:8080"
        self.assertEqual(self.analyzer.extract_domain(url4), "example.com")
    
    def test_get_tld(self):
        """Test TLD extraction."""
        self.assertEqual(self.analyzer.get_tld("example.com"), ".com")
        self.assertEqual(self.analyzer.get_tld("test.org"), ".org")
        self.assertEqual(self.analyzer.get_tld("site.co.uk"), ".uk")
        self.assertEqual(self.analyzer.get_tld("blog.example.io"), ".io")
    
    def test_extract_features(self):
        """Test feature extraction from email text."""
        # Email with no URLs
        email1 = "This is a regular email with no URLs."
        features1 = self.analyzer.extract_features(email1)
        self.assertEqual(features1["url_count"], 0)
        self.assertEqual(features1["unique_domains_count"], 0)
        
        # Email with a single URL
        email2 = "Check out http://example.com for more information."
        features2 = self.analyzer.extract_features(email2)
        self.assertEqual(features2["url_count"], 1)
        self.assertEqual(features2["unique_domains_count"], 1)
        self.assertEqual(features2["has_suspicious_tld"], 0)  # .com is not suspicious
        
        # Email with a suspicious TLD
        email3 = "Check out http://example.xyz for more information."
        features3 = self.analyzer.extract_features(email3)
        self.assertEqual(features3["has_suspicious_tld"], 1)
        
        # Email with a URL shortener
        email4 = "Check out https://bit.ly/2K7X0qP for more information."
        features4 = self.analyzer.extract_features(email4)
        self.assertEqual(features4["has_url_shortener"], 1)
        
        # Email with URL parameters
        email5 = "Check out https://example.com?param=value for more information."
        features5 = self.analyzer.extract_features(email5)
        self.assertEqual(features5["param_count"], 1)
        
        # Email with multiple domains
        email6 = "Check out http://example1.com and http://example2.com for more information."
        features6 = self.analyzer.extract_features(email6)
        self.assertEqual(features6["url_count"], 2)
        self.assertEqual(features6["unique_domains_count"], 2)
        
        # Email with IP address as domain
        email7 = "Check out http://192.168.1.1 for more information."
        features7 = self.analyzer.extract_features(email7)
        self.assertEqual(features7["ip_in_url"], 1)

if __name__ == "__main__":
    unittest.main() 
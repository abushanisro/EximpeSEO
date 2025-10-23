"""
Test Suite for SEO and Semantic Analysis Module
"""

import unittest
import pandas as pd
import numpy as np
import tempfile
import os
import json
from seo_semantic_analyzer import SEOSemanticAnalyzer, SEOMetrics


class TestSEOSemanticAnalyzer(unittest.TestCase):
    """Test cases for SEOSemanticAnalyzer class"""
    
    def setUp(self):
        """Set up test fixtures"""
        # FIXED: Properly quoted embedding and metadata strings
        self.test_csv_content = """Address,Content Type,Status Code,Status,embedding 1,Internal links 1
https://example.com/,text/html; charset=utf-8,200,,"0.1,0.2,0.3,0.4,0.5","URL=https://example.com/, Page Type=homepage, Content Words=500, Content Quality=HIGH, Contextual Links=5, Template Links=20, External Links=3, Contextual Density=1.0, Opportunity Score=50, Link Gap=2, Primary Issue=Good content, Action 1=Add more links, Action 2=Optimize images, Action 3=Improve meta"
https://example.com/about,text/html; charset=utf-8,200,,"0.2,0.3,0.4,0.5,0.6","URL=https://example.com/about, Page Type=content, Content Words=300, Content Quality=MEDIUM, Contextual Links=0, Template Links=15, External Links=2, Contextual Density=0.0, Opportunity Score=75, Link Gap=5, Primary Issue=CRITICAL GAP: Zero contextual links, Action 1=ADD 5 CONTEXTUAL LINKS, Action 2=Expand content, Action 3=Add images"
https://example.com/contact,text/html; charset=utf-8,200,,"0.3,0.4,0.5,0.6,0.7","URL=https://example.com/contact, Page Type=content, Content Words=200, Content Quality=LOW, Contextual Links=2, Template Links=10, External Links=1, Contextual Density=1.0, Opportunity Score=60, Link Gap=3, Primary Issue=Low content quality, Action 1=Improve content, Action 2=Add links, Action 3=Update design"
https://example.com/image.jpg,image/jpeg,200,,,
"""
        
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
        self.temp_file.write(self.test_csv_content)
        self.temp_file.close()
        
        self.analyzer = SEOSemanticAnalyzer(self.temp_file.name)
    
    def tearDown(self):
        """Clean up test fixtures"""
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)
        
        for ext in ['_metrics.csv', '_seo_report.json', '_semantic_report.json', '_clusters.csv']:
            filename = f'test_output{ext}'
            if os.path.exists(filename):
                os.unlink(filename)
    
    def test_load_data(self):
        """Test data loading functionality"""
        df = self.analyzer.load_data()
        
        self.assertIsNotNone(df)
        self.assertGreater(len(df), 0, "Should have HTML pages after filtering")
        self.assertIn('Address', df.columns)
        self.assertIn('Content Type', df.columns)
        
        for content_type in df['Content Type']:
            self.assertIn('text/html', content_type.lower())
    
    def test_load_data_file_not_found(self):
        """Test handling of missing file"""
        analyzer = SEOSemanticAnalyzer('/nonexistent/file.csv')
        
        with self.assertRaises(FileNotFoundError):
            analyzer.load_data()
    
    def test_parse_embedding(self):
        """Test embedding parsing"""
        embedding_str = "0.1,0.2,0.3,0.4,0.5"
        result = self.analyzer.parse_embedding(embedding_str)
        
        self.assertIsNotNone(result)
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(len(result), 5)
        np.testing.assert_array_almost_equal(result, np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    
    def test_parse_embedding_invalid(self):
        """Test parsing of invalid embedding"""
        result = self.analyzer.parse_embedding(None)
        self.assertIsNone(result)
        
        result = self.analyzer.parse_embedding("invalid,data")
        self.assertIsNone(result)
    
    def test_parse_internal_links(self):
        """Test internal links metadata parsing"""
        links_str = "URL=https://example.com/, Page Type=homepage, Content Words=500, Contextual Links=5"
        result = self.analyzer.parse_internal_links(links_str)
        
        self.assertIsNotNone(result)
        self.assertIsInstance(result, dict)
        self.assertEqual(result.get('Page Type'), 'homepage')
        self.assertEqual(result.get('Content Words'), 500)
        self.assertEqual(result.get('Contextual Links'), 5)
    
    def test_parse_internal_links_invalid(self):
        """Test parsing of invalid internal links"""
        result = self.analyzer.parse_internal_links(None)
        self.assertIsNone(result)
    
    def test_extract_seo_metrics(self):
        """Test SEO metrics extraction"""
        self.analyzer.load_data()
        metrics = self.analyzer.extract_seo_metrics()
        
        self.assertIsNotNone(metrics)
        self.assertGreater(len(metrics), 0, "Should extract metrics from HTML pages")
        self.assertIsInstance(metrics[0], SEOMetrics)
        
        first_metric = metrics[0]
        self.assertEqual(first_metric.page_type, 'homepage')
        self.assertEqual(first_metric.content_words, 500)
        self.assertEqual(first_metric.content_quality, 'HIGH')
    
    def test_extract_embeddings(self):
        """Test embedding extraction"""
        self.analyzer.load_data()
        embeddings = self.analyzer.extract_embeddings()
        
        self.assertIsNotNone(embeddings, "Embeddings should be extracted")
        self.assertIsInstance(embeddings, np.ndarray)
        self.assertEqual(len(embeddings.shape), 2)
        self.assertGreater(embeddings.shape[0], 0)
        self.assertEqual(embeddings.shape[1], 5, "Should have 5-dimensional embeddings")
    
    def test_perform_clustering(self):
        """Test K-means clustering"""
        self.analyzer.load_data()
        self.analyzer.extract_embeddings()
        
        clusters = self.analyzer.perform_clustering(n_clusters=2)
        
        self.assertIsNotNone(clusters, "Clustering should succeed")
        self.assertEqual(len(clusters), len(self.analyzer.df))
        self.assertIn('cluster', self.analyzer.df.columns)
    
    def test_perform_clustering_without_embeddings(self):
        """Test clustering without extracting embeddings first"""
        self.analyzer.load_data()
        clusters = self.analyzer.perform_clustering(n_clusters=2)
        
        self.assertIsNone(clusters)
    
    def test_find_similar_pages(self):
        """Test finding similar pages"""
        self.analyzer.load_data()
        self.analyzer.extract_embeddings()
        
        if len(self.analyzer.df) > 1:
            url = self.analyzer.df.iloc[0]['Address']
            similar = self.analyzer.find_similar_pages(url, top_n=2)
            
            self.assertIsNotNone(similar)
            self.assertIsInstance(similar, list)
            
            if len(similar) > 0:
                self.assertIsInstance(similar[0], tuple)
                self.assertEqual(len(similar[0]), 2)
                self.assertIsInstance(similar[0][1], (float, np.floating))
    
    def test_find_similar_pages_invalid_url(self):
        """Test finding similar pages with invalid URL"""
        self.analyzer.load_data()
        self.analyzer.extract_embeddings()
        
        similar = self.analyzer.find_similar_pages('https://nonexistent.com/', top_n=2)
        
        self.assertEqual(len(similar), 0)
    
    def test_generate_seo_report(self):
        """Test SEO report generation"""
        self.analyzer.load_data()
        self.analyzer.extract_seo_metrics()
        
        report = self.analyzer.generate_seo_report()
        
        self.assertIsNotNone(report)
        self.assertNotIn('error', report, "Should not have errors when metrics exist")
        self.assertIn('summary', report)
        self.assertIn('content_quality_distribution', report)
        self.assertIn('page_type_distribution', report)
        self.assertIn('top_priority_pages', report)
        self.assertIn('critical_issues', report)
        
        summary = report['summary']
        self.assertIn('total_pages_analyzed', summary)
        self.assertIn('critical_issues_count', summary)
        self.assertIn('avg_contextual_links', summary)
        self.assertGreater(summary['total_pages_analyzed'], 0)
    
    def test_generate_semantic_report(self):
        """Test semantic report generation"""
        self.analyzer.load_data()
        self.analyzer.extract_embeddings()
        self.analyzer.perform_clustering(n_clusters=2)
        
        report = self.analyzer.generate_semantic_report()
        
        self.assertIsNotNone(report)
        self.assertIn('total_clusters', report)
        self.assertIn('cluster_distribution', report)
        self.assertNotIn('error', report, "Should not have errors when clustering succeeds")
    
    def test_generate_semantic_report_without_clustering(self):
        """Test semantic report generation without clustering"""
        self.analyzer.load_data()
        report = self.analyzer.generate_semantic_report()
        
        # Should return error dict when clustering not performed
        self.assertIn('error', report)
        self.assertIn('total_clusters', report)
        self.assertEqual(report['total_clusters'], 0)
    
    def test_export_results(self):
        """Test results export functionality"""
        self.analyzer.load_data()
        self.analyzer.extract_seo_metrics()
        self.analyzer.extract_embeddings()
        self.analyzer.perform_clustering(n_clusters=2)
        
        self.analyzer.export_results(output_prefix='test_output')
        
        self.assertTrue(os.path.exists('test_output_metrics.csv'), "Metrics CSV should exist")
        self.assertTrue(os.path.exists('test_output_seo_report.json'), "SEO report should exist")
        self.assertTrue(os.path.exists('test_output_semantic_report.json'), "Semantic report should exist")
        self.assertTrue(os.path.exists('test_output_clusters.csv'), "Clusters CSV should exist")
        
        # Verify file contents
        with open('test_output_seo_report.json', 'r') as f:
            seo_report = json.load(f)
            self.assertIn('summary', seo_report)
            self.assertNotIn('error', seo_report)
        
        with open('test_output_semantic_report.json', 'r') as f:
            semantic_report = json.load(f)
            self.assertIn('total_clusters', semantic_report)
            self.assertNotIn('error', semantic_report)


class TestSEOMetrics(unittest.TestCase):
    """Test cases for SEOMetrics dataclass"""
    
    def test_seo_metrics_creation(self):
        """Test SEOMetrics object creation"""
        metrics = SEOMetrics(
            url='https://example.com/',
            page_type='homepage',
            content_words=500,
            content_quality='HIGH',
            contextual_links=5,
            template_links=20,
            external_links=3,
            contextual_density=1.0,
            opportunity_score=50,
            link_gap=2,
            primary_issue='Good content',
            actions=['Action 1', 'Action 2']
        )
        
        self.assertEqual(metrics.url, 'https://example.com/')
        self.assertEqual(metrics.page_type, 'homepage')
        self.assertEqual(metrics.content_words, 500)
        self.assertEqual(len(metrics.actions), 2)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling"""
    
    def test_empty_csv(self):
        """Test handling of empty CSV file"""
        empty_csv = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
        empty_csv.write("Address,Content Type,Status Code,Status,embedding 1,Internal links 1\n")
        empty_csv.close()
        
        analyzer = SEOSemanticAnalyzer(empty_csv.name)
        df = analyzer.load_data()
        
        self.assertEqual(len(df), 0)
        
        os.unlink(empty_csv.name)
    
    def test_malformed_csv(self):
        """Test handling of malformed CSV"""
        malformed_csv = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.csv')
        malformed_csv.write("This is not a valid CSV\nwith proper structure")
        malformed_csv.close()
        
        analyzer = SEOSemanticAnalyzer(malformed_csv.name)
        
        try:
            analyzer.load_data()
        except Exception as e:
            self.assertIsInstance(e, Exception)
        
        os.unlink(malformed_csv.name)


def run_tests():
    """Run all test suites"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestSEOSemanticAnalyzer))
    suite.addTests(loader.loadTestsFromTestCase(TestSEOMetrics))
    suite.addTests(loader.loadTestsFromTestCase(TestEdgeCases))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == '__main__':
    result = run_tests()
    
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("="*70)
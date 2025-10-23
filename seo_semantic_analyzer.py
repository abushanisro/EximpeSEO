"""
SEO and Semantic Analysis Module
Analyzes website crawl data for SEO optimization and content clustering
"""

import pandas as pd
import numpy as np
import json
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict
import re
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from urllib.parse import urlparse

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SEOMetrics:
    """Data class for SEO metrics"""
    url: str
    page_type: str
    content_words: int
    content_quality: str
    contextual_links: int
    template_links: int
    external_links: int
    contextual_density: float
    opportunity_score: int
    link_gap: int
    primary_issue: str
    actions: List[str]


class SEOSemanticAnalyzer:
    """Main analyzer class for SEO and semantic analysis"""
    
    def __init__(self, csv_path: str):
        """
        Initialize the analyzer with CSV file path
        
        Args:
            csv_path: Path to the CSV file containing crawl data
        """
        self.csv_path = csv_path
        self.df = None
        self.seo_metrics = []
        self.embeddings = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load and preprocess the CSV data
        
        Returns:
            Processed DataFrame
        """
        try:
            logger.info(f"Loading data from {self.csv_path}")
            self.df = pd.read_csv(self.csv_path)
            logger.info(f"Loaded {len(self.df)} records")
            
            # Log DataFrame columns for debugging
            logger.info(f"DataFrame columns: {list(self.df.columns)}")
            
            # Ensure Content Type is string and filter for HTML content
            if 'Content Type' in self.df.columns:
                self.df['Content Type'] = self.df['Content Type'].astype(str)
                self.df = self.df[self.df['Content Type'].str.contains('text/html', na=False, case=False)].copy()
                logger.info(f"Filtered to {len(self.df)} HTML pages")
            else:
                logger.warning("Content Type column not found, skipping HTML filter")
            
            # If DataFrame is empty, log a warning but proceed
            if len(self.df) == 0:
                logger.warning("No HTML pages found after filtering")
            
            return self.df
            
        except FileNotFoundError:
            logger.error(f"File not found: {self.csv_path}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def parse_embedding(self, embedding_str: str) -> Optional[np.ndarray]:
        """
        Parse embedding string to numpy array
        
        Args:
            embedding_str: Comma-separated embedding values
            
        Returns:
            Numpy array of embeddings or None if parsing fails
        """
        try:
            if pd.isna(embedding_str):
                return None
            values = [float(x.strip()) for x in str(embedding_str).split(',')]
            return np.array(values)
        except Exception as e:
            logger.warning(f"Error parsing embedding: {str(e)}")
            return None
    
    def _parse_numeric_value(self, value: str) -> Optional[float]:
        """
        Parse numeric values in various formats (75, 75/100, 75%, 3.14, '4 MISSING')
        
        Args:
            value: String value to parse
            
        Returns:
            Parsed numeric value or None if not numeric
        """
        try:
            value = value.strip()
            
            # Handle text-only values like 'NONE', 'N/A', etc.
            if value.upper() in ['NONE', 'N/A', 'NA', 'NULL', '']:
                return None
            
            # Handle fraction format like '75/100' - extract numerator
            if '/' in value:
                numerator = value.split('/')[0].strip()
                if numerator.replace('.', '', 1).replace('-', '', 1).isdigit():
                    return float(numerator)
            
            # Handle percentage format like '75%'
            if '%' in value:
                clean_value = value.replace('%', '').strip()
                if clean_value.replace('.', '', 1).replace('-', '', 1).isdigit():
                    return float(clean_value)
            
            # Handle formats like '4 MISSING' - extract leading number
            parts = value.split()
            if len(parts) > 1 and parts[0].replace('.', '', 1).replace('-', '', 1).isdigit():
                return float(parts[0]) if '.' in parts[0] else int(parts[0])
            
            # Handle regular numbers (integer or float)
            if value.replace('.', '', 1).replace('-', '', 1).isdigit():
                return float(value) if '.' in value else int(value)
            
            return None
            
        except (ValueError, AttributeError):
            return None
    
    def parse_internal_links(self, links_str: str) -> Optional[Dict]:
        """
        Parse internal links metadata string to dictionary
        
        Args:
            links_str: JSON-like string containing SEO metadata
            
        Returns:
            Dictionary of parsed metadata or None if parsing fails
        """
        try:
            if pd.isna(links_str):
                return None
            
            links_str = str(links_str).strip()
            
            # Remove outer braces
            if links_str.startswith('{') and links_str.endswith('}'):
                links_str = links_str[1:-1]
            
            result = {}
            
            # Split by comma but be careful with nested content
            parts = []
            current_part = []
            depth = 0
            
            for char in links_str + ',':
                if char in '[{':
                    depth += 1
                elif char in ']}':
                    depth -= 1
                
                if char == ',' and depth == 0:
                    if current_part:
                        parts.append(''.join(current_part).strip())
                        current_part = []
                else:
                    current_part.append(char)
            
            # Parse each key-value pair
            for part in parts:
                if '=' not in part:
                    continue
                    
                key, value = part.split('=', 1)
                key = key.strip()
                value = value.strip()
                
                # Handle different value types
                if value.startswith('[') and value.endswith(']'):
                    # List value
                    result[key] = [v.strip() for v in value[1:-1].split('|')]
                else:
                    # Try to parse as numeric (handle formats like '75/100' or '75%' or '75')
                    parsed_value = self._parse_numeric_value(value)
                    if parsed_value is not None:
                        result[key] = parsed_value
                    else:
                        # String value
                        result[key] = value
                    
            return result if result else None
            
        except Exception as e:
            logger.warning(f"Error parsing internal links: {str(e)}")
            return None
    
    def _find_embedding_column(self) -> Optional[str]:
        """
        Find the embedding column with flexible name matching.
        Handles common typos like 'emmbeding' vs 'embedding'.
        
        Returns:
            Column name if found, None otherwise
        """
        if self.df is None:
            return None
        
        # Exact match first
        candidates = ['embedding 1', 'Embedding 1', 'EMBEDDING 1', 'emmbeding 1', 'Emmbeding 1']
        for col in candidates:
            if col in self.df.columns:
                if col.startswith('emm'):
                    logger.info(f"Using column '{col}' for embeddings (detected typo in column name)")
                return col
        
        # Fuzzy match for common typos - look for any column with 'emb' or 'emm' and '1'
        for col in self.df.columns:
            col_lower = col.lower().replace(' ', '')
            if ('embed' in col_lower or 'emmbed' in col_lower or 'emb' in col_lower) and '1' in col_lower:
                logger.info(f"Using column '{col}' for embeddings (fuzzy match)")
                return col
        
        logger.error(f"No embedding column found. Available columns: {list(self.df.columns)}")
        return None
    
    def extract_seo_metrics(self) -> List[SEOMetrics]:
        """
        Extract SEO metrics from the dataframe
        
        Returns:
            List of SEOMetrics objects
        """
        logger.info("Extracting SEO metrics")
        self.seo_metrics = []
        
        if self.df is None or len(self.df) == 0:
            logger.warning("DataFrame is empty, cannot extract SEO metrics")
            return self.seo_metrics
        
        if 'Internal links 1' not in self.df.columns:
            logger.error("'Internal links 1' column not found in DataFrame")
            return self.seo_metrics
        
        for idx, row in self.df.iterrows():
            metadata = self.parse_internal_links(row.get('Internal links 1', ''))
            
            if metadata:
                actions = []
                for i in [1, 2, 3]:
                    action_key = f'Action {i}'
                    if action_key in metadata:
                        action_val = metadata[action_key]
                        if isinstance(action_val, list):
                            actions.extend(action_val)
                        else:
                            actions.append(str(action_val))
                
                # Helper function to safely convert to int, handling None values
                def safe_int(value, default=0):
                    if value is None:
                        return default
                    try:
                        return int(value)
                    except (ValueError, TypeError):
                        return default
                
                # Helper function to safely convert to float, handling None values
                def safe_float(value, default=0.0):
                    if value is None:
                        return default
                    try:
                        return float(value)
                    except (ValueError, TypeError):
                        return default
                
                metrics = SEOMetrics(
                    url=row['Address'],
                    page_type=str(metadata.get('Page Type', 'unknown')),
                    content_words=safe_int(metadata.get('Content Words'), 0),
                    content_quality=str(metadata.get('Content Quality', 'UNKNOWN')),
                    contextual_links=safe_int(metadata.get('Contextual Links'), 0),
                    template_links=safe_int(metadata.get('Template Links'), 0),
                    external_links=safe_int(metadata.get('External Links'), 0),
                    contextual_density=safe_float(metadata.get('Contextual Density'), 0.0),
                    opportunity_score=safe_int(metadata.get('Opportunity Score'), 0),
                    link_gap=safe_int(metadata.get('Link Gap'), 0),
                    primary_issue=str(metadata.get('Primary Issue', 'No issues detected')),
                    actions=actions
                )
                self.seo_metrics.append(metrics)
        
        logger.info(f"Extracted metrics for {len(self.seo_metrics)} pages")
        return self.seo_metrics
    
    def extract_embeddings(self) -> np.ndarray:
        """
        Extract and process embeddings from the dataframe
        
        Returns:
            2D numpy array of embeddings
        """
        logger.info("Extracting embeddings")
        embeddings_list = []
        valid_indices = []
        
        # Check if DataFrame is empty
        if self.df is None or len(self.df) == 0:
            logger.warning("DataFrame is empty, cannot extract embeddings")
            self.embeddings = None
            return None
        
        # Find embedding column (handles typos)
        embedding_column = self._find_embedding_column()
        if embedding_column is None:
            logger.error("No embedding column found in DataFrame")
            self.embeddings = None
            return None
        
        for idx, row in self.df.iterrows():
            embedding = self.parse_embedding(row.get(embedding_column, ''))
            if embedding is not None and len(embedding) > 0:
                embeddings_list.append(embedding)
                valid_indices.append(idx)
        
        if embeddings_list:
            self.embeddings = np.vstack(embeddings_list)
            self.df = self.df.loc[valid_indices].copy()
            logger.info(f"Extracted {self.embeddings.shape[0]} embeddings with dimension {self.embeddings.shape[1]}")
        else:
            logger.warning("No valid embeddings found")
            self.embeddings = None
            
        return self.embeddings
    
    def perform_clustering(self, n_clusters: int = 10) -> np.ndarray:
        """
        Perform K-means clustering on embeddings
        
        Args:
            n_clusters: Number of clusters to create
            
        Returns:
            Array of cluster labels
        """
        if self.embeddings is None:
            logger.error("Embeddings not extracted. Call extract_embeddings() first")
            return None
        
        # Adjust n_clusters if we have fewer samples
        n_samples = self.embeddings.shape[0]
        n_clusters = min(n_clusters, n_samples)
        
        logger.info(f"Performing K-means clustering with {n_clusters} clusters")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(self.embeddings)
        
        self.df['cluster'] = clusters
        logger.info("Clustering completed")
        
        return clusters
    
    def find_similar_pages(self, url: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Find semantically similar pages to a given URL
        
        Args:
            url: Target URL to find similar pages for
            top_n: Number of similar pages to return
            
        Returns:
            List of (url, similarity_score) tuples
        """
        if self.embeddings is None:
            logger.error("Embeddings not extracted")
            return []
        
        url_indices = self.df[self.df['Address'] == url].index
        if len(url_indices) == 0:
            logger.warning(f"URL not found: {url}")
            return []
        
        idx = url_indices[0]
        target_embedding = self.embeddings[idx].reshape(1, -1)
        
        similarities = cosine_similarity(target_embedding, self.embeddings)[0]
        
        # Get top N similar pages excluding the page itself
        similar_indices = np.argsort(similarities)[::-1][1:top_n+1]
        
        results = [
            (self.df.iloc[i]['Address'], similarities[i])
            for i in similar_indices
        ]
        
        return results
    
    def generate_seo_report(self) -> Dict:
        """
        Generate comprehensive SEO analysis report
        
        Returns:
            Dictionary containing SEO insights and recommendations
        """
        logger.info("Generating SEO report")
        
        if not self.seo_metrics:
            logger.error("SEO metrics not extracted")
            return {'summary': {}, 'error': 'No SEO metrics available'}
        
        total_pages = len(self.seo_metrics)
        
        critical_pages = [m for m in self.seo_metrics if 'CRITICAL' in m.primary_issue]
        low_opportunity = [m for m in self.seo_metrics if m.opportunity_score >= 70]
        zero_contextual = [m for m in self.seo_metrics if m.contextual_links == 0]
        
        quality_dist = defaultdict(int)
        for m in self.seo_metrics:
            quality_dist[m.content_quality] += 1
        
        page_type_dist = defaultdict(int)
        for m in self.seo_metrics:
            page_type_dist[m.page_type] += 1
        
        avg_contextual_links = np.mean([m.contextual_links for m in self.seo_metrics])
        avg_content_words = np.mean([m.content_words for m in self.seo_metrics])
        avg_opportunity_score = np.mean([m.opportunity_score for m in self.seo_metrics])
        
        report = {
            'summary': {
                'total_pages_analyzed': total_pages,
                'critical_issues_count': len(critical_pages),
                'high_opportunity_pages': len(low_opportunity),
                'zero_contextual_links': len(zero_contextual),
                'avg_contextual_links': round(avg_contextual_links, 2),
                'avg_content_words': round(avg_content_words, 2),
                'avg_opportunity_score': round(avg_opportunity_score, 2)
            },
            'content_quality_distribution': dict(quality_dist),
            'page_type_distribution': dict(page_type_dist),
            'top_priority_pages': [
                {
                    'url': m.url,
                    'opportunity_score': m.opportunity_score,
                    'primary_issue': m.primary_issue,
                    'actions': m.actions
                }
                for m in sorted(self.seo_metrics, key=lambda x: x.opportunity_score, reverse=True)[:20]
            ],
            'critical_issues': [
                {
                    'url': m.url,
                    'issue': m.primary_issue,
                    'link_gap': m.link_gap,
                    'actions': m.actions
                }
                for m in critical_pages[:20]
            ]
        }
        
        return report
    
    def generate_semantic_report(self) -> Dict:
        """
        Generate semantic analysis report based on clustering
        
        Returns:
            Dictionary containing semantic insights
        """
        logger.info("Generating semantic report")
        
        if 'cluster' not in self.df.columns or self.df.empty:
            logger.error("Clustering not performed or DataFrame is empty")
            return {'total_clusters': 0, 'cluster_distribution': [], 'error': 'No clustering data available'}
        
        cluster_stats = []
        for cluster_id in sorted(self.df['cluster'].unique()):
            cluster_pages = self.df[self.df['cluster'] == cluster_id]
            
            sample_urls = cluster_pages['Address'].head(5).tolist()
            
            cluster_stats.append({
                'cluster_id': int(cluster_id),
                'page_count': len(cluster_pages),
                'percentage': round(len(cluster_pages) / len(self.df) * 100, 2),
                'sample_urls': sample_urls
            })
        
        report = {
            'total_clusters': len(cluster_stats),
            'cluster_distribution': sorted(cluster_stats, key=lambda x: x['page_count'], reverse=True)
        }
        
        return report
    
    def export_results(self, output_prefix: str = 'seo_analysis'):
        """
        Export analysis results to CSV and JSON files
        
        Args:
            output_prefix: Prefix for output filenames
        """
        logger.info("Exporting results")
        
        if self.seo_metrics:
            seo_df = pd.DataFrame([
                {
                    'URL': m.url,
                    'Page Type': m.page_type,
                    'Content Words': m.content_words,
                    'Content Quality': m.content_quality,
                    'Contextual Links': m.contextual_links,
                    'Template Links': m.template_links,
                    'External Links': m.external_links,
                    'Contextual Density': m.contextual_density,
                    'Opportunity Score': m.opportunity_score,
                    'Link Gap': m.link_gap,
                    'Primary Issue': m.primary_issue,
                    'Action 1': m.actions[0] if len(m.actions) > 0 else '',
                    'Action 2': m.actions[1] if len(m.actions) > 1 else '',
                    'Action 3': m.actions[2] if len(m.actions) > 2 else ''
                }
                for m in self.seo_metrics
            ])
            seo_df.to_csv(f'{output_prefix}_metrics.csv', index=False)
            logger.info(f"Exported SEO metrics to {output_prefix}_metrics.csv")
        else:
            logger.warning("No SEO metrics to export")
        
        seo_report = self.generate_seo_report()
        with open(f'{output_prefix}_seo_report.json', 'w') as f:
            json.dump(seo_report, f, indent=2)
        logger.info(f"Exported SEO report to {output_prefix}_seo_report.json")
        
        if 'cluster' in self.df.columns and not self.df.empty:
            semantic_report = self.generate_semantic_report()
            with open(f'{output_prefix}_semantic_report.json', 'w') as f:
                json.dump(semantic_report, f, indent=2)
            logger.info(f"Exported semantic report to {output_prefix}_semantic_report.json")
            
            self.df[['Address', 'cluster']].to_csv(f'{output_prefix}_clusters.csv', index=False)
            logger.info(f"Exported cluster assignments to {output_prefix}_clusters.csv")
        else:
            logger.warning("No clustering data to export")


def main():
    """Main execution function"""
    
    csv_path = '/home/admin1/Desktop/eximpe/expime.csv'
    analyzer = SEOSemanticAnalyzer(csv_path)
    
    try:
        df = analyzer.load_data()
        if df.empty:
            print("No valid HTML pages found in the data.")
            return
        
        analyzer.extract_seo_metrics()
        embeddings = analyzer.extract_embeddings()
        
        if embeddings is not None:
            clusters = analyzer.perform_clustering(n_clusters=15)
            if clusters is not None:
                semantic_report = analyzer.generate_semantic_report()
                print("\nSemantic Analysis Summary:")
                print(f"Total Clusters: {semantic_report['total_clusters']}")
                print(f"Top 3 largest clusters:")
                for cluster in semantic_report['cluster_distribution'][:3]:
                    print(f"  Cluster {cluster['cluster_id']}: {cluster['page_count']} pages ({cluster['percentage']}%)")
        
        seo_report = analyzer.generate_seo_report()
        print("\nSEO Analysis Summary:")
        if 'error' not in seo_report:
            print(json.dumps(seo_report['summary'], indent=2))
        else:
            print(f"Error: {seo_report['error']}")
        
        analyzer.export_results(output_prefix='eximpe_analysis')
        print("\nAnalysis complete. Results exported to files.")
    
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}")
        print(f"Error: Analysis failed - {str(e)}")


if __name__ == "__main__":
    main()
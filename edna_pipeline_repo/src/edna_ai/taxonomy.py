"""Taxonomic annotation for eDNA sequences."""

from __future__ import annotations
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import re
from collections import Counter
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer
import faiss

class KmerTaxonomyMatcher:
    """Exact k-mer matching for taxonomic annotation."""
    
    def __init__(self, k: int = 8):
        self.k = k
        self.kmer_to_taxa: Dict[str, List[str]] = {}
        self.taxa_info: Dict[str, Dict[str, Any]] = {}
    
    def build_index(self, sequences: List[Tuple[str, str]], taxonomies: List[str]):
        """Build k-mer index from reference sequences."""
        for (seq_id, sequence), taxonomy in zip(sequences, taxonomies):
            # Extract k-mers from sequence
            seq_upper = sequence.upper()
            for i in range(len(seq_upper) - self.k + 1):
                kmer = seq_upper[i:i + self.k]
                if set(kmer) <= {"A", "C", "G", "T"}:
                    if kmer not in self.kmer_to_taxa:
                        self.kmer_to_taxa[kmer] = []
                    self.kmer_to_taxa[kmer].append(taxonomy)
            
            # Store taxonomy info
            self.taxa_info[seq_id] = {
                "taxonomy": taxonomy,
                "sequence": sequence
            }
    
    def query(self, sequences: List[str]) -> List[Optional[str]]:
        """Query sequences against k-mer index."""
        results = []
        
        for sequence in sequences:
            seq_upper = sequence.upper()
            taxa_counts: Counter = Counter()
            
            # Count k-mer matches
            for i in range(len(seq_upper) - self.k + 1):
                kmer = seq_upper[i:i + self.k]
                if kmer in self.kmer_to_taxa:
                    for taxon in self.kmer_to_taxa[kmer]:
                        taxa_counts[taxon] += 1
            
            # Return most common match or None
            if taxa_counts:
                best_match = taxa_counts.most_common(1)[0][0]
                results.append(best_match)
            else:
                results.append(None)
        
        return results

class NaiveBayesTaxonomyClassifier:
    """Naive Bayes classifier for taxonomic annotation."""
    
    def __init__(self, ngram_range: Tuple[int, int] = (3, 6), max_features: int = 10000):
        self.ngram_range = ngram_range
        self.max_features = max_features
        
        self.vectorizer = CountVectorizer(
            analyzer='char',
            ngram_range=ngram_range,
            max_features=max_features,
            lowercase=True
        )
        self.classifier = MultinomialNB(alpha=1.0)
        self.is_fitted = False
    
    def fit(self, sequences: List[str], taxonomies: List[str]):
        """Train classifier on reference sequences."""
        # Convert sequences to character n-grams
        X = self.vectorizer.fit_transform(sequences)
        
        # Train classifier
        self.classifier.fit(X, taxonomies)
        self.is_fitted = True
    
    def predict(self, sequences: List[str], return_proba: bool = False) -> List[str] | Tuple[List[str], np.ndarray]:
        """Predict taxonomies for sequences."""
        if not self.is_fitted:
            raise ValueError("Must call fit() first")
        
        X = self.vectorizer.transform(sequences)
        predictions = self.classifier.predict(X)
        
        if return_proba:
            probabilities = self.classifier.predict_proba(X)
            return predictions.tolist(), probabilities
        
        return predictions.tolist()

class FaissAnnotator:
    """FAISS-based nearest neighbor annotation."""
    
    def __init__(self, dim: int, metric: str = "L2"):
        self.dim = dim
        self.metric = metric
        
        if metric == "L2":
            self.index = faiss.IndexFlatL2(dim)
        elif metric == "IP":  # Inner product (cosine after normalization)
            self.index = faiss.IndexFlatIP(dim)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        self.labels: List[str] = []
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, labels: List[str]):
        """Build FAISS index from reference embeddings."""
        if X.shape[1] != self.dim:
            raise ValueError(f"Expected {self.dim} dimensions, got {X.shape[1]}")
        
        # Normalize if using inner product
        if self.metric == "IP":
            X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        
        self.index.add(X.astype('float32'))
        self.labels = labels
        self.is_fitted = True
    
    def query(self, Q: np.ndarray, k: int = 5) -> List[List[Tuple[str, float]]]:
        """Query embeddings against index."""
        if not self.is_fitted:
            raise ValueError("Must call fit() first")
        
        # Normalize if using inner product
        if self.metric == "IP":
            Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-8)
        
        distances, indices = self.index.search(Q.astype('float32'), k)
        
        results = []
        for i in range(len(Q)):
            matches = []
            for j in range(k):
                if indices[i, j] != -1 and indices[i, j] < len(self.labels):
                    label = self.labels[indices[i, j]]
                    distance = float(distances[i, j])
                    matches.append((label, distance))
            results.append(matches)
        
        return results

class TaxonomyCascade:
    """Complete taxonomic annotation cascade."""
    
    def __init__(
        self,
        kmer_k: int = 8,
        faiss_dim: int = 64,
        min_identity: float = 0.90,
        top_k: int = 5
    ):
        self.kmer_k = kmer_k
        self.faiss_dim = faiss_dim
        self.min_identity = min_identity
        self.top_k = top_k
        
        # Initialize components
        self.kmer_matcher = KmerTaxonomyMatcher(k=kmer_k)
        self.nb_classifier = NaiveBayesTaxonomyClassifier()
        self.faiss_annotator = FaissAnnotator(dim=faiss_dim)
        
        self.is_fitted = False
    
    def fit(
        self,
        ref_sequences: List[Tuple[str, str]],
        ref_taxonomies: List[str],
        ref_embeddings: np.ndarray
    ):
        """Train all annotation components."""
        sequences = [seq for _, seq in ref_sequences]
        
        # Train components
        self.kmer_matcher.build_index(ref_sequences, ref_taxonomies)
        self.nb_classifier.fit(sequences, ref_taxonomies)
        self.faiss_annotator.fit(ref_embeddings, ref_taxonomies)
        
        self.is_fitted = True
    
    def annotate(
        self,
        sequences: List[str],
        embeddings: np.ndarray,
        sequence_ids: List[str]
    ) -> pd.DataFrame:
        """Run complete annotation cascade."""
        if not self.is_fitted:
            raise ValueError("Must call fit() first")
        
        results = pd.DataFrame({
            "sequence_id": sequence_ids,
            "sequence": sequences
        })
        
        # Step 1: Exact k-mer matching
        kmer_matches = self.kmer_matcher.query(sequences)
        results["kmer_match"] = kmer_matches
        
        # Step 2: Naive Bayes classification
        nb_predictions, nb_proba = self.nb_classifier.predict(sequences, return_proba=True)
        results["nb_prediction"] = nb_predictions
        results["nb_confidence"] = np.max(nb_proba, axis=1)
        
        # Step 3: FAISS nearest neighbor
        faiss_results = self.faiss_annotator.query(embeddings, k=self.top_k)
        
        faiss_annotations = []
        faiss_distances = []
        
        for matches in faiss_results:
            if matches:
                best_match, best_distance = matches[0]
                faiss_annotations.append(best_match)
                faiss_distances.append(best_distance)
            else:
                faiss_annotations.append(None)
                faiss_distances.append(float('inf'))
        
        results["faiss_match"] = faiss_annotations
        results["faiss_distance"] = faiss_distances
        
        # Final annotation decision
        final_annotations = []
        confidence_scores = []
        methods_used = []
        
        for i in range(len(sequences)):
            # Priority cascade
            if kmer_matches[i] is not None:
                final_annotations.append(kmer_matches[i])
                confidence_scores.append(1.0)
                methods_used.append("exact_kmer")
            elif results.loc[i, "nb_confidence"] > 0.8:
                final_annotations.append(nb_predictions[i])
                confidence_scores.append(results.loc[i, "nb_confidence"])
                methods_used.append("naive_bayes")
            elif faiss_distances[i] < self.min_identity:
                final_annotations.append(faiss_annotations[i])
                confidence_scores.append(1.0 - faiss_distances[i] / 10.0)  # Normalize distance
                methods_used.append("faiss_similarity")
            else:
                final_annotations.append("Unknown")
                confidence_scores.append(0.0)
                methods_used.append("unknown")
        
        results["final_annotation"] = final_annotations
        results["confidence"] = confidence_scores
        results["method"] = methods_used
        
        return results

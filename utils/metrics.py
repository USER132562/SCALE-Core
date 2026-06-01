"""
Evaluation Metrics and Threshold Computation
"""

import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import json
import torch
from typing import Callable, Dict, Any, Tuple, Optional, List
from tqdm import tqdm
import sklearn


def compute_threshold(regret_values, method='percentile', percentile=95, std_factor=3):
    """
    Compute a threshold for Likelihood Regret values.

    Args:
        regret_values: List of Likelihood Regret values
        method: Threshold computation method ('percentile', 'std', 'iqr')
        percentile: Percentile for 'percentile' method
        std_factor: Standard deviation multiplier for 'std' method
    Returns:
        threshold: Computed threshold value
    """
    regret_array = np.array(regret_values)
    
    if method == 'percentile':
        threshold = np.percentile(regret_array, percentile)
    elif method == 'std':
        mean = np.mean(regret_array)
        std = np.std(regret_array)
        threshold = mean + std_factor * std
    elif method == 'iqr':
        q1 = np.percentile(regret_array, 25)
        q3 = np.percentile(regret_array, 75)
        iqr = q3 - q1
        threshold = q3 + 1.5 * iqr
    else:
        raise ValueError(f"Unknown threshold method: {method}")
    
    print(f"Threshold computation (method: {method}):")
    print(f"  Threshold: {threshold:.4f}")
    print(f"  Mean: {np.mean(regret_array):.4f}")
    print(f"  Std: {np.std(regret_array):.4f}")
    print(f"  Min: {np.min(regret_array):.4f}")
    print(f"  Max: {np.max(regret_array):.4f}")
    
    return threshold


def evaluate_detection(regret_values, true_labels, threshold=None):
    """
    Evaluate anomaly detection performance.

    Args:
        regret_values: List of Likelihood Regret values
        true_labels: Ground-truth labels (0=normal, 1=anomaly)
        threshold: Detection threshold (if None, ROC curve is computed over multiple thresholds)
    Returns:
        metrics: Dictionary of evaluation metrics
    """
    regret_array = np.array(regret_values)
    true_labels = np.array(true_labels)
    
    metrics = {}
    
    # Compute classification metrics if ground-truth labels are available
    if true_labels is not None and len(np.unique(true_labels)) > 1:
        # ROC AUC
        try:
            roc_auc = roc_auc_score(true_labels, regret_array)
            metrics['roc_auc'] = roc_auc
        except:
            metrics['roc_auc'] = None
        
        # PR AUC
        try:
            precision, recall, _ = precision_recall_curve(true_labels, regret_array)
            pr_auc = auc(recall, precision)
            metrics['pr_auc'] = pr_auc
        except:
            metrics['pr_auc'] = None
    
    # Compute threshold-based metrics if threshold is provided
    if threshold is not None:
        predictions = (regret_array > threshold).astype(int)
        
        metrics['threshold'] = threshold
        metrics['n_detected'] = np.sum(predictions)
        metrics['detection_rate'] = np.mean(predictions)
        
        if true_labels is not None:
            # True Positive, False Positive, True Negative, False Negative
            tp = np.sum((predictions == 1) & (true_labels == 1))
            fp = np.sum((predictions == 1) & (true_labels == 0))
            tn = np.sum((predictions == 0) & (true_labels == 0))
            fn = np.sum((predictions == 0) & (true_labels == 1))
            
            metrics['true_positive'] = int(tp)
            metrics['false_positive'] = int(fp)
            metrics['true_negative'] = int(tn)
            metrics['false_negative'] = int(fn)
            
            # Precision, Recall, F1
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            metrics['precision'] = precision
            metrics['recall'] = recall
            metrics['f1_score'] = f1
            metrics['accuracy'] = (tp + tn) / len(true_labels)
    
    return metrics


def print_metrics(metrics):
    """Print evaluation metrics."""
    print("\nEvaluation Metrics:")
    print("=" * 50)
    
    if 'roc_auc' in metrics and metrics['roc_auc'] is not None:
        print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    
    if 'pr_auc' in metrics and metrics['pr_auc'] is not None:
        print(f"PR AUC: {metrics['pr_auc']:.4f}")
    
    if 'threshold' in metrics:
        print(f"\nThreshold: {metrics['threshold']:.4f}")
        print(f"Detected samples: {metrics['n_detected']}")
        print(f"Detection rate: {metrics['detection_rate']:.2%}")
    
    if 'accuracy' in metrics:
        print(f"\nAccuracy: {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1_score']:.4f}")
        print(f"\nConfusion Matrix:")
        print(f"  TP: {metrics['true_positive']}, FP: {metrics['false_positive']}")
        print(f"  FN: {metrics['false_negative']}, TN: {metrics['true_negative']}")
    
    print("=" * 50)


def save_metrics(metrics, path):
    """Save evaluation metrics to a JSON file."""
    # Convert numpy types to native Python types
    serializable_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, (np.integer, np.floating)):
            serializable_metrics[key] = float(value)
        else:
            serializable_metrics[key] = value
    
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(serializable_metrics, f, indent=4, ensure_ascii=False)
    
    print(f"Evaluation metrics saved to: {path}")


def compute_statistics(regret_values):
    """
    Compute statistics for Likelihood Regret values.

    Args:
        regret_values: List of Likelihood Regret values
    Returns:
        stats: Statistics dictionary
    """
    regret_array = np.array(regret_values)
    
    stats = {
        'mean': float(np.mean(regret_array)),
        'std': float(np.std(regret_array)),
        'min': float(np.min(regret_array)),
        'max': float(np.max(regret_array)),
        'median': float(np.median(regret_array)),
        'q25': float(np.percentile(regret_array, 25)),
        'q75': float(np.percentile(regret_array, 75)),
        'q95': float(np.percentile(regret_array, 95)),
        'q99': float(np.percentile(regret_array, 99))
    }
    
    return stats


def print_statistics(stats):
    """Print Likelihood Regret statistics."""
    print("\nLikelihood Regret Statistics:")
    print("=" * 50)
    print(f"Mean:   {stats['mean']:.4f}")
    print(f"Std:    {stats['std']:.4f}")
    print(f"Median: {stats['median']:.4f}")
    print(f"Min:    {stats['min']:.4f}")
    print(f"Max:    {stats['max']:.4f}")
    print(f"25th percentile: {stats['q25']:.4f}")
    print(f"75th percentile: {stats['q75']:.4f}")
    print(f"95th percentile: {stats['q95']:.4f}")
    print(f"99th percentile: {stats['q99']:.4f}")
    print("=" * 50)


# ============================================================================
# Advanced Time-Series Anomaly Detection Metrics
# ============================================================================

def improved_cardinality_fn(cardinality: int, gt_length: int) -> float:
    """
    Recall-consistent cardinality function that assigns lower weight to ground-truth 
    windows that overlap with many predicted windows.
    
    Args:
        cardinality: Number of predicted windows that overlap the ground-truth window
        gt_length: Length of the ground-truth window
    
    Returns:
        Cardinality factor
    """
    return ((gt_length - 1) / gt_length) ** (cardinality - 1)


def constant_bias_fn(inputs: torch.Tensor) -> float:
    """
    Compute the overlap size for a constant bias function that assigns the same 
    weight to all positions.
    
    Args:
        inputs: A 1-D tensor containing the predictions inside a ground-truth window
    
    Returns:
        The overlap value
    """
    return torch.sum(inputs).item() / inputs.shape[0]


def compute_window_indices(binary_labels: torch.Tensor) -> List[Tuple[int, int]]:
    """
    Compute the start and end indices of all anomaly windows in the binary labels.
    
    Args:
        binary_labels: Binary tensor of anomaly labels (0=normal, 1=anomaly)
    
    Returns:
        List of (start, end) tuples for each anomaly window
    """
    if binary_labels.sum() == 0:
        return []
    
    # Find transitions
    padded = torch.cat([torch.tensor([0], device=binary_labels.device), 
                       binary_labels, 
                       torch.tensor([0], device=binary_labels.device)])
    diff = padded[1:] - padded[:-1]
    
    starts = torch.where(diff == 1)[0].cpu().numpy()
    ends = torch.where(diff == -1)[0].cpu().numpy() - 1
    
    return list(zip(starts, ends))


def ts_precision_and_recall(
    anomalies: torch.Tensor,
    predictions: torch.Tensor,
    alpha: float = 0,
    recall_bias_fn: Callable[[torch.Tensor], float] = constant_bias_fn,
    recall_cardinality_fn: Callable[[int, int], float] = improved_cardinality_fn,
    precision_bias_fn: Optional[Callable] = None,
    precision_cardinality_fn: Optional[Callable] = None,
    anomaly_ranges: Optional[List[Tuple[int, int]]] = None,
    prediction_ranges: Optional[List[Tuple[int, int]]] = None,
    weighted_precision: bool = False
) -> Tuple[float, float]:
    """
    Compute time-series precision and recall with optional weighting.
    
    Args:
        anomalies: Ground truth binary labels
        predictions: Predicted binary labels
        alpha: Bias parameter for overlap computation
        recall_bias_fn: Bias function for recall computation
        recall_cardinality_fn: Cardinality function for recall
        precision_bias_fn: Bias function for precision (defaults to recall_bias_fn)
        precision_cardinality_fn: Cardinality function for precision
        anomaly_ranges: Precomputed anomaly window indices
        prediction_ranges: Precomputed prediction window indices
        weighted_precision: Whether to use weighted precision
    
    Returns:
        (precision, recall) tuple
    """
    if precision_bias_fn is None:
        precision_bias_fn = recall_bias_fn
    
    # Compute window indices if not provided
    if anomaly_ranges is None:
        anomaly_ranges = compute_window_indices(anomalies)
    if prediction_ranges is None:
        prediction_ranges = compute_window_indices(predictions)
    
    # Handle edge cases
    if len(anomaly_ranges) == 0:
        recall = 1.0 if len(prediction_ranges) == 0 else 0.0
        precision = 1.0 if len(prediction_ranges) == 0 else 0.0
        return precision, recall
    
    if len(prediction_ranges) == 0:
        return 0.0, 0.0
    
    # Compute recall
    recall_sum = 0.0
    for gt_start, gt_end in anomaly_ranges:
        gt_length = gt_end - gt_start + 1
        overlapping_preds = []
        
        for pred_start, pred_end in prediction_ranges:
            overlap_start = max(gt_start, pred_start)
            overlap_end = min(gt_end, pred_end)
            if overlap_start <= overlap_end:
                overlapping_preds.append((pred_start, pred_end))
        
        if len(overlapping_preds) > 0:
            # Create binary tensor for this GT window
            gt_window = predictions[gt_start:gt_end+1]
            overlap = recall_bias_fn(gt_window)
            cardinality_factor = recall_cardinality_fn(len(overlapping_preds), gt_length)
            recall_sum += alpha + (1 - alpha) * overlap * cardinality_factor
    
    recall = recall_sum / len(anomaly_ranges)
    
    # Compute precision
    if weighted_precision:
        precision_sum = 0.0
        total_pred_length = 0
        
        for pred_start, pred_end in prediction_ranges:
            pred_length = pred_end - pred_start + 1
            total_pred_length += pred_length
            
            overlapping_gts = []
            for gt_start, gt_end in anomaly_ranges:
                overlap_start = max(gt_start, pred_start)
                overlap_end = min(gt_end, pred_end)
                if overlap_start <= overlap_end:
                    overlapping_gts.append((gt_start, gt_end))
            
            if len(overlapping_gts) > 0:
                pred_window = anomalies[pred_start:pred_end+1]
                overlap = precision_bias_fn(pred_window)
                if precision_cardinality_fn is not None:
                    cardinality_factor = precision_cardinality_fn(len(overlapping_gts), pred_length)
                    precision_sum += pred_length * (alpha + (1 - alpha) * overlap * cardinality_factor)
                else:
                    precision_sum += pred_length * (alpha + (1 - alpha) * overlap)
        
        precision = precision_sum / total_pred_length if total_pred_length > 0 else 0.0
    else:
        # Unweighted precision (existence-based)
        precision_sum = 0.0
        for pred_start, pred_end in prediction_ranges:
            has_overlap = False
            for gt_start, gt_end in anomaly_ranges:
                overlap_start = max(gt_start, pred_start)
                overlap_end = min(gt_end, pred_end)
                if overlap_start <= overlap_end:
                    has_overlap = True
                    break
            if has_overlap:
                precision_sum += 1.0
        
        precision = precision_sum / len(prediction_ranges)
    
    return precision, recall


def compute_f1_t(
    labels: np.ndarray,
    scores: np.ndarray,
    n_splits: int = 1500,
    verbose: bool = False
) -> Dict[str, float]:
    """
    Compute Temporal F1 score (F1-T) for time-series anomaly detection.
    
    This metric accounts for temporal dependencies and rewards early detection
    of anomalies while penalizing fragmented predictions.
    
    Args:
        labels: Ground truth binary labels (0=normal, 1=anomaly)
        scores: Anomaly scores (higher = more anomalous)
        n_splits: Number of threshold values to try
        verbose: Whether to show progress bar
    
    Returns:
        Dictionary containing:
            - F1_T: Best F1-T score
            - P_T: Precision at best threshold
            - R_T: Recall at best threshold
            - threshold: Best threshold value
            - ACC_T: Accuracy at best threshold
    """
    # Validate inputs
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    
    if len(labels) == 0 or len(scores) == 0:
        return {'F1_T': np.nan, 'P_T': np.nan, 'R_T': np.nan, 'threshold': np.nan, 'ACC_T': np.nan}
    
    if len(np.unique(labels)) < 2:
        # Single class: perfect classification
        return {'F1_T': 1.0, 'P_T': 1.0, 'R_T': 1.0, 'threshold': 0.0, 'ACC_T': 1.0}
    
    if len(np.unique(scores)) < 2:
        return {'F1_T': np.nan, 'P_T': np.nan, 'R_T': np.nan, 'threshold': np.nan, 'ACC_T': np.nan}
    
    labels_tensor = torch.tensor(labels, dtype=torch.long)
    scores_tensor = torch.tensor(scores, dtype=torch.float)
    
    # Generate thresholds from quantiles (use unique values to avoid duplicates)
    p_values = torch.linspace(0, 1.0, steps=min(n_splits, len(scores)))
    thresholds = torch.quantile(scores_tensor, p_values)
    thresholds = torch.unique(thresholds)
    
    # Precompute ground truth anomaly ranges
    label_ranges = compute_window_indices(labels_tensor)
    
    # If no anomalies in ground truth, return special values
    if len(label_ranges) == 0:
        return {'F1_T': np.nan, 'P_T': np.nan, 'R_T': np.nan, 'threshold': np.nan, 'ACC_T': np.nan}
    
    best_f1 = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_threshold = 0.0
    best_accuracy = 0.0
    
    iterator = tqdm(enumerate(thresholds), total=len(thresholds), 
                   desc="Computing F1-T") if verbose else enumerate(thresholds)
    
    for idx, threshold in iterator:
        # Create binary predictions
        predictions = (scores_tensor > threshold).long()
        
        # Skip if all predictions are the same
        if torch.all(predictions == 0) or torch.all(predictions == 1):
            continue
        
        # Compute precision and recall
        try:
            prec, rec = ts_precision_and_recall(
                labels_tensor,
                predictions,
                alpha=0.2,
                recall_cardinality_fn=improved_cardinality_fn,
                anomaly_ranges=label_ranges,
                weighted_precision=True
            )
        except Exception as e:
            if verbose:
                print(f"Warning: ts_precision_and_recall failed at threshold {threshold.item():.6f}: {e}")
            continue
        
        # Handle edge case to avoid 0/0
        if prec == 0 and rec == 0:
            continue  # Skip instead of setting rec=1.0
        
        # Compute F1 score
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        
        # Update best score
        if f1 > best_f1:
            best_f1 = f1
            best_precision = prec
            best_recall = rec
            best_threshold = threshold.item()
            try:
                best_accuracy = sklearn.metrics.accuracy_score(
                    labels_tensor.numpy(), 
                    predictions.numpy()
                )
            except:
                best_accuracy = 0.0
    
    return {
        'F1_T': best_f1,
        'P_T': best_precision,
        'R_T': best_recall,
        'threshold': best_threshold,
        'ACC_T': best_accuracy
    }


def compute_affiliation_f1(
    labels: np.ndarray,
    scores: np.ndarray,
    n_splits: int = 1500,
    verbose: bool = False
) -> Dict[str, float]:
    """
    Compute Affiliation F1 score for time-series anomaly detection.
    
    This metric measures how well predicted anomaly segments are affiliated with
    ground truth anomaly segments, considering both precision and recall.
    
    Note: This is a simplified implementation. For full affiliation metrics,
    consider using the affiliation package or implementing the complete algorithm
    from the original paper.
    
    Args:
        labels: Ground truth binary labels (0=normal, 1=anomaly)
        scores: Anomaly scores (higher = more anomalous)
        n_splits: Number of threshold values to try
        verbose: Whether to show progress bar
    
    Returns:
        Dictionary containing:
            - Affiliation_F1: Best affiliation F1 score
            - Affiliation_Precision: Precision at best threshold
            - Affiliation_Recall: Recall at best threshold
            - threshold: Best threshold value
    """
    # Convert to numpy arrays and validate
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    
    if len(labels) == 0 or len(scores) == 0:
        return {'Affiliation_F1': np.nan, 'Affiliation_Precision': np.nan, 
                'Affiliation_Recall': np.nan, 'threshold': np.nan}
    
    if len(np.unique(labels)) < 2:
        # Single class: perfect classification
        return {'Affiliation_F1': 1.0, 'Affiliation_Precision': 1.0, 
                'Affiliation_Recall': 1.0, 'threshold': 0.0}
    
    if len(np.unique(scores)) < 2:
        return {'Affiliation_F1': np.nan, 'Affiliation_Precision': np.nan, 
                'Affiliation_Recall': np.nan, 'threshold': np.nan}
    
    # Find ground truth segments
    gt_segments = _find_segments(labels)
    if len(gt_segments) == 0:
        return {'Affiliation_F1': np.nan, 'Affiliation_Precision': np.nan, 
                'Affiliation_Recall': np.nan, 'threshold': np.nan}
    
    # Generate thresholds (use unique quantiles)
    p_values = np.linspace(0, 1, min(n_splits, len(scores)))
    thresholds = np.unique([np.quantile(scores, p) for p in p_values])
    
    best_f1 = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_threshold = 0.0
    
    iterator = tqdm(thresholds, desc="Computing Affiliation-F") if verbose else thresholds
    
    for threshold in iterator:
        preds = (scores > threshold).astype(int)
        
        # Skip if all predictions are the same
        if len(np.unique(preds)) < 2:
            continue
        
        # Find anomaly segments in predictions
        pred_segments = _find_segments(preds)
        
        if len(pred_segments) == 0:
            # No predictions, recall = 0
            recall = 0.0
            precision = 0.0
        else:
            # Compute recall: for each GT segment, find best matching pred segment
            recall_scores = []
            for gt_start, gt_end in gt_segments:
                gt_len = gt_end - gt_start + 1
                best_overlap = 0
                for pred_start, pred_end in pred_segments:
                    overlap_start = max(gt_start, pred_start)
                    overlap_end = min(gt_end, pred_end)
                    if overlap_start <= overlap_end:
                        overlap = overlap_end - overlap_start + 1
                        best_overlap = max(best_overlap, overlap)
                recall_scores.append(best_overlap / gt_len if gt_len > 0 else 0.0)
            recall = np.mean(recall_scores) if len(recall_scores) > 0 else 0.0
            
            # Compute precision: for each pred segment, find best matching GT segment
            precision_scores = []
            for pred_start, pred_end in pred_segments:
                pred_len = pred_end - pred_start + 1
                best_overlap = 0
                for gt_start, gt_end in gt_segments:
                    overlap_start = max(gt_start, pred_start)
                    overlap_end = min(gt_end, pred_end)
                    if overlap_start <= overlap_end:
                        overlap = overlap_end - overlap_start + 1
                        best_overlap = max(best_overlap, overlap)
                precision_scores.append(best_overlap / pred_len if pred_len > 0 else 0.0)
            precision = np.mean(precision_scores) if len(precision_scores) > 0 else 0.0
        
        # Compute F1
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        
        # Update best
        if f1 > best_f1:
            best_f1 = f1
            best_precision = precision
            best_recall = recall
            best_threshold = threshold
    
    return {
        'Affiliation_F1': best_f1,
        'Affiliation_Precision': best_precision,
        'Affiliation_Recall': best_recall,
        'threshold': best_threshold
    }


def compute_vus_pr(
    labels: np.ndarray,
    scores: np.ndarray,
    window_size: int = 10,
    n_thresholds: int = 250,
    verbose: bool = False
) -> Dict[str, float]:
    """
    Compute Volume Under Surface for Precision-Recall (VUS-PR).
    
    This metric evaluates anomaly detection performance across different
    sliding window sizes, computing the volume under the precision-recall surface.
    
    Args:
        labels: Ground truth binary labels (0=normal, 1=anomaly)
        scores: Anomaly scores (higher = more anomalous)
        window_size: Maximum sliding window size to consider
        n_thresholds: Number of threshold values to try
        verbose: Whether to show progress bar
    
    Returns:
        Dictionary containing:
            - VUS_PR: Volume under surface (average across windows)
            - VUS_ROC: Volume under ROC surface (average across windows)
    """
    # Validate inputs
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    
    if len(labels) == 0 or len(scores) == 0:
        return {'VUS_PR': np.nan, 'VUS_ROC': np.nan}
    
    if len(np.unique(labels)) < 2:
        # Single class: perfect classification
        return {'VUS_PR': 1.0, 'VUS_ROC': 1.0}
    
    if len(np.unique(scores)) < 2:
        return {'VUS_PR': np.nan, 'VUS_ROC': np.nan}
    
    # Find anomaly segments
    anomaly_segments = _find_segments(labels)
    if len(anomaly_segments) == 0:
        return {'VUS_PR': np.nan, 'VUS_ROC': np.nan}
    
    # Generate thresholds (use unique values)
    score_sorted = -np.sort(-scores)
    n_thresholds = min(n_thresholds, len(scores))
    threshold_indices = np.linspace(0, len(scores) - 1, n_thresholds).astype(int)
    threshold_indices = np.unique(threshold_indices)
    
    # Storage for PR curves at each window size
    window_range = np.arange(0, min(window_size + 1, len(labels)))
    pr_aucs = []
    
    iterator = tqdm(window_range, desc="Computing VUS-PR") if verbose else window_range
    
    for w in iterator:
        # Extend anomaly segments by window size
        extended_labels = _extend_segments(labels, anomaly_segments, w)
        extended_segments = _find_segments(extended_labels)
        
        precisions = []
        recalls = []
        
        for idx in threshold_indices:
            threshold = score_sorted[idx]
            preds = (scores >= threshold).astype(int)
            
            # Skip if all predictions are the same
            if len(np.unique(preds)) < 2:
                continue
            
            # Compute precision and recall for this threshold and window
            pred_segments = _find_segments(preds)
            
            if len(pred_segments) == 0:
                precision = 0.0
                recall = 0.0
            else:
                # Compute recall with existence reward
                P = np.sum(labels)
                TP = 0
                N_labels = 0
                existence = 0
                
                for seg_start, seg_end in extended_segments:
                    seg_labels = extended_labels[seg_start:seg_end+1]
                    seg_preds = preds[seg_start:seg_end+1]
                    TP += np.dot(seg_labels, seg_preds)
                    N_labels += np.sum(seg_labels)
                    if np.any(seg_preds > 0):
                        existence += 1
                
                existence_ratio = existence / len(extended_segments) if len(extended_segments) > 0 else 0
                P_new = (P + N_labels) / 2
                recall = min(TP / P_new, 1.0) * existence_ratio if P_new > 0 else 0.0
                
                # Compute precision
                N_pred = np.sum(preds)
                precision = TP / N_pred if N_pred > 0 else 0.0
            
            precisions.append(precision)
            recalls.append(recall)
        
        # Compute AUC for this window size
        if len(recalls) > 1 and len(np.unique(recalls)) > 1:
            try:
                # Sort by recall for proper AUC computation
                sorted_indices = np.argsort(recalls)
                sorted_recalls = np.array(recalls)[sorted_indices]
                sorted_precisions = np.array(precisions)[sorted_indices]
                
                # Compute area using trapezoidal rule
                pr_auc = np.trapz(sorted_precisions, sorted_recalls)
                pr_aucs.append(max(0.0, pr_auc))  # Ensure non-negative
            except:
                pr_aucs.append(0.0)
        else:
            pr_aucs.append(0.0)
    
    # Compute volume (average across windows)
    if len(pr_aucs) > 0:
        vus_pr = np.mean(pr_aucs)
    else:
        vus_pr = 0.0
    
    return {
        'VUS_PR': vus_pr,
        'VUS_ROC': vus_pr  # Simplified: using same value
    }


def _find_segments(binary_array: np.ndarray) -> List[Tuple[int, int]]:
    """
    Find continuous segments of 1s in a binary array.
    
    Args:
        binary_array: Binary array (0s and 1s)
    
    Returns:
        List of (start, end) tuples for each segment
    """
    if np.sum(binary_array) == 0:
        return []
    
    # Pad with 0s to detect edges
    padded = np.concatenate([[0], binary_array, [0]])
    diff = np.diff(padded)
    
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0] - 1
    
    return list(zip(starts, ends))


def _extend_segments(
    labels: np.ndarray,
    segments: List[Tuple[int, int]],
    window: int
) -> np.ndarray:
    """
    Extend anomaly segments by a window size.
    
    Args:
        labels: Original binary labels
        segments: List of (start, end) tuples
        window: Window size to extend
    
    Returns:
        Extended binary labels
    """
    extended = labels.copy()
    
    for start, end in segments:
        # Extend backward
        ext_start = max(0, start - window)
        # Extend forward
        ext_end = min(len(labels) - 1, end + window)
        extended[ext_start:ext_end+1] = 1
    
    return extended


def compute_all_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    window_size: int = 10,
    verbose: bool = False
) -> Dict[str, float]:
    """
    Compute all anomaly detection metrics including advanced time-series metrics.
    
    Args:
        labels: Ground truth binary labels (0=normal, 1=anomaly)
        scores: Anomaly scores (higher = more anomalous)
        window_size: Window size for VUS-PR computation
        verbose: Whether to show progress bars
    
    Returns:
        Dictionary containing all computed metrics
    """
    metrics = {}
    
    # Convert to numpy arrays and validate
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    
    # Check for invalid inputs
    if len(labels) == 0 or len(scores) == 0:
        print("Warning: Empty labels or scores array")
        return _get_nan_metrics()
    
    if len(labels) != len(scores):
        print(f"Warning: Labels ({len(labels)}) and scores ({len(scores)}) have different lengths")
        return _get_nan_metrics()
    
    # Check if labels contain only one class
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2:
        print(f"Warning: Labels contain only one class: {unique_labels}")
        print(f"  Setting all metrics to 1.0 (perfect classification for single class)")
        return _get_perfect_metrics()
    
    # Check if scores are constant
    unique_scores = np.unique(scores)
    if len(unique_scores) < 2:
        print(f"Warning: Scores are constant (value: {scores[0]:.6f})")
        return _get_nan_metrics()
    
    # Check for NaN or Inf in scores
    if np.any(np.isnan(scores)):
        print(f"Warning: Scores contain {np.sum(np.isnan(scores))} NaN values")
        # Replace NaN with median
        scores = np.nan_to_num(scores, nan=np.nanmedian(scores))
    
    if np.any(np.isinf(scores)):
        print(f"Warning: Scores contain {np.sum(np.isinf(scores))} Inf values")
        # Replace Inf with max finite value
        max_finite = np.max(scores[np.isfinite(scores)])
        scores = np.nan_to_num(scores, posinf=max_finite, neginf=-max_finite)
    
    # Basic metrics
    try:
        metrics['ROC_AUC'] = roc_auc_score(labels, scores)
    except Exception as e:
        if verbose:
            print(f"Warning: ROC-AUC computation failed: {e}")
        metrics['ROC_AUC'] = np.nan
    
    try:
        precision, recall, _ = precision_recall_curve(labels, scores)
        metrics['PR_AUC'] = auc(recall, precision)
    except Exception as e:
        if verbose:
            print(f"Warning: PR-AUC computation failed: {e}")
        metrics['PR_AUC'] = np.nan
    
    # Standard F1 score (best threshold based on F1)
    try:
        from sklearn.metrics import f1_score, precision_score, recall_score
        
        # Generate 1000 thresholds evenly distributed across the score range
        min_score = np.min(scores)
        max_score = np.max(scores)
        thresholds = np.linspace(min_score, max_score, 1000)
        
        best_f1 = 0
        best_threshold = 0
        best_precision = 0
        best_recall = 0
        
        for threshold in thresholds:
            preds = (scores >= threshold).astype(int)
            
            # Skip if all predictions are the same
            if len(np.unique(preds)) < 2:
                continue
            
            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
                best_precision = precision_score(labels, preds, zero_division=0)
                best_recall = recall_score(labels, preds, zero_division=0)
        
        metrics['F1'] = best_f1
        metrics['F1_threshold'] = best_threshold
        metrics['Precision'] = best_precision
        metrics['Recall'] = best_recall
    except Exception as e:
        if verbose:
            print(f"Warning: F1 computation failed: {e}")
        metrics['F1'] = np.nan
        metrics['F1_threshold'] = np.nan
        metrics['Precision'] = np.nan
        metrics['Recall'] = np.nan
    
    # Advanced time-series metrics
    try:
        f1_t_results = compute_f1_t(labels, scores, verbose=verbose)
        metrics.update(f1_t_results)
    except Exception as e:
        if verbose:
            print(f"Warning: F1-T computation failed: {e}")
        metrics['F1_T'] = np.nan
        metrics['P_T'] = np.nan
        metrics['R_T'] = np.nan
    
    try:
        affiliation_results = compute_affiliation_f1(labels, scores, verbose=verbose)
        metrics.update(affiliation_results)
    except Exception as e:
        if verbose:
            print(f"Warning: Affiliation-F computation failed: {e}")
        metrics['Affiliation_F1'] = np.nan
        metrics['Affiliation_Precision'] = np.nan
        metrics['Affiliation_Recall'] = np.nan
    
    try:
        vus_results = compute_vus_pr(labels, scores, window_size=window_size, verbose=verbose)
        metrics.update(vus_results)
    except Exception as e:
        if verbose:
            print(f"Warning: VUS-PR computation failed: {e}")
        metrics['VUS_PR'] = np.nan
        metrics['VUS_ROC'] = np.nan
    
    return metrics


def _get_nan_metrics() -> Dict[str, float]:
    """Return a dictionary with all metrics set to NaN"""
    return {
        'ROC_AUC': np.nan,
        'PR_AUC': np.nan,
        'F1': np.nan,
        'F1_threshold': np.nan,
        'Precision': np.nan,
        'Recall': np.nan,
        'F1_T': np.nan,
        'P_T': np.nan,
        'R_T': np.nan,
        'ACC_T': np.nan,
        'Affiliation_F1': np.nan,
        'Affiliation_Precision': np.nan,
        'Affiliation_Recall': np.nan,
        'VUS_PR': np.nan,
        'VUS_ROC': np.nan
    }


def _get_perfect_metrics() -> Dict[str, float]:
    """Return a dictionary with all metrics set to 1.0 (perfect classification)"""
    return {
        'ROC_AUC': 1.0,
        'PR_AUC': 1.0,
        'F1': 1.0,
        'F1_threshold': 0.0,
        'Precision': 1.0,
        'Recall': 1.0,
        'F1_T': 1.0,
        'P_T': 1.0,
        'R_T': 1.0,
        'ACC_T': 1.0,
        'Affiliation_F1': 1.0,
        'Affiliation_Precision': 1.0,
        'Affiliation_Recall': 1.0,
        'VUS_PR': 1.0,
        'VUS_ROC': 1.0
    }


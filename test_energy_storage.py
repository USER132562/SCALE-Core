"""
Test script for the processed_energy_storage dataset with the online MoE framework.

This script is dedicated to running online anomaly detection experiments
on the energy storage benchmark datasets.
"""

import os
import sys
import numpy as np
import pandas as pd
import argparse
import json
import torch
from pathlib import Path
import time
import subprocess
import yaml

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

from core import OnlineMoEDetector
from models.masked_causal_vae_tcn import MaskedCausalVAE_TCN
from utils.config_utils import load_config_from_yaml


# ──────────────────────────────────────────────────────────────────────────────
# Utility functions: result saving and metric computation
# ──────────────────────────────────────────────────────────────────────────────

def save_online_results(online_results, output_file):
    """Save per-timestep detection results as CSV / NPZ / JSON."""
    import pandas as pd

    df = pd.DataFrame(online_results)

    csv_file = output_file.replace('.npz', '.csv')
    df.to_csv(csv_file, index=False)

    save_dict = {}
    for key in df.columns:
        if key == 'all_slr':
            continue
        try:
            save_dict[key] = df[key].values
        except Exception:
            pass
    np.savez(output_file, **save_dict)

    summary_file = output_file.replace('.npz', '_summary.json')
    summary = {
        'total_samples': len(df),
        'num_experts': int(df['expert_id'].max() + 1),
        'sample_types': df['sample_type'].value_counts().to_dict(),
        'update_rate': float(df['is_updated'].mean()),
        'drift_rate': float(df['is_drift'].mean()),
        'new_experts_created': int(df['new_expert_created'].sum())
    }
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=4)

    print(f"  ✓ Saved CSV: {csv_file}")
    print(f"  ✓ Saved NPZ: {output_file}")
    print(f"  ✓ Saved summary: {summary_file}")


def compute_online_metrics(online_results, stream_labels):
    """Compute AUC / F1 / Precision / Recall metrics for online detection."""
    from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix

    timesteps, predictions, labels, scores = [], [], [], []
    for result in online_results:
        if result['true_label'] is not None:
            timesteps.append(result['timestep'])
            scores.append(result['final_score'])
            labels.append(result['true_label'])
            threshold = result.get('threshold', np.median(scores) if scores else 1.0)
            predictions.append(1 if result['final_score'] > threshold else 0)

    if not labels:
        return {'error': 'No labels provided'}

    labels = np.array(labels)
    predictions = np.array(predictions)
    scores = np.array(scores)

    try:
        auc = roc_auc_score(labels, scores)
    except Exception:
        auc = 0.5

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary', zero_division=0
    )
    cm = confusion_matrix(labels, predictions)

    metrics = {
        'overall': {
            'auc': float(auc),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'confusion_matrix': cm.tolist()
        },
        'per_expert': {},
        'sample_counts': {
            'total': len(online_results),
            'labeled': len(labels),
            'anomalies': int(labels.sum())
        }
    }

    for result in online_results:
        expert_id = int(result['expert_id'].item() if hasattr(result['expert_id'], 'item') else result['expert_id'])
        metrics['per_expert'].setdefault(expert_id, {'usage_count': 0, 'update_count': 0})
        metrics['per_expert'][expert_id]['usage_count'] += 1
        if result['is_updated']:
            metrics['per_expert'][expert_id]['update_count'] += 1

    return metrics


def normalize_fault_type(fault_type):
    """
    Normalize a fault-type name to handle variant Chinese characters.

    Args:
        fault_type: Raw fault-type name string.

    Returns:
        Normalized fault-type name string.
    """
    return fault_type.replace('其它', '其他')


def find_energy_storage_datasets(data_root='data/processed_energy_storage'):
    """
    Load all energy storage datasets from scenarios_summary.csv (new format)
    or processing_summary.csv (legacy format).

    Returns:
        List of dataset info dictionaries.
    """
    datasets = []

    data_root = Path(data_root)
    if not data_root.is_absolute():
        script_dir = Path(__file__).parent
        data_root = script_dir / data_root

    if not data_root.exists():
        print(f"\n[WARN] Data directory not found: {data_root}")
        return datasets

    summary_file_new = data_root / 'scenarios_summary.csv'
    summary_file_old = data_root / 'processing_summary.csv'

    summary_file = None
    is_new_format = False

    if summary_file_new.exists():
        summary_file = summary_file_new
        is_new_format = True
        print(f"\n✓ Found new-format summary file: scenarios_summary.csv")
    elif summary_file_old.exists():
        summary_file = summary_file_old
        is_new_format = False
        print(f"\n✓ Found legacy summary file: processing_summary.csv")
    else:
        print(f"\n[WARN] No summary file found")
        print(f"  Searched: {summary_file_new}")
        print(f"  Searched: {summary_file_old}")
        return datasets

    try:
        df = pd.read_csv(summary_file)
        print(f"✓ Loaded {len(df)} dataset entries from summary file")

        for idx, row in df.iterrows():
            if is_new_format:
                # New format: scenarios_summary.csv
                # Columns: scenario_id, fault_category, num_conditions, num_samples,
                #          num_windows, normal_windows, fault_windows, num_features,
                #          features_file, labels_file
                scenario_id = row['scenario_id']
                fault_category = row['fault_category']

                # Paths stored in CSV may be absolute Windows paths;
                # extract only the filename to stay cross-platform.
                features_path_str = str(row['features_file'])
                labels_path_str = str(row['labels_file'])

                # Support both Windows and POSIX path separators
                if '\\' in features_path_str:
                    features_filename = features_path_str.split('\\')[-1]
                else:
                    features_filename = features_path_str.split('/')[-1]

                if '\\' in labels_path_str:
                    labels_filename = labels_path_str.split('\\')[-1]
                else:
                    labels_filename = labels_path_str.split('/')[-1]

                features_file = data_root / fault_category / features_filename
                labels_file = data_root / fault_category / labels_filename

                domain_label_file = labels_file.parent / labels_file.name.replace(
                    '_test_anomaly_label.npy', '_test_domain_label.npy'
                )

                if not features_file.exists():
                    print(f"  [SKIP] Features file not found: {features_file}")
                    continue

                if not labels_file.exists():
                    print(f"  [SKIP] Labels file not found: {labels_file}")
                    continue

                # num_features is the raw feature count (e.g. 76), not the
                # flattened window dimension.
                dataset_info = {
                    'name': scenario_id,
                    'fault_type': fault_category,
                    'prefix': scenario_id,
                    'test_data': str(features_file),
                    'test_label': str(labels_file),
                    'num_samples': int(row['num_windows']),
                    'num_features': int(row['num_features']),
                    'normal_samples': int(row['normal_windows']),
                    'fault_samples': int(row['fault_windows']),
                    'is_new_format': True
                }

                if domain_label_file.exists():
                    dataset_info['test_domain_label'] = str(domain_label_file)

                datasets.append(dataset_info)

            else:
                # Legacy format: processing_summary.csv
                fault_type = row['fault_type']
                prefix = row['prefix']

                features_path_str = str(row['features_file'])
                labels_path_str = str(row['labels_file'])

                if '\\' in features_path_str:
                    features_filename = features_path_str.split('\\')[-1]
                else:
                    features_filename = features_path_str.split('/')[-1]

                if '\\' in labels_path_str:
                    labels_filename = labels_path_str.split('\\')[-1]
                else:
                    labels_filename = labels_path_str.split('/')[-1]

                features_file = data_root / fault_type / features_filename
                labels_file = data_root / fault_type / labels_filename

                domain_label_file = labels_file.parent / labels_file.name.replace(
                    '_test_anomaly_label.npy', '_test_domain_label.npy'
                )

                if not features_file.exists():
                    print(f"  [SKIP] Features file not found: {features_file}")
                    continue

                if not labels_file.exists():
                    print(f"  [SKIP] Labels file not found: {labels_file}")
                    continue

                dataset_name = f"{fault_type}_{prefix}"

                dataset_info = {
                    'name': dataset_name,
                    'fault_type': fault_type,
                    'prefix': prefix,
                    'test_data': str(features_file),
                    'test_label': str(labels_file),
                    'num_samples': int(row['num_windows']),
                    'feature_dim': int(row['feature_dim']),
                    'normal_samples': int(row['normal_samples']),
                    'fault_samples': int(row['fault_samples']),
                    'is_new_format': False
                }

                if domain_label_file.exists():
                    dataset_info['test_domain_label'] = str(domain_label_file)

                datasets.append(dataset_info)

        print(f"✓ Successfully loaded {len(datasets)} valid datasets")

    except Exception as e:
        print(f"\n[ERROR] Failed to read summary file: {e}")
        import traceback
        traceback.print_exc()

    return datasets


def load_config_for_dataset(dataset_name, config_dir='config'):
    """
    Load the YAML configuration file corresponding to a dataset.

    Args:
        dataset_name: Dataset name (e.g. "scenario_1").
        config_dir: Directory containing YAML config files.

    Returns:
        dict: Nested configuration dictionary, or None if not found.
    """
    script_dir = Path(__file__).parent
    config_path = script_dir / config_dir

    normalized_name = normalize_fault_type(dataset_name)

    possible_names = [
        f"{normalized_name}.yaml",
        f"{dataset_name}.yaml",
        f"{normalized_name.replace('_', '-')}.yaml",
        f"{normalized_name.split('_')[0]}.yaml",
        f"{dataset_name.split('_')[0]}.yaml",
    ]

    print(f"  🔍 Trying config files:")
    for name in possible_names:
        yaml_file = config_path / name
        exists_mark = "✓" if yaml_file.exists() else "✗"
        print(f"      [{exists_mark}] {name}")

    for name in possible_names:
        yaml_file = config_path / name
        if yaml_file.exists():
            try:
                print(f"  ✓ Found config file: {name}")
                with open(yaml_file, 'r', encoding='utf-8') as f:
                    config_dict = yaml.safe_load(f)
                print(f"  ✓ Config loaded successfully")
                return config_dict
            except Exception as e:
                print(f"  ⚠️  Failed to load config {name}: {e}")
                continue

    print(f"  ℹ️  No config file found; using default parameters")
    print(f"      Search path: {config_path}")
    return None


def merge_config_to_args(args, config_dict):
    """
    Merge a YAML configuration dictionary into an argparse Namespace.

    Args:
        args: argparse.Namespace object to update.
        config_dict: Nested configuration dictionary loaded from YAML.
    """
    if config_dict is None:
        return

    config_mapping = {
        # Data parameters
        ('data', 'window_size'): 'window_size',

        # Model parameters
        ('model', 'latent_dim_c'): 'latent_dim_c',
        ('model', 'latent_dim_s'): 'latent_dim_s',
        ('model', 'num_tcn_blocks'): 'num_tcn_blocks',
        ('model', 'tcn_hidden_dim'): 'tcn_hidden_dim',
        ('model', 'kernel_size'): 'kernel_size',
        ('model', 'dropout'): 'dropout',
        ('model', 'use_shared_decoder'): 'use_shared_decoder',

        # Masked TCN parameters
        ('masked_tcn', 'num_masks'): 'num_masks',
        ('masked_tcn', 'mask_dropout'): 'mask_dropout',
        ('masked_tcn', 'attention_num_heads'): 'attention_num_heads',
        ('masked_tcn', 'attention_hidden_dim'): 'attention_hidden_dim',
        
        # Training parameters
        ('training', 'batch_size'): 'batch_size',
        ('training', 'lr'): 'lr',
        ('training', 'grad_clip'): 'grad_clip',

        # Loss weights
        ('loss_weights', 'beta'): 'beta',
        ('loss_weights', 'lambda_hsic'): 'lambda_hsic',
        ('loss_weights', 'lambda_diversity'): 'lambda_diversity',
        ('loss_weights', 'lambda_pred'): 'lambda_pred',
        ('loss_weights', 'lambda_c_cons'): 'lambda_c_cons',
        ('loss_weights', 'lambda_s_cons'): 'lambda_s_cons',
        ('loss_weights', 'lambda_prior'): 'lambda_prior',

        # Warmup parameters
        ('warmup', 'warmup_samples'): 'warmup_samples',
        ('warmup', 'warmup_epochs'): 'warmup_epochs',

        # Online training parameters
        ('online_training', 'buffer_size'): 'buffer_size',
        ('online_training', 'buffer_span_threshold'): 'buffer_span_threshold',
        ('online_training', 'slr_quantile'): 'slr_quantile',
        ('online_training', 'slr_margin'): 'slr_margin',
        ('online_training', 'finetune_epochs'): 'finetune_epochs',
        ('online_training', 'online_epochs'): 'online_epochs',
        ('online_training', 'diversity_margin'): 'diversity_margin',
        ('online_training', 'normalizer_min_samples'): 'normalizer_min_samples',
        ('online_training', 'ewma_alpha'): 'ewma_alpha',

        # Global threshold parameters
        ('online_training', 'use_adaptive_threshold'): 'use_adaptive_threshold',
        ('online_training', 'adaptive_percentile'): 'adaptive_percentile',
        ('online_training', 'adaptive_window_size'): 'adaptive_window_size',
        ('online_training', 'adaptive_min_samples'): 'adaptive_min_samples',
        ('online_training', 'fixed_threshold_quantile'): 'fixed_threshold_quantile',
        ('online_training', 'default_threshold'): 'default_threshold',

        # MAP parameters
        ('map_optimization', 'map_epochs_routing'): 'map_epochs_routing',
        ('map_optimization', 'map_epochs_stat'): 'map_epochs_stat',

        # Predictor parameters
        ('predictor', 'use_causal_predictor'): 'use_causal_predictor',
        ('predictor', 'predictor_type'): 'predictor_type',
        ('predictor', 'history_length'): 'history_length',
        ('predictor', 'lambda_koopman'): 'lambda_koopman',
        ('predictor', 'lambda_koopman_reg'): 'lambda_koopman_reg',
    }
    
    updated_params = []

    for (section, key), arg_name in config_mapping.items():
        if section in config_dict and key in config_dict[section]:
            old_value = getattr(args, arg_name, None)
            new_value = config_dict[section][key]
            setattr(args, arg_name, new_value)
            updated_params.append(f"{arg_name}: {old_value} → {new_value}")
    
    # Special handling for nested Koopman config
    if 'predictor' in config_dict and 'koopman_config' in config_dict['predictor']:
        koopman_config = config_dict['predictor']['koopman_config']
        if 'reg_type' in koopman_config:
            old_value = getattr(args, 'reg_type', None)
            new_value = koopman_config['reg_type']
            setattr(args, 'reg_type', new_value)
            updated_params.append(f"reg_type: {old_value} → {new_value}")
        if 'init_type' in koopman_config:
            old_value = getattr(args, 'init_type', None)
            new_value = koopman_config['init_type']
            setattr(args, 'init_type', new_value)
            updated_params.append(f"init_type: {old_value} → {new_value}")
    
    if updated_params:
        print(f"  ✓ Updated {len(updated_params)} parameters from config file:")
        categories = {
            'Model': ['latent_dim_c', 'latent_dim_s', 'num_tcn_blocks', 'tcn_hidden_dim'],
            'Training': ['batch_size', 'lr', 'warmup_samples', 'warmup_epochs', 'finetune_epochs'],
            'Online': ['buffer_size', 'slr_quantile', 'slr_margin', 'online_epochs'],
            'Loss weights': ['beta', 'lambda_hsic', 'lambda_diversity', 'lambda_pred'],
        }

        for category, param_names in categories.items():
            category_params = [p for p in updated_params if any(pn in p for pn in param_names)]
            if category_params:
                print(f"\n    {category}:")
                for param in category_params[:3]:
                    print(f"      • {param}")
                if len(category_params) > 3:
                    print(f"      ... and {len(category_params) - 3} more")
    else:
        print(f"  ⚠️  Warning: config loaded but no matching parameters found")
        print(f"      Config sections: {list(config_dict.keys())}")



def create_args_for_dataset(dataset_info, base_args):
    """Build a per-dataset argparse Namespace from the base arguments."""
    args = argparse.Namespace(**vars(base_args))

    args.experiment_name = dataset_info['name']
    args.stream_data_path = dataset_info['test_data']
    args.stream_labels_path = dataset_info['test_label']

    if 'test_domain_label' in dataset_info:
        args.stream_domain_labels_path = dataset_info['test_domain_label']
    else:
        args.stream_domain_labels_path = None

    args.data_dir = str(Path(dataset_info['test_data']).parent)

    script_dir = Path(__file__).parent
    args.save_dir = str(script_dir / 'results' / 'energy_storage' / dataset_info['name'])

    print(f"\n  Looking for config: {dataset_info['name']}")

    config_dict = load_config_for_dataset(dataset_info['name'], base_args.config_dir)

    if config_dict:
        merge_config_to_args(args, config_dict)

    if dataset_info.get('is_new_format', False):
        # New format: num_features is the raw feature count
        args.input_dim = dataset_info['num_features']
        print(f"  ✓ New format: input_dim = {args.input_dim} (raw feature count)")
    else:
        # Legacy format: feature_dim = window_size * input_dim
        if args.window_size > 0:
            args.input_dim = dataset_info['feature_dim'] // args.window_size
            print(f"  ✓ Legacy format: input_dim = {dataset_info['feature_dim']} / {args.window_size} = {args.input_dim}")

    return args


def run_online_detection(args):
    """Run online anomaly detection on a single dataset."""
    print("\n" + "="*80)
    print(f"Testing: {args.experiment_name}")
    print("="*80)

    start_time = time.time()

    try:
        print(f"\n📁 Loading stream data...")
        stream_data = np.load(args.stream_data_path)
        print(f"  Data shape: {stream_data.shape}")

        # ========== Data health check ==========
        print(f"\n🔍 Data health check...")

        nan_count = np.isnan(stream_data).sum()
        if nan_count > 0:
            nan_ratio = nan_count / stream_data.size
            print(f"  [WARN] Detected {nan_count} NaN values ({nan_ratio:.2%})")

            samples_with_nan = np.any(np.isnan(stream_data), axis=1).sum()
            print(f"  [WARN] Samples containing NaN: {samples_with_nan}/{len(stream_data)}")

            print(f"  [INFO] Filling NaN with column means...")
            col_means = np.nanmean(stream_data, axis=0)

            nan_mask = np.isnan(stream_data)
            for col_idx in range(stream_data.shape[1]):
                col_nan_mask = nan_mask[:, col_idx]
                if col_nan_mask.any():
                    if np.isnan(col_means[col_idx]):
                        stream_data[col_nan_mask, col_idx] = 0.0
                        print(f"    [WARN] Column {col_idx} is all-NaN; filled with 0")
                    else:
                        stream_data[col_nan_mask, col_idx] = col_means[col_idx]

            print(f"  [OK] NaN values handled")
        else:
            print(f"  [OK] No NaN values")

        inf_count = np.isinf(stream_data).sum()
        if inf_count > 0:
            print(f"  [WARN] Detected {inf_count} Inf values")
            # Replace Inf with finite column max/min
            for col_idx in range(stream_data.shape[1]):
                col_data = stream_data[:, col_idx]
                pos_inf_mask = np.isposinf(col_data)
                neg_inf_mask = np.isneginf(col_data)
                
                if pos_inf_mask.any():
                    finite_max = np.max(col_data[np.isfinite(col_data)]) if np.any(np.isfinite(col_data)) else 1e10
                    stream_data[pos_inf_mask, col_idx] = finite_max
                
                if neg_inf_mask.any():
                    finite_min = np.min(col_data[np.isfinite(col_data)]) if np.any(np.isfinite(col_data)) else -1e10
                    stream_data[neg_inf_mask, col_idx] = finite_min
            
            print(f"  [OK] Inf values handled")
        else:
            print(f"  [OK] No Inf values")

        data_min, data_max = stream_data.min(), stream_data.max()
        data_mean, data_std = stream_data.mean(), stream_data.std()
        print(f"  [INFO] Data range: [{data_min:.4f}, {data_max:.4f}]")
        print(f"  [INFO] Data stats: mean={data_mean:.4f}, std={data_std:.4f}")

        col_stds = np.std(stream_data, axis=0)
        constant_cols = np.sum(col_stds < 1e-10)
        if constant_cols > 0:
            print(f"  [WARN] Detected {constant_cols} constant columns (std < 1e-10)")

        if data_std < 1e-10:
            print(f"  [ERROR] All data nearly identical (std={data_std:.2e}); training is not possible")
            return {
                'dataset': args.experiment_name,
                'success': False,
                'error': 'All data is constant'
            }

        print(f"  [OK] Data health check passed")

        stream_labels = None
        if args.stream_labels_path and os.path.exists(args.stream_labels_path):
            stream_labels = np.load(args.stream_labels_path)
            print(f"  Label shape: {stream_labels.shape}")
            print(f"  Normal: {(stream_labels == 0).sum()}, Anomaly: {(stream_labels == 1).sum()}")

        if len(stream_data) <= args.warmup_samples:
            print(f"  [WARN] Not enough samples (need > {args.warmup_samples}); skipping...")
            return {
                'dataset': args.experiment_name,
                'success': False,
                'error': 'Not enough samples'
            }

        print(f"  Input dim (p): {args.input_dim}")
        print(f"  Window size: {args.window_size}")
        print(f"  Warmup samples: {args.warmup_samples}")
        print(f"  Online samples: {len(stream_data) - args.warmup_samples}")

        os.makedirs(args.save_dir, exist_ok=True)

        config_path = os.path.join(args.save_dir, 'config.json')
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(vars(args), f, indent=4, default=str, ensure_ascii=True)

        print(f"\n🏗️  Building model...")
        
        predictor_config = None
        if hasattr(args, 'use_causal_predictor') and args.use_causal_predictor:
            predictor_config = {
                'type': getattr(args, 'predictor_type', 'koopman'),
                'history_length': getattr(args, 'history_length', 10),
                'lambda_koopman': getattr(args, 'lambda_koopman', 1.0),
                'lambda_koopman_reg': getattr(args, 'lambda_koopman_reg', 0.1),
                'reg_type': getattr(args, 'reg_type', 'frobenius'),
                'init_type': getattr(args, 'init_type', 'identity'),
            }
        
        base_model = MaskedCausalVAE_TCN(
            input_dim=args.input_dim,
            window_size=getattr(args, 'window_size', 10),
            latent_dim_c=args.latent_dim_c,
            latent_dim_s=args.latent_dim_s,
            num_tcn_blocks=args.num_tcn_blocks,
            tcn_hidden_dim=args.tcn_hidden_dim,
            kernel_size=args.kernel_size,
            dropout=args.dropout,
            num_masks=getattr(args, 'num_masks', 5),
            mask_dropout=getattr(args, 'mask_dropout', 0.1),
            attention_num_heads=getattr(args, 'attention_num_heads', 4),
            attention_hidden_dim=getattr(args, 'attention_hidden_dim', 32),
            use_predictor=hasattr(args, 'use_causal_predictor') and args.use_causal_predictor,
            predictor_config=predictor_config
        ).to(args.device)
        
        detector = OnlineMoEDetector(base_model, args)

        print(f"\n🔧 Warmup phase...")
        warmup_data = stream_data[:args.warmup_samples]
        detector.warmup_phase_streaming(warmup_data)

        print(f"\n🔄 Online detection phase...")
        online_results = detector.online_detect_and_adapt_phase(stream_data, stream_labels)

        print(f"\n💾 Saving results...")
        results_file = os.path.join(args.save_dir, 'online_results.npz')
        save_online_results(online_results, results_file)

        print(f"\n💾 Saving model...")
        model_file = os.path.join(args.save_dir, 'online_moe_model.pth')
        detector.save_model(model_file)
        print(f"  ✓ Model saved: {model_file}")
        print(f"  ✓ Expert count: {len(detector.experts)}")

        metrics = None
        if stream_labels is not None:
            print(f"\n📊 Computing metrics...")
            metrics = compute_online_metrics(online_results, stream_labels)

            metrics_file = os.path.join(args.save_dir, 'online_metrics.json')
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=4, ensure_ascii=False)

            print(f"\n  Results:")
            print(f"    AUC-ROC:   {metrics['overall']['auc']:.4f}")
            print(f"    F1-Score:  {metrics['overall']['f1']:.4f}")
            print(f"    Precision: {metrics['overall']['precision']:.4f}")
            print(f"    Recall:    {metrics['overall']['recall']:.4f}")

        elapsed = time.time() - start_time
        print(f"\n✅ Done in {elapsed:.1f}s")
        
        return {
            'dataset': args.experiment_name,
            'num_samples': len(stream_data),
            'num_experts': len(detector.experts),
            'metrics': metrics['overall'] if metrics else None,
            'elapsed_time': elapsed,
            'success': True
        }
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        
        return {
            'dataset': args.experiment_name,
            'success': False,
            'error': str(e)
        }


def print_summary_table(all_results):
    """Print a summary table of all results."""
    print("\n" + "="*100)
    print("Test Summary")
    print("="*100)

    print(f"\n{'Dataset':<35} {'Samples':<8} {'Experts':<8} {'AUC':<8} {'F1':<8} {'Time(s)':<10} {'Status':<10}")
    print("-"*100)
    
    for result in all_results:
        dataset = result['dataset'][:33]
        
        if result['success']:
            samples = result['num_samples']
            experts = result['num_experts']
            
            if result['metrics']:
                auc = f"{result['metrics']['auc']:.4f}"
                f1 = f"{result['metrics']['f1']:.4f}"
            else:
                auc = "N/A"
                f1 = "N/A"
            
            elapsed = f"{result['elapsed_time']:.1f}"
            status = "✅ OK"
        else:
            samples = "-"
            experts = "-"
            auc = "-"
            f1 = "-"
            elapsed = "-"
            error_msg = result.get('error', 'Failed')[:10]
            status = f"❌ {error_msg}"
        
        print(f"{dataset:<35} {str(samples):<8} {str(experts):<8} {auc:<8} {f1:<8} {elapsed:<10} {status:<10}")
    
    print("="*100)
    
    successful = [r for r in all_results if r['success']]
    if successful:
        print(f"\nSuccess: {len(successful)}/{len(all_results)}")

        if any(r['metrics'] for r in successful):
            avg_auc = np.mean([r['metrics']['auc'] for r in successful if r['metrics']])
            avg_f1 = np.mean([r['metrics']['f1'] for r in successful if r['metrics']])
            total_time = sum(r['elapsed_time'] for r in successful)

            print(f"Average AUC: {avg_auc:.4f}")
            print(f"Average F1:  {avg_f1:.4f}")
            print(f"Total time:  {total_time:.1f}s")


class _TeeLogger:
    """Lightweight tee wrapper that writes to both a file and the original stdout."""
    def __init__(self, filepath, original):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self._file = open(filepath, 'w', encoding='utf-8', buffering=1)
        self._orig = original

    def write(self, msg):
        self._orig.write(msg)
        self._orig.flush()
        self._file.write(msg)

    def flush(self):
        self._orig.flush()
        self._file.flush()

    def close(self):
        self._file.close()

    # Forward other attributes to the original stream
    def __getattr__(self, attr):
        return getattr(self._orig, attr)


def main():
    parser = argparse.ArgumentParser(description='Online anomaly detection on energy storage datasets')

    # Data arguments
    parser.add_argument('--data_root', type=str,
                       default='data/processed_energy_storage',
                       help='Root directory of the energy storage datasets')
    parser.add_argument('--config_dir', type=str, default='config',
                       help='Directory containing YAML config files')
    parser.add_argument('--fault_type', type=str, default=None,
                       help='Filter by fault type (e.g. "sensor_drift")')
    parser.add_argument('--dataset', type=str, default=None,
                       help='Run a single named dataset (e.g. "scenario_1")')

    # Stream parameters
    parser.add_argument('--warmup_samples', type=int, default=500,
                       help='Number of warmup samples')
    parser.add_argument('--window_size', type=int, default=10,
                       help='Temporal window size')
    
    # Model parameters
    parser.add_argument('--latent_dim_c', type=int, default=32)
    parser.add_argument('--latent_dim_s', type=int, default=32)
    parser.add_argument('--num_tcn_blocks', type=int, default=2)
    parser.add_argument('--tcn_hidden_dim', type=int, default=32)
    parser.add_argument('--kernel_size', type=int, default=3)
    parser.add_argument('--dropout', type=float, default=0.0)
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--warmup_epochs', type=int, default=10)
    parser.add_argument('--finetune_epochs', type=int, default=3)
    parser.add_argument('--grad_clip', type=float, default=5.0,
                       help='Gradient clipping threshold (0 = no clipping)')
    
    # Loss weights
    parser.add_argument('--beta', type=float, default=0.001)
    parser.add_argument('--lambda_hsic', type=float, default=3.0)
    parser.add_argument('--lambda_diversity', type=float, default=1.0)
    parser.add_argument('--lambda_pred', type=float, default=1.0)
    parser.add_argument('--lambda_c_cons', type=float, default=0.1)
    parser.add_argument('--lambda_s_cons', type=float, default=0.1)
    parser.add_argument('--lambda_prior', type=float, default=0.1)
    
    # Online parameters
    parser.add_argument('--buffer_size', type=int, default=50)
    parser.add_argument('--buffer_span_threshold', type=float, default=0.5)
    parser.add_argument('--slr_quantile', type=float, default=0.90,
                       help='SLR threshold quantile per-expert')
    parser.add_argument('--slr_margin', type=float, default=0.6,
                       help='SLR margin for drift detection')
    parser.add_argument('--online_epochs', type=int, default=1,
                       help='Number of epochs per sample during online phase')
    parser.add_argument('--diversity_margin', type=float, default=1.0,
                       help='Diversity margin for contrastive loss')
    parser.add_argument('--num_masks', type=int, default=5)
    parser.add_argument('--mask_dropout', type=float, default=0.5)
    parser.add_argument('--normalizer_min_samples', type=int, default=1,
                       help='EWMA/Welford normalizer: min samples before normalization activates')
    parser.add_argument('--ewma_alpha', type=float, default=0.05,
                       help='EWMA smoothing factor (0<alpha<1). Smaller=slower adapt, larger=faster adapt')
    
    # Global threshold parameters
    parser.add_argument('--use_adaptive_threshold', action='store_true', default=False,
                       help='Use adaptive threshold (default: use fixed quantile threshold)')
    parser.add_argument('--adaptive_percentile', type=float, default=100,
                       help='Global anomaly score percentile for adaptive threshold')
    parser.add_argument('--adaptive_window_size', type=int, default=300,
                       help='Window size for adaptive threshold')
    parser.add_argument('--adaptive_min_samples', type=int, default=20,
                       help='Min samples for adaptive threshold')
    parser.add_argument('--fixed_threshold_quantile', type=float, default=0.95,
                       help='Quantile for fixed threshold (computed from warmup scores)')
    parser.add_argument('--default_threshold', type=float, default=10.0,
                       help='Default threshold before warmup')
    
    # Predictor parameters
    parser.add_argument('--use_causal_predictor', action='store_true', default=True)
    parser.add_argument('--predictor_type', type=str, default='koopman')
    parser.add_argument('--history_length', type=int, default=5)
    parser.add_argument('--lambda_koopman', type=float, default=1.0)
    parser.add_argument('--lambda_koopman_reg', type=float, default=0.1)
    parser.add_argument('--reg_type', type=str, default='frobenius',
                       help='Koopman regularization type: frobenius, l2, etc.')
    parser.add_argument('--init_type', type=str, default='identity',
                       help='Koopman initialization type: identity, random, etc.')
    
    # MAP parameters
    parser.add_argument('--map_epochs_routing', type=int, default=10)
    parser.add_argument('--map_epochs_stat', type=int, default=5)
    
    # System parameters
    parser.add_argument('--device', type=str,
                       default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)

    # Execution control
    parser.add_argument('--max_datasets', type=int, default=None,
                       help='Maximum number of datasets to test')
    parser.add_argument('--skip_visualization', action='store_true', default=False,
                       help='Skip visualization generation')
    
    args = parser.parse_args()

    # Ensure UTF-8 output so emoji and special characters work on all platforms
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

    # ── Log file: tee stdout to a timestamped log file ───────────────────────
    import datetime
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'results', 'energy_storage')
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(log_dir, f'run_{ts}.log')
    _tee = _TeeLogger(log_path, sys.stdout)
    sys.stdout = _tee
    print(f"📝 Logging to: {log_path}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("="*100)
    print("Energy Storage Dataset - Online Anomaly Detection Test")
    print("="*100)
    print(f"Data root:    {args.data_root}")
    print(f"Config dir:   {args.config_dir}")
    print(f"Device:       {args.device}")
    print(f"Warmup:       {args.warmup_samples} samples")
    print(f"Window size:  {args.window_size}")
    print(f"\nNote: a YAML config will be searched for each dataset.")
    print(f"      Command-line / default values are used when none is found.")
    print("="*100)

    print(f"\n📂 Scanning datasets...")
    datasets = find_energy_storage_datasets(args.data_root)

    if len(datasets) == 0:
        print(f"❌ No datasets found")
        return

    print(f"\nFound {len(datasets)} datasets")

    fault_types = {}
    for ds in datasets:
        ft = normalize_fault_type(ds['fault_type'])
        if ft not in fault_types:
            fault_types[ft] = []
        fault_types[ft].append(ds['prefix'])

    for ft, prefixes in fault_types.items():
        print(f"  {ft}: {len(prefixes)} dataset(s)")

    if args.fault_type:
        normalized_fault_type = normalize_fault_type(args.fault_type)
        datasets = [ds for ds in datasets if normalize_fault_type(ds['fault_type']) == normalized_fault_type]
        print(f"\n⚠️  Filtered to fault type: {args.fault_type} → {normalized_fault_type} ({len(datasets)} datasets)")

    if args.dataset:
        normalized_dataset = normalize_fault_type(args.dataset)
        datasets = [ds for ds in datasets if normalize_fault_type(ds['name']) == normalized_dataset]
        if len(datasets) == 0:
            print(f"❌ Dataset not found: {args.dataset} (normalized: {normalized_dataset})")
            return
        print(f"\n⚠️  Selected dataset: {args.dataset} (normalized: {normalized_dataset})")

    if args.max_datasets:
        datasets = datasets[:args.max_datasets]
        print(f"\n⚠️  Limited to first {args.max_datasets} datasets")

    all_results = []

    for i, dataset_info in enumerate(datasets, 1):
        print(f"\n{'='*100}")
        print(f"Dataset {i}/{len(datasets)}: {dataset_info['name']}")
        print(f"{'='*100}")

        dataset_args = create_args_for_dataset(dataset_info, args)

        result = run_online_detection(dataset_args)
        all_results.append(result)

        if result['success'] and not args.skip_visualization:
            try:
                print(f"\n📊 Generating visualizations...")
                script_dir = Path(__file__).parent
                viz_script = script_dir / 'visualize_results.py'

                cmd = [
                    sys.executable, str(viz_script),
                    '--results_dir', dataset_args.save_dir,
                ]

                data_dir = getattr(dataset_args, 'data_dir', None)
                if data_dir and os.path.isdir(data_dir):
                    cmd.extend(['--data_dir', data_dir])

                result_viz = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=120
                )

                if result_viz.returncode == 0:
                    print(f"  ✓ Visualization done")
                    print(f"  📁 Saved to: {dataset_args.save_dir}/visualizations/")
                    if result_viz.stdout:
                        for line in result_viz.stdout.strip().splitlines():
                            print(f"    {line}")
                else:
                    print(f"  ⚠️  Visualization failed (exit code {result_viz.returncode})")
                    if result_viz.stderr:
                        print(result_viz.stderr[:500])

            except Exception as e:
                print(f"  ⚠️  Visualization failed: {e}")

    print_summary_table(all_results)

    results_root = Path(__file__).parent / 'results' / 'energy_storage'
    results_root.mkdir(parents=True, exist_ok=True)

    summary_file = results_root / 'testing_summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=4, default=str, ensure_ascii=False)
    print(f"\n💾 Summary saved: {summary_file}")

    print(f"\n✅ All tests complete!")

    if isinstance(sys.stdout, _TeeLogger):
        sys.stdout = sys.stdout._orig
        _tee.close()
        print(f"📝 Log saved: {log_path}")


if __name__ == '__main__':
    main()

"""
Configuration Utilities

Helper functions for loading and merging configurations from YAML files
"""

import yaml
import argparse
import os
from pathlib import Path


def load_yaml_config(config_path):
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to YAML configuration file
        
    Returns:
        dict: Configuration dictionary
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    print(f"✓ Loaded configuration from: {config_path}")
    return config


def unflatten_nested_yaml(config_dict):
    """
    Convert nested YAML structure to flat structure matching argparse parameter names
    
    Example:
        {'data': {'train_data_path': 'x.npy'}} -> {'train_data_path': 'x.npy'}
        {'model': {'latent_dim_c': 64}} -> {'latent_dim_c': 64}
    
    Special handling:
        - 'dataset_mode': extract 'enabled' as boolean
        - 'predictor': extract direct values, skip nested dicts like 'tcn_config'
    
    Args:
        config_dict: Nested dictionary from YAML
        
    Returns:
        dict: Flattened dictionary with standard parameter names
    """
    flat_dict = {}
    
    # Define section mappings - directly extract values without prefix
    for section, params in config_dict.items():
        if isinstance(params, dict):
            for key, value in params.items():
                # Skip nested config dicts (like tcn_config, koopman_config)
                if key in ['tcn_config', 'koopman_config']:
                    continue
                
                # Special handling for 'enabled' fields
                if key == 'enabled' and section == 'dataset_mode':
                    flat_dict['dataset_mode'] = value
                else:
                    # Use the parameter name directly (without section prefix)
                    flat_dict[key] = value
        else:
            # Top-level parameters
            flat_dict[section] = params
    
    return flat_dict


def merge_config_with_args(args, config_dict):
    """
    Merge YAML configuration with command-line arguments
    
    Priority (high to low):
    1. Command-line arguments (if explicitly provided by user)
    2. YAML configuration values
    3. argparse defaults
    
    Since we can't easily detect which args were explicitly set by user,
    we use a simpler strategy: always apply YAML values, but allow the
    calling code to handle experiment_name properly.
    
    Args:
        args: argparse.Namespace from command-line
        config_dict: dict from YAML file (can be nested)
        
    Returns:
        argparse.Namespace: Merged configuration
    """
    # First, unflatten nested YAML structure
    if any(isinstance(v, dict) for v in config_dict.values()):
        config_dict = unflatten_nested_yaml(config_dict)
    
    # Convert args to dict
    args_dict = vars(args)
    
    # List of parameters that should NOT be overridden from YAML
    # (because they are set by experiment_name logic)
    protected_params = set()
    if hasattr(args, 'experiment_name') and args.experiment_name is not None:
        # If using experiment_name mode, protect data paths
        protected_params = {
            'train_data_path', 
            'test_data_path', 
            'test_anomaly_labels_path',
            'save_dir'
        }
    
    # Count how many parameters are being updated
    updated_count = 0
    
    # Apply YAML values to args
    for key, yaml_value in config_dict.items():
        if key in args_dict and key not in protected_params:
            # Skip if YAML value is None or empty
            if yaml_value is None or (isinstance(yaml_value, str) and yaml_value == ''):
                continue
            
            old_value = args_dict[key]
            args_dict[key] = yaml_value
            
            # Track updates for debugging
            if old_value != yaml_value:
                updated_count += 1
    
    print(f"✓ Applied {updated_count} parameters from YAML configuration")
    
    # Convert back to Namespace
    merged_args = argparse.Namespace(**args_dict)
    
    return merged_args


def flatten_dict(d, parent_key='', sep='_'):
    """
    Flatten nested dictionary
    
    Example:
        {'model': {'latent_dim': 64}} -> {'model_latent_dim': 64}
    
    Args:
        d: Dictionary to flatten
        parent_key: Parent key for recursion
        sep: Separator for keys
        
    Returns:
        dict: Flattened dictionary
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def load_config_from_yaml(config_path):
    """
    Load and flatten YAML configuration
    Supports nested structure like:
    
    model:
      latent_dim_c: 64
      latent_dim_s: 64
    training:
      lr: 0.001
      batch_size: 16
    
    Extracts parameter values directly (e.g., latent_dim_c: 64, lr: 0.001)
    to match argparse parameter names.
    
    Args:
        config_path: Path to YAML file
        
    Returns:
        dict: Flattened configuration with standard parameter names
    """
    config = load_yaml_config(config_path)
    
    # Check if config is already flat (all values are non-dict)
    all_flat = all(not isinstance(v, dict) for v in config.values())
    
    if all_flat:
        return config
    else:
        # Use unflatten_nested_yaml to extract parameter values
        # This converts {'model': {'latent_dim_c': 64}} to {'latent_dim_c': 64}
        flattened = unflatten_nested_yaml(config)
        return flattened


def print_config_comparison(args, config_dict):
    """
    Print comparison of YAML config and final args
    
    Args:
        args: Final merged arguments
        config_dict: Original YAML configuration (can be nested)
    """
    print("\n" + "="*80)
    print("CONFIGURATION SUMMARY")
    print("="*80)
    
    args_dict = vars(args)
    
    # Flatten config_dict if it's nested
    if any(isinstance(v, dict) for v in config_dict.values()):
        flat_config = unflatten_nested_yaml(config_dict)
    else:
        flat_config = config_dict
    
    # Group parameters
    groups = {
        'Data': ['train_data_path', 'test_data_path', 'test_anomaly_labels_path', 'window_size'],
        'Model': ['latent_dim_c', 'latent_dim_s', 'num_tcn_blocks', 'tcn_hidden_dim', 
                  'kernel_size', 'dropout', 'use_shared_decoder'],
        'Training': ['batch_size', 'lr', 'warmup_samples', 'warmup_epochs', 
                     'online_epochs', 'finetune_epochs'],
        'Loss Weights': ['beta', 'lambda_hsic', 'lambda_diversity', 'lambda_pred',
                        'lambda_c_cons', 'lambda_s_cons', 'lambda_prior'],
        'Masked TCN': ['num_masks', 'mask_dropout', 'attention_num_heads', 'attention_hidden_dim'],
        'Domain Drift': ['buffer_size', 'buffer_span_threshold', 'slr_quantile', 'diversity_margin'],
        'MAP Optimization': ['map_epochs_routing', 'map_epochs_stat'],
        'Predictor': ['use_causal_predictor', 'predictor_type', 'history_length',
                      'lambda_koopman', 'lambda_koopman_reg'],
        'System': ['device', 'seed', 'save_dir'],
    }
    
    yaml_count = 0
    default_count = 0
    
    for group_name, param_names in groups.items():
        print(f"\n{group_name}:")
        for param in param_names:
            if param in args_dict:
                value = args_dict[param]
                
                # Check if value came from YAML
                if param in flat_config:
                    source = "✓ YAML"
                    yaml_count += 1
                else:
                    source = "  Default"
                    default_count += 1
                
                # Format value nicely
                if isinstance(value, float):
                    value_str = f"{value:.4f}" if value < 1 else f"{value:.2f}"
                else:
                    value_str = str(value)
                
                print(f"  {param:30s} = {value_str:15s} ({source})")
    
    print("\n" + "="*80)
    print(f"Summary: {yaml_count} parameters from YAML, {default_count} using defaults")
    print("="*80 + "\n")

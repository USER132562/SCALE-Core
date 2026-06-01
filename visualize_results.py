"""
Visualization for Online MoE Anomaly Detection Results

Produces two plots:
  1. domain_vs_expert.png        - Staircase: true domain label vs predicted expert (single panel)
  2. anomaly_score_over_time.png - Anomaly score time series (clean, reference style)

Usage:
    python visualize_results.py --results_dir results/energy_storage/exo_standard_single_2
                                --data_dir data/processed_energy_storage/exo_standard_single_2
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import warnings
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
_BASE_EXPERT_COLORS = [
    '#2196F3', '#FF5722', '#4CAF50', '#9C27B0',
    '#FF9800', '#00BCD4', '#E91E63', '#607D8B',
    '#795548', '#009688', '#CDDC39', '#FF5252',
    '#40C4FF', '#69F0AE', '#EA80FC', '#FFD740',
    '#FF6D00', '#00B0FF', '#76FF03', '#E040FB',
]

def _expert_color(i):
    return _BASE_EXPERT_COLORS[i % len(_BASE_EXPERT_COLORS)]

NORMAL_COLOR    = '#90CAF9'
ANOMALY_COLOR   = '#EF9A9A'
DRIFT_COLOR     = '#FFF176'
WARMUP_COLOR    = '#E0E0E0'
THRESHOLD_COLOR = '#F44336'
SCORE_COLOR     = '#1565C0'


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def load_results(results_dir):
    npz_path = os.path.join(results_dir, 'online_results.npz')
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"online_results.npz not found in {results_dir}")
    data = np.load(npz_path, allow_pickle=True)
    res = {k: data[k] for k in data.keys()}
    for key in ('sample_type',):
        if res[key].dtype == object:
            res[key] = np.array([str(v) if v is not None else 'warmup' for v in res[key]])
    return res


def load_domain_labels(data_dir):
    path = os.path.join(data_dir, 'test_domain_label.npy')
    if os.path.exists(path):
        return np.load(path)
    return None


# ===========================================================================
# Plot 1 – Domain vs Expert  (single-panel staircase, reference style)
# ===========================================================================

def plot_domain_vs_expert(res, domain_labels, save_path):
    """
    Single panel staircase plot:
      - Green solid step line : True domain label
      - Blue dashed step line : Predicted expert ID
      - Red vertical dashed   : New expert creation events (labelled)
      - Matching rate annotation in top-left corner
    """
    T           = len(res['timestep'])
    t           = res['timestep']
    expert_id   = res['expert_id'].astype(int)
    sample_type = res['sample_type']
    new_expert  = res['new_expert_created'].astype(bool)

    warmup_mask  = np.array([str(s) == 'warmup' for s in sample_type])
    warmup_end_t = int(t[warmup_mask].max()) if warmup_mask.any() else 0

    # Matching rate on non-warmup normal samples
    matching_rate = None
    dl = None
    if domain_labels is not None:
        dl = domain_labels[:T]
        normal_mask = np.array([str(s) == 'normal' for s in sample_type])
        if normal_mask.any():
            match = int(np.sum(dl[normal_mask] == expert_id[normal_mask]))
            matching_rate = match / normal_mask.sum() * 100

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.set_title(
        f"Testing Phase: True Domain vs Predicted Expert  (Warmup: {warmup_end_t} samples)",
        fontsize=12, fontweight='bold'
    )

    # True domain staircase
    if dl is not None:
        ax.step(t, dl, where='post', color='#2E7D32', linewidth=1.8,
                label='True Domain Label', zorder=3)

    # Predicted expert: monotonically increasing counter —
    # starts at 0, increments by 1 each time a new expert is created
    latest_expert = np.zeros(T, dtype=int)
    counter = 0
    for i in range(T):
        if new_expert[i]:
            counter += 1
        latest_expert[i] = counter
    ax.step(t, latest_expert, where='post', color='#1565C0', linewidth=1.4,
            linestyle='--', label='Expert Count (cumulative)', zorder=2)

    # Expert creation verticals — labelled sequentially (1, 2, 3 …)
    creation_times = t[new_expert]
    y_max_data = max(
        int(dl.max()) if dl is not None else 0,
        int(latest_expert.max())
    ) + 1
    for seq_idx, ct in enumerate(creation_times):
        ax.axvline(ct, color='#C62828', linewidth=1.2, linestyle='--', alpha=0.85, zorder=4)
        ax.text(ct + (t[-1] - t[0]) * 0.003, y_max_data * 0.97,
                f'Expert {seq_idx + 1}', color='#C62828', fontsize=7.5,
                rotation=90, va='top', ha='left', zorder=5)

    # Matching rate annotation
    if matching_rate is not None:
        ax.text(0.01, 0.97, f'Matching Rate (Normal): {matching_rate:.2f}%',
                transform=ax.transAxes, fontsize=9, color='#C62828', va='top', ha='left',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.75, edgecolor='none'))

    ax.set_xlabel('Timestep', fontsize=11)
    ax.set_ylabel('Domain / Expert ID', fontsize=11)
    ax.legend(loc='upper left', fontsize=9, framealpha=0.85)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.3, y_max_data + 0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ===========================================================================
# Plot 2 – Anomaly Score Time Series  (reference style: bottom-left of detection_summary)
# ===========================================================================

def plot_anomaly_score_over_time(res, save_path):
    """
    Clean single-panel anomaly score time series:
      - Blue line   : anomaly score
      - Red dots    : true anomaly points
      - Red shading : true anomaly regions
    Legend shows score line + anomaly point count.
    """
    T          = len(res['timestep'])
    t          = res['timestep']
    score      = res['final_score'].astype(float)
    true_label = res['true_label'].astype(int)

    n_anomaly = int((true_label == 1).sum())

    # Clip extreme outliers for readability (keep 99th pct * 1.5 as ceiling)
    pos_scores = score[score > 0]
    score_ceil = np.percentile(pos_scores, 99) * 1.5 if pos_scores.size else score.max()
    score_plot = np.clip(score, 0, score_ceil)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_title('Anomaly Score Time Series', fontsize=12, fontweight='bold')

    # True anomaly shaded regions
    in_anom = False
    seg_start = 0
    for i in range(T + 1):
        cur = (true_label[i] == 1) if i < T else False
        if cur and not in_anom:
            seg_start = t[i]; in_anom = True
        elif not cur and in_anom:
            ax.axvspan(seg_start - 0.5, t[i - 1] + 0.5,
                       color='#FFCDD2', alpha=0.55, linewidth=0)
            in_anom = False

    # Score line
    ax.plot(t, score_plot, color='#5B9BD5', linewidth=1.0, alpha=0.9,
            label='Anomaly Score', zorder=2)

    # True anomaly dots
    anom_mask = true_label == 1
    if anom_mask.any():
        ax.scatter(t[anom_mask], score_plot[anom_mask],
                   color='#C62828', s=18, zorder=5, alpha=0.85,
                   label=f'Anomaly Points (n={n_anomaly})')

    ax.set_xlabel('Timestep', fontsize=11)
    ax.set_ylabel('Anomaly Score', fontsize=11)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description='Visualize online MoE detection results')
    parser.add_argument('--results_dir', type=str, required=True,
                        help='Directory with online_results.npz')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Directory with test_with_anomalies.npy and test_domain_label.npy')
    parser.add_argument('--out_dir',     type=str, default=None,
                        help='Output directory (default: results_dir/visualizations)')
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.results_dir, 'visualizations')
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Visualizing: {args.results_dir}")
    print(f"Output:      {out_dir}")
    print('='*60)

    res = load_results(args.results_dir)
    print(f"  {len(res['timestep'])} timestep results")

    domain_labels = load_domain_labels(args.data_dir) if args.data_dir else None
    if domain_labels is not None:
        print(f"  Domain labels: {domain_labels.shape}")

    print()
    plot_domain_vs_expert(res, domain_labels,
                          save_path=os.path.join(out_dir, 'domain_vs_expert.png'))

    plot_anomaly_score_over_time(res,
                                 save_path=os.path.join(out_dir, 'anomaly_score_over_time.png'))

    print(f"\nAll visualizations saved to: {out_dir}")
    print('='*60)


if __name__ == '__main__':
    main()

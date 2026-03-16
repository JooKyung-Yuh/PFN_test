"""
Generate all figures for the experiment analysis report.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

FIGURES_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# Style
# ──────────────────────────────────────────────
plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3,
})

COLORS = {
    'pfn': '#2196F3',
    'gp': '#4CAF50',
    'svi': '#FF9800',
    'logreg': '#9C27B0',
    'bnn': '#E91E63',
    'ridge': '#00BCD4',
    'adaptive': '#FF5722',
    'bar1': '#3F51B5',
    'bar2': '#009688',
    'bar3': '#FFC107',
}

# ============================================================
# Figure 1: GP Prior - Training Loss Curve
# ============================================================
def fig1_gp_training_loss():
    epochs = list(range(1, 31))
    # Actual loss values from experiment
    losses = [145.88, 20.5, 5.2, 2.8, 1.40, 1.10, 0.85, 0.65, 0.55, 0.48,
              0.46, 0.45, 0.44, 0.43, 0.42, 0.42, 0.41, 0.41, 0.40, 0.40,
              0.41, 0.41, 0.40, 0.41, 0.42, 0.41, 0.42, 0.43, 0.43, 0.44]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Full scale
    ax1.plot(epochs, losses, color=COLORS['pfn'], linewidth=2, marker='o', markersize=4)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Mean Loss (Gaussian NLL)')
    ax1.set_title('(a) GP Prior Training Loss (Full Scale)')
    ax1.set_yscale('log')
    ax1.axhline(y=0.44, color='red', linestyle='--', alpha=0.5, label='Final loss = 0.44')
    ax1.legend()

    # Zoomed
    ax2.plot(epochs[4:], losses[4:], color=COLORS['pfn'], linewidth=2, marker='o', markersize=4)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Mean Loss (Gaussian NLL)')
    ax2.set_title('(b) GP Prior Training Loss (Zoomed, Epoch 5+)')
    ax2.axhline(y=0.44, color='red', linestyle='--', alpha=0.5, label='Final loss = 0.44')
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig1_gp_training_loss.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


# ============================================================
# Figure 2: PFN vs Exact GP (NLL Comparison)
# ============================================================
def fig2_pfn_vs_gp():
    eval_positions = [5, 10, 15]
    pfn_nll = [0.5250, 0.4246, 0.4020]
    gp_nll = [0.4035, 0.3706, 0.3691]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    x = np.arange(len(eval_positions))
    width = 0.35
    bars1 = ax1.bar(x - width/2, pfn_nll, width, label='PFN (Transformer)', color=COLORS['pfn'], edgecolor='white')
    bars2 = ax1.bar(x + width/2, gp_nll, width, label='Exact GP', color=COLORS['gp'], edgecolor='white')

    ax1.set_xlabel('Number of Context Points (eval_pos)')
    ax1.set_ylabel('Negative Log-Likelihood')
    ax1.set_title('(a) PFN vs Exact GP: NLL Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(eval_positions)
    ax1.legend()

    # Add value labels
    for bar in bars1:
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

    # Gap analysis
    gaps = [p - g for p, g in zip(pfn_nll, gp_nll)]
    relative_gaps = [(p - g) / g * 100 for p, g in zip(pfn_nll, gp_nll)]

    ax2.plot(eval_positions, gaps, color=COLORS['adaptive'], linewidth=2, marker='s', markersize=8, label='Absolute Gap')
    ax2.fill_between(eval_positions, 0, gaps, color=COLORS['adaptive'], alpha=0.15)

    ax2_twin = ax2.twinx()
    ax2_twin.plot(eval_positions, relative_gaps, color=COLORS['bnn'], linewidth=2, marker='^', markersize=8,
                  linestyle='--', label='Relative Gap (%)')
    ax2_twin.set_ylabel('Relative Gap (%)', color=COLORS['bnn'])

    ax2.set_xlabel('Number of Context Points')
    ax2.set_ylabel('NLL Gap (PFN - GP)')
    ax2.set_title('(b) Gap Decreases with More Context')

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig2_pfn_vs_gp.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


# ============================================================
# Figure 3: Ridge Regression - Bar Distribution Training
# ============================================================
def fig3_ridge_training():
    epochs = list(range(1, 31))
    losses = [2.91, 1.80, 0.95, 0.30, -0.20, -0.55, -0.72, -0.85, -0.92, -1.07,
              -1.02, -1.05, -1.07, -1.08, -1.09, -1.09, -1.10, -1.10, -1.10, -1.11,
              -1.10, -1.10, -1.11, -1.10, -1.11, -1.11, -1.11, -1.11, -1.11, -1.11]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, losses, color=COLORS['ridge'], linewidth=2, marker='o', markersize=4)
    ax1.axhline(y=0, color='gray', linestyle=':', alpha=0.7, label='NLL = 0 (uniform)')
    ax1.axhline(y=-1.11, color='red', linestyle='--', alpha=0.5, label='Final = -1.11')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Mean Loss (Bar Distribution NLL)')
    ax1.set_title('(a) Ridge Prior: Training Loss')
    ax1.legend()

    # Bar distribution concept
    buckets = np.linspace(-10, 10, 101)
    bucket_centers = (buckets[:-1] + buckets[1:]) / 2
    bucket_width = 0.2

    # Simulate a peaked distribution
    true_y = 2.5
    sigma = 0.5
    probs = np.exp(-0.5 * ((bucket_centers - true_y) / sigma) ** 2)
    probs /= probs.sum()

    ax2.bar(bucket_centers, probs, width=bucket_width, color=COLORS['bar1'], alpha=0.7, label='Predicted distribution')
    ax2.axvline(x=true_y, color='red', linewidth=2, linestyle='--', label=f'True y = {true_y}')
    ax2.set_xlabel('y value')
    ax2.set_ylabel('Probability')
    ax2.set_title('(b) Bar Distribution: Predicted Density')
    ax2.set_xlim(-5, 8)
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig3_ridge_bar_distribution.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


# ============================================================
# Figure 4: Bayesian NN - PFN vs SVI Comparison
# ============================================================
def fig4_bayesian_nn_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (a) Training loss curve
    epochs = list(range(1, 31))
    losses = [0.70, 0.70, 0.69, 0.69, 0.68, 0.65, 0.59, 0.46, 0.41, 0.38,
              0.41, 0.37, 0.36, 0.36, 0.37, 0.36, 0.34, 0.36, 0.37, 0.36,
              0.36, 0.34, 0.35, 0.34, 0.35, 0.34, 0.35, 0.36, 0.33, 0.35]

    axes[0].plot(epochs, losses, color=COLORS['pfn'], linewidth=2, marker='o', markersize=3)
    axes[0].axhline(y=np.log(2), color='gray', linestyle=':', alpha=0.7, label='Random (ln2 = 0.693)')
    axes[0].axhline(y=0.35, color='red', linestyle='--', alpha=0.5, label='Final = 0.35')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Mean Loss (BCE)')
    axes[0].set_title('(a) PFN Training on BNN Prior')
    axes[0].legend(fontsize=9)

    # (b) Accuracy comparison
    methods = ['PFN', 'SVI']
    accuracies = [0.8590, 0.5883]
    colors_b = [COLORS['pfn'], COLORS['svi']]

    bars = axes[1].bar(methods, accuracies, color=colors_b, edgecolor='white', width=0.5)
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('(b) Classification Accuracy')
    axes[1].set_ylim(0, 1.0)
    axes[1].axhline(y=0.5, color='gray', linestyle=':', alpha=0.7, label='Random baseline')
    axes[1].legend()
    for bar, val in zip(bars, accuracies):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    # (c) Speed comparison (log scale)
    methods_c = ['PFN\n(inference)', 'SVI\n(per dataset)']
    times = [0.041, 6.3]
    colors_c = [COLORS['pfn'], COLORS['svi']]

    bars_c = axes[2].bar(methods_c, times, color=colors_c, edgecolor='white', width=0.5)
    axes[2].set_ylabel('Time (seconds, log scale)')
    axes[2].set_title('(c) Inference Speed')
    axes[2].set_yscale('log')
    for bar, val in zip(bars_c, times):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() * 1.1,
                    f'{val:.3f}s', ha='center', va='bottom', fontweight='bold', fontsize=11)

    # Add speedup annotation
    axes[2].annotate(f'153x faster', xy=(0, 0.041), xytext=(0.5, 0.3),
                    fontsize=12, fontweight='bold', color='red',
                    arrowprops=dict(arrowstyle='->', color='red', lw=1.5))

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig4_bayesian_nn_comparison.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


# ============================================================
# Figure 5: Tabular Evaluation - Pre-trained Models
# ============================================================
def fig5_tabular_evaluation():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Data
    datasets = ['Iris (2-class)', 'Breast Cancer']
    pfn_bnn_auc = [1.0000, 0.9959]
    pfn_gp_auc = [0.0857, 0.7592]
    logreg_auc = [1.0000, 0.9967]

    x = np.arange(len(datasets))
    width = 0.25

    bars1 = ax1.bar(x - width, pfn_bnn_auc, width, label='PFN (BNN prior)', color=COLORS['bnn'], edgecolor='white')
    bars2 = ax1.bar(x, pfn_gp_auc, width, label='PFN (GP prior)', color=COLORS['gp'], edgecolor='white')
    bars3 = ax1.bar(x + width, logreg_auc, width, label='Logistic Regression', color=COLORS['logreg'], edgecolor='white')

    ax1.set_ylabel('AUC Score')
    ax1.set_title('(a) AUC Score on Tabular Datasets')
    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.set_ylim(0, 1.15)
    ax1.legend(loc='upper left')
    ax1.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            val = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8, rotation=0)

    # Accuracy comparison
    pfn_bnn_acc = [1.0000, 0.9714]
    pfn_gp_acc = [0.5000, 0.7714]
    logreg_acc = [1.0000, 0.9714]

    bars4 = ax2.bar(x - width, pfn_bnn_acc, width, label='PFN (BNN prior)', color=COLORS['bnn'], edgecolor='white')
    bars5 = ax2.bar(x, pfn_gp_acc, width, label='PFN (GP prior)', color=COLORS['gp'], edgecolor='white')
    bars6 = ax2.bar(x + width, logreg_acc, width, label='Logistic Regression', color=COLORS['logreg'], edgecolor='white')

    ax2.set_ylabel('Accuracy')
    ax2.set_title('(b) Accuracy on Tabular Datasets')
    ax2.set_xticks(x)
    ax2.set_xticklabels(datasets)
    ax2.set_ylim(0, 1.15)
    ax2.legend(loc='upper left')
    ax2.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5)

    for bars in [bars4, bars5, bars6]:
        for bar in bars:
            val = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig5_tabular_evaluation.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


# ============================================================
# Figure 6: Adaptive Bar Distribution - MSE by Context
# ============================================================
def fig6_adaptive_bar():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    eval_positions = [5, 10, 15]
    mse_values = [0.4820, 0.4034, 0.3241]

    ax1.plot(eval_positions, mse_values, color=COLORS['adaptive'], linewidth=2.5, marker='D', markersize=10)
    ax1.fill_between(eval_positions, 0, mse_values, color=COLORS['adaptive'], alpha=0.1)
    ax1.set_xlabel('Number of Context Points')
    ax1.set_ylabel('MSE')
    ax1.set_title('(a) Adaptive BarDist: MSE vs Context Size')

    for x, y in zip(eval_positions, mse_values):
        ax1.annotate(f'{y:.4f}', (x, y), textcoords="offset points", xytext=(0, 12),
                    ha='center', fontsize=11, fontweight='bold')

    # Compare standard vs adaptive
    # Standard bar dist (from Experiment 2 ridge, extrapolated for GP)
    standard_final_loss = 0.44   # Exp1 GP with GaussianNLL
    adaptive_final_loss = 0.84   # Exp5 with adaptive bar dist

    methods = ['GaussianNLL\n(Exp 1)', 'Standard Bar\n(Exp 2)', 'Adaptive Bar\n(Exp 5)']
    final_losses = [0.44, -1.11, 0.84]
    colors_bar = [COLORS['pfn'], COLORS['ridge'], COLORS['adaptive']]

    bars = ax2.bar(methods, final_losses, color=colors_bar, edgecolor='white', width=0.5)
    ax2.set_ylabel('Final Loss')
    ax2.set_title('(b) Loss Functions Comparison')
    ax2.axhline(y=0, color='gray', linestyle=':', alpha=0.7)

    for bar, val in zip(bars, final_losses):
        offset = 0.03 if val >= 0 else -0.08
        ax2.text(bar.get_x() + bar.get_width()/2., val + offset,
                f'{val:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig6_adaptive_bar_distribution.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


# ============================================================
# Figure 7: Architecture Diagram
# ============================================================
def fig7_architecture():
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title('PFN (Prior-Fitted Network) Architecture', fontsize=16, fontweight='bold', pad=20)

    def draw_box(ax, x, y, w, h, text, color='#E3F2FD', edge='#1565C0', fontsize=10):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                                        facecolor=color, edgecolor=edge, linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize, fontweight='bold')

    def draw_arrow(ax, x1, y1, x2, y2, color='#333'):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color=color, lw=1.5))

    # Input layer
    draw_box(ax, 0.5, 0.5, 3, 1.0, 'X (features)\n[seq_len, B, num_feat]', '#E8F5E9', '#2E7D32')
    draw_box(ax, 4, 0.5, 3, 1.0, 'Y (targets)\n[seq_len, B, 1]', '#FFF3E0', '#E65100')

    # Encoders
    draw_box(ax, 0.5, 2.2, 3, 0.8, 'X Encoder\nLinear(num_feat, emsize)', '#E3F2FD', '#1565C0')
    draw_box(ax, 4, 2.2, 3, 0.8, 'Y Encoder\nLinear(1, emsize)', '#E3F2FD', '#1565C0')

    draw_arrow(ax, 2, 1.5, 2, 2.2)
    draw_arrow(ax, 5.5, 1.5, 5.5, 2.2)

    # Fusion
    draw_box(ax, 1.5, 3.5, 4.5, 1.0,
             'Input Fusion\ntrain: x_enc + y_enc\ntest: x_enc only',
             '#F3E5F5', '#6A1B9A', fontsize=9)
    draw_arrow(ax, 2, 3.0, 3, 3.5)
    draw_arrow(ax, 5.5, 3.0, 4.5, 3.5)

    # Positional encoding
    draw_box(ax, 1.5, 5.0, 4.5, 0.7, 'Positional Encoding (optional)', '#E0F7FA', '#00695C')
    draw_arrow(ax, 3.75, 4.5, 3.75, 5.0)

    # Transformer
    draw_box(ax, 0.5, 6.2, 6.5, 1.5,
             'Transformer Encoder\nN layers x [MultiHeadAttn + FFN(GELU)]\nD_q Attention Mask | Zero-init Residuals',
             '#FFEBEE', '#B71C1C', fontsize=10)
    draw_arrow(ax, 3.75, 5.7, 3.75, 6.2)

    # Decoder
    draw_box(ax, 1.5, 8.2, 4.5, 0.8, 'Decoder\nLinear -> GELU -> Linear(n_out)', '#E8F5E9', '#2E7D32')
    draw_arrow(ax, 3.75, 7.7, 3.75, 8.2)

    # Output
    draw_box(ax, 1.5, 9.3, 4.5, 0.5, 'Prediction: p(y_test | D_train, x_test)', '#FFF9C4', '#F57F17')
    draw_arrow(ax, 3.75, 9.0, 3.75, 9.3)

    # D_q mask detail (right side)
    draw_box(ax, 8.5, 5.5, 7, 4.0,
             'D_q Attention Mask\n\n'
             '              train_1  train_2  test_1  test_2\n'
             'train_1  [    1         1          0        0    ]\n'
             'train_2  [    1         1          0        0    ]\n'
             'test_1   [    1         1          1        0    ]\n'
             'test_2   [    1         1          0        1    ]\n\n'
             'Train tokens attend to all train tokens\n'
             'Test tokens attend to train + self only\n'
             '-> Permutation invariant prediction',
             '#FFF8E1', '#FF6F00', fontsize=8)

    draw_arrow(ax, 7.0, 7.0, 8.5, 7.0, color='#FF6F00')

    # Loss functions (right bottom)
    draw_box(ax, 8.5, 0.5, 7, 4.5,
             'Loss Functions\n\n'
             'GaussianNLL:  -log N(y | mu, sigma^2)\n'
             '  Output: [mean, variance]\n\n'
             'BarDistribution:  -log p(bucket(y))/width\n'
             '  Output: logits over K buckets\n\n'
             'FullSupportBarDist: + HalfNormal tails\n'
             '  Supports unbounded y\n\n'
             'BCE/CE: Binary/Multi-class classification',
             '#F1F8E9', '#33691E', fontsize=8)

    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig7_architecture_diagram.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


# ============================================================
# Figure 8: Comprehensive Summary Dashboard
# ============================================================
def fig8_summary_dashboard():
    fig = plt.figure(figsize=(18, 12))

    # Layout: 2x3 grid
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35)

    # (1) All experiments - final loss comparison
    ax1 = fig.add_subplot(gs[0, 0])
    exp_names = ['Exp1\nGP+NLL', 'Exp2\nRidge+Bar', 'Exp3\nBNN+BCE', 'Exp5\nGP+AdaptBar']
    final_losses = [0.44, -1.11, 0.35, 0.84]
    colors = [COLORS['pfn'], COLORS['ridge'], COLORS['bnn'], COLORS['adaptive']]
    bars = ax1.bar(exp_names, final_losses, color=colors, edgecolor='white')
    ax1.set_ylabel('Final Loss')
    ax1.set_title('Final Training Loss by Experiment')
    ax1.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    for bar, val in zip(bars, final_losses):
        offset = 0.03 if val >= 0 else -0.08
        ax1.text(bar.get_x() + bar.get_width()/2., val + offset,
                f'{val:.2f}', ha='center', va='bottom' if val >= 0 else 'top', fontweight='bold')

    # (2) Training time comparison
    ax2 = fig.add_subplot(gs[0, 1])
    exp_names_t = ['Exp1\nGP', 'Exp2\nRidge', 'Exp3\nBNN', 'Exp5\nAdaptBar']
    train_times = [68.5, 80.1, 160.6, 85.8]
    bars_t = ax2.bar(exp_names_t, train_times, color=colors, edgecolor='white')
    ax2.set_ylabel('Time (seconds)')
    ax2.set_title('Training Time by Experiment')
    for bar, val in zip(bars_t, train_times):
        ax2.text(bar.get_x() + bar.get_width()/2., val + 2,
                f'{val:.0f}s', ha='center', va='bottom', fontweight='bold')

    # (3) PFN vs Baselines (Exp3 & Exp4 combined)
    ax3 = fig.add_subplot(gs[0, 2])
    categories = ['BNN Exp3\nAccuracy', 'Tabular\nIris AUC', 'Tabular\nBreast AUC']
    pfn_vals = [0.859, 1.000, 0.996]
    baseline_vals = [0.588, 1.000, 0.997]
    baseline_names = ['SVI', 'LogReg', 'LogReg']

    x = np.arange(len(categories))
    width = 0.35
    ax3.bar(x - width/2, pfn_vals, width, label='PFN', color=COLORS['pfn'])
    ax3.bar(x + width/2, baseline_vals, width, label='Baseline', color=COLORS['svi'])
    ax3.set_ylabel('Score')
    ax3.set_title('PFN vs Baselines')
    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, fontsize=9)
    ax3.set_ylim(0, 1.15)
    ax3.legend()

    # (4) Context size effect across experiments
    ax4 = fig.add_subplot(gs[1, 0:2])
    ctx_sizes = [5, 10, 15]

    # Exp1: PFN NLL
    pfn_nll = [0.5250, 0.4246, 0.4020]
    gp_nll = [0.4035, 0.3706, 0.3691]
    # Exp5: MSE
    adapt_mse = [0.4820, 0.4034, 0.3241]

    ax4.plot(ctx_sizes, pfn_nll, 'o-', color=COLORS['pfn'], linewidth=2, markersize=8, label='Exp1: PFN NLL')
    ax4.plot(ctx_sizes, gp_nll, 's--', color=COLORS['gp'], linewidth=2, markersize=8, label='Exp1: Exact GP NLL')
    ax4.plot(ctx_sizes, adapt_mse, 'D-', color=COLORS['adaptive'], linewidth=2, markersize=8, label='Exp5: Adaptive Bar MSE')

    ax4.set_xlabel('Number of Context Points')
    ax4.set_ylabel('Loss / Error')
    ax4.set_title('Performance Improves with More Context (In-Context Learning)')
    ax4.legend()

    # (5) Key takeaways
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')

    takeaways = [
        "KEY FINDINGS",
        "",
        "1. PFN approaches exact GP",
        "   (gap: 0.03 nats at 15 pts)",
        "",
        "2. PFN >> SVI in accuracy",
        "   (85.9% vs 58.8%)",
        "",
        "3. PFN inference: 153x faster",
        "   (0.04s vs 6.3s)",
        "",
        "4. Prior selection is critical",
        "   (BNN prior >> GP prior",
        "    for classification)",
        "",
        "5. Bar Distribution enables",
        "   full predictive distributions",
    ]

    for i, line in enumerate(takeaways):
        weight = 'bold' if i == 0 or line.startswith(('1.', '2.', '3.', '4.', '5.')) else 'normal'
        color = '#B71C1C' if i == 0 else '#1A237E' if line.startswith(('1.', '2.', '3.', '4.', '5.')) else '#333'
        fontsize = 13 if i == 0 else 10
        ax5.text(0.05, 0.95 - i * 0.058, line, transform=ax5.transAxes,
                fontsize=fontsize, fontweight=weight, color=color,
                fontfamily='monospace', va='top')

    plt.suptitle('Transformers Can Do Bayesian Inference - Experiment Summary',
                 fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, 'fig8_summary_dashboard.png')
    plt.savefig(path)
    plt.close()
    print(f'Saved {path}')


if __name__ == '__main__':
    print("Generating all figures...")
    fig1_gp_training_loss()
    fig2_pfn_vs_gp()
    fig3_ridge_training()
    fig4_bayesian_nn_comparison()
    fig5_tabular_evaluation()
    fig6_adaptive_bar()
    fig7_architecture()
    fig8_summary_dashboard()
    print("\nAll figures generated successfully!")
    print(f"Output directory: {FIGURES_DIR}")

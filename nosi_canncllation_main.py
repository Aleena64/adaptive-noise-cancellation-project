"""
Adaptive Noise Cancellation - Complete Implementation with Visualizations
==========================================================================
Phase 1: Foundation LMS Implementation
Phase 2: Advanced Variants with Comprehensive Comparison

Features:
- Standard LMS (baseline)
- Variable Step-Size LMS (VSS-LMS)
- Leaky LMS (LLMS)
- Normalized LMS (NLMS)
- Hybrid Two-Stage Architecture
- Beautiful, clean visualizations
- Comprehensive performance comparison

Author: Advanced DSP Course Project
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List
from abc import ABC, abstractmethod

# Set plot style for professional appearance
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9


# ============================================================================
# BASE CLASS - Consistent Interface
# ============================================================================

class AdaptiveFilter(ABC):
    """Abstract base class for all adaptive filter variants."""
    
    def __init__(self, filter_length: int, **kwargs):
        self.L = filter_length
        self.weights = np.zeros(filter_length)
        self.buffer = np.zeros(filter_length)
        self.iteration = 0
        
        # Performance tracking
        self.mse_history = []
        self.weight_norm_history = []
        self.step_size_history = []
        
    @abstractmethod
    def update(self, x: float, d: float) -> Tuple[float, float]:
        """Process one sample. Must be implemented by subclasses."""
        pass
    
    def filter_signal(self, reference: np.ndarray, desired: np.ndarray) -> Dict:
        """Filter entire signal and track performance."""
        N = len(reference)
        output = np.zeros(N)
        error = np.zeros(N)
        
        for n in range(N):
            y, e = self.update(reference[n], desired[n])
            output[n] = y
            error[n] = e
            self.iteration = n
        
        # Compute smoothed MSE
        mse_smooth = self._smooth_mse(error)
        
        return {
            'output': output,
            'error': error,
            'mse': mse_smooth,
            'weights_final': self.weights.copy(),
            'weight_norm_history': np.array(self.weight_norm_history),
            'step_size_history': np.array(self.step_size_history),
            'final_mse': np.mean(error[-1000:] ** 2),
            'algorithm': self.__class__.__name__
        }
    
    def _smooth_mse(self, error: np.ndarray, window: int = 200) -> np.ndarray:
        """Apply moving average to MSE for smooth visualization."""
        mse = error ** 2
        kernel = np.ones(window) / window
        return np.convolve(mse, kernel, mode='same')


# ============================================================================
# ALGORITHM IMPLEMENTATIONS
# ============================================================================

class StandardLMS(AdaptiveFilter):
    """Classical LMS Algorithm (Baseline)"""
    
    def __init__(self, filter_length: int, step_size: float):
        super().__init__(filter_length)
        self.mu = step_size
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        y = np.dot(self.weights, self.buffer)
        e = d - y
        self.weights += self.mu * e * self.buffer
        
        self.weight_norm_history.append(np.linalg.norm(self.weights))
        self.step_size_history.append(self.mu)
        
        return y, e


class VariableStepSizeLMS(AdaptiveFilter):
    """Variable Step-Size LMS with Lorentzian adaptation"""
    
    def __init__(self, filter_length: int, mu_max: float = 0.01, 
                 mu_min: float = 0.0001, beta: float = 100.0):
        super().__init__(filter_length)
        self.mu_max = mu_max
        self.mu_min = mu_min
        self.beta = beta
        self.mu_current = mu_max
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        y = np.dot(self.weights, self.buffer)
        e = d - y
        
        # Adapt step-size based on error
        error_power = e ** 2
        self.mu_current = self.mu_max / (1 + self.beta * error_power)
        self.mu_current = np.clip(self.mu_current, self.mu_min, self.mu_max)
        
        self.weights += self.mu_current * e * self.buffer
        
        self.weight_norm_history.append(np.linalg.norm(self.weights))
        self.step_size_history.append(self.mu_current)
        
        return y, e


class LeakyLMS(AdaptiveFilter):
    """Leaky LMS with coefficient drift prevention"""
    
    def __init__(self, filter_length: int, step_size: float, gamma: float = 0.999):
        super().__init__(filter_length)
        self.mu = step_size
        self.gamma = gamma
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        y = np.dot(self.weights, self.buffer)
        e = d - y
        
        # Leaky update with drift prevention
        self.weights = self.gamma * self.weights + self.mu * e * self.buffer
        
        self.weight_norm_history.append(np.linalg.norm(self.weights))
        self.step_size_history.append(self.mu)
        
        return y, e


class NormalizedLMS(AdaptiveFilter):
    """Normalized LMS with input power normalization"""
    
    def __init__(self, filter_length: int, mu: float = 0.5, epsilon: float = 1e-6):
        super().__init__(filter_length)
        self.mu = mu
        self.epsilon = epsilon
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        y = np.dot(self.weights, self.buffer)
        e = d - y
        
        # Normalize by input power
        input_power = np.dot(self.buffer, self.buffer)
        normalized_step = self.mu / (self.epsilon + input_power)
        self.weights += normalized_step * e * self.buffer
        
        self.weight_norm_history.append(np.linalg.norm(self.weights))
        self.step_size_history.append(normalized_step)
        
        return y, e


class ZeroPhaseFilter:
    """Zero-phase filtering for pre-processing"""
    
    def __init__(self, cutoff_freq: float, fs: int):
        self.cutoff = cutoff_freq
        self.fs = fs
        omega = 2 * np.pi * cutoff_freq / fs
        self.alpha = 1 - np.exp(-omega)
    
    def filter(self, signal: np.ndarray) -> np.ndarray:
        """Apply zero-phase filtering using forward-backward approach"""
        y_forward = self._ema_filter(signal)
        y_backward = self._ema_filter(y_forward[::-1])[::-1]
        return y_backward
    
    def _ema_filter(self, signal: np.ndarray) -> np.ndarray:
        filtered = np.zeros_like(signal)
        filtered[0] = signal[0]
        for n in range(1, len(signal)):
            filtered[n] = self.alpha * signal[n] + (1 - self.alpha) * filtered[n-1]
        return filtered


class HybridTwoStageProcessor:
    """Hybrid architecture: Zero-phase + Adaptive filtering"""
    
    def __init__(self, zp_cutoff: float, fs: int, adaptive_filter: AdaptiveFilter):
        self.zp_filter = ZeroPhaseFilter(zp_cutoff, fs)
        self.adaptive_filter = adaptive_filter
        
    def process(self, reference: np.ndarray, desired: np.ndarray) -> Dict:
        # Stage 1: Zero-phase pre-processing
        desired_zp = self.zp_filter.filter(desired)
        reference_zp = self.zp_filter.filter(reference)
        
        # Stage 2: Adaptive filtering
        results = self.adaptive_filter.filter_signal(reference_zp, desired_zp)
        results['stage1_output'] = desired_zp
        results['hybrid'] = True
        
        return results


# ============================================================================
# PERFORMANCE METRICS
# ============================================================================

def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """Calculate Signal-to-Noise Ratio in dB"""
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    return 10 * np.log10(signal_power / (noise_power + 1e-12))


def calculate_convergence_time(mse_curve: np.ndarray, fs: int) -> Tuple[int, float]:
    """Calculate convergence time and sample index"""
    final_mse = np.mean(mse_curve[-1000:])
    threshold = 1.1 * final_mse
    converged_idx = np.where(mse_curve < threshold)[0]
    
    if len(converged_idx) > 0:
        conv_sample = converged_idx[0]
    else:
        conv_sample = len(mse_curve)
    
    conv_time_ms = (conv_sample / fs) * 1000
    return conv_sample, conv_time_ms


# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def plot_time_domain_signals(t: np.ndarray, clean: np.ndarray, 
                            noisy: np.ndarray, filtered: np.ndarray,
                            algorithm_name: str):
    """Plot time-domain comparison with clean separation"""
    fig, axes = plt.subplots(3, 1, figsize=(15, 9))
    fig.suptitle(f'Time-Domain Signal Comparison - {algorithm_name}', 
                 fontsize=14, fontweight='bold', y=0.995)
    
    # Zoom to first 0.1 seconds for clarity
    zoom_samples = int(0.1 * len(t) / (t[-1] - t[0]))
    
    # Clean signal
    axes[0].plot(t[:zoom_samples], clean[:zoom_samples], 'g-', linewidth=1.5, label='Clean Signal')
    axes[0].set_ylabel('Amplitude', fontweight='bold')
    axes[0].set_title('Original Clean Signal', fontweight='bold')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([t[0], t[zoom_samples-1]])
    
    # Noisy signal
    axes[1].plot(t[:zoom_samples], noisy[:zoom_samples], 'r-', linewidth=1, 
                alpha=0.7, label='Noisy Signal')
    axes[1].set_ylabel('Amplitude', fontweight='bold')
    axes[1].set_title('Noisy Signal (Input)', fontweight='bold')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([t[0], t[zoom_samples-1]])
    
    # Filtered signal
    axes[2].plot(t[:zoom_samples], filtered[:zoom_samples], 'b-', linewidth=1.5,
                label='Filtered Signal')
    axes[2].plot(t[:zoom_samples], clean[:zoom_samples], 'g--', linewidth=1, 
                alpha=0.5, label='Clean Reference')
    axes[2].set_xlabel('Time (seconds)', fontweight='bold')
    axes[2].set_ylabel('Amplitude', fontweight='bold')
    axes[2].set_title('Filtered Output (After Noise Cancellation)', fontweight='bold')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlim([t[0], t[zoom_samples-1]])
    
    plt.tight_layout()
    return fig


def plot_convergence_curves(results_dict: Dict, t: np.ndarray):
    """Plot MSE convergence curves for all algorithms"""
    fig, ax = plt.subplots(1, 1, figsize=(15, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    linestyles = ['-', '--', '-.', ':', '-', '--']
    
    for idx, (name, result) in enumerate(results_dict.items()):
        mse_db = 10 * np.log10(result['mse'] + 1e-12)
        ax.plot(t, mse_db, linestyles[idx % len(linestyles)], 
               color=colors[idx % len(colors)], linewidth=2, 
               label=name, alpha=0.8)
    
    ax.set_xlabel('Time (seconds)', fontweight='bold')
    ax.set_ylabel('MSE (dB)', fontweight='bold')
    ax.set_title('Convergence Curves Comparison - All Algorithms', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_step_size_adaptation(results_dict: Dict, t: np.ndarray):
    """Plot step-size adaptation for VSS-LMS"""
    fig, ax = plt.subplots(1, 1, figsize=(15, 6))
    
    for name, result in results_dict.items():
        if 'VSS' in name or 'Variable' in name:
            step_history = result['step_size_history']
            if len(step_history) > 0:
                ax.plot(t, step_history, linewidth=2, label=name, alpha=0.8)
    
    ax.set_xlabel('Time (seconds)', fontweight='bold')
    ax.set_ylabel('Step Size (μ)', fontweight='bold')
    ax.set_title('Variable Step-Size Adaptation Over Time', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_performance_comparison(comparison_metrics: Dict):
    """Plot bar charts comparing algorithm performance"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Comprehensive Performance Comparison', 
                fontsize=14, fontweight='bold', y=0.995)
    
    algorithms = list(comparison_metrics.keys())
    colors = plt.cm.Set3(np.linspace(0, 1, len(algorithms)))
    
    # Convergence time
    conv_times = [comparison_metrics[alg]['convergence_time_ms'] for alg in algorithms]
    axes[0, 0].bar(range(len(algorithms)), conv_times, color=colors, edgecolor='black', linewidth=1.5)
    axes[0, 0].set_xticks(range(len(algorithms)))
    axes[0, 0].set_xticklabels(algorithms, rotation=45, ha='right')
    axes[0, 0].set_ylabel('Time (ms)', fontweight='bold')
    axes[0, 0].set_title('Convergence Speed', fontweight='bold')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Final MSE
    final_mses = [comparison_metrics[alg]['final_mse'] for alg in algorithms]
    axes[0, 1].bar(range(len(algorithms)), final_mses, color=colors, edgecolor='black', linewidth=1.5)
    axes[0, 1].set_xticks(range(len(algorithms)))
    axes[0, 1].set_xticklabels(algorithms, rotation=45, ha='right')
    axes[0, 1].set_ylabel('MSE', fontweight='bold')
    axes[0, 1].set_title('Steady-State MSE (Lower is Better)', fontweight='bold')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # SNR Improvement
    snr_improvements = [comparison_metrics[alg]['snr_improvement_db'] for alg in algorithms]
    axes[1, 0].bar(range(len(algorithms)), snr_improvements, color=colors, edgecolor='black', linewidth=1.5)
    axes[1, 0].set_xticks(range(len(algorithms)))
    axes[1, 0].set_xticklabels(algorithms, rotation=45, ha='right')
    axes[1, 0].set_ylabel('SNR Gain (dB)', fontweight='bold')
    axes[1, 0].set_title('SNR Improvement (Higher is Better)', fontweight='bold')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Summary table
    axes[1, 1].axis('off')
    table_data = []
    for alg in algorithms:
        table_data.append([
            alg,
            f"{comparison_metrics[alg]['convergence_time_ms']:.1f}",
            f"{comparison_metrics[alg]['final_mse']:.6f}",
            f"{comparison_metrics[alg]['snr_improvement_db']:.2f}"
        ])
    
    table = axes[1, 1].table(cellText=table_data,
                            colLabels=['Algorithm', 'Conv.(ms)', 'MSE', 'SNR(dB)'],
                            cellLoc='center',
                            loc='center',
                            bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(table_data) + 1):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.tight_layout()
    return fig


def plot_weight_evolution(results_dict: Dict, t: np.ndarray):
    """Plot weight norm evolution over time"""
    fig, ax = plt.subplots(1, 1, figsize=(15, 6))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    for idx, (name, result) in enumerate(results_dict.items()):
        weight_norm = result['weight_norm_history']
        if len(weight_norm) > 0:
            ax.plot(t, weight_norm, linewidth=2, 
                   color=colors[idx % len(colors)], 
                   label=name, alpha=0.8)
    
    ax.set_xlabel('Time (seconds)', fontweight='bold')
    ax.set_ylabel('Weight Vector Norm ||w||', fontweight='bold')
    ax.set_title('Weight Vector Evolution Over Time', 
                fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# ============================================================================
# MAIN DEMONSTRATION
# ============================================================================

def main():
    """Complete demonstration with all algorithms and visualizations"""
    
    print("\n" + "="*80)
    print("ADAPTIVE NOISE CANCELLATION - COMPLETE DEMONSTRATION")
    print("="*80)
    
    # Configuration
    FS = 16000
    DURATION = 3.0
    FILTER_LEN = 32
    SNR_INPUT = 5
    
    print(f"\n[Configuration]")
    print(f"  Sampling Rate: {FS} Hz")
    print(f"  Duration: {DURATION} s")
    print(f"  Filter Length: {FILTER_LEN} taps")
    print(f"  Input SNR: {SNR_INPUT} dB")
    
    # Generate signals
    print(f"\n[Generating Test Signals...]")
    N = int(DURATION * FS)
    t = np.arange(N) / FS
    
    # Clean signal: Multi-tone
    clean = (np.sin(2*np.pi*440*t) + 
             0.5*np.sin(2*np.pi*880*t) +
             0.3*np.sin(2*np.pi*1320*t))
    clean = 0.7 * clean / np.max(np.abs(clean))
    
    # Noise
    noise_ref = np.random.randn(N) * 0.5
    signal_power = np.mean(clean ** 2)
    noise_power_target = signal_power / (10 ** (SNR_INPUT / 10))
    noise = noise_ref * np.sqrt(noise_power_target / np.mean(noise_ref ** 2))
    desired = clean + noise
    
    input_snr = calculate_snr(clean, noise)
    print(f"  ✓ Signals generated (Actual Input SNR: {input_snr:.2f} dB)")
    
    # Initialize all algorithms
    print(f"\n[Initializing Algorithms...]")
    algorithms = {
        'Standard LMS': StandardLMS(FILTER_LEN, step_size=0.001),
        'VSS-LMS': VariableStepSizeLMS(FILTER_LEN, mu_max=0.01, mu_min=0.0001, beta=100),
        'Leaky LMS': LeakyLMS(FILTER_LEN, step_size=0.001, gamma=0.999),
        'NLMS': NormalizedLMS(FILTER_LEN, mu=0.5, epsilon=1e-6),
    }
    
    # Add Hybrid
    hybrid = HybridTwoStageProcessor(
        zp_cutoff=500, fs=FS,
        adaptive_filter=NormalizedLMS(FILTER_LEN, mu=0.5)
    )
    
    print(f"  ✓ {len(algorithms)} algorithms + 1 hybrid initialized")
    
    # Run all algorithms
    print(f"\n[Running Algorithms...]")
    results = {}
    comparison_metrics = {}
    
    for name, alg in algorithms.items():
        print(f"  Processing: {name}...")
        result = alg.filter_signal(noise_ref, desired)
        results[name] = result
        
        # Calculate metrics
        filtered = result['error']
        residual_noise = filtered - clean
        output_snr = calculate_snr(clean, residual_noise)
        conv_samples, conv_time = calculate_convergence_time(result['mse'], FS)
        
        comparison_metrics[name] = {
            'convergence_time_ms': conv_time,
            'convergence_samples': conv_samples,
            'final_mse': result['final_mse'],
            'output_snr_db': output_snr,
            'snr_improvement_db': output_snr - input_snr
        }
        
        print(f"    → Conv: {conv_time:.1f}ms | MSE: {result['final_mse']:.6f} | SNR: +{output_snr - input_snr:.2f}dB")
    
    # Process Hybrid
    print(f"  Processing: Hybrid (ZP + NLMS)...")
    result = hybrid.process(noise_ref, desired)
    results['Hybrid'] = result
    
    filtered = result['error']
    residual_noise = filtered - clean
    output_snr = calculate_snr(clean, residual_noise)
    conv_samples, conv_time = calculate_convergence_time(result['mse'], FS)
    
    comparison_metrics['Hybrid'] = {
        'convergence_time_ms': conv_time,
        'convergence_samples': conv_samples,
        'final_mse': result['final_mse'],
        'output_snr_db': output_snr,
        'snr_improvement_db': output_snr - input_snr
    }
    
    print(f"    → Conv: {conv_time:.1f}ms | MSE: {result['final_mse']:.6f} | SNR: +{output_snr - input_snr:.2f}dB")
    
    # Generate all visualizations
    print(f"\n[Generating Visualizations...]")
    
    # 1. Time-domain comparison (for best algorithm - Hybrid)
    print(f"  Creating time-domain plots...")
    fig1 = plot_time_domain_signals(t, clean, desired, 
                                    results['Hybrid']['error'], 
                                    'Hybrid (Best Performance)')
    
    # 2. Convergence curves
    print(f"  Creating convergence curves...")
    fig2 = plot_convergence_curves(results, t)
    
    # 3. Step-size adaptation
    print(f"  Creating step-size adaptation plot...")
    fig3 = plot_step_size_adaptation(results, t)
    
    # 4. Performance comparison
    print(f"  Creating performance comparison...")
    fig4 = plot_performance_comparison(comparison_metrics)
    
    # 5. Weight evolution
    print(f"  Creating weight evolution plot...")
    fig5 = plot_weight_evolution(results, t)
    
    # Summary table
    print(f"\n" + "="*80)
    print("PERFORMANCE SUMMARY")
    print("="*80)
    print(f"{'Algorithm':<20} {'Conv.(ms)':<12} {'Final MSE':<14} {'SNR Imp.(dB)':<12}")
    print("-"*80)
    for name, metrics in comparison_metrics.items():
        print(f"{name:<20} {metrics['convergence_time_ms']:>10.1f}  "
              f"{metrics['final_mse']:>12.6f}  {metrics['snr_improvement_db']:>10.2f}")
    print("="*80)
    
    # Find best performer
    best_alg = max(comparison_metrics.items(), 
                   key=lambda x: x[1]['snr_improvement_db'])
    print(f"\n✓ Best Overall Performance: {best_alg[0]}")
    print(f"  SNR Improvement: {best_alg[1]['snr_improvement_db']:.2f} dB")
    print(f"  Convergence Time: {best_alg[1]['convergence_time_ms']:.1f} ms")
    
    print(f"\n[All visualizations ready! Close plot windows to continue...]")
    plt.show()
    
    print(f"\n" + "="*80)
    print("DEMONSTRATION COMPLETE")
    print("="*80)
    
    return results, comparison_metrics


if __name__ == "__main__":
    results, metrics = main()
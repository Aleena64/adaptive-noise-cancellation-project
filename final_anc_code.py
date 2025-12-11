import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple
from abc import ABC, abstractmethod
import warnings

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams.update({
    'figure.figsize': (15, 10),
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9
})

class AdaptiveFilter(ABC):
    
    def __init__(self, filter_length: int):
        self.L = filter_length
        self.weights = np.zeros(filter_length)
        self.buffer = np.zeros(filter_length)
        self.weight_norm_history = []
        self.step_size_history = []
        
    @abstractmethod
    def update(self, x: float, d: float) -> Tuple[float, float]:
        pass
    
    def filter_signal(self, reference: np.ndarray, desired: np.ndarray) -> Dict:
        N = len(reference)
        output = np.zeros(N)
        error = np.zeros(N)
        
        for n in range(N):
            y, e = self.update(reference[n], desired[n])
            output[n] = y
            error[n] = e
        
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
        mse = error ** 2
        kernel = np.ones(window) / window
        return np.convolve(mse, kernel, mode='same')

class StandardLMS(AdaptiveFilter):
    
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
    
    def __init__(self, filter_length: int, mu_max: float = 0.01, 
                 mu_min: float = 0.0001, beta: float = 100.0, method: str = 'lorentzian'):
        super().__init__(filter_length)
        self.mu_max = mu_max
        self.mu_min = mu_min
        self.beta = beta
        self.method = method
        self.mu_current = mu_max
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        y = np.dot(self.weights, self.buffer)
        e = d - y
        
        error_power = e ** 2
        if self.method == 'karni':
            self.mu_current = 0.01 * np.exp(-self.beta * error_power)
        else:
            self.mu_current = self.mu_max / (1 + self.beta * error_power)
        
        self.mu_current = np.clip(self.mu_current, self.mu_min, self.mu_max)
        self.weights += self.mu_current * e * self.buffer
        
        self.weight_norm_history.append(np.linalg.norm(self.weights))
        self.step_size_history.append(self.mu_current)
        return y, e


class LeakyLMS(AdaptiveFilter):
    
    def __init__(self, filter_length: int, step_size: float, gamma: float = 0.999):
        super().__init__(filter_length)
        self.mu = step_size
        self.gamma = gamma
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        y = np.dot(self.weights, self.buffer)
        e = d - y
        self.weights = self.gamma * self.weights + self.mu * e * self.buffer
        self.weight_norm_history.append(np.linalg.norm(self.weights))
        self.step_size_history.append(self.mu)
        return y, e


class NormalizedLMS(AdaptiveFilter):
    
    def __init__(self, filter_length: int, mu: float = 0.5, epsilon: float = 1e-6):
        super().__init__(filter_length)
        self.mu = mu
        self.epsilon = epsilon
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        y = np.dot(self.weights, self.buffer)
        e = d - y
        input_power = np.dot(self.buffer, self.buffer)
        normalized_step = self.mu / (self.epsilon + input_power)
        self.weights += normalized_step * e * self.buffer
        self.weight_norm_history.append(np.linalg.norm(self.weights))
        self.step_size_history.append(normalized_step)
        return y, e


class ZeroPhaseFilter:
    
    def __init__(self, cutoff_freq: float, fs: int):
        omega = 2 * np.pi * cutoff_freq / fs
        self.alpha = 1 - np.exp(-omega)
    
    def filter(self, signal: np.ndarray) -> np.ndarray:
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
    
    def __init__(self, zp_cutoff: float, fs: int, adaptive_filter: AdaptiveFilter):
        self.zp_filter = ZeroPhaseFilter(zp_cutoff, fs)
        self.adaptive_filter = adaptive_filter
        
    def process(self, reference: np.ndarray, desired: np.ndarray) -> Dict:
        desired_zp = self.zp_filter.filter(desired)
        reference_zp = self.zp_filter.filter(reference)
        results = self.adaptive_filter.filter_signal(reference_zp, desired_zp)
        results['stage1_output'] = desired_zp
        results['hybrid'] = True
        return results


class NoiseTypeDetector:
    
    @staticmethod
    def analyze_noise(signal: np.ndarray, window_size: int = 1000) -> Dict:
        N = len(signal)
        n_windows = max(N // window_size, 1)
        
        window_means = []
        window_vars = []
        
        for i in range(n_windows):
            start = i * window_size
            end = min(start + window_size, N)
            window = signal[start:end]
            window_means.append(np.mean(window))
            window_vars.append(np.var(window))
        
        mean_variation = np.var(window_means) if len(window_means) > 1 else 0
        var_variation = np.var(window_vars) if len(window_vars) > 1 else 0
        
        threshold = 3 * np.std(signal)
        impulse_ratio = np.sum(np.abs(signal) > threshold) / N
        
        overall_var = np.var(signal)
        is_stationary = (mean_variation < 0.01 * overall_var and 
                        var_variation < 0.1 * np.mean(window_vars))
        is_impulsive = impulse_ratio > 0.05
        signal_power = np.var(signal)
        
        if N > 50000:
            recommendation = "LeakyLMS"
            rationale = "Long-duration signal. LLMS prevents coefficient drift."
        elif not is_stationary and signal_power > 0.1:
            recommendation = "VSS-LMS"
            rationale = "Non-stationary noise. VSS-LMS adapts to changing conditions."
        elif signal_power > 1.0:
            recommendation = "NLMS"
            rationale = "High power signal. NLMS provides power-independent stability."
        elif is_stationary:
            recommendation = "StandardLMS"
            rationale = "Stationary noise. Standard LMS is efficient."
        else:
            recommendation = "Hybrid"
            rationale = "Complex noise. Hybrid combines complementary strengths."
        
        return {
            'stationary': is_stationary,
            'impulsive': is_impulsive,
            'signal_power': signal_power,
            'recommendation': recommendation,
            'rationale': rationale
        }

def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    if noise_power < 1e-12:
        return 100.0
    return 10 * np.log10(signal_power / noise_power)


def calculate_convergence_time(mse_curve: np.ndarray, fs: int) -> Tuple[int, float]:
    final_mse = np.mean(mse_curve[-1000:])
    threshold = 1.1 * final_mse
    converged_idx = np.where(mse_curve < threshold)[0]
    if len(converged_idx) > 0:
        conv_sample = converged_idx[0]
    else:
        conv_sample = len(mse_curve)
    conv_time_ms = (conv_sample / fs) * 1000
    return conv_sample, conv_time_ms

def plot_time_domain(t, clean, noisy, filtered, algorithm_name):
    fig, axes = plt.subplots(3, 1, figsize=(15, 9))
    fig.suptitle(f'Time-Domain Signals - {algorithm_name}', fontsize=14, fontweight='bold')
    
    zoom = int(0.1 * len(t) / (t[-1] - t[0]))
    
    axes[0].plot(t[:zoom], clean[:zoom], 'g-', linewidth=1.5, label='Clean')
    axes[0].set_ylabel('Amplitude')
    axes[0].set_title('Original Clean Signal')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(t[:zoom], noisy[:zoom], 'r-', linewidth=1, alpha=0.7, label='Noisy')
    axes[1].set_ylabel('Amplitude')
    axes[1].set_title('Noisy Signal (Input)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(t[:zoom], filtered[:zoom], 'b-', linewidth=1.5, label='Filtered')
    axes[2].plot(t[:zoom], clean[:zoom], 'g--', linewidth=1, alpha=0.5, label='Clean Ref')
    axes[2].set_xlabel('Time (seconds)')
    axes[2].set_ylabel('Amplitude')
    axes[2].set_title('Filtered Output')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_convergence(results_dict, t):
    fig, ax = plt.subplots(1, 1, figsize=(15, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    styles = ['-', '--', '-.', ':', '-', '--']
    
    for idx, (name, result) in enumerate(results_dict.items()):
        mse_db = 10 * np.log10(result['mse'] + 1e-12)
        ax.plot(t, mse_db, styles[idx % len(styles)], color=colors[idx % len(colors)], 
               linewidth=2, label=name, alpha=0.8)
    
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('MSE (dB)')
    ax.set_title('Convergence Curves - All Algorithms', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_step_size(results_dict, t):
    fig, ax = plt.subplots(1, 1, figsize=(15, 6))
    
    for name, result in results_dict.items():
        if 'VSS' in name or 'Variable' in name:
            step_history = result['step_size_history']
            if len(step_history) > 0:
                ax.plot(t, step_history, linewidth=2, label=name, alpha=0.8)
    
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Step Size (μ)')
    ax.set_title('Variable Step-Size Adaptation', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_performance_bars(comparison_metrics):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Performance Comparison', fontsize=14, fontweight='bold')
    
    algorithms = list(comparison_metrics.keys())
    colors = plt.cm.Set3(np.linspace(0, 1, len(algorithms)))

    conv_times = [comparison_metrics[alg]['convergence_time_ms'] for alg in algorithms]
    axes[0, 0].bar(range(len(algorithms)), conv_times, color=colors, edgecolor='black', linewidth=1.5)
    axes[0, 0].set_xticks(range(len(algorithms)))
    axes[0, 0].set_xticklabels(algorithms, rotation=45, ha='right')
    axes[0, 0].set_ylabel('Time (ms)')
    axes[0, 0].set_title('Convergence Speed')
    axes[0, 0].grid(axis='y', alpha=0.3)

    final_mses = [comparison_metrics[alg]['final_mse'] for alg in algorithms]
    axes[0, 1].bar(range(len(algorithms)), final_mses, color=colors, edgecolor='black', linewidth=1.5)
    axes[0, 1].set_xticks(range(len(algorithms)))
    axes[0, 1].set_xticklabels(algorithms, rotation=45, ha='right')
    axes[0, 1].set_ylabel('MSE')
    axes[0, 1].set_title('Steady-State MSE')
    axes[0, 1].grid(axis='y', alpha=0.3)

    snr_improvements = [comparison_metrics[alg]['snr_improvement_db'] for alg in algorithms]
    axes[1, 0].bar(range(len(algorithms)), snr_improvements, color=colors, edgecolor='black', linewidth=1.5)
    axes[1, 0].set_xticks(range(len(algorithms)))
    axes[1, 0].set_xticklabels(algorithms, rotation=45, ha='right')
    axes[1, 0].set_ylabel('SNR Gain (dB)')
    axes[1, 0].set_title('SNR Improvement')
    axes[1, 0].grid(axis='y', alpha=0.3)

    axes[1, 1].axis('off')
    table_data = []
    for alg in algorithms:
        table_data.append([
            alg[:15],
            f"{comparison_metrics[alg]['convergence_time_ms']:.1f}",
            f"{comparison_metrics[alg]['final_mse']:.6f}",
            f"{comparison_metrics[alg]['snr_improvement_db']:.2f}"
        ])
    
    table = axes[1, 1].table(cellText=table_data,
                            colLabels=['Algorithm', 'Conv(ms)', 'MSE', 'SNR(dB)'],
                            cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    for i in range(4):
        table[(0, i)].set_facecolor('#40466e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    for i in range(1, len(table_data) + 1):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.tight_layout()
    return fig


def plot_weight_evolution(results_dict, t):
    fig, ax = plt.subplots(1, 1, figsize=(15, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    for idx, (name, result) in enumerate(results_dict.items()):
        weight_norm = result['weight_norm_history']
        if len(weight_norm) > 0:
            ax.plot(t, weight_norm, linewidth=2, color=colors[idx % len(colors)], 
                   label=name, alpha=0.8)
    
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Weight Norm ||w||')
    ax.set_title('Weight Evolution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def main():
    print("\n" + "="*80)
    print("ADAPTIVE NOISE CANCELLATION - FINAL DEMONSTRATION")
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

    print(f"\n[Generating Signals]")
    N = int(DURATION * FS)
    t = np.arange(N) / FS
    
    clean = (np.sin(2*np.pi*440*t) + 0.5*np.sin(2*np.pi*880*t) + 0.3*np.sin(2*np.pi*1320*t))
    clean = 0.7 * clean / np.max(np.abs(clean))
    
    noise_ref = np.random.randn(N) * 0.5
    signal_power = np.mean(clean ** 2)
    noise_power_target = signal_power / (10 ** (SNR_INPUT / 10))
    noise = noise_ref * np.sqrt(noise_power_target / np.mean(noise_ref ** 2))
    desired = clean + noise
    
    input_snr = calculate_snr(clean, noise)
    print(f"   Generated (Input SNR: {input_snr:.2f} dB)")

    print(f"\n[Noise Analysis]")
    detector = NoiseTypeDetector()
    noise_analysis = detector.analyze_noise(noise)
    print(f"  Stationary: {noise_analysis['stationary']}")
    print(f"  Recommendation: {noise_analysis['recommendation']}")
    print(f"  Rationale: {noise_analysis['rationale']}")

    print(f"\n[Running Algorithms]")
    algorithms = {
        'Standard LMS': StandardLMS(FILTER_LEN, 0.001),
        'VSS-LMS (Lorentzian)': VariableStepSizeLMS(FILTER_LEN, 0.01, 0.0001, 100, 'lorentzian'),
        'VSS-LMS (Karni)': VariableStepSizeLMS(FILTER_LEN, 0.01, 0.0001, 50, 'karni'),
        'Leaky LMS': LeakyLMS(FILTER_LEN, 0.001, 0.999),
        'NLMS': NormalizedLMS(FILTER_LEN, 0.5, 1e-6),
    }
    
    results = {}
    comparison_metrics = {}
    
    for name, alg in algorithms.items():
        print(f"  {name}...", end=' ')
        result = alg.filter_signal(noise_ref, desired)
        results[name] = result
        
        filtered = result['error']
        residual_noise = filtered - clean
        output_snr = calculate_snr(clean, residual_noise)
        conv_samples, conv_time = calculate_convergence_time(result['mse'], FS)
        
        comparison_metrics[name] = {
            'convergence_time_ms': conv_time,
            'final_mse': result['final_mse'],
            'snr_improvement_db': output_snr - input_snr
        }
        
        print(f"Conv: {conv_time:.1f}ms | SNR: +{output_snr - input_snr:.2f}dB")

    print(f"  Hybrid...", end=' ')
    hybrid = HybridTwoStageProcessor(500, FS, NormalizedLMS(FILTER_LEN, 0.5))
    result = hybrid.process(noise_ref, desired)
    results['Hybrid'] = result
    
    filtered = result['error']
    residual_noise = filtered - clean
    output_snr = calculate_snr(clean, residual_noise)
    conv_samples, conv_time = calculate_convergence_time(result['mse'], FS)
    
    comparison_metrics['Hybrid'] = {
        'convergence_time_ms': conv_time,
        'final_mse': result['final_mse'],
        'snr_improvement_db': output_snr - input_snr
    }
    
    print(f"Conv: {conv_time:.1f}ms | SNR: +{output_snr - input_snr:.2f}dB")
    
    print("PERFORMANCE SUMMARY")
    print(f"{'Algorithm':<22} {'Conv(ms)':<12} {'MSE':<14} {'SNR Imp(dB)':<12}")
    for name, metrics in comparison_metrics.items():
        print(f"{name:<22} {metrics['convergence_time_ms']:>10.1f}  "
              f"{metrics['final_mse']:>12.6f}  {metrics['snr_improvement_db']:>10.2f}")
    
    best_alg = max(comparison_metrics.items(), key=lambda x: x[1]['snr_improvement_db'])
    print(f"\nBest Performance: {best_alg[0]}")
    print(f"  SNR Improvement: {best_alg[1]['snr_improvement_db']:.2f} dB")
    
    print(f"\n[Creating Visualizations]")
    fig1 = plot_time_domain(t, clean, desired, results['Hybrid']['error'], 'Hybrid')
    fig2 = plot_convergence(results, t)
    fig3 = plot_step_size(results, t)
    fig4 = plot_performance_bars(comparison_metrics)
    fig5 = plot_weight_evolution(results, t)
    plt.show()
    
    
    return results, comparison_metrics


if __name__ == "__main__":
    results, metrics = main()
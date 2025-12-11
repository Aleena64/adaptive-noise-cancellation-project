"""
Adaptive Noise Cancellation - LMS Algorithm Foundation
========================================================
Clean, extensible implementation focusing on core concepts.

LMS Update Rule: w(n+1) = w(n) + μ·e(n)·x(n)
Author: DSP Course Project
"""

import numpy as np
from typing import Dict, Tuple


class LMSFilter:
    """
    Least Mean Squares (LMS) Adaptive Filter
    
    Core adaptive filtering with weight updates based on error minimization.
    """
    
    def __init__(self, filter_length: int, step_size: float):
        """
        Initialize LMS filter.
        
        Args:
            filter_length: Number of filter taps (order + 1)
            step_size: Learning rate μ (controls adaptation speed)
        """
        self.L = filter_length
        self.mu = step_size
        self.weights = np.zeros(filter_length)
        self.buffer = np.zeros(filter_length)
        
    def update(self, x: float, d: float) -> Tuple[float, float]:
        """
        Process one sample and adapt weights.
        
        Args:
            x: Reference input sample
            d: Desired output sample
            
        Returns:
            (y, e): Filter output and error signal
        """
        # Shift buffer and insert new sample
        self.buffer = np.roll(self.buffer, 1)
        self.buffer[0] = x
        
        # Compute output: y = w^T · x
        y = np.dot(self.weights, self.buffer)
        
        # Compute error: e = d - y
        e = d - y
        
        # Update weights: w = w + μ·e·x (gradient descent)
        self.weights += self.mu * e * self.buffer
        
        return y, e
    
    def filter(self, reference: np.ndarray, desired: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Filter entire signal.
        
        Args:
            reference: Reference signal (correlated with noise)
            desired: Desired signal (noisy signal to clean)
            
        Returns:
            Dictionary with 'output', 'error', and 'mse' arrays
        """
        N = len(reference)
        output = np.zeros(N)
        error = np.zeros(N)
        mse = np.zeros(N)
        
        for n in range(N):
            y, e = self.update(reference[n], desired[n])
            output[n] = y
            error[n] = e
            mse[n] = e ** 2
        
        # Smooth MSE with moving average
        window = 100
        mse = np.convolve(mse, np.ones(window)/window, mode='same')
        
        return {'output': output, 'error': error, 'mse': mse}


class SignalGenerator:
    """Generate test signals for ANC demonstration."""
    
    def __init__(self, fs: int = 16000):
        """
        Args:
            fs: Sampling rate in Hz
        """
        self.fs = fs
    
    def sine_wave(self, duration: float, freq: float) -> np.ndarray:
        """Generate sinusoidal signal."""
        t = np.arange(int(duration * self.fs)) / self.fs
        return np.sin(2 * np.pi * freq * t)
    
    def white_noise(self, duration: float, power: float = 1.0) -> np.ndarray:
        """Generate white Gaussian noise."""
        N = int(duration * self.fs)
        noise = np.random.randn(N)
        return noise * np.sqrt(power)
    
    def add_noise(self, signal: np.ndarray, snr_db: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Add noise to signal at specified SNR.
        
        Args:
            signal: Clean signal
            snr_db: Desired SNR in decibels
            
        Returns:
            (noisy_signal, noise)
        """
        # Generate noise
        noise = np.random.randn(len(signal))
        
        # Calculate powers
        signal_power = np.mean(signal ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        
        # Scale noise
        noise = noise * np.sqrt(noise_power / np.mean(noise ** 2))
        
        return signal + noise, noise


def calculate_snr(signal: np.ndarray, noise: np.ndarray) -> float:
    """Calculate Signal-to-Noise Ratio in dB."""
    signal_power = np.mean(signal ** 2)
    noise_power = np.mean(noise ** 2)
    return 10 * np.log10(signal_power / (noise_power + 1e-12))


def demo():
    """Demonstrate LMS adaptive noise cancellation."""
    
    print("=" * 60)
    print("LMS Adaptive Noise Cancellation - Core Demo")
    print("=" * 60)
    
    # Configuration
    FS = 16000          # Sampling rate
    DURATION = 2.0      # Signal duration (seconds)
    FILTER_LEN = 32     # Filter taps
    MU = 0.001          # Step size
    SNR_INPUT = 5       # Input SNR (dB)
    
    print(f"\nSetup:")
    print(f"  Sampling Rate: {FS} Hz")
    print(f"  Duration: {DURATION} s")
    print(f"  Filter Length: {FILTER_LEN}")
    print(f"  Step Size (μ): {MU}")
    print(f"  Input SNR: {SNR_INPUT} dB")
    
    # Generate signals
    print("\n" + "-" * 60)
    print("Generating Signals...")
    
    sig_gen = SignalGenerator(fs=FS)
    
    # Clean signal: two-tone audio
    clean = sig_gen.sine_wave(DURATION, 440) + 0.5 * sig_gen.sine_wave(DURATION, 880)
    clean = 0.7 * clean / np.max(np.abs(clean))
    
    # Noise reference (correlated with actual noise)
    noise_ref = sig_gen.white_noise(DURATION, power=0.5)
    
    # Create noisy signal
    noisy, actual_noise = sig_gen.add_noise(clean, SNR_INPUT)
    
    print(f"  Clean signal power: {np.mean(clean**2):.4f}")
    print(f"  Noise power: {np.mean(actual_noise**2):.4f}")
    
    # Apply LMS filter
    print("\n" + "-" * 60)
    print("Applying LMS Filter...")
    
    lms = LMSFilter(filter_length=FILTER_LEN, step_size=MU)
    results = lms.filter(noise_ref, noisy)
    
    filtered = results['error']  # Cleaned signal
    mse_curve = results['mse']
    
    print(f"  Final MSE: {mse_curve[-1]:.6f}")
    print(f"  Final weight norm: {np.linalg.norm(lms.weights):.4f}")
    
    # Performance metrics
    print("\n" + "-" * 60)
    print("Performance Metrics:")
    
    input_snr = calculate_snr(clean, actual_noise)
    output_noise = filtered - clean
    output_snr = calculate_snr(clean, output_noise)
    
    print(f"  Input SNR:  {input_snr:.2f} dB")
    print(f"  Output SNR: {output_snr:.2f} dB")
    print(f"  Improvement: {output_snr - input_snr:.2f} dB")
    
    # Convergence analysis
    converged_idx = np.where(mse_curve < 1.1 * mse_curve[-1000:].mean())[0]
    if len(converged_idx) > 0:
        conv_time = converged_idx[0] / FS * 1000
        print(f"  Convergence time: {conv_time:.1f} ms")
    
    print("\n" + "=" * 60)
    print("Demo Complete!")
    print("=" * 60)
    
    return {
        'clean': clean,
        'noisy': noisy,
        'filtered': filtered,
        'mse': mse_curve,
        'weights': lms.weights,
        'metrics': {
            'input_snr': input_snr,
            'output_snr': output_snr,
            'improvement': output_snr - input_snr
        }
    }


if __name__ == "__main__":
    results = demo()
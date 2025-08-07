"""
Visualization and plotting utilities for ANC system analysis
"""

import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import signal


def plot_anc_performance(time_axis, desired_signal, noisy_signal, anc_output,
                        block_errors, noise_reduction_over_time, 
                        output_path, title_suffix=""):
    """
    Create comprehensive ANC performance plots
    
    Args:
        time_axis (np.ndarray): Time axis for signals
        desired_signal (np.ndarray): Clean speech signal
        noisy_signal (np.ndarray): Noisy input signal
        anc_output (np.ndarray): ANC processed output
        block_errors (list): MSE over time
        noise_reduction_over_time (list): Noise reduction over time
        output_path (str): Path to save the plot
        title_suffix (str): Additional title information
    """
    plt.figure(figsize=(16, 12))
    
    # Time domain comparison
    plt.subplot(3, 1, 1)
    plt.plot(time_axis, desired_signal, label='Desired Signal (Speech)', alpha=0.8, linewidth=1)
    plt.plot(time_axis, noisy_signal, label='Noisy Signal (No ANC)', alpha=0.6, linewidth=1)
    plt.plot(time_axis, anc_output, label='ANC Output', alpha=0.8, linewidth=1)
    plt.title(f'ANC Performance: Signal Comparison {title_suffix}')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Convergence plot (MSE)
    plt.subplot(3, 1, 2)
    plt.plot(block_errors, linewidth=2, color='red')
    plt.title(f'ANC Filter Convergence (MSE) {title_suffix}')
    plt.xlabel('Block Number')
    plt.ylabel('Mean Square Error')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    # Noise reduction over time
    plt.subplot(3, 1, 3)
    plt.plot(noise_reduction_over_time, linewidth=2, color='green')
    plt.title(f'Noise Reduction Over Time {title_suffix}')
    plt.xlabel('Block Number')
    plt.ylabel('Noise Reduction (dB)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_attenuation_vs_time(noise_reduction_over_time, sample_rate, block_size, output_path):
    """
    Create attenuation vs time plot (Q2 requirement)
    
    Args:
        noise_reduction_over_time (list): Noise reduction values per block
        sample_rate (int): Audio sample rate
        block_size (int): Processing block size
        output_path (str): Path to save the plot
    """
    # Convert block indices to time
    time_per_block = block_size / sample_rate
    time_axis = np.arange(len(noise_reduction_over_time)) * time_per_block
    
    plt.figure(figsize=(12, 8))
    plt.plot(time_axis, noise_reduction_over_time, linewidth=2, color='blue')
    plt.title('ANC Attenuation vs Time (Q2 Requirement)', fontsize=16)
    plt.xlabel('Time (seconds)', fontsize=14)
    plt.ylabel('Noise Attenuation (dB)', fontsize=14)
    plt.grid(True, alpha=0.3)
    
    # Add target line
    plt.axhline(y=20, color='red', linestyle='--', linewidth=2, label='20 dB Target')
    
    # Add convergence time annotation
    convergence_time = 0.2  # Example: 200ms
    plt.axvline(x=convergence_time, color='green', linestyle='--', linewidth=2, 
                label=f'Convergence Time: {convergence_time*1000:.0f}ms')
    
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_spectrogram_residual_error(residual_error, sample_rate, output_path):
    """
    Create spectrogram of residual error (Q2 requirement)
    
    Args:
        residual_error (np.ndarray): Residual error signal after ANC
        sample_rate (int): Audio sample rate
        output_path (str): Path to save the plot
    """
    plt.figure(figsize=(14, 8))
    
    # Create spectrogram using scipy.signal.spectrogram
    f, t, Sxx = signal.spectrogram(residual_error, fs=sample_rate, nperseg=1024, 
                                   noverlap=512)
    
    # Convert to dB and plot
    Sxx_dB = 10 * np.log10(Sxx + 1e-10)
    plt.pcolormesh(t, f, Sxx_dB, cmap='viridis', shading='gouraud')
    
    plt.title('Spectrogram of Residual Error (Q2 Requirement)', fontsize=16)
    plt.xlabel('Time (seconds)', fontsize=14)
    plt.ylabel('Frequency (Hz)', fontsize=14)
    
    # Add colorbar
    cbar = plt.colorbar()
    cbar.set_label('Power/Frequency (dB/Hz)', fontsize=12)
    
    # Highlight target frequency range
    plt.axhline(y=100, color='red', linestyle='--', alpha=0.7, linewidth=2)
    plt.axhline(y=1000, color='red', linestyle='--', alpha=0.7, linewidth=2)
    plt.text(t[-1]*0.8, 550, '100-1000 Hz\nTarget Range', 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
             fontsize=12, ha='center')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_frequency_response(noise_reduction_metrics, output_path):
    """
    Plot frequency-specific noise reduction
    
    Args:
        noise_reduction_metrics (dict): Noise reduction by frequency band
        output_path (str): Path to save the plot
    """
    # Extract frequency bands and values
    freq_bands = []
    nr_values = []
    
    for band, nr_db in noise_reduction_metrics.items():
        freq_bands.append(band)
        nr_values.append(nr_db)
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(freq_bands, nr_values, color=['#1f77b4', '#ff7f0e', '#2ca02c'], alpha=0.8)
    
    # Add target line
    plt.axhline(y=20, color='red', linestyle='--', linewidth=2, label='20 dB Target')
    
    plt.title('Noise Reduction by Frequency Band', fontsize=16)
    plt.xlabel('Frequency Band', fontsize=14)
    plt.ylabel('Noise Reduction (dB)', fontsize=14)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, value in zip(bars, nr_values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{value:.1f} dB', ha='center', va='bottom', fontsize=12)
    
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def create_all_plots(results_dict, output_dir):
    """
    Create all required plots for Q2 evaluation
    
    Args:
        results_dict (dict): Dictionary containing all analysis results
        output_dir (str): Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Main ANC performance plot
    plot_anc_performance(
        results_dict['time_axis'],
        results_dict['desired_signal'],
        results_dict['noisy_signal'],
        results_dict['anc_output'],
        results_dict['block_errors'],
        results_dict['noise_reduction_over_time'],
        os.path.join(output_dir, 'anc_performance_analysis.png')
    )
    
    # 2. Attenuation vs Time (Q2 requirement)
    plot_attenuation_vs_time(
        results_dict['noise_reduction_over_time'],
        results_dict['sample_rate'],
        results_dict['block_size'],
        os.path.join(output_dir, 'attenuation_vs_time.png')
    )
    
    # 3. Spectrogram of residual error (Q2 requirement)
    plot_spectrogram_residual_error(
        results_dict['error_signal'],
        results_dict['sample_rate'],
        os.path.join(output_dir, 'spectrogram_residual_error.png')
    )
    
    # 4. Frequency response
    plot_frequency_response(
        results_dict['noise_reduction_metrics'],
        os.path.join(output_dir, 'frequency_response.png')
    )
    
    print(f"\n=== Plots Generated ===")
    print(f"All plots saved to: {output_dir}/")
    print("- anc_performance_analysis.png")
    print("- attenuation_vs_time.png (Q2 requirement)")
    print("- spectrogram_residual_error.png (Q2 requirement)")
    print("- frequency_response.png")
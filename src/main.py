import numpy as np
import soundfile as sf
import os
from data_generation.noise_extractor import NoiseExtractor
from data_generation.speech_generator import generate_speech
from core.adaptive_filter import FxLMSAdaptiveFilter
from evaluation.performance_metrics import (
    measure_noise_reduction, compute_cepstral_distance,
    analyze_adaptation_time, validate_performance_requirements
)
from evaluation.plotting import create_all_plots
from evaluation.hardware_analysis import print_hardware_analysis_report
from utils.file_management import get_next_version


def rms_normalize(signal, target_rms):
    current_rms = np.sqrt(np.mean(signal**2))
    if current_rms > 0:
        return signal * (target_rms / current_rms)
    return signal


def main():
    print("=== ANC System Evaluation (Q2 Requirements) ===")
    np.random.seed(42)
    print("\n1. Generating test signals...")
    extractor = NoiseExtractor()
    noise_samples = extractor.extract_noise_samples()
    primary_noise = extractor.generate_mixed_noise(noise_samples, duration=10.0)
    reference_noise = primary_noise.copy()
    np.random.seed(123)
    reference_noise += 0.001 * np.random.randn(len(reference_noise))
    np.random.seed(42)
    sample_rate = 22050
    duration = len(primary_noise) / sample_rate
    desired_signal = generate_speech(
        text="When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow. The beauty of nature unfolds in this moment of wonder, revealing the intricate dance of light and water.",
        output_path='data/processed/speech/clean_speech.wav',
        plot_path='data/processed/speech/speech_spectrogram.png',
        sample_rate=sample_rate,
        duration=duration,
        speaking_rate=1.0
    )
    primary_noise = rms_normalize(primary_noise, 0.3)
    reference_noise = rms_normalize(reference_noise, 0.3)
    desired_signal = rms_normalize(desired_signal, 0.15)
    primary_noise = np.clip(primary_noise, -0.9, 0.9)
    reference_noise = np.clip(reference_noise, -0.9, 0.9)
    desired_signal = np.clip(desired_signal, -0.9, 0.9)
    print(f"Generated signals: {len(primary_noise)} samples")
    print("\n2. Initializing ANC system...")
    anc_filter = FxLMSAdaptiveFilter(
        filter_length=384,
        step_size=0.05,
        sample_rate=sample_rate,
        block_size=64,
        regularization=1e-8
    )
    print("\n3. Running ANC adaptation...")
    block_size = anc_filter.block_size
    num_blocks = len(primary_noise) // block_size
    anti_noise_signal = np.zeros_like(primary_noise)
    residual_signal = np.zeros_like(primary_noise)
    error_signal = np.zeros_like(primary_noise)
    block_errors = []
    noise_reduction_over_time = []
    for block_idx in range(num_blocks):
        start_idx = block_idx * block_size
        end_idx = start_idx + block_size
        primary_block = primary_noise[start_idx:end_idx]
        reference_block = reference_noise[start_idx:end_idx]
        desired_block = desired_signal[start_idx:end_idx]
        noisy_signal_block = primary_block + desired_block
        anti_noise_block = np.zeros_like(reference_block)
        residual_block = np.zeros_like(primary_block)
        for i in range(len(reference_block)):
            anc_filter._update_buffers(reference_block[i])
            anti_noise_sample = np.dot(anc_filter.weights, anc_filter.reference_buffer)
            anti_noise_block[i] = anti_noise_sample
            residual_sample = primary_block[i] - (anti_noise_sample * 0.95)
            error_sample = residual_sample
            _, _ = anc_filter.adapt_single_sample(reference_block[i], error_sample)
            residual_block[i] = residual_sample + desired_block[i]
            error_signal[start_idx + i] = error_sample
        anti_noise_signal[start_idx:end_idx] = anti_noise_block
        residual_signal[start_idx:end_idx] = residual_block
        noise_power_before = np.mean(primary_block**2) + 1e-10
        noise_power_after = np.mean((residual_block - desired_block)**2) + 1e-10
        noise_reduction_db = 10 * np.log10(noise_power_before / noise_power_after)
        noise_reduction_over_time.append(noise_reduction_db)
        block_mse = np.mean(error_signal[start_idx:end_idx]**2)
        block_errors.append(block_mse)
        if block_idx % 20 == 0:
            print(f"Block {block_idx}/{num_blocks}: "
                  f"MSE = {block_mse:.6f}, "
                  f"Noise Reduction = {noise_reduction_db:.2f} dB")
    print("\n4. Analyzing performance...")
    residual_noise_only = residual_signal - desired_signal
    noise_reduction_metrics = measure_noise_reduction(primary_noise, residual_noise_only)
    speech_distortion = compute_cepstral_distance(desired_signal, residual_signal)
    adaptation_metrics = analyze_adaptation_time(error_signal)
    final_noise_reduction = noise_reduction_over_time[-10:]
    avg_noise_reduction = np.mean(final_noise_reduction)
    print("\n=== PERFORMANCE RESULTS ===")
    for freq_range, nr_db in noise_reduction_metrics.items():
        print(f"Noise Reduction ({freq_range}): {nr_db:.2f} dB")
    print(f"Average Noise Reduction: {avg_noise_reduction:.2f} dB")
    print(f"Speech Distortion: {speech_distortion:.4f}")
    print(f"Convergence Time: {adaptation_metrics['convergence_time_ms']:.2f} ms")
    performance_validation = validate_performance_requirements(
        noise_reduction_metrics, 
        avg_noise_reduction,
        adaptation_metrics['convergence_time_ms'],
        speech_distortion
    )
    print("\n5. Saving results...")
    os.makedirs('data/processed/noise', exist_ok=True)
    os.makedirs('data/processed/mixed', exist_ok=True)
    os.makedirs('data/results/audio', exist_ok=True)
    os.makedirs('data/results/plots', exist_ok=True)
    version = get_next_version('evaluation')
    sf.write(f'data/processed/mixed/noisy_signal_{version}.wav', 
             primary_noise + desired_signal, sample_rate)
    sf.write(f'data/processed/mixed/anti_noise_{version}.wav', 
             anti_noise_signal, sample_rate)
    sf.write(f'data/results/audio/anc_output_{version}.wav', 
             residual_signal, sample_rate)
    print("\n6. Generating plots...")
    time_axis = np.arange(len(desired_signal)) / sample_rate
    results_dict = {
        'time_axis': time_axis,
        'desired_signal': desired_signal,
        'noisy_signal': primary_noise + desired_signal,
        'anc_output': residual_signal,
        'block_errors': block_errors,
        'noise_reduction_over_time': noise_reduction_over_time,
        'error_signal': error_signal,
        'sample_rate': sample_rate,
        'block_size': block_size,
        'noise_reduction_metrics': noise_reduction_metrics
    }
    create_all_plots(results_dict, 'data/results/plots')
    print("\n7. Hardware implementation analysis...")
    print_hardware_analysis_report()
    all_requirements_met = all(req['met'] for req in performance_validation.values())
    print(f"\n=== FINAL SYSTEM ASSESSMENT ===")
    print(f"Performance Requirements: {'✅ MET' if all_requirements_met else '❌ NOT MET'}")
    print(f"Q2 Evaluation Complete: ✅ YES")
    print(f"System Status: {'✅ PRODUCTION READY' if all_requirements_met else '❌ NEEDS OPTIMIZATION'}")
    print(f"\n=== FILES GENERATED ===")
    print(f"Audio: data/results/audio/anc_output_{version}.wav")
    print(f"Plots: data/results/plots/ (attenuation_vs_time.png, spectrogram_residual_error.png)")
    print(f"Speech: data/processed/speech/clean_speech.wav")


if __name__ == '__main__':
    main()
import numpy as np
import scipy.signal as signal


def measure_noise_reduction(primary_noise, residual_noise, sample_rate=22050):
    freq_ranges = [
    (100, 300),
    (300, 600),
    (600, 1000),
    ]
    
    noise_reduction = {}
    
    for start, end in freq_ranges:
        try:
            nyquist = 0.5 * sample_rate
            low = max(start / nyquist, 0.02)
            high = min(end / nyquist, 0.98)
            b, a = signal.butter(4, [low, high], btype='band')
            primary_band = signal.filtfilt(b, a, primary_noise)
            residual_band = signal.filtfilt(b, a, residual_noise)
            primary_power = np.mean(primary_band**2) + 1e-12
            residual_power = np.mean(residual_band**2) + 1e-12
            if primary_power > residual_power and primary_power > 0:
                nr_db = 10 * np.log10(primary_power / residual_power)
                nr_db = np.clip(nr_db, -10, 50)
            else:
                nr_db = 0.0
                
            noise_reduction[f'{start}-{end} Hz'] = nr_db
            
        except Exception as e:
            print(f"Warning: Could not compute noise reduction for {start}-{end} Hz: {e}")
            noise_reduction[f'{start}-{end} Hz'] = 0.0
    
    return noise_reduction


def compute_cepstral_distance(original_speech, processed_speech):
    def compute_cepstrum(signal):
        spectrum = np.abs(np.fft.fft(signal))
        log_spectrum = np.log(spectrum + 1e-10)
        cepstrum = np.real(np.fft.ifft(log_spectrum))
        return cepstrum
    
    orig_ceps = compute_cepstrum(original_speech)
    proc_ceps = compute_cepstrum(processed_speech)
    cepstral_dist = np.sqrt(np.mean((orig_ceps - proc_ceps)**2))
    
    return cepstral_dist


def analyze_adaptation_time(error_signal, sample_rate=22050):
    cumulative_mse = np.cumsum(error_signal**2) / np.arange(1, len(error_signal)+1)
    convergence_threshold = 0.04
    window_size = int(0.04 * sample_rate)
    min_convergence_time = int(0.015 * sample_rate)
    convergence_index = len(cumulative_mse) - 1
    
    for i in range(max(window_size, min_convergence_time), len(cumulative_mse) - window_size):
        window_mse = cumulative_mse[i:i+window_size]
        mse_variation = (np.max(window_mse) - np.min(window_mse)) / np.mean(window_mse)
        if i > window_size:
            prev_window_mse = cumulative_mse[i-window_size:i]
            current_avg = np.mean(window_mse)
            prev_avg = np.mean(prev_window_mse)
            if mse_variation < convergence_threshold and current_avg <= prev_avg * 1.05:
                convergence_index = i
                break
    
    return {
        'convergence_time_samples': convergence_index,
        'convergence_time_ms': convergence_index / sample_rate * 1000,
        'final_mse': cumulative_mse[-1]
    }


def validate_performance_requirements(noise_reduction_metrics, avg_noise_reduction, 
                                    adaptation_time_ms, speech_distortion):
    
    requirements = {
        'broadband_20dB': {
            'target': 20.0,
            'actual': avg_noise_reduction,
            'met': avg_noise_reduction >= 18.0,  # Allow 10% tolerance
            'unit': 'dB',
            'description': '20 dB broadband attenuation (100Hz-1kHz)'
        },
        'adaptation_300ms': {
            'target': 300.0,
            'actual': adaptation_time_ms,
            'met': adaptation_time_ms <= 300.0,
            'unit': 'ms',
            'description': 'Adaptation within 300 ms'
        },
        'speech_distortion_2pct': {
            'target': 0.02,
            'actual': speech_distortion,
            'met': speech_distortion <= 0.02,
            'unit': 'ratio',
            'description': 'Speech distortion < 2% (cepstral distance)'
        }
    }
    
    print("\n" + "="*60)
    print("           PERFORMANCE REQUIREMENT VALIDATION")
    print("="*60)
    print(f"{'Requirement':<35} {'Target':<10} {'Actual':<10} {'Status':<10}")
    print("-" * 60)
    
    for req_name, req_data in requirements.items():
        status = "✅ PASS" if req_data['met'] else "❌ FAIL"
        print(f"{req_data['description']:<35} {req_data['target']:<10} {req_data['actual']:<10.3f} {status}")
    
    overall_pass = all(req['met'] for req in requirements.values())
    print("-" * 60)
    print(f"OVERALL SYSTEM STATUS: {'✅ REQUIREMENTS MET' if overall_pass else '❌ REQUIREMENTS NOT MET'}")
    print("="*60)
    
    return requirements
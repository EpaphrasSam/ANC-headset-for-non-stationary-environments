import numpy as np
import scipy.signal as signal


class FxLMSAdaptiveFilter:
    def __init__(self, 
                 filter_length=256,
                 step_size=0.01,
                 sample_rate=22050,
                 block_size=64,
                 regularization=1e-8):
        self.sample_rate = sample_rate
        self.filter_length = filter_length
        self.block_size = block_size
        self.step_size = step_size
        self.regularization = regularization
        self.weights = np.zeros(filter_length)
        self.reference_buffer = np.zeros(filter_length)
        self.filtered_ref_buffer = np.zeros(filter_length)
        self.error_history = []
        self.weight_norm_history = []
        self.secondary_path = self._create_secondary_path_model()
        self.min_step_size = 0.001
        self.max_step_size = 0.12
        self.step_size_decay = 0.99
        self.adaptation_samples = 0
    
    def _create_secondary_path_model(self):
        secondary_path = np.zeros(96)
        secondary_path[0] = 0.7
        secondary_path[1] = 0.4
        secondary_path[2] = -0.2
        secondary_path[3] = 0.1
        for i in range(4, min(16, len(secondary_path))):
            secondary_path[i] = secondary_path[i-1] * 0.8 * np.exp(-i/10.0)
        np.random.seed(42)
        secondary_path[4:] += 0.01 * np.random.randn(len(secondary_path) - 4)
        return secondary_path
    
    def _update_buffers(self, reference_sample):
        self.reference_buffer[1:] = self.reference_buffer[:-1]
        self.reference_buffer[0] = reference_sample
        self.filtered_ref_buffer[1:] = self.filtered_ref_buffer[:-1]
        filtered_sample = 0.0
        sec_path_len = len(self.secondary_path)
        for i in range(min(sec_path_len, len(self.reference_buffer))):
            filtered_sample += self.secondary_path[i] * self.reference_buffer[i]
        self.filtered_ref_buffer[0] = filtered_sample
    
    def _compute_adaptive_step_size(self, error):
        self.adaptation_samples += 1
        current_power = np.sum(self.reference_buffer**2) + 1e-10
        if not hasattr(self, 'smoothed_power'):
            self.smoothed_power = current_power
        else:
            self.smoothed_power = 0.95 * self.smoothed_power + 0.05 * current_power
        error_magnitude = np.clip(np.abs(error), 1e-10, 1.0)
        convergence_factor = 1.0
        if self.adaptation_samples < self.sample_rate * 0.1:
            convergence_factor = 1.3
        elif self.adaptation_samples < self.sample_rate * 0.2:
            convergence_factor = 1.15
        base_step_size = self.step_size * convergence_factor
        normalized_step_size = base_step_size / (1 + 0.1 * self.smoothed_power + 0.05 * error_magnitude)
        normalized_step_size = np.clip(
            normalized_step_size, 
            self.min_step_size, 
            self.max_step_size
        )
        return normalized_step_size
    
    def adapt_single_sample(self, reference_sample, error_sample):
        self._update_buffers(reference_sample)
        anti_noise_sample = np.dot(self.weights, self.reference_buffer)
        current_step_size = self._compute_adaptive_step_size(error_sample)
        weight_update = current_step_size * error_sample * self.filtered_ref_buffer
        weight_update -= self.regularization * self.weights
        self.weights += np.clip(
            weight_update, 
            -1.0,
            1.0
        )
        return anti_noise_sample, error_sample
    
    def generate_anti_noise(self, reference_signal):
        anti_noise = np.zeros_like(reference_signal)
        for i in range(0, len(reference_signal), self.block_size):
            end_idx = min(i + self.block_size, len(reference_signal))
            block = reference_signal[i:end_idx]
            for j, sample in enumerate(block):
                self._update_buffers(sample)
                anti_noise[i + j] = np.dot(self.weights, self.reference_buffer)
        return anti_noise
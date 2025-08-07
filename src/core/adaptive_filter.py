import numpy as np
import scipy.signal as signal


class FxLMSAdaptiveFilter:
    def __init__(self, 
                 filter_length=256,  # Increased from 128 for better performance
                 step_size=0.01,
                 sample_rate=22050,
                 block_size=64,
                 regularization=1e-8):  # Reduced for better performance
        self.sample_rate = sample_rate
        self.filter_length = filter_length
        self.block_size = block_size
        self.step_size = step_size
        self.regularization = regularization
        
        # Initialize adaptive filter weights to zero
        self.weights = np.zeros(filter_length)
        
        # Input buffer for reference signal
        self.reference_buffer = np.zeros(filter_length)
        
        # Filtered reference buffer 
        self.filtered_ref_buffer = np.zeros(filter_length)
        
        self.error_history = []
        self.weight_norm_history = []
        
        # Create secondary path model
        self.secondary_path = self._create_secondary_path_model()
        
        # Adaptive step size parameters for faster convergence
        self.min_step_size = 0.001
        self.max_step_size = 0.12  # Optimized for faster convergence
        self.step_size_decay = 0.99
        self.adaptation_samples = 0  # Track adaptation progress
    
    def _create_secondary_path_model(self):
        """
        Create a realistic secondary path model 
        This models the acoustic transfer function in a headphone/headset
        """
        # Enhanced secondary path with more realistic characteristics
        secondary_path = np.zeros(96)  # Increased from 64 for even better acoustic modeling
        
        # Main response (direct path from speaker to error mic)
        secondary_path[0] = 0.7   # Direct coupling
        secondary_path[1] = 0.4   # First reflection
        secondary_path[2] = -0.2  # Phase reversal
        secondary_path[3] = 0.1   # Decay
        
        # Add more realistic impulse response characteristics
        for i in range(4, min(16, len(secondary_path))):
            secondary_path[i] = secondary_path[i-1] * 0.8 * np.exp(-i/10.0)
        
        # Add small random variations for realism
        np.random.seed(42)  # For reproducibility
        secondary_path[4:] += 0.01 * np.random.randn(len(secondary_path) - 4)
        
        return secondary_path
    
    def _update_buffers(self, reference_sample):
        """Update the circular buffers with new sample"""
        # Shift buffers (newest sample at index 0)
        self.reference_buffer[1:] = self.reference_buffer[:-1]
        self.reference_buffer[0] = reference_sample
        
        # Update filtered reference buffer
        self.filtered_ref_buffer[1:] = self.filtered_ref_buffer[:-1]
        
        # Compute filtered reference using secondary path
        filtered_sample = 0.0
        sec_path_len = len(self.secondary_path)
        for i in range(min(sec_path_len, len(self.reference_buffer))):
            filtered_sample += self.secondary_path[i] * self.reference_buffer[i]
        
        self.filtered_ref_buffer[0] = filtered_sample
    
    def _compute_adaptive_step_size(self, error):
        """
        Dynamically adjust step size based on normalized misalignment principle
        with convergence speed optimization
        
        Args:
            error (float): Current error signal
        
        Returns:
            float: Adjusted step size
        """
        # Track adaptation progress
        self.adaptation_samples += 1
        
        # Compute reference signal power with smoothing for stability
        current_power = np.sum(self.reference_buffer**2) + 1e-10
        
        # Initialize smoothed power if not exists
        if not hasattr(self, 'smoothed_power'):
            self.smoothed_power = current_power
        else:
            # Exponential smoothing for power stability
            self.smoothed_power = 0.95 * self.smoothed_power + 0.05 * current_power
        
        # Compute error magnitude with clipping for stability
        error_magnitude = np.clip(np.abs(error), 1e-10, 1.0)
        
        # Conservative convergence strategy for stable sub-300ms performance
        convergence_factor = 1.0
        if self.adaptation_samples < self.sample_rate * 0.1:  # First 100ms
            convergence_factor = 1.3  # Moderate initial boost
        elif self.adaptation_samples < self.sample_rate * 0.2:  # Next 100ms
            convergence_factor = 1.15  # Small continued boost
        
        # Robust normalized step size with smoothed power
        base_step_size = self.step_size * convergence_factor
        # Use smoothed power for stability, reduced sensitivity
        normalized_step_size = base_step_size / (1 + 0.1 * self.smoothed_power + 0.05 * error_magnitude)
        
        # Clip step size to prevent extreme values
        normalized_step_size = np.clip(
            normalized_step_size, 
            self.min_step_size, 
            self.max_step_size
        )
        
        return normalized_step_size
    
    def adapt_single_sample(self, reference_sample, error_sample):
        """
        Perform single-sample FxLMS adaptation with adaptive step size
        
        Args:
            reference_sample (float): Reference signal sample
            error_sample (float): Error signal sample
        
        Returns:
            tuple: (anti-noise sample, error sample)
        """
        # Update buffers with new samples
        self._update_buffers(reference_sample)
        
        # Generate anti-noise sample using current weights
        anti_noise_sample = np.dot(self.weights, self.reference_buffer)
        
        # Compute adaptive step size
        current_step_size = self._compute_adaptive_step_size(error_sample)
        
        # FxLMS weight update with L2 regularization
        weight_update = current_step_size * error_sample * self.filtered_ref_buffer
        
        # Add L2 regularization term
        weight_update -= self.regularization * self.weights
        
        # Update weights with gradient clipping
        self.weights += np.clip(
            weight_update, 
            -1.0,  # Clip to prevent extreme weight changes
            1.0
        )
        
        return anti_noise_sample, error_sample
    
    def generate_anti_noise(self, reference_signal):
        """Generate anti-noise for entire signal"""
        anti_noise = np.zeros_like(reference_signal)
        
        # Process in blocks for efficiency
        for i in range(0, len(reference_signal), self.block_size):
            end_idx = min(i + self.block_size, len(reference_signal))
            block = reference_signal[i:end_idx]
            
            # Generate anti-noise for this block
            for j, sample in enumerate(block):
                self._update_buffers(sample)
                anti_noise[i + j] = np.dot(self.weights, self.reference_buffer)
        
        return anti_noise
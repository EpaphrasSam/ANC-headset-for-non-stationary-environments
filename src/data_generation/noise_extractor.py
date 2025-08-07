import os
import pandas as pd
import numpy as np
import librosa

class NoiseExtractor:
    def __init__(self, dataset_path='data/UrbanSound8K'):
        """
        Initialize noise extractor
        
        Args:
            dataset_path (str): Path to UrbanSound8K dataset
        """
        self.metadata_path = os.path.join(dataset_path, 'metadata', 'UrbanSound8K.csv')
        self.audio_path = os.path.join(dataset_path, 'audio')
        
        # Load metadata
        self.metadata = pd.read_csv(self.metadata_path)
        
        # Noise-relevant classes
        self.noise_classes = [
            'engine_idling', 
            'drilling', 
            'jackhammer', 
            'siren', 
            'car_horn'
        ]

    def extract_noise_samples(self, 
                               noise_classes=None, 
                               max_samples_per_class=100, 
                               sample_rate=44100,
                               max_duration=4.0):
        """
        Extract noise samples for ANC
        
        Args:
            noise_classes (list): List of noise classes to extract
            max_samples_per_class (int): Maximum samples per noise class
            sample_rate (int): Desired sample rate
            max_duration (float): Maximum duration of audio clips
        
        Returns:
            dict: Noise samples for each class
        """
        # Use default noise classes if not specified
        if noise_classes is None:
            noise_classes = self.noise_classes
        
        # Filter metadata
        noise_metadata = self.metadata[
            (self.metadata['class'].isin(noise_classes)) & 
            (self.metadata['salience'] == 1)  # Foreground sounds
        ]
        
        # Noise samples dictionary
        noise_samples = {}
        
        for noise_class in noise_classes:
            # Get samples for this class
            class_samples = noise_metadata[noise_metadata['class'] == noise_class]
            
            # Limit number of samples
            class_samples = class_samples.sample(
                n=min(len(class_samples), max_samples_per_class)
            )
            
            # Extract audio samples
            audio_clips = []
            for _, row in class_samples.iterrows():
                # Construct file path
                fold = row['fold']
                filename = row['slice_file_name']
                file_path = os.path.join(self.audio_path, f'fold{fold}', filename)
                
                # Load audio
                try:
                    # Load audio with fixed duration
                    audio, _ = librosa.load(file_path, sr=sample_rate, duration=max_duration)
                    
                    # Ensure consistent length
                    target_length = int(max_duration * sample_rate)
                    if len(audio) < target_length:
                        # Pad if too short
                        audio = np.pad(audio, (0, target_length - len(audio)), 'constant')
                    else:
                        # Truncate if too long
                        audio = audio[:target_length]
                    
                    audio_clips.append(audio)
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
            
            noise_samples[noise_class] = audio_clips
        
        return noise_samples

    def generate_mixed_noise(self, 
                               noise_samples, 
                               duration=10.0, 
                               sample_rate=22050):
        """
        Generate mixed noise signal with consistent characteristics
        
        Args:
            noise_samples (dict): Noise samples from extract_noise_samples
            duration (float): Duration of mixed noise
            sample_rate (int): Sample rate
        
        Returns:
            np.ndarray: Mixed noise signal
        """
        # Set random seed for reproducibility
        np.random.seed(42)
        
        # Initialize mixed noise with zeros
        mixed_noise = np.zeros(int(duration * sample_rate))
        
        # Ensure noise is present from the beginning
        total_samples = len(mixed_noise)
        
        # Select noise samples from different classes
        for noise_class, samples in noise_samples.items():
            if samples:
                # Randomly select a sample
                sample = samples[np.random.randint(len(samples))]
                
                # Repeat or tile the sample to fill the duration
                repeats = int(np.ceil(total_samples / len(sample)))
                extended_sample = np.tile(sample, repeats)[:total_samples]
                
                # Add the extended sample to mixed noise
                mixed_noise += extended_sample * np.random.uniform(0.5, 1.0)
        
        # Normalize to prevent clipping
        mixed_noise = mixed_noise / np.max(np.abs(mixed_noise))
        
        return mixed_noise

def main():
    # Demonstrate noise extraction
    extractor = NoiseExtractor()
    
    # Extract noise samples
    noise_samples = extractor.extract_noise_samples()
    
    # Generate mixed noise
    mixed_noise = extractor.generate_mixed_noise(noise_samples)
    
    # Optional: Save or further process
    print(f"Mixed noise shape: {mixed_noise.shape}")
    
    # Optional: Save mixed noise as WAV
    import soundfile as sf
    sf.write('data/mixed_noise_sample.wav', mixed_noise, 44100)
    print("Mixed noise sample saved to data/mixed_noise_sample.wav")

if __name__ == '__main__':
    main()
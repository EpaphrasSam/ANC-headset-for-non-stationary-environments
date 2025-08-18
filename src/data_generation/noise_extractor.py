import os
import pandas as pd
import numpy as np
import librosa

class NoiseExtractor:
    def __init__(self, dataset_path='data/UrbanSound8K'):
    # Initialize with dataset paths
        self.metadata_path = os.path.join(dataset_path, 'metadata', 'UrbanSound8K.csv')
        self.audio_path = os.path.join(dataset_path, 'audio')
        self.metadata = pd.read_csv(self.metadata_path)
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
        if noise_classes is None:
            noise_classes = self.noise_classes
        noise_metadata = self.metadata[
            (self.metadata['class'].isin(noise_classes)) & 
            (self.metadata['salience'] == 1)
        ]
        noise_samples = {}
        for noise_class in noise_classes:
            class_samples = noise_metadata[noise_metadata['class'] == noise_class]
            class_samples = class_samples.sample(
                n=min(len(class_samples), max_samples_per_class)
            )
            audio_clips = []
            for _, row in class_samples.iterrows():
                fold = row['fold']
                filename = row['slice_file_name']
                file_path = os.path.join(self.audio_path, f'fold{fold}', filename)
                try:
                    audio, _ = librosa.load(file_path, sr=sample_rate, duration=max_duration)
                    target_length = int(max_duration * sample_rate)
                    if len(audio) < target_length:
                        audio = np.pad(audio, (0, target_length - len(audio)), 'constant')
                    else:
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
        np.random.seed(42)
        mixed_noise = np.zeros(int(duration * sample_rate))
        total_samples = len(mixed_noise)
        for noise_class, samples in noise_samples.items():
            if samples:
                sample = samples[np.random.randint(len(samples))]
                repeats = int(np.ceil(total_samples / len(sample)))
                extended_sample = np.tile(sample, repeats)[:total_samples]
                mixed_noise += extended_sample * np.random.uniform(0.5, 1.0)
        mixed_noise = mixed_noise / np.max(np.abs(mixed_noise))
        return mixed_noise

def main():
    extractor = NoiseExtractor()
    noise_samples = extractor.extract_noise_samples()
    mixed_noise = extractor.generate_mixed_noise(noise_samples)
    print(f"Mixed noise shape: {mixed_noise.shape}")
    import soundfile as sf
    sf.write('data/mixed_noise_sample.wav', mixed_noise, 44100)
    print("Mixed noise sample saved to data/mixed_noise_sample.wav")

if __name__ == '__main__':
    main()
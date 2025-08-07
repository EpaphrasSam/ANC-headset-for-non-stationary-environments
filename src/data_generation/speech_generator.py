import torch
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import os

def generate_speech(text="When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow.", 
                    output_path='data/audio_variations/generated_speech.wav',
                    plot_path='data/audio_variations/speech_spectrogram.png',
                    speaker=None,
                    sample_rate=22050,  # Standard TTS sample rate
                    duration=10.0,  # Changed to 10 seconds
                    speaking_rate=1.0):  # Control speaking speed
    """
    Generate speech using Coqui TTS
    
    Parameters:
    - text: Text to convert to speech
    - output_path: Path to save the generated audio
    - plot_path: Path to save the spectrogram
    - speaker: Speaker name or ID for multi-speaker models
    - sample_rate: Sampling rate for the audio
    - duration: Duration of the generated speech (truncated or padded if needed)
    - speaking_rate: Speed of speech (1.0 is normal, < 1 is slower, > 1 is faster)
    
    Returns:
    - numpy array of the generated speech
    """
    try:
        from TTS.api import TTS
    except ImportError:
        print("Coqui TTS is not installed. Please install it using:")
        print("pip install coqui-tts")
        return None

    # Get device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize TTS with a multilingual model
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)

    # List available speakers if no speaker is provided
    if speaker is None:
        speakers = tts.speakers
        if not speakers:
            print("No speakers available.")
            return None
        
        # Choose the first speaker by default
        speaker = speakers[0]
        print(f"No speaker specified. Using default speaker: {speaker}")

    # Generate speech
    wav = tts.tts(
        text=text,
        language="en",  # English language
        speaker=speaker,  # Use the specified or default speaker
        speed=speaking_rate  # Control speaking speed
    )

    # Convert to numpy array
    speech_signal = np.array(wav)

    # Ensure full 10-second speech by extending text if needed
    attempts = 0
    while len(speech_signal) / sample_rate < duration and attempts < 3:
        # Extend text to generate longer speech
        extended_text = text + " " + text
        wav = tts.tts(
            text=extended_text,
            language="en",
            speaker=speaker,
            speed=speaking_rate
        )
        speech_signal = np.array(wav)
        attempts += 1

    # Ensure exactly 10 seconds
    target_length = int(duration * sample_rate)
    if len(speech_signal) > target_length:
        # Truncate if too long
        speech_signal = speech_signal[:target_length]
    elif len(speech_signal) < target_length:
        # Pad with zeros if too short
        speech_signal = np.pad(speech_signal, (0, target_length - len(speech_signal)), 'constant')

    # Normalize the signal
    speech_signal = speech_signal / np.max(np.abs(speech_signal))

    # Save audio file
    try:
        # Ensure directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Write audio file with error handling
        sf.write(output_path, speech_signal, sample_rate)
    except Exception as e:
        print(f"Error saving audio file {output_path}: {e}")
        # Fallback: try writing to a different location
        fallback_path = os.path.join('data', 'audio_variations', os.path.basename(output_path))
        try:
            sf.write(fallback_path, speech_signal, sample_rate)
            print(f"Saved audio to fallback location: {fallback_path}")
        except Exception as fallback_error:
            print(f"Fallback save failed: {fallback_error}")
            # Last resort: return the signal without saving
            return speech_signal

    # Create spectrogram
    plt.figure(figsize=(12, 6))
    plt.specgram(speech_signal, Fs=sample_rate)
    plt.title(f'Speech Spectrogram (Speaker: {speaker}, Rate: {speaking_rate}x)')
    plt.xlabel('Time')
    plt.ylabel('Frequency')
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    print(f"Speech generated and saved to {output_path}")
    print(f"Spectrogram saved to {plot_path}")
    print(f"Used speaker: {speaker}")
    print(f"Speaking rate: {speaking_rate}x")

    return speech_signal

def list_speakers():
    """
    List available speakers for the TTS model
    
    Returns:
    - List of available speakers
    """
    try:
        from TTS.api import TTS
    except ImportError:
        print("Coqui TTS is not installed. Please install it using:")
        print("pip install coqui-tts")
        return []

    # Initialize TTS with a multilingual model
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
    
    print("Available speakers:")
    for i, speaker in enumerate(tts.speakers, 1):
        print(f"{i}. {speaker}")
    
    return tts.speakers

def main():
    # List available speakers first
    speakers = list_speakers()
    
    # Example usage
    text = "When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow."
    
    # If speakers are available, use the first one
    if speakers:
        # Generate speech at normal speed
        generate_speech(text, 
                        speaker=speakers[0], 
                        speaking_rate=0.8,  # Slightly slower for more natural speech
                        output_path='data/audio_variations/generated_speech_slow.wav',
                        plot_path='data/audio_variations/speech_spectrogram_slow.png')
    else:
        generate_speech(text)

if __name__ == '__main__':
    main()
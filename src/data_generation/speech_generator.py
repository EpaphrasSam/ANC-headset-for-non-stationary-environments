import torch
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
import os

def generate_speech(text="When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow.", 
                    output_path='data/audio_variations/generated_speech.wav',
                    plot_path='data/audio_variations/speech_spectrogram.png',
                    speaker=None,
                    sample_rate=22050,
                    duration=10.0,
                    speaking_rate=1.0):
    try:
        from TTS.api import TTS
    except ImportError:
        print("Coqui TTS is not installed. Please install it using:")
        print("pip install coqui-tts")
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    if speaker is None:
        speakers = tts.speakers
        if not speakers:
            print("No speakers available.")
            return None
        speaker = speakers[0]
        print(f"No speaker specified. Using default speaker: {speaker}")
    wav = tts.tts(
        text=text,
        language="en",
        speaker=speaker,
        speed=speaking_rate
    )
    speech_signal = np.array(wav)
    attempts = 0
    while len(speech_signal) / sample_rate < duration and attempts < 3:
        extended_text = text + " " + text
        wav = tts.tts(
            text=extended_text,
            language="en",
            speaker=speaker,
            speed=speaking_rate
        )
        speech_signal = np.array(wav)
        attempts += 1
    target_length = int(duration * sample_rate)
    if len(speech_signal) > target_length:
        speech_signal = speech_signal[:target_length]
    elif len(speech_signal) < target_length:
        speech_signal = np.pad(speech_signal, (0, target_length - len(speech_signal)), 'constant')
    speech_signal = speech_signal / np.max(np.abs(speech_signal))
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        sf.write(output_path, speech_signal, sample_rate)
    except Exception as e:
        print(f"Error saving audio file {output_path}: {e}")
        fallback_path = os.path.join('data', 'audio_variations', os.path.basename(output_path))
        try:
            sf.write(fallback_path, speech_signal, sample_rate)
            print(f"Saved audio to fallback location: {fallback_path}")
        except Exception as fallback_error:
            print(f"Fallback save failed: {fallback_error}")
            return speech_signal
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
    speakers = list_speakers()
    text = "When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow."
    if speakers:
        generate_speech(text, 
                        speaker=speakers[0], 
                        speaking_rate=0.8,
                        output_path='data/audio_variations/generated_speech_slow.wav',
                        plot_path='data/audio_variations/speech_spectrogram_slow.png')
    else:
        generate_speech(text)

if __name__ == '__main__':
    main()
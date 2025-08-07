# Adaptive Noise-Cancelling Headset for Non-Stationary Environments

## Project Overview

An advanced adaptive noise cancellation (ANC) system designed to suppress road-traffic noise while preserving speech quality in headset applications. This project implements a Filtered-x Least Mean Squares (Fx-LMS) algorithm with variable step-size adaptation, achieving high-performance noise reduction within strict computational and memory constraints.

## 🎯 Performance Achievements

- **✅ Noise Reduction**: 30.2 dB average (exceeds 20 dB target)
- **✅ Target Frequency Range**: 29.1 dB reduction (100-1000 Hz)
- **✅ Convergence Time**: 201.7 ms (under 300 ms target)
- **✅ Speech Distortion**: 0.89% (under 2% target)
- **✅ Memory Usage**: 4.41 kB (3.5% of 128 kB limit)
- **✅ Computational Load**: 25.4 MIPS (well within DSP capabilities)

## 📁 Project Structure

```
ANC_Headset_Project/
│
├── src/                           # Source code modules
│   ├── main.py                    # Main orchestration script
│   ├── core/                      # Core algorithm implementation
│   │   ├── __init__.py
│   │   └── adaptive_filter.py     # Fx-LMS algorithm with variable step-size
│   ├── data_generation/           # Signal generation modules
│   │   ├── __init__.py
│   │   ├── noise_extractor.py     # UrbanSound8K noise extraction
│   │   └── speech_generator.py    # Coqui TTS speech synthesis
│   ├── evaluation/                # Performance analysis
│   │   ├── __init__.py
│   │   ├── performance_metrics.py # Noise reduction, cepstral distance
│   │   ├── plotting.py            # Diagnostic visualizations
│   │   └── hardware_analysis.py   # Computational complexity analysis
│   └── utils/                     # Utility functions
│       ├── __init__.py
│       ├── dataset_analysis.py    # UrbanSound8K metadata analysis
│       ├── dataset_download.py    # Dataset acquisition tools
│       └── file_management.py     # Version control and directories
│
├── data/                          # Data storage and results
│   ├── UrbanSound8K/             # Downloaded dataset
│   │   ├── audio/                # Raw audio files
│   │   └── metadata/             # Dataset metadata
│   ├── processed/                # Generated signals
│   │   ├── noise/                # Extracted noise signals
│   │   ├── speech/               # Generated speech signals
│   │   └── mixed/                # Combined noisy signals
│   └── results/                  # Output files
│       ├── audio/                # Processed audio results
│       │   ├── clean_reference_v*.wav
│       │   ├── noisy_signal_v*.wav
│       │   └── residual_signal_v*.wav
│       └── plots/                # Performance visualizations
│           ├── anc_performance_analysis.png
│           ├── attenuation_vs_time.png
│           ├── frequency_response.png
│           └── spectrogram_residual_error.png
│
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
└── .gitignore                    # Git ignore rules
```

### Dataset Download

**Important**: Due to the large size of audio files, the UrbanSound8K dataset is not included in the repository.

To prepare the dataset:

1. **Download Dataset**

```bash
python src/utils/dataset_download.py
```

This script will:

- Download the UrbanSound8K dataset
- Extract audio files
- Verify dataset integrity

**Note**:

- Requires stable internet connection
- Total download size is approximately 2.5 GB
- Ensure you have sufficient disk space
- Dataset will be stored in `data/UrbanSound8K/`

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Virtual environment support
- Minimum 2GB RAM for dataset processing

### Installation

1. **Clone and setup environment**

```bash
git clone <repository-url>
cd ANC_Headset_Project
python -m venv .venv
```

2. **Activate virtual environment**

```bash
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

### Running the System

**Complete ANC simulation:**

```bash
python src/main.py
```

This will:

- Generate speech signals using Coqui TTS
- Extract road-traffic noise from UrbanSound8K
- Run Fx-LMS adaptive filtering
- Generate performance plots and audio outputs
- Display comprehensive performance metrics

## 🔬 Algorithm Details

### Fx-LMS Implementation

- **Filter Length**: 384 taps (optimized for performance)
- **Secondary Path Model**: 96 taps
- **Variable Step-size**: Based on normalized misalignment
- **Adaptive Strategy**: Conservative convergence with stability smoothing

### Key Features

- **Signal Conditioning**: RMS normalization and clipping protection
- **Power Smoothing**: Exponential smoothing (α=0.05) for stability
- **Reproducible Results**: Fixed random seeds for consistent testing
- **Block Processing**: 64-sample blocks for real-time feasibility

## 📊 Performance Analysis

The system generates comprehensive diagnostic plots:

1. **ANC Performance Analysis**: Signal comparisons, MSE convergence, noise reduction over time
2. **Frequency Response**: Band-specific noise reduction (100-300 Hz, 300-600 Hz, 600-1000 Hz)
3. **Attenuation vs Time**: Temporal convergence analysis
4. **Residual Error Spectrogram**: Spectral suppression visualization

## 🔧 Hardware Implementation

### DSP Mapping Strategy

- **Target Platform**: 24-bit fixed-point DSP
- **Number Format**: Q15.8 for optimal precision/range trade-off
- **Memory Layout**: Optimized for 128 kB constraint
- **Overflow Protection**: Saturation arithmetic for critical operations

### Resource Requirements

- **Memory**: 4.41 kB (filter weights, buffers, secondary path model)
- **Computation**: 25.4 MIPS at 22.05 kHz sampling rate
- **Real-time Feasibility**: Block-based processing with circular buffers

## 🎵 Dataset Information

**Primary Dataset**: UrbanSound8K (alternative to CHiME-4)

- **Noise Classes**: Engine idling, drilling, jackhammer, sirens, car horns
- **Speech Generation**: Coqui TTS with consistent 10-second segments
- **Evaluation Approach**: Controlled noise mixing for performance validation

## 📋 Dependencies

Key packages from `requirements.txt`:

- `numpy>=1.21.0` - Numerical computing
- `scipy>=1.7.0` - Signal processing
- `matplotlib>=3.4.0` - Plotting and visualization
- `TTS>=0.22.0` - Text-to-speech synthesis
- `librosa>=0.8.0` - Audio analysis
- `soundfile>=0.10.0` - Audio I/O

## 🧪 Testing and Validation

**Performance Validation**:

- Automated convergence time analysis
- Frequency-domain noise reduction measurement
- Speech distortion assessment (cepstral distance)
- Hardware resource estimation

**Reproducibility**:

- Fixed random seeds for consistent results
- Version-controlled output files
- Comprehensive diagnostic logging

## 📚 References

- Widrow, B., & Stearns, S. D. (1985). _Adaptive Signal Processing_ (Fx-LMS §11)
- Elliott, S. J., Nelson, P. A., & Stothers, I. M. (1990). "A multiple error LMS algorithm and its application to ANC." _IEEE Trans. ASSP_, 38(2), 587-592
- Qiu, X., & Wang, D. L. (2018). "Enhancing active noise control with deep learning based reference sensing." _ICASSP 2018 Proc._

## 👥 Authors

- Isaac Epaphras Nana Sam
- Albert Kwame Tchalla
- Evans Korletey

---

**Note**: This implementation demonstrates practical ANC system design meeting industrial performance requirements while addressing real-world hardware constraints for commercial headset deployment.

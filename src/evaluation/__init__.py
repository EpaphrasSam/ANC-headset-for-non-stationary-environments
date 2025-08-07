"""
Evaluation and analysis tools for ANC system
"""

from .performance_metrics import (
    measure_noise_reduction,
    compute_cepstral_distance,
    analyze_adaptation_time,
    validate_performance_requirements
)

from .plotting import (
    plot_anc_performance,
    plot_attenuation_vs_time,
    plot_spectrogram_residual_error,
    create_all_plots
)

from .hardware_analysis import (
    estimate_computational_complexity,
    compare_algorithms_complexity,
    print_hardware_analysis_report
)

__all__ = [
    'measure_noise_reduction',
    'compute_cepstral_distance', 
    'analyze_adaptation_time',
    'validate_performance_requirements',
    'plot_anc_performance',
    'plot_attenuation_vs_time',
    'plot_spectrogram_residual_error',
    'create_all_plots',
    'estimate_computational_complexity',
    'compare_algorithms_complexity',
    'print_hardware_analysis_report'
]
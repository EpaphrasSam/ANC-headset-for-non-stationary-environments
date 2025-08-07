"""
File management utilities for organized data storage
"""

import os
import re


def get_next_version(base_pattern, search_dir='data'):
    """
    Find the next version number for file naming
    
    Args:
        base_pattern (str): Base pattern to search for
        search_dir (str): Directory to search in
    
    Returns:
        str: Next version string (e.g., 'v1', 'v2', etc.)
    """
    # Search in all subdirectories
    existing_files = []
    for root, dirs, files in os.walk(search_dir):
        for file in files:
            if base_pattern in file:
                existing_files.append(file)
    
    if not existing_files:
        return 'v1'
    
    versions = []
    for filename in existing_files:
        match = re.search(r'v(\d+)', filename)
        if match:
            versions.append(int(match.group(1)))
    
    return f'v{max(versions + [0]) + 1}'


def create_data_directories():
    """
    Create organized directory structure for data storage
    """
    directories = [
        'data/raw/UrbanSound8K',
        'data/raw/CHiME3',
        'data/processed/noise',
        'data/processed/speech',
        'data/processed/mixed',
        'data/results/plots',
        'data/results/metrics',
        'data/results/audio',
        'data/cache'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("Created organized directory structure:")
    for directory in directories:
        print(f"  {directory}/")


def organize_existing_files():
    """
    Move existing files to organized structure
    """
    # This function would help reorganize existing files
    # Implementation depends on current file locations
    pass


if __name__ == '__main__':
    create_data_directories()
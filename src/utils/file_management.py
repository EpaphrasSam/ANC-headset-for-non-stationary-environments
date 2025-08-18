import os
import re


def get_next_version(base_pattern, search_dir='data'):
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
    pass


if __name__ == '__main__':
    create_data_directories()
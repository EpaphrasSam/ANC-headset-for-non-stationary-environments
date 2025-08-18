import os
import logging
import urllib.request
import zipfile
import tarfile

def format_size(bytes):
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes < 1024.0:
            return f"{bytes:.2f} {unit}"
        bytes /= 1024.0

def get_remote_file_size(url):
    try:
        # Send HEAD request to get file size
        request = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(request) as response:
            # Try to get Content-Length header
            size = int(response.headers.get('Content-Length', -1))
            return size
    except Exception:
        return -1

class DownloadProgressBar:
    def __init__(self, filename, url):
        self.filename = filename
        self.url = url
        self.last_percent = 0
        self.total_size = get_remote_file_size(url)
        self.start_time = None
        self.last_downloaded = 0

    def __call__(self, block_count, block_size, total_size):
        import time

        if total_size > 0:
            self.total_size = total_size
        if self.start_time is None:
            self.start_time = time.time()
        downloaded = block_count * block_size
        current_time = time.time()
        time_elapsed = current_time - self.start_time
        
        if time_elapsed > 0:
            speed = (downloaded - self.last_downloaded) / time_elapsed
            speed_str = format_size(speed) + "/s"
        else:
            speed_str = "N/A"

        if self.total_size > 0:
            percent = min(int(downloaded * 100 / self.total_size), 100)
        else:
            percent = 0

        # Print progress if changed
        if percent > self.last_percent:
            downloaded_size = format_size(downloaded)
            total_size_str = (format_size(self.total_size) 
                              if self.total_size > 0 
                              else "Unknown size")
            print(f"Downloading {self.filename}")
            print(f"Progress: {percent}%")
            print(f"Downloaded: {downloaded_size} / {total_size_str}")
            print(f"Speed: {speed_str}")
            print("-" * 40)

            # Update tracking variables
            self.last_percent = percent
            self.last_downloaded = downloaded

class NoiseDatasetDownloader:
    def __init__(self, data_dir='data/raw'):
    # Initialize noise dataset downloader
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        logging.basicConfig(level=logging.INFO, 
                            format='%(asctime)s - %(levelname)s: %(message)s')
        self.logger = logging.getLogger(__name__)
        
        self.datasets = {
            'UrbanSound8K': {
                'urls': [
                    'https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz',
                ],
                'filename': 'UrbanSound8K.tar.gz'
            },
            'ESC-50': {
                'urls': [
                    'https://github.com/karoldvl/ESC-50/archive/master.zip'
                ],
                'filename': 'ESC-50.zip'
            },
            
        }

    def download_dataset(self, dataset_name):
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset {dataset_name} not available")
        
        dataset = self.datasets[dataset_name]
        download_path = os.path.join(self.data_dir, dataset['filename'])
        
        for url in dataset['urls']:
            try:
                self.logger.info(f"Attempting to download {dataset_name} from {url}")
                if dataset_name == 'AudioSet':
                    urllib.request.urlretrieve(url, download_path)
                else:
                    urllib.request.urlretrieve(
                        url, 
                        download_path, 
                        DownloadProgressBar(dataset['filename'], url)
                    )
                break
            
            except Exception as e:
                self.logger.warning(f"Failed to download from {url}: {e}")
                continue
        else:
            raise RuntimeError(f"Could not download {dataset_name} from any source")
        
        if not download_path.endswith('.csv'):
            self._extract_dataset(download_path)
        
        self.logger.info(f"{dataset_name} dataset downloaded successfully!")
        return download_path

    def _extract_dataset(self, file_path):
        try:
            print(f"Extracting {os.path.basename(file_path)}...")
            if file_path.endswith('.zip'):
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(self.data_dir)
            elif file_path.endswith('.tar.gz'):
                with tarfile.open(file_path, 'r:gz') as tar_ref:
                    tar_ref.extractall(self.data_dir)
            os.remove(file_path)
            self.logger.info(f"Extracted {file_path}")
        
        except Exception as e:
            self.logger.error(f"Error extracting {file_path}: {e}")
            raise

def main():
    downloader = NoiseDatasetDownloader(data_dir='data/raw')
    
    # List of datasets to download
    datasets_to_download = [
        'UrbanSound8K', 
        'ESC-50', 
    ]
    
    try:
        # Download specified datasets
        for dataset in datasets_to_download:
            downloader.download_dataset(dataset)
    
    except Exception as e:
        print(f"Dataset download failed: {e}")

if __name__ == '__main__':
    main()
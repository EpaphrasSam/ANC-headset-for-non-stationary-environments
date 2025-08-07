import pandas as pd

# Read the CSV file
df = pd.read_csv('data/UrbanSound8K/metadata/UrbanSound8K.csv')

# Display basic information
print("Dataset Overview:")
print("-" * 20)
print(f"Total Samples: {len(df)}")

print("\nClass Distribution:")
class_counts = df['class'].value_counts()
print(class_counts)

print("\nSamples per Fold:")
fold_counts = df['fold'].value_counts().sort_index()
print(fold_counts)

print("\nMetadata Insights:")
print(f"Unique Freesound IDs: {df['fsID'].nunique()}")

print("\nSalience Distribution:")
print(df['salience'].value_counts())

# Detailed class information
print("\nDetailed Class Information:")
class_details = df.groupby('class').agg({
    'slice_file_name': 'count',
    'start': ['min', 'max'],
    'end': ['min', 'max']
})
print(class_details)
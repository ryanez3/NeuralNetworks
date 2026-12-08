import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

dataset_path = './GTSDB/archive/TrainIJCNN2013/TrainIJCNN2013'
gt_file = os.path.join(dataset_path, 'gt.txt')

cols = ['image_filename', 'x1', 'y1', 'x2', 'y2', 'class_id']
df = pd.read_csv(gt_file, sep=';', names=cols)
print(df.head())

df['width'] = df['x2'] - df['x1']
df['height'] = df['y2'] - df['y1']

print("\nSign size statistics:")
print(df[['width', 'height']].describe())

# signs per class
plt.figure(figsize=(12, 5))
df['class_id'].value_counts().sort_index().plot(kind='bar', color='steelblue')
plt.title('Class distribution in GTSDB')
plt.xlabel('Class ID')
plt.ylabel('Number of signs')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('class_distribution.png')
print("\nSaved class_distribution.png")

# box sizes, the tiny ones will be hard to detect
plt.figure(figsize=(8, 6))
plt.scatter(df['width'], df['height'], alpha=0.5, color='darkred')
plt.title('Bounding box dimensions')
plt.xlabel('Width (px)')
plt.ylabel('Height (px)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('size_scatter.png')
print("Saved size_scatter.png")

# rare classes (<3 samples) would break the stratified split, so we remove them
counts = df['class_id'].value_counts()
keep = counts[counts >= 3].index
df_filtered = df[df['class_id'].isin(keep)].copy()
print(f"\nRemoved {len(df) - len(df_filtered)} signs from classes with fewer than 3 examples.")

# first cut: 70% train, rest goes to val/test
train_df, temp_df = train_test_split(
    df_filtered, test_size=0.30, random_state=42, stratify=df_filtered['class_id']
)

# halve the rest -> 15% val, 15% test
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)

print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# these CSVs get loaded in preparer.py
train_df.to_csv('train_split.csv', index=False)
val_df.to_csv('val_split.csv', index=False)
test_df.to_csv('test_split.csv', index=False)
print("\nSaved splits to CSV.")

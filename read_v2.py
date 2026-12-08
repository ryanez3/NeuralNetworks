import os

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# AJUSTA esta ruta a la carpeta donde esta gt.txt
dataset_path = './TrainIJCNN2013/TrainIJCNN2013'
gt_file = os.path.join(dataset_path, 'gt.txt')

cols = ['image_filename', 'x1', 'y1', 'x2', 'y2', 'class_id']
df = pd.read_csv(gt_file, sep=';', names=cols)
print(f"Total: {len(df)} senales en {df['image_filename'].nunique()} imagenes, "
      f"{df['class_id'].nunique()} clases")
# We delete the classes with fewer than 3 examples
MIN_SAMPLES = 3
counts = df['class_id'].value_counts()
keep = counts[counts >= MIN_SAMPLES].index
removed = len(df) - df['class_id'].isin(keep).sum()
print(f"Removes {removed} signs with fewer than {MIN_SAMPLES} examples: "
      f"{sorted(counts[counts < MIN_SAMPLES].index)}")
df = df[df['class_id'].isin(keep)].copy()

def take_first_fold(data, n_splits, seed=42):
    """Separa ~1/n_splits de los datos sin partir ninguna imagen entre los dos
    lados (grupos = imagen) y manteniendo las clases lo mas repartidas posible."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rest_idx, held_idx = next(
        sgkf.split(data, data['class_id'], groups=data['image_filename'])
    )
    return data.iloc[rest_idx], data.iloc[held_idx]


# ~14% test (1/7), luego ~17% del resto para val (1/6) -> aprox 70/15/15
train_val_df, test_df = take_first_fold(df, n_splits=7)
train_df, val_df = take_first_fold(train_val_df, n_splits=6)

# Comprobaciones: ninguna imagen puede estar en dos splits
imgs = {n: set(d['image_filename']) for n, d in
        [('train', train_df), ('val', val_df), ('test', test_df)]}
assert not (imgs['train'] & imgs['val']), "Fuga train/val"
assert not (imgs['train'] & imgs['test']), "Fuga train/test"
assert not (imgs['val'] & imgs['test']), "Fuga val/test"

print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# Informe de clases por split
report = pd.DataFrame({
    'total': df['class_id'].value_counts(),
    'train': train_df['class_id'].value_counts(),
    'val': val_df['class_id'].value_counts(),
    'test': test_df['class_id'].value_counts(),
}).fillna(0).astype(int).sort_index()
print("\nSenales por clase y split:")
print(report.to_string())

print("\nClases que NO estan en train:", list(report.index[report['train'] == 0]))
print("Clases sin ejemplos en val   :", list(report.index[report['val'] == 0]))
print("Clases sin ejemplos en test  :", list(report.index[report['test'] == 0]))

train_df.to_csv('train_split.csv', index=False)
val_df.to_csv('val_split.csv', index=False)
test_df.to_csv('test_split.csv', index=False)
print("\nSaved splits to CSV.")
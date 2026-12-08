import os
import random

import pandas as pd

# AJUSTA esta ruta a la carpeta donde esta gt.txt
dataset_path = './TrainIJCNN2013/TrainIJCNN2013'
gt_file = os.path.join(dataset_path, 'gt.txt')

SEED = 42
TARGET = {'train': 0.70, 'val': 0.15, 'test': 0.15}

cols = ['image_filename', 'x1', 'y1', 'x2', 'y2', 'class_id']
df = pd.read_csv(gt_file, sep=';', names=cols)
print(f"Total: {len(df)} senales en {df['image_filename'].nunique()} imagenes, "
      f"{df['class_id'].nunique()} clases")

rng = random.Random(SEED)

# imagen -> clases que contiene, y clase -> imagenes donde aparece
img_classes = df.groupby('image_filename')['class_id'].apply(set).to_dict()
class_imgs = {}
for img, cs in img_classes.items():
    for c in cs:
        class_imgs.setdefault(c, []).append(img)

assign = {}  # imagen -> 'train' / 'val' / 'test'

# 1) Clases con menos de 3 imagenes distintas: imposible tenerlas en los 3 splits.
#    Van enteras a train.
impossible = sorted(c for c, imgs in class_imgs.items() if len(imgs) < 3)
print(f"\nClases con menos de 3 imagenes (solo en train): {impossible}")
for c in impossible:
    for img in class_imgs[c]:
        assign[img] = 'train'

# 2) Para el resto, de la mas rara a la mas comun, asegurar 1 imagen en cada split
possible = [c for c in class_imgs if c not in impossible]
for c in sorted(possible, key=lambda k: len(class_imgs[k])):
    for s in ['val', 'test', 'train']:
        if any(assign.get(i) == s for i in class_imgs[c]):
            continue  # ya tiene ejemplo en este split
        free = [i for i in class_imgs[c] if i not in assign]
        if free:
            assign[rng.choice(free)] = s

# 3) Repartir el resto de imagenes hasta acercarse a 70/15/15 (en numero de senales)
n_signs = df['image_filename'].value_counts().to_dict()
total = len(df)
current = {s: 0 for s in TARGET}
for img, s in assign.items():
    current[s] += n_signs[img]

rest = [i for i in img_classes if i not in assign]
rng.shuffle(rest)
for img in rest:
    s = max(TARGET, key=lambda k: TARGET[k] * total - current[k])
    assign[img] = s
    current[s] += n_signs[img]

df['split'] = df['image_filename'].map(assign)
train_df = df[df['split'] == 'train'].drop(columns='split')
val_df = df[df['split'] == 'val'].drop(columns='split')
test_df = df[df['split'] == 'test'].drop(columns='split')

# Comprobaciones: ninguna imagen puede estar en dos splits
imgs = {n: set(d['image_filename']) for n, d in
        [('train', train_df), ('val', val_df), ('test', test_df)]}
assert not (imgs['train'] & imgs['val']), "Fuga train/val"
assert not (imgs['train'] & imgs['test']), "Fuga train/test"
assert not (imgs['val'] & imgs['test']), "Fuga val/test"

print(f"\nTrain: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

report = pd.DataFrame({
    'total': df['class_id'].value_counts(),
    'train': train_df['class_id'].value_counts(),
    'val': val_df['class_id'].value_counts(),
    'test': test_df['class_id'].value_counts(),
}).fillna(0).astype(int).sort_index()
print("\nSenales por clase y split:")
print(report.to_string())

print("\nClases sin ejemplos en train:", list(report.index[report['train'] == 0]))
print("Clases sin ejemplos en val   :", list(report.index[report['val'] == 0]))
print("Clases sin ejemplos en test  :", list(report.index[report['test'] == 0]))

train_df.to_csv('train_split.csv', index=False)
val_df.to_csv('val_split.csv', index=False)
test_df.to_csv('test_split.csv', index=False)
print("\nSaved splits to CSV.")

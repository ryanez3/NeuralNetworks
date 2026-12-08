import os
import cv2
import pandas as pd

dataset_path = './TrainIJCNN2013/TrainIJCNN2013'
output_dir = './processed_dataset'

# splits created by read.py
splits = {
    'train': pd.read_csv('train_split.csv'),
    'val': pd.read_csv('val_split.csv'),
    'test': pd.read_csv('test_split.csv'),
}

print("Cropping signs...")

for split_name, df in splits.items():
    print(f"{split_name}: {len(df)} signs")

    for idx, row in df.iterrows():
        img_name = row['image_filename']
        x1, y1, x2, y2 = row['x1'], row['y1'], row['x2'], row['y2']
        class_id = row['class_id']

        img_path = os.path.join(dataset_path, img_name)
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"Could not load {img_path}, check the path.")
            continue

        # numpy indexes rows (y) first, then columns (x)
        crop = img[y1:y2, x1:x2]
        # check if the crop is valid
        if crop.size == 0:
            print(f"Could not crop {img_path}, check the coordinates.")
            continue

        # one folder per class, e.g. processed_dataset/train/11
        class_dir = os.path.join(output_dir, split_name, str(class_id))
        os.makedirs(class_dir, exist_ok=True)

        # the index avoids overwriting when an image has several signs
        save_name = f"{img_name.split('.')[0]}_{idx}.png"
        cv2.imwrite(os.path.join(class_dir, save_name), crop)

print("\nDone, dataset ready.")

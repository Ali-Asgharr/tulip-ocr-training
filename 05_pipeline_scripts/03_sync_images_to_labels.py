import os
import pandas as pd
import shutil

# 1. Set your paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
csv_file_path = os.path.join(PROJECT_ROOT, "04_labels", "april_crops_unlabeled.csv")
images_folder_path = os.path.join(PROJECT_ROOT, "03_cropped_cells", "may_labeled")
trash_folder_path = os.path.join(PROJECT_ROOT, "03_cropped_cells", "orphaned_images")  # Where we will hide the extra images

# Create the trash folder if it doesn't exist
os.makedirs(trash_folder_path, exist_ok=True)

# 2. Load your clean labels
df = pd.read_csv(csv_file_path)
# Get a list of all filenames that ACTUALLY have labels
labeled_images = set(df['Filename'].astype(str).str.strip().tolist())

# 3. Get a list of all images currently in your folder
all_images_in_folder = set(os.listdir(images_folder_path))

# 4. Find the discrepancies
# Images in folder, but NOT in your CSV (The 246 ghost images)
orphaned_images = all_images_in_folder - labeled_images 

# Images in your CSV, but MISSING from the folder (Just in case!)
missing_images = labeled_images - all_images_in_folder

# 5. Move the orphaned images out of the way
moved_count = 0
for img in orphaned_images:
    src_path = os.path.join(images_folder_path, img)
    dst_path = os.path.join(trash_folder_path, img)
    shutil.move(src_path, dst_path)
    moved_count += 1

print(f"--- SYNC COMPLETE ---")
print(f"Total images in folder originally: {len(all_images_in_folder)}")
print(f"Total labels in CSV: {len(labeled_images)}")
print(f"Moved {moved_count} orphaned images to '{trash_folder_path}'.")
print(f"WARNING: {len(missing_images)} images are in your CSV but missing from the folder!")

# Your images folder is now perfectly synced to your 573 labels!

# import os
# import pandas as pd

# csv_file_path = os.path.join(PROJECT_ROOT, "04_labels", "april_crops_unlabeled.csv")
# images_folder_path = os.path.join(PROJECT_ROOT, "03_cropped_cells", "may_labeled")

# df = pd.read_csv(csv_file_path)
# labeled_images = set(df['Filename'].astype(str).str.strip().tolist())
# all_images_in_folder = set(os.listdir(images_folder_path))

# missing_images = labeled_images - all_images_in_folder

# print("--- MISSING FILES ---")
# for img in missing_images:
#     print(img)
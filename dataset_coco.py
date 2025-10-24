import os
import requests
from tqdm import tqdm
from zipfile import ZipFile
import shutil
from src.utils import get_most_common_image_size


coco_files = {
    "train2017.zip": "http://images.cocodataset.org/zips/train2017.zip",
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "test2017.zip": "http://images.cocodataset.org/zips/test2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
    "image_info_test2017.zip": "http://images.cocodataset.org/annotations/image_info_test2017.zip"
}

download_dir = "coco"
os.makedirs(download_dir, exist_ok=True)
os.chdir(download_dir)
print(f"Working inside: {os.getcwd()}")

def download_file(url, dest_path):
    if os.path.exists(dest_path):
        print(f"Already downloaded: {dest_path}")
        return
    
    print(f"Downloading {url}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))

    with open(dest_path, 'wb') as f, tqdm(
        desc=dest_path,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024
    ) as bar:
        for data in response.iter_content(1024):
            f.write(data)
            bar.update(len(data))

def extract_zip(zip_path, extract_to="."):
    print(f"Extracting {zip_path}...")
    with ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

def prepare_annotations(src_folder, dest_folder):
    os.makedirs(dest_folder, exist_ok=True)
    for file in os.listdir(src_folder):
        if file.endswith(".json"):
            shutil.move(os.path.join(src_folder, file), os.path.join(dest_folder, file))

for filename, url in coco_files.items():
    zip_path = os.path.join(download_dir, filename)
    download_file(url, zip_path)
    if "train2017" in filename:
        extract_to = os.path.join(download_dir, "train2017")
    elif "val2017" in filename:
        extract_to = os.path.join(download_dir, "val2017")
    elif "test2017" in filename:
        extract_to = os.path.join(download_dir, "test2017")
    else:
        extract_to = download_dir  
    extract_zip(zip_path, extract_to)
prepare_annotations(download_dir, os.path.join(download_dir, "annotations"))

print("COCO dataset is ready!")
print(f"Train images: {os.path.join(download_dir,'train2017')}")
print(f"Val images: {os.path.join(download_dir,'val2017')}")
print(f"Annotations: {os.path.join(download_dir,'annotations')}")

for filename in coco_files.keys():
    zip_path = os.path.join(download_dir, filename)
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print(f"Deleted {zip_path}")

get_most_common_image_size("coco")
target_size = get_most_common_image_size


import os
import xml.etree.ElementTree as ET
import random
import shutil

# Original dataset paths
IMAGE_DIR = r"D:\Road_Damage_Dataset\RDD2022\India\India\train\images"
ANNOTATION_DIR = r"D:\Road_Damage_Dataset\RDD2022\India\India\train\annotations\xmls"

# Prepared dataset will be stored on D drive
OUTPUT_DIR = r"D:\Road_Damage_Dataset\YOLO_India_4class"

# Selected classes
CLASS_MAP = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}

random.seed(42)
items = []

for filename in os.listdir(ANNOTATION_DIR):
    if not filename.lower().endswith(".xml"):
        continue

    xml_path = os.path.join(ANNOTATION_DIR, filename)
    root = ET.parse(xml_path).getroot()

    objects = root.findall("object")
    labels = [obj.findtext("name") for obj in objects]

    # Keep empty images or images containing only selected classes
    if any(label not in CLASS_MAP for label in labels):
        continue

    image_name = root.findtext("filename")
    if not image_name:
        image_name = os.path.splitext(filename)[0] + ".jpg"

    image_path = os.path.join(IMAGE_DIR, image_name)

    if not os.path.isfile(image_path):
        print("Image missing:", image_name)
        continue

    height = int(root.find("size").findtext("height"))
    width = int(root.find("size").findtext("width"))

    yolo_labels = []

    for obj in objects:
        label = obj.findtext("name")
        box = obj.find("bndbox")

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        yolo_labels.append(
            f"{CLASS_MAP[label]} {x_center} {y_center} {box_width} {box_height}"
        )

    items.append((image_path, image_name, yolo_labels))

# Shuffle and split into training and validation
random.shuffle(items)
split_index = int(len(items) * 0.8)

splits = {
    "train": items[:split_index],
    "val": items[split_index:]
}

for split, records in splits.items():
    image_out = os.path.join(OUTPUT_DIR, "images", split)
    label_out = os.path.join(OUTPUT_DIR, "labels", split)

    os.makedirs(image_out, exist_ok=True)
    os.makedirs(label_out, exist_ok=True)

    for image_path, image_name, labels in records:
        shutil.copy2(image_path, os.path.join(image_out, image_name))

        label_name = os.path.splitext(image_name)[0] + ".txt"

        with open(os.path.join(label_out, label_name), "w") as f:
            f.write("\n".join(labels))

    print(split, "images:", len(records))

print("\nDataset preparation completed!")
print("Output:", OUTPUT_DIR)

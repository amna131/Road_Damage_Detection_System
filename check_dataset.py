
import os
import xml.etree.ElementTree as ET
from collections import Counter

# Change this path if your India dataset is in a different location
ANNOTATION_DIR = r"D:\Road_Damage_Dataset\RDD2022\India\India\train\annotations\xmls"

class_counts = Counter()
empty_files = 0
total_files = 0

for filename in os.listdir(ANNOTATION_DIR):
    if filename.endswith(".xml"):
        total_files += 1

        file_path = os.path.join(ANNOTATION_DIR, filename)
        tree = ET.parse(file_path)
        root = tree.getroot()

        objects = root.findall("object")

        if not objects:
            empty_files += 1

        for obj in objects:
            label = obj.find("name").text
            class_counts[label] += 1

print("Total XML files:", total_files)
print("Images without damage:", empty_files)
print("\nDamage class counts:")

for label, count in sorted(class_counts.items()):
    print(label, ":", count)

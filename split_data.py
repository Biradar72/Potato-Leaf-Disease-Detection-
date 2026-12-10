import os, shutil, random
from pathlib import Path

src   = Path(r"F:\projects\potato\archive\PlantVillage")  # extracted dataset
dest  = Path(r"F:\projects\potato\potato_disease\data")   # inside your project
split = 0.8
classes = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

for cls in classes:
    images = list((src / cls).glob("*.jpg"))
    random.shuffle(images)
    cut = int(len(images) * split)
    for phase, imgs in [("train", images[:cut]), ("val", images[cut:])]:
        out = dest / phase / cls
        out.mkdir(parents=True, exist_ok=True)
        for img in imgs:
            shutil.copy(img, out / img.name)
    print(f"{cls}: {cut} train, {len(images)-cut} val")

print("\nDone! Data is ready at:", dest)
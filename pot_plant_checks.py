import json
from collections import Counter

with open("instances_default.json", encoding="utf-8") as f:
    coco = json.load(f)

cats = {c["id"]: c["name"] for c in coco["categories"]}

plants = [a for a in coco["annotations"] if cats[a["category_id"]] == "Planta"]
pots = [a for a in coco["annotations"] if cats[a["category_id"]] == "Matera"]

def key(a):
    attrs = a["attributes"]
    return attrs.get("No.Coleccion"), attrs.get("Bd-F-C")

plant_keys = Counter(key(a) for a in plants)
pot_keys = Counter(key(a) for a in pots)

print("plants:", len(plants))
print("pots:", len(pots))

print("pots without matching plant:")
for k in pot_keys:
    if k not in plant_keys:
        print(k)

print("plants without matching pot:")
for k in plant_keys:
    if k not in pot_keys:
        print(k)
import json, os

with open("code.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

# Fix data cleaning cell - remove imghdr, use extension-only check
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "os.path.getsize(image_path)" in src and "img_exts" in src:
        cell["source"] = [
            "data_dir = 'images'\n",
            "img_exts = {'.jpeg', '.jpg', '.bmp', '.png'}\n",
            "\n",
            "if not os.path.exists(data_dir):\n",
            "    print(f'Error: {data_dir} directory not found.')\n",
            "else:\n",
            "    removed = 0\n",
            "    for image_class in os.listdir(data_dir):\n",
            "        class_path = os.path.join(data_dir, image_class)\n",
            "        if not os.path.isdir(class_path):\n",
            "            continue\n",
            "        for image in os.listdir(class_path):\n",
            "            image_path = os.path.join(class_path, image)\n",
            "            try:\n",
            "                ext = os.path.splitext(image)[1].lower()\n",
            "                if ext not in img_exts:\n",
            "                    print(f'Removing (bad format): {image_path}')\n",
            "                    os.remove(image_path)\n",
            "                    removed += 1\n",
            "            except Exception as e:\n",
            "                print(f'Issue with image {image_path}: {e}')\n",
            "\n",
            "    print(f'Cleaning complete. Removed {removed} invalid images.')\n",
        ]
        print("Fixed data cleaning cell")
        break

# Also remove imghdr import from Step 2
for i, cell in enumerate(nb["cells"]):
    src = "".join(cell.get("source", []))
    if "import imghdr" in src:
        cell["source"] = [line for line in cell["source"] if "import imghdr" not in line]
        print("Removed imghdr import")
        break

with open("code.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("Notebook saved")

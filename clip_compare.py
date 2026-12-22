import os
import re
import gc
import random

import torch
import open_clip
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from PIL import Image
import tifffile
from scipy.stats import norm

# ============================================================
# SETTINGS
# ============================================================

device = "cpu"
REPEATS = 12
NUM_IMAGES = 16

datasets = {
    "Lily": r"C:\Users\srush\Downloads\lily_filtered",
    "Restaurant": r"C:\Users\srush\Downloads\restuarant_retouch",
    "Memorial": r"C:\Users\srush\Downloads\memorial_retouch",
    "Mountain": r"C:\Users\srush\Downloads\moutain_retouch",
    "No Parking": r"C:\Users\srush\Downloads\noparking_retouch",
    "Portrait": r"C:\Users\srush\Downloads\potrait_retouch",
    "Bedroom": r"C:\Users\srush\Downloads\bedroom_retouch",
    "Sunflower": r"C:\Users\srush\Downloads\sunflower-filtered"
}

# ============================================================
# LOAD OPENCLIP
# ============================================================

model, _, preprocess = open_clip.create_model_and_transforms(
    "RN50",
    pretrained="openai"
)

tokenizer = open_clip.get_tokenizer("RN50")

model.eval()
model = model.to(device)

prompts = [
    "a sharp clear image",
    "a blurry image"
]

with torch.no_grad():
    text_tokens = tokenizer(prompts).to(device)
    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

# ============================================================
# IMAGE SCORING FUNCTION
# ============================================================

def clip_score(image_path):

    try:
        filename = os.path.basename(image_path)

        if filename.lower().endswith((".tif", ".tiff")):
            arr = tifffile.imread(image_path)

            if arr.ndim == 2:
                image = Image.fromarray(arr)
            else:
                image = Image.fromarray(arr[:, :, :3])
        else:
            image = Image.open(image_path)

        image = image.convert("RGB")

        width, height = image.size

        crop_ratio = random.uniform(0.80, 1.00)

        crop_w = int(width * crop_ratio)
        crop_h = int(height * crop_ratio)

        left = random.randint(0, width - crop_w)
        top = random.randint(0, height - crop_h)

        image = image.crop((left, top, left + crop_w, top + crop_h))

        image_input = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            similarity = image_features @ text_features.T

        sharp = similarity[0][0].item()
        blur = similarity[0][1].item()

        score = sharp - blur

        image.close()
        del image_input
        del image_features
        gc.collect()

        return score

    except Exception as e:
        print("ERROR:", image_path, e)
        return -999

# ============================================================
# TRUE JND FUNCTION
# ============================================================

def calculate_true_jnd(dataset_name, input_folder):

    print("\n====================================")
    print("Processing Dataset:", dataset_name)
    print("Folder:", input_folder)
    print("====================================")

    files = [
        f for f in os.listdir(input_folder)
        if f.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg"))
    ]

    files = sorted(
        files,
        key=lambda x: int(re.findall(r"filtered_(\d+)", x)[0])
    )

    files = files[:NUM_IMAGES]

    print("Total Images:", len(files))

    pairwise_results = []

    all_pairs = []

    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            all_pairs.append((files[i], files[j]))

    random.shuffle(all_pairs)

    print("Total Unique Pairs:", len(all_pairs))
    print("Total Comparisons:", len(all_pairs) * REPEATS)

    for a, b in all_pairs:

        a_wins = 0
        b_wins = 0

        path_a = os.path.join(input_folder, a)
        path_b = os.path.join(input_folder, b)

        for repeat in range(1, REPEATS + 1):

            score_a = clip_score(path_a)
            score_b = clip_score(path_b)

            if score_a > score_b:
                a_wins += 1
            else:
                b_wins += 1

        pairwise_results.append({
            "Image_A": a,
            "Image_B": b,
            "A_Wins": a_wins,
            "B_Wins": b_wins
        })

    pairwise_df = pd.DataFrame(pairwise_results)

    safe_name = dataset_name.lower().replace(" ", "_")

    pairwise_df.to_csv(
        f"{safe_name}_pairwise_frequency.csv",
        index=False
    )

    # ============================================================
    # FREQUENCY MATRIX
    # ============================================================

    frequency_matrix = pd.DataFrame(
        0,
        index=files,
        columns=files
    )

    for _, row in pairwise_df.iterrows():

        image_a = row["Image_A"]
        image_b = row["Image_B"]

        a_wins = row["A_Wins"]
        b_wins = row["B_Wins"]

        # Row = losing image, Column = winning image
        frequency_matrix.loc[image_b, image_a] += a_wins
        frequency_matrix.loc[image_a, image_b] += b_wins

    frequency_matrix.to_csv(
        f"{safe_name}_frequency_matrix.csv"
    )

    # ============================================================
    # TRUE JND USING THURSTONE CASE V
    # ============================================================

    image_names = files

    proportion_matrix = pd.DataFrame(
        0.5,
        index=image_names,
        columns=image_names
    )

    for i in image_names:
        for j in image_names:

            if i == j:
                proportion_matrix.loc[i, j] = 0.5
            else:
                i_beats_j = frequency_matrix.loc[j, i]
                j_beats_i = frequency_matrix.loc[i, j]

                total = i_beats_j + j_beats_i

                if total > 0:
                    proportion_matrix.loc[i, j] = i_beats_j / total
                else:
                    proportion_matrix.loc[i, j] = 0.5

    proportion_matrix = proportion_matrix.clip(0.01, 0.99)

    z_matrix = proportion_matrix.copy()

    for row in z_matrix.index:
        for col in z_matrix.columns:
            z_matrix.loc[row, col] = norm.ppf(
                proportion_matrix.loc[row, col]
            )

    for img in image_names:
        z_matrix.loc[img, img] = 0

    scale_values = z_matrix.mean(axis=1)

    true_jnd_values = scale_values - scale_values.min()

    anchor_strengths = []

    for image_name in image_names:
        strength = int(re.findall(r"filtered_(\d+)", image_name)[0])
        anchor_strengths.append(strength)

    jnd_df = pd.DataFrame({
        "Dataset": dataset_name,
        "Image": image_names,
        "Anchor_Strength": anchor_strengths,
        "True_JND_Scale": true_jnd_values.values
    })

    jnd_df = jnd_df.sort_values(by="Anchor_Strength")

    jnd_df.to_csv(
        f"{safe_name}_true_jnd.csv",
        index=False
    )

    print("Saved:", f"{safe_name}_true_jnd.csv")

    return jnd_df

# ============================================================
# RUN ALL DATASETS
# ============================================================

all_jnd_dfs = []

for dataset_name, folder_path in datasets.items():

    jnd_df = calculate_true_jnd(dataset_name, folder_path)
    all_jnd_dfs.append(jnd_df)

combined_df = pd.concat(all_jnd_dfs, ignore_index=True)

combined_df.to_csv(
    "combined_true_jnd_all_datasets.csv",
    index=False
)

print("\nSaved: combined_true_jnd_all_datasets.csv")

# ============================================================
# COMBINED JND PLOT
# ============================================================

plt.figure(figsize=(10, 7))

all_x = []
all_y = []

for dataset_name in datasets.keys():

    temp_df = combined_df[combined_df["Dataset"] == dataset_name]

    x = temp_df["Anchor_Strength"]
    y = temp_df["True_JND_Scale"]

    plt.plot(
        x,
        y,
        marker="o",
        linewidth=2,
        label=dataset_name
    )

    all_x.extend(x)
    all_y.extend(y)

# ============================================================
# OVERALL LINEAR FIT
# ============================================================

all_x = np.array(all_x)
all_y = np.array(all_y)

m, c = np.polyfit(all_x, all_y, 1)

x_fit = np.linspace(all_x.min(), all_x.max(), 100)
y_fit = m * x_fit + c

plt.plot(
    x_fit,
    y_fit,
    linestyle="--",
    linewidth=3,
    color="black",
    label="Linear fit (all)"
)

plt.xlabel("Anchor / Stimulus Strength", fontsize=14)
plt.ylabel("True JND Scale Value", fontsize=14)
plt.title("Combined True JND vs Anchor Strength", fontsize=16)

plt.grid(True)
plt.legend(fontsize=10)

plt.tight_layout()

plt.savefig(
    "combined_true_jnd_all_datasets.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved: combined_true_jnd_all_datasets.png")
import os
import sys
from multiprocessing import cpu_count

import faiss
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

exp_dir = str(sys.argv[1])
index_algorithm = str(sys.argv[2])

try:
    print("\n[3/3] - Starting the index generation process...")
    feature_dir = os.path.join(exp_dir, "data", "features")
    model_name = os.path.basename(exp_dir)

    index_filename = f"{model_name}.index"
    index_filepath = os.path.join(exp_dir, index_filename)

    if os.path.exists(index_filepath):
        print(f"Index already exists, skipping generation: '{index_filepath}'")
    else:
        npys = []
        listdir_res = sorted(os.listdir(feature_dir))

        # ncols is pinned so tqdm does not ignore bar_format on broken terminal width detection
        for name in tqdm(listdir_res, desc="Loading HuBERT features", bar_format="{desc}: {n}/{total}", ncols=80):
            file_path = os.path.join(feature_dir, name)
            phone = np.load(file_path)
            npys.append(phone)

        if not npys:
            raise FileNotFoundError(f"No HuBERT features found in '{feature_dir}'. Run feature extraction first.")

        big_npy = np.concatenate(npys, axis=0).astype(np.float32)
        feature_dim = big_npy.shape[1]  # 256 for v1 models, 768 for v2 models

        big_npy_idx = np.arange(big_npy.shape[0])
        np.random.shuffle(big_npy_idx)
        big_npy = big_npy[big_npy_idx]

        if big_npy.shape[0] > 2e5 and index_algorithm in ("Auto", "KMeans"):
            big_npy = (
                MiniBatchKMeans(
                    n_clusters=10000,
                    verbose=True,
                    batch_size=256 * cpu_count(),
                    compute_labels=False,
                    init="random",
                )
                .fit(big_npy)
                .cluster_centers_
            )

        n_ivf = min(int(16 * np.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39)

        index_added = faiss.index_factory(feature_dim, f"IVF{n_ivf},Flat")
        index_ivf_added = faiss.extract_index_ivf(index_added)
        index_ivf_added.nprobe = 1

        print("Training the index...")
        index_added.train(big_npy)

        batch_size_add = 8192
        for i in tqdm(
            range(0, big_npy.shape[0], batch_size_add),
            desc="Adding vectors to the index",
            bar_format="{desc}: {n}/{total}",
            ncols=80,
        ):
            index_added.add(big_npy[i : i + batch_size_add])

        faiss.write_index(index_added, index_filepath)
        print(f"✓ Index saved successfully - '{index_filepath}'")

except Exception as error:
    print(f"An error occurred while building the index: {error}")
    print("If you are running this code in a virtual environment, make sure you have enough GPU resources to generate the index file.")
    sys.exit(1)

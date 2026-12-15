import argparse
from pathlib import Path

import numpy as np
from PIL import Image

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--dir", type=str, required=True, help="Path to PSF calibration image dir")
    parser.add_argument("--repeat_cnt", type=int, default=4, help="TOMBO repeats in each direction")
    parser.add_argument("--kernel_size", type=int, required=True, help="Size of PSFs")
    parser.add_argument("--output", type=str, required=True, help="Output location of loaded PSFs")

    args = parser.parse_args()

    directory = Path(args.dir)
    output = Path(args.output)
    repeat_cnt = args.repeat_cnt
    kernel_size = args.kernel_size

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd number.")

    if not directory.is_dir():
        raise ValueError("Path must point to a directory")

    image_extensions = [".png", ".jpg"]
    image_paths = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in image_extensions
    )

    if len(image_paths) != repeat_cnt ** 2:
        raise ValueError(f"Expected {repeat_cnt ** 2} images.")

    psfs_list = []
    radius = kernel_size // 2

    for img_path in image_paths:
        if not img_path.is_file() or img_path.suffix.lower() not in image_extensions:
            continue

        with Image.open(img_path) as img:
            if img.width != img.height or img.width % 2 == 0:
                raise ValueError(f"Invalid image dimensions: {img_path}")
            if img.width < kernel_size:
                raise ValueError(f"Image too small: {img_path}")
            array = np.asarray(img)

        center = array.shape[0] // 2

        array = array[
            center - radius:center + radius + 1,
            center - radius:center + radius + 1,
            :
        ]

        array = np.transpose(array, (2, 0, 1))
        psfs_list.append(array.astype(np.float32))

    psfs = np.stack(psfs_list, axis=0)

    sums = psfs.sum(axis=(-2, -1), keepdims=True)
    if np.any(sums <= 0):
        raise ValueError("Cannot normalize a zero-energy PSF.")
    psfs /= sums

    output = Path(f"{output}.npy") if output.suffix.lower() != ".npy" else output
    output.parent.mkdir(parents=True, exist_ok=True)

    np.save(output, psfs)

    print(f"Saved PSFs: {psfs.shape}")
    print(f"Output: {output}")

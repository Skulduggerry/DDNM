import argparse
import sys
from pathlib import Path

import PySpin
import numpy as np
import yaml
from PIL import Image


class PsfsGenerator:
    def __init__(self, calibration):
        self.calibration = calibration

        self.input_size = int(calibration.input.image_size)
        self.repeat_cnt = int(calibration.ddnm.repeat_cnt)
        self.num_units = self.repeat_cnt ** 2
        self.output_size = int(calibration.ddnm.output_size)
        self.kernel_size = int(calibration.ddnm.kernel_size)

        self.lens_out_size = self.output_size // self.repeat_cnt
        self.downsample_factor = self.input_size // self.lens_out_size

        self.low_resolution_pixel_pitch_mm = float(calibration.ddnm.low_resolution_pixel_pitch_mm)
        self.focal_length_mm = float(calibration.ddnm.focal_length_mm)

        self.center_positions = self._psfs_center_positions()
        self.kernel_radius = self.kernel_size // 2

    def _psfs_center_positions(self) -> list[tuple[float, float]]:
        centers = []

        if len(self.calibration.lenses) != self.num_units:
            raise Exception(
                f"Given calibration for {len(self.calibration.lenses)} units but should be {self.num_units}")

        for lens in self.calibration.lenses:
            y = float(lens["row"]) * self.lens_out_size + (self.lens_out_size - 1) / 2
            x = float(lens["col"]) * self.lens_out_size + (self.lens_out_size - 1) / 2
            dy = float(lens["dy_px"]) / self.downsample_factor
            dx = float(lens["dx_px"]) / self.downsample_factor
            centers.append((y + dy, x + dx))

        return centers

    def generate_psfs(self, image: np.ndarray):
        if image.shape[0] != image.shape[1]:
            raise ValueError(f"Image must be square but has shape {image.shape}")
        if image.shape[2] != 3:
            raise ValueError(f"Unexpected image shape {image.shape}. Expected (size, size, 3)")

        patch_size = image.shape[0] // self.repeat_cnt

        psfs_path = Path(self.calibration.ddnm.psfs_file)
        output = psfs_path.with_suffix(".npy") if psfs_path.suffix.lower() != ".npy" else psfs_path
        output.parent.mkdir(parents=True, exist_ok=True)

        psfs_img_dir = output.parent / f"{output.stem}_images"
        psfs_img_dir.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(psfs_img_dir / f"image.png")

        image = image.astype(np.float32)
        psfs_list = []
        for row in range(self.repeat_cnt):
            for col in range(self.repeat_cnt):
                patch = image[
                    row * patch_size:(row + 1) * patch_size,
                    col * patch_size:(col + 1) * patch_size,
                    :
                ]
                cy, cx = self.center_positions[col * self.repeat_cnt + row]
                cy, cx = int(round(cy)), int(round(cx))

                y0 = cy - self.kernel_radius
                y1 = y0 + self.kernel_size
                x0 = cx - self.kernel_radius
                x1 = x0 + self.kernel_size

                if y0 < 0 or x0 < 0 or y1 > patch.shape[0] or x1 > patch.shape[1]:
                    raise ValueError(
                        f"Kernel at ({cy}, {cx}) with size {self.kernel_size} "
                        f"exceeds patch bounds {patch.shape[:2]}"
                    )

                psf = patch[y0:y1, x0:x1, :]

                # Save unnormalized PSF as RGB PNG (PIL expects H, W, 3 uint8)
                psf_img = np.clip(psf, 0, 255).astype(np.uint8)
                Image.fromarray(psf_img).save(psfs_img_dir / f"psf_r{row}_c{col}.png")

                # Assign the transposed view so psfs has shape (N, 3, H, W)
                psf = np.transpose(psf, (2, 0, 1))
                psfs_list.append(psf)

        psfs = np.stack(psfs_list, axis=0)

        sums = psfs.sum(axis=(-2, -1), keepdims=True)
        if np.any(sums <= 0):
            raise ValueError("Cannot normalize a zero-energy PSF.")
        psfs /= sums

        np.save(output, psfs)

        print(f"Saved PSFs: {psfs.shape}")
        print(f"Output: {output}")
        print(f"PSF images saved to: {psfs_img_dir}")


def dict2namespace(config):
    namespace = argparse.Namespace()
    for key, value in config.items():
        if isinstance(value, dict):
            new_value = dict2namespace(value)
        else:
            new_value = value
        setattr(namespace, key, new_value)
    return namespace


def get_camera(cam_list: PySpin.CameraList) -> PySpin.CameraPtr | None:
    num_cameras = cam_list.GetSize()

    if num_cameras == 0:
        print('No camera found!')
        input('Done! Press Enter to exit...')
        return None
    elif num_cameras == 1:
        camera = cam_list[0]

        nodemap_tldevice = camera.GetTLDeviceNodeMap()
        vendor = PySpin.CStringPtr(nodemap_tldevice.GetNode("DeviceVendorName")).GetValue()
        model = PySpin.CStringPtr(nodemap_tldevice.GetNode("DeviceModelName")).GetValue()

        print("One camera connected")
        print(f"Vendor: {vendor}")
        print(f"Model: {model}")
        return camera
    else:
        print(f"{num_cameras} connected: ")
        for i in range(num_cameras):
            nodemap_tldevice = cam_list[i].GetTLDeviceNodeMap()
            model = PySpin.CStringPtr(nodemap_tldevice.GetNode("DeviceModelName")).GetValue()
            print(f"{i + 1}: {model}")

        index = int(input(f"Which camera do you want to choose ({1} - {num_cameras})")) - 1
        if not (0 <= index < num_cameras):
            print("Invalid number!")
            return None

        camera = cam_list[index]
        model = PySpin.CStringPtr(camera.GetTLDeviceNodeMap().GetNode("DeviceModelName")).GetValue()
        print(f"User choice: {model}")
        return camera


def capture_image(cam: PySpin.CameraPtr) -> np.ndarray | None:
    processor = PySpin.ImageProcessor()

    try:
        cam.BeginAcquisition()
        image_result = cam.GetNextImage(1000)

        if image_result.IsIncomplete():
            print('Image incomplete with image status %d ...' % image_result.GetImageStatus())
            return None
        else:
            image_converted = processor.Convert(image_result, PySpin.PixelFormat_RGB8)

        image_result.Release()
        return image_converted.GetNDArray().copy()
    except PySpin.SpinnakerException as ex:
        print('Error: %s' % ex)
        return None
    finally:
        cam.EndAcquisition()


def setup_camera(camera: PySpin.CameraPtr):
    nodemap = camera.GetNodeMap()

    # Remove offset
    node_offset_x = PySpin.CIntegerPtr(nodemap.GetNode("OffsetX"))
    node_offset_y = PySpin.CIntegerPtr(nodemap.GetNode("OffsetY"))
    if PySpin.IsWritable(node_offset_x):
        node_offset_x.SetValue(node_offset_x.GetMin())
    if PySpin.IsWritable(node_offset_y):
        node_offset_y.SetValue(node_offset_y.GetMin())

    # Crop
    node_width = PySpin.CIntegerPtr(nodemap.GetNode("Width"))
    node_height = PySpin.CIntegerPtr(nodemap.GetNode("Height"))
    size = min(node_width.GetMax(), node_height.GetMax())

    if PySpin.IsWritable(node_width) and PySpin.IsWritable(node_height):
        node_width.SetValue(size)
        node_height.SetValue(size)

    # Center crop
    if PySpin.IsWritable(node_offset_x):
        offset_x = (node_width.GetMax() - node_width.GetValue()) // 2
        node_offset_x.SetValue(offset_x)

    if PySpin.IsWritable(node_offset_y):
        offset_y = (node_height.GetMax() - node_height.GetValue()) // 2
        node_offset_y.SetValue(offset_y)


def main() -> bool:
    # Load config
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)

    args = parser.parse_args()
    config_path = Path(args.config)

    with open(config_path) as f:
        calibration = dict2namespace(yaml.safe_load(f))

    system = PySpin.System_GetInstance()
    cam_list = system.GetCameras()
    try:
        # Choose camera
        camera = get_camera(cam_list)
        if camera is None:
            return False
        camera.Init()

        setup_camera(camera)

        # Acquire PSF
        image = capture_image(camera)
        if image is None:
            return False
    finally:
        # Cleanup
        del camera
        cam_list.Clear()
        system.ReleaseInstance()

    generator = PsfsGenerator(calibration)
    generator.generate_psfs(image)

    return False


if __name__ == "__main__":
    if main():
        sys.exit(0)
    else:
        sys.exit(1)

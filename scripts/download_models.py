#!/usr/bin/env python3
import os
import tarfile
import urllib.request


MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

YOLO_ONNX_URL = "https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n.onnx"
TF_TAR_URL = "http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz"
SSD_PBTXT_URL = "https://github.com/opencv/opencv_extra/raw/master/testdata/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt"


def download(url, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"Downloading {url} -> {dst}")
    urllib.request.urlretrieve(url, dst)


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # YOLOv5 ONNX
    yolo_path = os.path.join(MODELS_DIR, "yolov5n.onnx")
    if not os.path.exists(yolo_path):
        download(YOLO_ONNX_URL, yolo_path)
    else:
        print(f"Already exists: {yolo_path}")

    # SSD MobileNet v2 (fallback)
    pb_path = os.path.join(MODELS_DIR, "ssd_mobilenet_v2_coco_2018_03_29.pb")
    pbtxt_path = os.path.join(MODELS_DIR, "ssd_mobilenet_v2_coco_2018_03_29.pbtxt")

    if not os.path.exists(pb_path):
        tar_path = os.path.join(MODELS_DIR, "ssd_mobilenet_v2_coco_2018_03_29.tar.gz")
        download(TF_TAR_URL, tar_path)
        with tarfile.open(tar_path, "r:gz") as tar:
            for member in tar.getmembers():
                if member.name.endswith("frozen_inference_graph.pb"):
                    member.name = os.path.basename(member.name)
                    tar.extract(member, MODELS_DIR)
                    os.rename(
                        os.path.join(MODELS_DIR, "frozen_inference_graph.pb"),
                        pb_path,
                    )
                    break
        os.remove(tar_path)
    else:
        print(f"Already exists: {pb_path}")

    if not os.path.exists(pbtxt_path):
        download(SSD_PBTXT_URL, pbtxt_path)
    else:
        print(f"Already exists: {pbtxt_path}")


if __name__ == "__main__":
    main()

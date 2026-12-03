import argparse
import os
import cv2
import numpy as np
from paddleocr import PPOCRModel, PPStructureV2Table
from paddleocr.postprocess import StructurePostProcessor, TextPostProcessor
from paddleocr.preprocess import PreProcessor

def parse_args():
    parser = argparse.ArgumentParser(description="PPOCR Table Recognition Pipeline")
    parser.add_argument("--detection_model", type=str, required=True, help="Path to detection model")
    parser.add_argument("--recognition_model", type=str, required=True, help="Path to recognition model")
    parser.add_argument("--table_recognition_model", type=str, required=True, help="Path to table recognition model")
    parser.add_argument("--recognition_label", type=str, required=True, help="Path to recognition model label file")
    parser.add_argument("--table_dict", type=str, required=True, help="Path to table recognition dictionary")
    parser.add_argument("--recognition_batch_size", type=int, default=1, help="Recognition model inference batch size")
    parser.add_argument("--image_path", type=str, required=True, help="Test image file path")
    parser.add_argument("--device", type=str, default="gpu", help="Inference device type (cpu/gpu)")
    parser.add_argument("--device_id", type=str, default="0", help="Device ID")
    parser.add_argument("--backend", type=str, default="onnx", help="Inference backend type (onnx/tensorrt)")
    return parser.parse_args()

def build_runtime_options(args):
    options = {
        "detection": {"model_file": args.detection_model, "device": args.device, "device_id": args.device_id, "backend": args.backend},
        "recognition": {"model_file": args.recognition_model, "label_file": args.recognition_label, "device": args.device, "device_id": args.device_id, "backend": args.backend},
        "table_recognition": {"model_file": args.table_recognition_model, "dict_path": args.table_dict, "device": args.device, "device_id": args.device_id, "backend": args.backend}
    }
    
    if args.backend == "tensorrt":
        for key in options:
            options[key]["dynamic_shape"] = True
            options[key]["cache_file"] = f"cache_{key}.trt"
    return options

def load_models_and_setup(args, options):
    detection_model = PPOCRModel(model_file=options["detection"]["model_file"], device=args.device, device_id=args.device_id, backend=args.backend)
    recognition_model = PPOCRModel(model_file=options["recognition"]["model_file"], label_file=options["recognition"]["label_file"], device=args.device, device_id=args.device_id, backend=args.backend)
    table_model = PPOCRModel(model_file=options["table_recognition"]["model_file"], dict_path=options["table_recognition"]["dict_path"], device=args.device, device_id=args.device_id, backend=args.backend)
    
    detection_model.set_preprocessor(PreProcessor())
    detection_model.set_postprocessor(StructurePostProcessor())
    
    return detection_model, recognition_model, table_model

def main():
    args = parse_args()
    options = build_runtime_options(args)
    detection_model, recognition_model, table_model = load_models_and_setup(args, options)
    
    pp_structure = PPStructureV2Table(
        detection_model=detection_model,
        recognition_model=recognition_model,
        table_recognition_model=table_model,
        recognition_batch_size=args.recognition_batch_size
    )
    
    image = cv2.imread(args.image_path)
    if image is None:
        raise ValueError(f"Failed to read image: {args.image_path}")
    
    result = pp_structure(image)
    print(result)
    
    if result and len(result) > 0:
        visualized_image = result[0].get_image()
        if visualized_image is not None:
            cv2.imwrite("output_visualized.png", visualized_image)
            print("Visualized image saved to output_visualized.png")

if __name__ == "__main__":
    main()
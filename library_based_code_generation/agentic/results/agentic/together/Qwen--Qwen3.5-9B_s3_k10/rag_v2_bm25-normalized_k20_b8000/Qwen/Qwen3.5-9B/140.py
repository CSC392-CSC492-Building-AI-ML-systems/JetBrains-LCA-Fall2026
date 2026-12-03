import argparse
import os
import cv2
import numpy as np
from ppocr.utils.utility import get_logger
from ppocr.postprocess.structures import TableStructureResult
from ppocr.utils.utility import check_and_read

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detection_model", type=str, default="detection_model")
    parser.add_argument("--recognition_model", type=str, default="recognition_model")
    parser.add_argument("--table_recognition_model", type=str, default="table_recognition_model")
    parser.add_argument("--recognition_label", type=str, default="recognition_label")
    parser.add_argument("--table_dict_path", type=str, default="table_dict_path")
    parser.add_argument("--recognition_batch_size", type=int, default=1)
    parser.add_argument("--image_path", type=str, default="image_path")
    parser.add_argument("--device", type=str, default="gpu")
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument("--backend", type=str, default="onnx")
    return parser.parse_args()

def build_runtime_options(args):
    detection_options = DynamicOptions()
    recognition_options = DynamicOptions()
    table_recognition_options = DynamicOptions()

    if args.backend == "tensorrt":
        if args.device == "gpu":
            detection_options.set_backend("tensorrt")
            detection_options.set_device("gpu", args.device_id)
            detection_options.set_dynamic_shape(True)
            detection_options.set_trt_cache_file("detection.trt")
            
            recognition_options.set_backend("tensorrt")
            recognition_options.set_device("gpu", args.device_id)
            recognition_options.set_dynamic_shape(True)
            recognition_options.set_trt_cache_file("recognition.trt")
            
            table_recognition_options.set_backend("tensorrt")
            table_recognition_options.set_device("gpu", args.device_id)
            table_recognition_options.set_dynamic_shape(True)
            table_recognition_options.set_trt_cache_file("table_recognition.trt")
        else:
            raise ValueError("TensorRT backend only supports GPU device.")
    else:
        if args.device == "gpu":
            detection_options.set_backend("onnx")
            detection_options.set_device("gpu", args.device_id)
            recognition_options.set_backend("onnx")
            recognition_options.set_device("gpu", args.device_id)
            table_recognition_options.set_backend("onnx")
            table_recognition_options.set_device("gpu", args.device_id)
        elif args.device == "cpu":
            detection_options.set_backend("onnx")
            detection_options.set_device("cpu")
            recognition_options.set_backend("onnx")
            recognition_options.set_device("cpu")
            table_recognition_options.set_backend("onnx")
            table_recognition_options.set_device("cpu")
        else:
            raise ValueError(f"Unsupported device: {args.device}")

    return detection_options, recognition_options, table_recognition_options

def load_models_and_setup(args, detection_options, recognition_options, table_recognition_options):
    from ppocr.modeling.infer import CreateInferencer
    
    detection_inferencer = CreateInferencer(
        model_dir=args.detection_model,
        device=args.device,
        device_id=args.device_id,
        backend=args.backend,
        options=detection_options
    )
    
    recognition_inferencer = CreateInferencer(
        model_dir=args.recognition_model,
        label=args.recognition_label,
        device=args.device,
        device_id=args.device_id,
        backend=args.backend,
        options=recognition_options
    )
    
    table_recognition_inferencer = CreateInferencer(
        model_dir=args.table_recognition_model,
        dict_path=args.table_dict_path,
        device=args.device,
        device_id=args.device_id,
        backend=args.backend,
        options=table_recognition_options
    )
    
    detection_model = detection_inferencer.get_model()
    recognition_model = recognition_inferencer.get_model()
    table_recognition_model = table_recognition_inferencer.get_model()
    
    detection_preprocessor = detection_inferencer.get_preprocessor()
    detection_postprocessor = detection_inferencer.get_postprocessor()
    
    recognition_preprocessor = recognition_inferencer.get_preprocessor()
    recognition_postprocessor = recognition_inferencer.get_postprocessor()
    
    table_preprocessor = table_recognition_inferencer.get_preprocessor()
    table_postprocessor = table_recognition_inferencer.get_postprocessor()
    
    return detection_model, recognition_model, table_recognition_model, \
           detection_preprocessor, detection_postprocessor, \
           recognition_preprocessor, recognition_postprocessor, \
           table_preprocessor, table_postprocessor

def main():
    args = parse_args()
    
    detection_options, recognition_options, table_recognition_options = build_runtime_options(args)
    
    detection_model, recognition_model, table_recognition_model, \
    detection_preprocessor, detection_postprocessor, \
    recognition_preprocessor, recognition_postprocessor, \
    table_preprocessor, table_postprocessor = load_models_and_setup(args, detection_options, recognition_options, table_recognition_options)
    
    from ppocr.modeling.infer import PPStructureV2Table
    structure = PPStructureV2Table(
        detection_model=detection_model,
        recognition_model=recognition_model,
        table_recognition_model=table_recognition_model,
        detection_preprocessor=detection_preprocessor,
        detection_postprocessor=detection_postprocessor,
        recognition_preprocessor=recognition_preprocessor,
        recognition_postprocessor=recognition_postprocessor,
        table_preprocessor=table_preprocessor,
        table_postprocessor=table_postprocessor,
        recognition_batch_size=args.recognition_batch_size
    )
    
    image_path = args.image_path
    if not os.path.exists(image_path):
        print(f"Image path {image_path} does not exist.")
        return
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to read image from {image_path}.")
        return
    
    result = structure.predict([img])
    
    if result:
        print(f"Prediction Result: {result}")
        
        vis_img = structure.visualize([img], result)
        vis_path = "visualized_result.png"
        cv2.imwrite(vis_path, vis_img)
        print(f"Visualized image saved to {vis_path}")

if __name__ == "__main__":
    main()
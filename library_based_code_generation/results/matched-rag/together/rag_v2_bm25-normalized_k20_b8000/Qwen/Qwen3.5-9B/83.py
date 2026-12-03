import os
import numpy as np
import cv2
from paz import processors, transforms, utils

# Create a dummy image for demonstration if not provided
def create_dummy_image():
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    img[:] = 128
    # Draw a simple rectangle
    cv2.rectangle(img, (50, 50), (174, 174), (255, 0, 0), -1)
    return img

# Define the image augmentation pipeline
def create_image_augmentation_pipeline():
    pipeline = processors.SequentialProcessor()
    pipeline.add(transforms.RandomContrast(0.8, 1.2))
    pipeline.add(transforms.RandomBrightness(0.8, 1.2))
    pipeline.add(transforms.RandomSaturation(0.8, 1.2))
    pipeline.add(transforms.RandomHue(-0.1, 0.1))
    return pipeline

# Define the box augmentation pipeline
def create_box_augmentation_pipeline():
    pipeline = processors.SequentialProcessor()
    pipeline.add(transforms.ToImageBoxCoordinates())
    pipeline.add(transforms.ExpandBoxes())
    pipeline.add(transforms.RandomSampleCrop())
    pipeline.add(transforms.RandomFlipBoxesLeftRight())
    return pipeline

# Define the drawing boxes pipeline
def create_drawing_boxes_pipeline():
    pipeline = processors.SequentialProcessor()
    pipeline.add(transforms.DrawBoxes())
    return pipeline

# Define the preprocessing boxes pipeline
def create_preprocessing_boxes_pipeline():
    pipeline = processors.SequentialProcessor()
    pipeline.add(transforms.MatchBoxesToDefaultBoxes())
    pipeline.add(transforms.EncodeBoxes())
    pipeline.add(transforms.ExpandClassLabelToOneHotVector())
    return pipeline

# Main execution
if __name__ == "__main__":
    # Create dummy image
    image = create_dummy_image()
    
    # Define default boxes (example)
    default_boxes = np.array([[50, 50, 174, 174], [100, 100, 150, 150]], dtype=np.float32)
    class_labels = np.array([1, 2])
    
    # Create pipelines
    image_pipeline = create_image_augmentation_pipeline()
    box_pipeline = create_box_augmentation_pipeline()
    draw_pipeline = create_drawing_boxes_pipeline()
    preprocess_box_pipeline = create_preprocessing_boxes_pipeline()
    
    # Create a processor that combines everything
    processor = processors.SequentialProcessor()
    processor.add(image_pipeline)
    processor.add(box_pipeline)
    processor.add(draw_pipeline)
    processor.add(preprocess_box_pipeline)
    
    # Prepare boxes for the pipeline
    boxes = np.array([[50, 50, 174, 174]], dtype=np.float32)
    labels = np.array([1])
    
    # Process the image and boxes
    augmented_image, augmented_boxes, augmented_labels = processor.run(image, boxes, labels)
    
    # Display the augmented image
    cv2.imshow("Augmented Image", augmented_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Create a sequence generator for processing batches
    class ImageSequenceGenerator:
        def __init__(self, image_path, box_path, batch_size=1, num_samples=10):
            self.image_path = image_path
            self.box_path = box_path
            self.batch_size = batch_size
            self.num_samples = num_samples
            self.images = [create_dummy_image() for _ in range(num_samples)]
            self.boxes = [np.array([[50, 50, 174, 174]], dtype=np.float32) for _ in range(num_samples)]
            self.labels = [np.array([1]) for _ in range(num_samples)]
            self.current_index = 0
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            start_idx = idx * self.batch_size
            end_idx = start_idx + self.batch_size
            batch_images = self.images[start_idx:end_idx]
            batch_boxes = self.boxes[start_idx:end_idx]
            batch_labels = self.labels[start_idx:end_idx]
            return batch_images, batch_boxes, batch_labels
    
    # Example usage of the sequence generator
    generator = ImageSequenceGenerator("", "", batch_size=2, num_samples=5)
    for i in range(len(generator)):
        batch_images, batch_boxes, batch_labels = generator[i]
        print(f"Batch {i}: Images shape {batch_images.shape}, Boxes shape {batch_boxes.shape}")
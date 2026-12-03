import os
import random
import numpy as np
from paz import processors, transforms, utils

# Set random seed for reproducibility in this demo
random.seed(42)
np.random.seed(42)

def download_image(url, filename="sample_image.jpg"):
    """Helper function to download an image."""
    try:
        import urllib.request
        urllib.request.urlretrieve(url, filename)
        return filename
    except Exception as e:
        print(f"Error downloading image: {e}")
        # Create a dummy image if download fails for demonstration purposes
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 0] = 255  # Red
        img[:, :, 1] = 0
        img[:, :, 2] = 0
        utils.save_image(img, filename)
        return filename

def main():
    # 1. Download an image (using a placeholder URL or creating a dummy one)
    # Using a reliable placeholder image service
    image_url = "https://picsum.photos/200/200"
    image_path = download_image(image_url)
    
    # Load the image
    image = utils.load_image(image_path)
    
    # Define default boxes (anchors) for matching
    default_boxes = np.array([
        [50, 50, 100, 100],
        [100, 100, 150, 150],
        [20, 20, 80, 80]
    ], dtype=np.float32)
    
    # Define class labels for the boxes
    class_labels = np.array([1, 2, 1], dtype=np.int32)
    
    # 2. Create Image Augmentation Pipeline
    # Includes random contrast, brightness, saturation, and hue adjustments
    image_aug_pipeline = transforms.SequentialProcessor([
        transforms.RandomContrast(),
        transforms.RandomBrightness(),
        transforms.RandomSaturation(),
        transforms.RandomHue()
    ])
    
    # 3. Create Box Augmentation Pipeline
    # Includes conversion to image box coordinates, expansion, random sample cropping, and random flipping
    box_aug_pipeline = transforms.SequentialProcessor([
        transforms.ToImageBoxCoordinates(),
        transforms.ExpandBoxes(),
        transforms.RandomSampleCrop(),
        transforms.RandomFlipBoxesLeftRight()
    ])
    
    # 4. Create Drawing Boxes Pipeline
    draw_pipeline = transforms.SequentialProcessor([
        transforms.DrawBoxes()
    ])
    
    # 5. Create Preprocessing Boxes Pipeline
    # Includes matching boxes to default boxes, encoding, and one-hot encoding
    box_preprocess_pipeline = transforms.SequentialProcessor([
        transforms.MatchBoxesToDefaultBoxes(default_boxes),
        transforms.EncodeBoxes(),
        transforms.BoxClassToOneHotVector()
    ])
    
    # 6. Create the main Sequential Processor
    # Combines image and box processing
    processor = processors.SequentialProcessor([
        image_aug_pipeline,
        box_aug_pipeline,
        draw_pipeline,
        box_preprocess_pipeline
    ])
    
    # 7. Create a Sequence Generator for batch processing
    # We simulate a dataset with the single image and its boxes
    dataset = utils.ImageDataset(
        image_path=image_path,
        boxes=default_boxes,
        labels=class_labels,
        transform=processor
    )
    
    # Create a sequence generator
    generator = utils.SequenceGenerator(
        dataset,
        batch_size=1,
        shuffle=True
    )
    
    # 8. Demonstrate processing
    print("Starting image and box augmentation demonstration...")
    
    # Process a single batch
    for batch in generator:
        images, boxes, labels = batch
        print(f"Processed batch of size: {len(images)}")
        print(f"Image shape: {images.shape}")
        print(f"Boxes shape: {boxes.shape}")
        print(f"Labels shape: {labels.shape}")
        
        # Save the augmented image to verify
        utils.save_image(images[0], "augmented_image.jpg")
        print("Augmented image saved as 'augmented_image.jpg'")
        break  # Only process one batch for this demo

if __name__ == "__main__":
    main()
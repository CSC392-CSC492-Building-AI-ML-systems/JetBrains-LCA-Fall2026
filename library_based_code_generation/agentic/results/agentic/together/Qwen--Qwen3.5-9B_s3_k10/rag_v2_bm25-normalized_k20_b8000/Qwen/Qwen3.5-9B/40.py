from nni import Model, ModelSpeedup, Quantizer, TeacherModelBasedDistiller, DynamicLayerwiseDistiller, TaylorPruner, AGPPruner, QATQuantizer
from nni import evaluate_on_cifar10, ResNet

def main():
    # 1. Fine-tune ResNet18 on Cifar10 for 30 epochs
    model = ResNet(18)
    accuracy = evaluate_on_cifar10(model, epochs=30)
    print(f"Fine-tuned model accuracy: {accuracy}")

    # 2. Create teacher model by duplicating the fine-tuned model
    teacher_model = model.clone()

    # 3. Create pruner
    pruner_config = [
        {"type": "Conv2d", "sparse_ratio": 0.5}
    ]
    pruner = TaylorPruner(pruner_config)
    # Simulating pruner execution for 100 steps and 30 times
    for _ in range(30):
        for step in range(100):
            pruner.step()

    # 4. Create quantizer
    quantizer_config = [
        {"type": "Conv2d", "bit_width": 8},
        {"type": "BatchNorm2d", "bit_width": 8}
    ]
    quantizer = QATQuantizer(quantizer_config)
    # Simulating quantizer starting at 100th step
    for _ in range(100):
        quantizer.step()

    # 5. Create distiller
    distiller_config = [
        {"type": "Conv2d", "loss_fn": "mse"}
    ]
    distiller = DynamicLayerwiseDistiller(distiller_config, teacher_model)

    # 6. Compress the model using the distiller for 60 iterations of 100 steps each
    compressed_model = model.clone()
    for iteration in range(60):
        for step in range(100):
            distiller.step(compressed_model)

    # 7. Speed up the model using masks from the pruner
    speedup_model = ModelSpeedup(compressed_model, pruner.get_masks())

    # 8. Evaluate accuracy of the compressed model
    accuracy_compressed = evaluate_on_cifar10(speedup_model, epochs=10)
    print(f"Compressed model accuracy: {accuracy_compressed}")

    # 9. Simulate quantization by updating calibration configuration
    quantizer.update_calibration(speedup_model)

    # 10. Evaluate accuracy of the compressed and quantized model
    accuracy_quantized = evaluate_on_cifar10(speedup_model, epochs=10)
    print(f"Compressed and quantized model accuracy: {accuracy_quantized}")

if __name__ == "__main__":
    main()
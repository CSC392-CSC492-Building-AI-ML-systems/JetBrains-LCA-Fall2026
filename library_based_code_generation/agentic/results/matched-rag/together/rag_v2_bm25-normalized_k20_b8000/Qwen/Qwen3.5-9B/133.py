import argparse
import os
from fate_flow.pipeline import FATEPipeline
from fate_flow.component import *
from fateflow import HeteroNN, HeteroNNGuestModel, HeteroNNHostModel, HeteroNNGuest, NNModel

def create_hetero_nn_model(config):
    """
    Creates and configures the HeteroNN model with guest and host components.
    """
    # Initialize the HeteroNN model
    model = HeteroNN()
    
    # Configure Host Model
    host_model = HeteroNNHostModel()
    host_model.set_params(
        num_epochs=config.get('epochs', 10),
        learning_rate=config.get('learning_rate', 0.01),
        batch_size=config.get('batch_size', 32)
    )
    model.set_host_model(host_model)
    
    # Configure Guest Model
    guest_model = HeteroNNGuestModel()
    guest_model.set_params(
        num_epochs=config.get('epochs', 10),
        learning_rate=config.get('learning_rate', 0.01),
        batch_size=config.get('batch_size', 32)
    )
    model.set_guest_model(guest_model)
    
    # Set interactive layer parameters if needed
    # model.set_interactive_layer_params(...)
    
    # Set meta parameters
    model.set_meta({
        'task_type': 'classification',
        'num_classes': 2
    })
    
    return model

def main(config_file):
    # Parse configuration file
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Configuration file {config_file} not found.")
    
    config = {}
    with open(config_file, 'r') as f:
        for line in f:
            if '=' in line and not line.strip().startswith('#'):
                key, value = line.strip().split('=', 1)
                config[key.strip()] = value.strip()
    
    # Convert string values to appropriate types
    if 'epochs' in config:
        config['epochs'] = int(config['epochs'])
    if 'learning_rate' in config:
        config['learning_rate'] = float(config['learning_rate'])
    if 'batch_size' in config:
        config['batch_size'] = int(config['batch_size'])
    
    # Create the HeteroNN model
    model = create_hetero_nn_model(config)
    
    # Create the pipeline
    pipeline = FATEPipeline()
    
    # Add components
    # 1. Read Data
    read_data = pipeline.add_component('read_data', component_func=init_data_and_variable)
    
    # 2. Transform Data
    transform_data = pipeline.add_component('transform_data', component_func=data_and_header_alignment)
    
    # 3. Intersect Data
    intersect_data = pipeline.add_component('intersect_data', component_func=create_and_get)
    
    # 4. Train Model
    train_model = pipeline.add_component('train_model', component_func=model.fit)
    
    # 5. Evaluate Model
    evaluate_model = pipeline.add_component('evaluate_model', component_func=_classification_and_regression_extract)
    
    # Compile the pipeline
    pipeline.compile()
    
    # Fit the pipeline (Mocking the fit process as actual data loading isn't provided)
    # In a real scenario, you would pass data here.
    # pipeline.fit(data_source)
    
    # Print summary of the HeteroNN component
    print("HeteroNN Model Summary:")
    print(model.get_meta())
    print(model.get_params())
    
    # Example of setting specific parameters dynamically
    # set_hetero_nn_model_param(model, 'custom_param', 'value')
    
    print("Pipeline created and configured successfully.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run HeteroNN binary classification pipeline.")
    parser.add_argument("--config", type=str, required=True, help="Path to the configuration file.")
    args = parser.parse_args()
    
    main(args.config)
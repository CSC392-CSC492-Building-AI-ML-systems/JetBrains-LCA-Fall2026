import argparse
import os
from fate_flow.core import Pipeline
from fate_flow.core import Reader, DataTransform, Intersection, Evaluation
from fate_flow.core import HeteroNN
from torch import nn
import torch

def create_guest_bottom_model():
    return nn.Linear(10, 5)

def create_guest_top_model():
    return nn.Linear(5, 1)

def create_host_bottom_model():
    return nn.Linear(10, 5)

def create_interactive_layer():
    return nn.Linear(5, 5)

def create_hetero_nn_model():
    guest_bottom = create_guest_bottom_model()
    guest_top = create_guest_top_model()
    host_bottom = create_host_bottom_model()
    interactive = create_interactive_layer()
    
    class CustomHeteroNN(nn.Module):
        def __init__(self, guest_bottom, guest_top, host_bottom, interactive):
            super(CustomHeteroNN, self).__init__()
            self.guest_bottom = guest_bottom
            self.guest_top = guest_top
            self.host_bottom = host_bottom
            self.interactive = interactive
            
        def forward(self, guest_input, host_input):
            guest_feat = self.guest_bottom(guest_input)
            host_feat = self.host_bottom(host_input)
            interactive_feat = self.interactive(guest_feat)
            combined = torch.cat([guest_feat, interactive_feat, host_feat], dim=1)
            output = self.guest_top(combined)
            return output
    
    return CustomHeteroNN(guest_bottom, guest_top, host_bottom, interactive)

def main(config_path):
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file {config_path} not found.")
    
    config = {}
    with open(config_path, 'r') as f:
        for line in f:
            if '=' in line and not line.strip().startswith('#'):
                key, value = line.strip().split('=', 1)
                config[key.strip()] = value.strip()
    
    epochs = int(config.get('epochs', 10))
    learning_rate = float(config.get('learning_rate', 0.01))
    batch_size = int(config.get('batch_size', 32))
    task_type = config.get('task_type', 'binary')
    
    pipeline = Pipeline()
    
    reader = Reader()
    reader.set_data_path(config.get('data_path', './data/train.csv'))
    reader.set_label_column(config.get('label_column', 'label'))
    pipeline.add_component(reader, 'reader')
    
    data_transform = DataTransform()
    data_transform.set_normalize(True)
    pipeline.add_component(data_transform, 'data_transform')
    
    intersection = Intersection()
    intersection.set_guest_data_path(config.get('guest_data_path', './data/guest.csv'))
    intersection.set_host_data_path(config.get('host_data_path', './data/host.csv'))
    pipeline.add_component(intersection, 'intersection')
    
    hetero_nn = HeteroNN()
    hetero_nn.set_model(create_hetero_nn_model())
    hetero_nn.set_epochs(epochs)
    hetero_nn.set_learning_rate(learning_rate)
    hetero_nn.set_batch_size(batch_size)
    hetero_nn.set_task_type(task_type)
    hetero_nn.set_optimizer('adam')
    hetero_nn.set_loss_function('binary_cross_entropy')
    pipeline.add_component(hetero_nn, 'hetero_nn')
    
    evaluation = Evaluation()
    evaluation.set_metric('accuracy')
    pipeline.add_component(evaluation, 'evaluation')
    
    pipeline.compile()
    pipeline.fit_a_learner('hetero_nn', 'reader', 'data_transform', 'intersection')
    
    meta = get_hetero_nn_model_meta(hetero_nn)
    param = get_hetero_nn_model_param(hetero_nn)
    
    print("HeteroNN Model Summary:")
    print(f"Meta: {meta}")
    print(f"Params: {param}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run HeteroNN Pipeline')
    parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
    args = parser.parse_args()
    main(args.config)
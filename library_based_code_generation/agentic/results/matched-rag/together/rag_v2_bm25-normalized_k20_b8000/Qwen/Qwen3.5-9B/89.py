import argparse
import json
import os
import tempfile
from fate.federated import PipelineConfig, PipelineJob
from fate.federated import make_temp_pipeline, fit_a_learner, _run_pipeline_jobs
from fate.federated import predict_pipeline, _evaluate_classification_and_regression_metrics
from fate.federated import lr_train_pipeline, stat_and_transform, data_and_header_alignment

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

def main(config_path):
    config = load_config(config_path)
    
    # Define roles and data sources
    guest_role = config.get('guest_role', 'guest')
    host_role = config.get('host_role', 'host')
    arbiter_role = config.get('arbiter_role', 'arbiter')
    
    guest_table = config.get('guest_table', 'guest_data')
    host_table = config.get('host_table', 'host_data')
    
    # Create training pipeline configuration
    train_config = PipelineConfig(
        roles=[guest_role, host_role, arbiter_role],
        data_reader_guest=guest_table,
        data_reader_host=host_table,
        learner='logistic_regression',
        learner_params={
            'penalty': config.get('penalty', 'l2'),
            'optimizer': config.get('optimizer', 'sgd'),
            'tolerance': config.get('tolerance', 1e-4),
            'alpha': config.get('alpha', 0.01),
            'max_iter': config.get('max_iter', 100),
            'early_stopping': config.get('early_stopping', True),
            'batch_size': config.get('batch_size', 64),
            'learning_rate': config.get('learning_rate', 0.01),
            'decay': config.get('decay', 0.0),
            'init_method': config.get('init_method', 'zeros'),
            'cv_params': config.get('cv_params', {'n_splits': 5})
        },
        transformer_params={
            'scale': config.get('scale', True),
            'normalize': config.get('normalize', True)
        }
    )
    
    # Create and compile training pipeline
    train_pipeline = make_temp_pipeline(train_config)
    train_pipeline.compile()
    
    # Fit the pipeline
    fit_a_learner(train_pipeline)
    
    # Deploy selected components
    deploy_components = config.get('deploy_components', ['data_reader', 'transformer', 'learner'])
    train_pipeline.deploy(deploy_components)
    
    # Create prediction pipeline
    pred_config = PipelineConfig(
        roles=[guest_role, host_role, arbiter_role],
        data_reader_guest=guest_table,
        data_reader_host=host_table,
        learner='logistic_regression',
        learner_params=train_pipeline.learner_params,
        transformer_params=train_pipeline.transformer_params
    )
    
    pred_pipeline = predict_pipeline(pred_config)
    pred_pipeline.compile()
    
    # Make predictions
    predictions = pred_pipeline.predict()
    
    # Save DSL and configuration
    with open('prediction_dsl.json', 'w') as f:
        json.dump(pred_pipeline.dsl, f, indent=2)
    
    with open('prediction_config.json', 'w') as f:
        json.dump(pred_pipeline.config, f, indent=2)
    
    # Evaluate model
    metrics = _evaluate_classification_and_regression_metrics(pred_pipeline)
    
    # Print summaries
    print("Logistic Regression Summary:")
    print(train_pipeline.learner.summary())
    
    print("\nEvaluation Summary:")
    print(metrics)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FATE ML Pipeline')
    parser.add_argument('config_file', type=str, help='Path to the configuration JSON file')
    args = parser.parse_args()
    
    main(args.config_file)
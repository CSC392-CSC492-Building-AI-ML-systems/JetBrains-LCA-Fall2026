from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, DataCollatorForTokenClassification
from datasets import load_dataset
import os
import sys

@dataclass
class TransformerBatchOutput:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    token_type_ids: Optional[torch.Tensor] = None

def create_transformer_tokenizer(model_name: str = "bert-base-uncased") -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(model_name)

def create_transformer_model(model_name: str = "bert-base-uncased", num_labels: int = 2) -> AutoModelForTokenClassification:
    return AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

def convert_transformer_inputs(batch: Dict[str, torch.Tensor]) -> TransformerBatchOutput:
    return TransformerBatchOutput(
        input_ids=batch['input_ids'],
        attention_mask=batch['attention_mask'],
        labels=batch['labels'],
        token_type_ids=batch.get('token_type_ids')
    )

def convert_transformer_outputs(outputs: Dict[str, torch.Tensor], num_labels: int) -> List[List[int]]:
    logits = outputs['logits']
    probs = torch.softmax(logits, dim=-1)
    predictions = torch.argmax(probs, dim=-1).cpu().numpy()
    return predictions.tolist()

def evaluate_tagger(model, tokenizer, dataset, num_labels: int) -> Dict[str, float]:
    model.eval()
    all_preds = []
    all_labels = []
    
    for batch in dataset:
        inputs = tokenizer(batch['input_ids'], batch['attention_mask'], return_tensors='pt', padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
        preds = convert_transformer_outputs(outputs, num_labels)
        all_preds.extend(preds)
        all_labels.extend(batch['labels'])
    
    correct = sum(1 for p, l in zip(all_preds, all_labels) if p == l)
    total = len(all_preds)
    return {'accuracy': correct / total if total > 0 else 0.0}

def group_pairs_into_minibatches(data: List[Tuple[str, List[int]]], batch_size: int) -> List[List[Tuple[str, List[int]]]]:
    return [data[i:i+batch_size] for i in range(0, len(data), batch_size)]

def train_transformer_tagger(
    model_name: str = "bert-base-uncased",
    num_labels: int = 2,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    output_dir: str = "./transformer_tagger_output"
):
    # Check for GPU usage
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load configuration and resolve to construct objects
    tokenizer = create_transformer_tokenizer(model_name)
    model = create_transformer_model(model_name, num_labels)
    model.to(device)
    
    # Load dataset
    dataset = load_dataset("glue", "mrpc", split="train")  # Using MRPC as a placeholder for sequence labeling task
    # Convert to sequence labeling format (simplified for demonstration)
    # In a real scenario, you would load a proper NER or POS dataset
    processed_dataset = []
    for item in dataset:
        text = item['sentence1'] + " " + item['sentence2']
        # Dummy labels for demonstration (random)
        labels = [0] * len(tokenizer.encode(text, add_special_tokens=True))
        processed_dataset.append({'text': text, 'labels': labels})
    
    # Create training dataset with proper format
    train_dataset = []
    for item in processed_dataset:
        encoded = tokenizer(item['text'], max_length=max_length, padding='max_length', truncation=True)
        encoded['labels'] = item['labels']
        train_dataset.append(encoded)
    
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor([d['input_ids'] for d in train_dataset]),
        torch.tensor([d['attention_mask'] for d in train_dataset]),
        torch.tensor([d['labels'] for d in train_dataset])
    )
    
    # Initialize model, optimizer, and training parameters
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        save_strategy='epoch',
        evaluation_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
        logging_steps=10,
        report_to='none'
    )
    
    # Create data collator
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    
    # Create Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer
    )
    
    # Train the model
    trainer.train()
    
    # Evaluate
    eval_results = evaluate_tagger(model, tokenizer, train_dataset, num_labels)
    print(f"Evaluation Results: {eval_results}")
    
    return model, tokenizer, eval_results

def main():
    train_transformer_tagger()

if __name__ == "__main__":
    main()
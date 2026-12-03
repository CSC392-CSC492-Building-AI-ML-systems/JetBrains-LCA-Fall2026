from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, DataCollatorForTokenClassification
from thinc.api import Model, to_gpu, test_model_defaults_to_cpu, test_model_gpu, test_model_can_save_to_disk, mx_model, tf_model, get_model, _clone_model, resize_model, CustomModel, UndecoratedModel, dummy_model, lists_of_integers
from thinc.models import create_model
from thinc.test import test_predict_and_begin_update_match

@dataclass
class TransformerBatchOutput:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    token_type_ids: Optional[torch.Tensor] = None
    labels: Optional[torch.Tensor] = None

def create_transformer_tokenizer(model_name: str = "bert-base-uncased") -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(model_name)

def create_transformer_model(model_name: str = "bert-base-uncased", num_labels: int = 2) -> AutoModelForTokenClassification:
    return AutoModelForTokenClassification.from_pretrained(model_name, num_labels=num_labels)

def convert_transformer_inputs(inputs: Dict[str, torch.Tensor]) -> TransformerBatchOutput:
    return TransformerBatchOutput(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        token_type_ids=inputs.get("token_type_ids"),
        labels=inputs.get("labels")
    )

def convert_transformer_outputs(outputs: Dict[str, torch.Tensor], input_ids: torch.Tensor) -> List[List[float]]:
    logits = outputs["logits"]
    batch_size, seq_len, num_labels = logits.shape
    predictions = []
    for i in range(batch_size):
        row = []
        for j in range(seq_len):
            if input_ids[i, j] != -100:  # Ignore padding
                row.append(logits[i, j].tolist())
            else:
                row.append([0.0] * num_labels)
        predictions.append(row)
    return predictions

def evaluate_sequences(model: AutoModelForTokenClassification, tokenizer: AutoTokenizer, sequences: List[str], labels: List[List[int]]) -> Dict[str, float]:
    model.eval()
    inputs = tokenizer(sequences, is_split_into_words=True, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fn = nn.CrossEntropyLoss()
        total_loss = 0.0
        correct = 0
        total = 0
        for i, seq in enumerate(sequences):
            word_ids = inputs.word_ids(batch_index=i)
            pred_ids = torch.argmax(logits[i], dim=-1)
            true_ids = labels[i]
            for w_id, p_id in zip(word_ids, pred_ids):
                if w_id is not None:
                    total += 1
                    if p_id == true_ids[w_id]:
                        correct += 1
        accuracy = correct / total if total > 0 else 0.0
        return {"accuracy": accuracy}

def group_pairs_into_minibatches(sequences: List[str], labels: List[List[int]], batch_size: int) -> List[Tuple[List[str], List[List[int]]]]:
    combined = list(zip(sequences, labels))
    return [combined[i:i+batch_size] for i in range(0, len(combined), batch_size)]

def train_transformer_tagger(
    model_name: str = "bert-base-uncased",
    num_labels: int = 2,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 128,
    dataset_path: str = "data",
    use_gpu: bool = True
) -> None:
    tokenizer = create_transformer_tokenizer(model_name)
    model = create_transformer_model(model_name, num_labels)
    
    if use_gpu and torch.cuda.is_available():
        model = model.to("cuda")
        print("Using GPU")
    else:
        print("Using CPU")
    
    # Simulating dataset loading
    sequences = ["This is a sample sentence.", "Another example here."] * 100
    labels = [[0, 1, 0, 1, 0, 1, 0, 1, 0, 1]] * 100
    
    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    train_dataset = [{"input_ids": [], "attention_mask": [], "labels": []}]  # Placeholder for real dataset
    
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="no",
        evaluation_strategy="no"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator
    )
    
    trainer.train()
    print("Training completed")

if __name__ == "__main__":
    train_transformer_tagger()
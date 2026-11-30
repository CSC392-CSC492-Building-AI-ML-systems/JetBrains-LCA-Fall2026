import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from avalanche.benchmarks import continual_configuration
from avalanche.training.plugins import.plugins
from avalanche.training.strategies import Naive
from avalanche.core import ContinualLearningEngine
from typing import List, Tuple, Optional
import random
import numpy as np

class MTDataCollator:
    def __init__(self, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: List[Tuple[str, str]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_texts, tgt_texts = zip(*batch)
        
        # Tokenize source
        src_enc = self.tokenizer(
            src_texts, 
            max_length=self.max_length, 
            padding='max_length', 
            truncation=True, 
            return_tensors='pt'
        )
        
        # Tokenize target
        tgt_enc = self.tokenizer(
            tgt_texts, 
            max_length=self.max_length, 
            padding='max_length', 
            truncation=True, 
            return_tensors='pt'
        )
        
        # Prepare decoder input (shift right)
        decoder_input_ids = tgt_enc['input_ids'][:, :-1, :]
        decoder_attention_mask = tgt_enc['attention_mask'][:, :-1, :]
        
        # Prepare labels (shift right, pad with -100 for loss calculation)
        labels = tgt_enc['input_ids'][:, 1:, :].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return src_enc['input_ids'], src_enc['attention_mask'], decoder_input_ids, decoder_attention_mask, labels

class AvalancheMTStrategy(Naive):
    def __init__(self, model, optimizer, data_loader, criterion=None, device='cuda'):
        super().__init__(model, optimizer, data_loader, criterion=criterion, device=device)
        self.criterion = criterion or nn.CrossEntropyLoss(ignore_index=-100)
        self.device = device

    def forward(self, batch):
        src_ids, src_mask, dec_ids, dec_mask, labels = batch
        src_ids = src_ids.to(self.device)
        src_mask = src_mask.to(self.device)
        dec_ids = dec_ids.to(self.device)
        dec_mask = dec_mask.to(self.device)
        labels = labels.to(self.device)
        
        outputs = self.model(
            input_ids=src_ids,
            attention_mask=src_mask,
            decoder_input_ids=dec_ids,
            decoder_attention_mask=dec_mask
        )
        return outputs

    def criterion(self, outputs, labels):
        return self.criterion(outputs.logits, labels)

def create_mt_model(tokenizer, num_layers=6, d_model=512, nhead=8):
    model = AutoModelForSeq2SeqLM.from_pretrained(
        "t5-small",
        num_labels=len(tokenizer),
        tie_word_embeddings=False
    )
    return model

def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Mock dataset creation (In real scenario, load from Huggingface datasets library)
    def create_mock_dataset(split, num_samples=100):
        data = []
        for _ in range(num_samples):
            src = f"Translate this sentence to French: {random.choice(['Hello', 'World', 'Machine Learning'])}"
            tgt = f"Traduis cette phrase en français: {random.choice(['Bonjour', 'Monde', 'Apprentissage automatique'])}"
            data.append((src, tgt))
        return data

    train_data = create_mock_dataset("train", 200)
    val_data = create_mock_dataset("val", 50)
    test_data = create_mock_dataset("test", 50)
    
    # Create collator
    collator = MTDataCollator(tokenizer)
    
    # Create loaders
    def create_loader(data, batch_size=4):
        dataset = torch.utils.data.TensorDataset(
            torch.tensor(data, dtype=torch.long)
        )
        # In a real scenario, you would wrap this properly with the collator
        # For this example, we assume the collator handles the tuple unpacking
        return DataLoader(dataset, batch_size=batch_size, collate_fn=lambda x: [
            (d[0], d[1]) for d in x
        ])

    train_loader = create_loader(train_data)
    val_loader = create_loader(val_data)
    test_loader = create_loader(test_data)
    
    # Initialize model
    model = create_mt_model(tokenizer)
    model.to(device)
    
    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    
    # Criterion
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    # Create strategy
    strategy = AvalancheMTStrategy(
        model=model,
        optimizer=optimizer,
        data_loader=train_loader,
        criterion=criterion,
        device=device
    )
    
    # Setup Continual Learning Engine
    engine = ContinualLearningEngine(strategy)
    
    # Simulate tasks (simplified for demonstration)
    # In real Avalanche usage, you would use phase_and_task or a custom benchmark
    # Here we just run one phase for demonstration
    engine.train(
        train_loader,
        num_epochs=5,
        task_name="mt_task_1"
    )
    
    # Evaluate
    engine.evaluate(
        test_loader,
        task_name="mt_task_1"
    )
    
    print("Training and evaluation completed.")

if __name__ == "__main__":
    main()
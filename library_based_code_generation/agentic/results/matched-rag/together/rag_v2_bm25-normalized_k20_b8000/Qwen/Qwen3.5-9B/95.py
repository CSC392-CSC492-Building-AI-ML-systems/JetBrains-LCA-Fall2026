import torch
from datasets import load_dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration
from avalanche.benchmarks import continual_configuration
from avalanche.models import Naive, BaseModel
from avalanche.training.plugins import EvaluationPlugin
from sklearn.model_selection import train_test_split

class T5TranslationAdapter(Naive):
    def __init__(self, model, optimizer=None, device=None):
        super().__init__(model, optimizer, device)
        self.model = model

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

def main():
    # Load SQuAD dataset
    squad_dataset = load_dataset("squad", "v2.0", split="train")
    
    # Preprocess: Create simple question-answer pairs for demonstration
    # In a real scenario, you would use proper NLP preprocessing
    squad_dataset = squad_dataset.map(lambda x: {
        "question": x["question"],
        "answer": x["answers"]["text"][0] if x["answers"]["text"] else "No answer found"
    })
    
    # Divide into training and validation sets
    train_dataset, val_dataset = train_test_split(squad_dataset, test_size=0.2, random_state=42)
    
    # Initialize T5 model and tokenizer
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    
    # Wrap model with custom adapter
    model = T5TranslationAdapter(model)
    
    # Create a simple continual learning scenario
    # Note: For SQuAD, we simulate a single task as the library expects specific data formats
    from avalanche.benchmarks import VLBench
    from torch.utils.data import DataLoader
    
    # Prepare data loaders
    def collate_fn(batch):
        questions = [item["question"] for item in batch]
        answers = [item["answer"] for item in batch]
        input_ids = tokenizer(questions, return_tensors="pt", padding=True, truncation=True).input_ids
        attention_mask = tokenizer(questions, return_tensors="pt", padding=True, truncation=True).attention_mask
        labels = tokenizer(answers, return_tensors="pt", padding=True, truncation=True).input_ids
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
    
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
    
    # Create a simple scenario
    from avalanche.benchmarks import SyntheticTask
    from avalanche.datasets import ExperienceDataset
    
    # Create a simple experience dataset
    exp_dataset = ExperienceDataset(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=None,
        task_id=0
    )
    
    # Create scenario
    from avalanche.benchmarks import ContinualLearningScenario
    scenario = ContinualLearningScenario(
        experience_dataset=exp_dataset,
        n_classes=1,
        task_id=0
    )
    
    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Create training configuration
    from avalanche.training import create_supervised_trainer
    from avalanche.training.plugins import EvaluationPlugin
    
    trainer = create_supervised_trainer(
        model,
        optimizer,
        criterion=torch.nn.CrossEntropyLoss(),
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    
    # Add evaluation plugin
    trainer.add_plugin(EvaluationPlugin(
        eval_interval=1,
        eval_metric="accuracy",
        save_best_acc=True
    ))
    
    # Train the model
    trainer.train(scenario.train_dataset, scenario.train_loader)
    
    # Test the model with a question
    test_question = "What is the capital of France?"
    input_ids = tokenizer(test_question, return_tensors="pt", padding=True, truncation=True).input_ids
    attention_mask = tokenizer(test_question, return_tensors="pt", padding=True, truncation=True).attention_mask
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        predicted_ids = torch.argmax(outputs.logits, dim=-1)
        predicted_answer = tokenizer.decode(predicted_ids[0], skip_special_tokens=True)
    
    print(f"Question: {test_question}")
    print(f"Answer: {predicted_answer}")

if __name__ == "__main__":
    main()
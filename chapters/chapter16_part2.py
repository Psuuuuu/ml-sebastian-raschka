import matplotlib.pyplot as plt 
from plotting.visualize import PlotConfig
PlotConfig.enable_svg()

# ------------------- Using GPT-2 to generate new text

from transformers import pipeline, set_seed

generator = pipeline('text-generation', model='gpt2')

set_seed(123)
generator('Hey readers, today is', max_length=20, num_return_sequences=3)

from transformers import GPT2Tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
text = 'Let us encode this sentence'
encoded_input = tokenizer(text, return_tensors='pt')
print(encoded_input)

from transformers import GPT2Model
model = GPT2Model.from_pretrained('gpt2')
output = model(**encoded_input)

output['last_hidden_state'].shape


# --------- Bidirectional pre-training with BERT
# ======== The best of both worlds: BART
# ========= Fine-tunilng a BERT model in PyTorch
# ----------------------- Loading theIMDB movie review dataset

import gzip
import shutil
import time

import pandas as pd
import requests
import torch
import torch.nn.functional as F
import torchtext

import transformers
from transformers import DistilBertTokenizerFast
from transformers import DistilBertForSequenceClassification

torch.backends.cudnn.deterministic = True
RANDOM_SEED = 123
torch.manual_seed(RANDOM_SEED)
DEVICE =  torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_EPOCHS = 3

df = pd.read_csv(r'data/movie_data.csv')
df.head(3)

train_texts = df.iloc[:35000]['review'].values
train_labels = df.iloc[:35000]['sentiment'].values

valid_text = df.iloc[35000:40000]['review'].values
valid_labels = df.iloc[35000:40000]['sentiment'].values

test_texts = df.iloc[40000:]['review'].values
test_labels = df.iloc[40000:]['sentiment'].values 

# Tokenizing the dataset 
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

train_encodings = tokenizer(list(train_texts), truncation=True, padding=True)
valid_encodings = tokenizer(list(valid_text), truncation=True, padding=True)
test_encodings = tokenizer(list(test_texts), truncation=True, padding=True)

class IMDbDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item 
    
    def __len__(self):
        return len(self.labels)


train_dataset = IMDbDataset(train_encodings, train_labels)
valid_dataset = IMDbDataset(valid_encodings, valid_labels)
test_dataset = IMDbDataset(test_encodings, test_labels)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=16, shuffle=True)
valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=16, shuffle=False)
test_loader  = torch.utils.data.DataLoader(test_dataset, batch_size=16, shuffle=False)


# Loading and fine-tuning a pre-trained BERT model

model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased')
model.to(DEVICE)
model.train()

optim = torch.optim.Adam(model.parameters(), lr=5e-5)

def compute_accuracy(model, data_loader, device):
    with torch.no_grad():
        correct_pred, num_examples = 0,0
        for batch_idx, batch in enumerate(data_loader):
            ### Prepar data
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs['logits']
            predicted_labels = torch.argmax(logits, 1)
            num_examples += labels.size(0)
            correct_pred += (predicted_labels == labels).sum()
        return correct_pred.float()/num_examples * 100

start_time = time.time()

for epoch in range(NUM_EPOCHS):

    model.train()

    for batch_idx, batch in enumerate(train_loader):

        # prepare data
        input_ids = batch['input_ids'].to(DEVICE)
        attention_mask = batch['attention_mask'].to(DEVICE)
        labels = batch['labels'].to(DEVICE)

        # Forward pass
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss, logits = outputs['loss'], outputs['logits']

        # Backward pass
        optim.zero_grad()
        loss.backward()
        optim.step()

        # Logging 
        if not batch_idx % 250:
            print(f'Epoch: {epoch+1:04d}/{NUM_EPOCHS:04d}',
                  f'  | Batch',
                  f'{batch_idx:04d}',
                  f'{len(train_loader):04d}  |',
                  f'Loss: {loss:.4f}')
        
    model.eval()

    with torch.set_grad_enabled(False):
        print(f'Training accuracy: ',
              f'{compute_accuracy(model, train_loader, DEVICE):.2f}%',
              f'\nValid accuracy: ',
              f'{compute_accuracy(model, valid_loader, DEVICE):.3f}%')
        print(f'Time elasped: {(time.time() - start_time)/60:.2f} min')

print(f'total Training Time: {(time.time() - start_time)/60:.2f} min')
print(f'Test accuracy: {compute_accuracy(model, test_loader, DEVICE):.2f}%')

# ---------- Fine-tuning a transformer more conveniently using the Trainer API

model = DistilBertForSequenceClassification.from_pretrained('distilbert-base-uncased')
model. to(DEVICE)
model.train()

optim = torch.optim.Adam(model.parameters(), lr=5e-5)

from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir=r'./results',
    num_train_epochs=1,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    logging_dir=r'./logs',
    logging_steps=10,
)

trainer=Trainer(
    model=model,
    args=training_args,

    train_dataset=train_dataset,
    optimizers=(optim, None) # optim and learning rate scheduler
)

# from datasets import load_metric 
from evaluate import load
import numpy as np

metric = load('accuracy')

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # note: logits are a numpy array, not a pytorch tensor
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

trainer=Trainer(
    model=model,
    args=training_args,

    train_dataset = train_dataset,
    eval_dataset = test_dataset,
    compute_metrics = compute_metrics,
    optimizers = (optim, None) # optim and learning rate scheduler
)

start_time = time.time()
trainer.train()

print(f'Total Training Time: {(time.time() - start_time)/60:.2f} min')
print(trainer.evaluate())
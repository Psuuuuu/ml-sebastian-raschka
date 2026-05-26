# chapter 15: Modeling sequential Data Using Recurrent Neural Networks
import time
# import os
# os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import matplotlib.pyplot as plt 
from plotting.visualize import PlotConfig
PlotConfig.enable_svg()


#------------------------------- Introducing sequential data 
# Modeling sequential data- order matters 

# sequential data versus time series data
# Representing sequences
# The different categories of sequence modeling
#  RNNs for modeling sequences 
# Uderstanding the dataflow in RNNs
# Computing activations in an RNN

# Hidden recurrence versus output recurrence 

import torch
import torch.nn as nn 

torch.manual_seed(1)
rnn_layer = nn.RNN(input_size=5, hidden_size=2, num_layers=1, batch_first=True)

w_xh = rnn_layer.weight_ih_l0
w_hh = rnn_layer.weight_hh_l0
b_xh = rnn_layer.bias_ih_l0
b_hh = rnn_layer.bias_hh_l0

print('W_xh shape:', w_xh.shape)
print('W_hh shape:', w_hh.shape)
print('b_xh shape:', b_xh.shape)
print('b_hh shape:', b_hh.shape)


x_seq = torch.tensor([[1.0]*5, [2.0]*5, [3.0]*5]).float()
# output of the simple RNN:
output, hn = rnn_layer(torch.reshape(x_seq, (1,3,5)))
# manually computing the output:
out_man = []
for t in range(3):
    xt = torch.reshape(x_seq[t], (1,5))
    print(f'Time steP {t} =>')
    print('   Input           :', xt.numpy())

    ht = torch.matmul(xt, torch.transpose(w_xh, 0, 1)) + b_xh
    print('   Hidden          :', ht.detach().numpy())
    if t>0:
        prev_h = out_man[t-1]
    else:
        prev_h = torch.zeros((ht.shape))
    ot = ht +torch.matmul(prev_h, torch.transpose(w_hh, 0, 1)) + b_hh

    ot = torch.tanh(ot)

    out_man.append(ot)
    print('   Output (manual) :', ot.detach().numpy())
    print('   Rnn output      :', output[:,t].detach().numpy())
    print()


# The challegnes of learning long-range interactions 

# Long short-term memory cells 

# Implementing RNNs for sequence modeling in PyTorch

# ------------------------------------------ Project one - predicting the sentimetn of IMDB movie reviews 

# Preparing the moview review data 

# --<> torchtext not working 

import os
import torch
from torch.utils.data import Dataset, random_split

class IMDBDataset(Dataset):
    def __init__(self, root_dir, split='train'):
        """
        root_dir: path to 'aclImdb' folder
        split: 'train' or 'test'
        """
        self.samples = []
        split_dir = os.path.join(root_dir, split)
        for label in ['pos', 'neg']:
            label_dir = os.path.join(split_dir, label)
            for filename in os.listdir(label_dir):
                if filename.endswith(".txt"):
                    filepath = os.path.join(label_dir, filename)
                    with open(filepath, 'r', encoding='utf-8') as f:
                        review = f.read().strip()
                        self.samples.append(( 1 if label == 'pos' else 0, review))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


train_dataset = IMDBDataset(r'data/aclImdb', split='train')
test_dataset = IMDBDataset(r'data/aclImdb', split='test')



## step 1: create the datasets 

from torch.utils.data.dataset import random_split
torch.manual_seed(1)

train_dataset, valid_dataset = random_split(list(train_dataset), [20000, 5000])

## step 2: find unique tokens (words)

import re 
from collections import Counter, OrderedDict

def tokenizer(text):
    text = re.sub('<[^>]*>', '', text)
    emoticons = re.findall('(?::|;|=)(?:-)?(?:\)|\(|D|P)', text.lower())
    text = re.sub('[\W]+', ' ', text.lower()) +\
        ' '.join(emoticons).replace('-', '')
    tokenized = text.split()
    return tokenized

token_counts = Counter()
for label, line in train_dataset:
    tokens = tokenizer(line)
    token_counts.update(tokens)
print('Vocab-size:', len(token_counts))


## step 3: encoding each unique token into integers 
import torchtext 
# from torchtext.vocab import Vocab 

# sorted_by_freq_tuples = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)
# ordered_dict = OrderedDict(sorted_by_freq_tuples)
# vocab = Vocab(ordered_dict)
# vocab.insert_token("<pad>", 0)
# vocab.insert_token('<unk>', 1)
# vocab.set_default_index(vocab["<unk>"])
# print([vocab[token] for token in ['this', 'is', 'an', 'example']])


from torchtext.vocab import Vocab
vocab = Vocab(token_counts, specials=['<unk>', '<pad>'])
print([vocab[token] for token in ['this', 'is', 'an', 'example']])


## step 3-A: define the functions for transformation
text_pipeline = lambda x: [vocab[token] for token in tokenizer(x)]
label_pipeline = lambda x: 1. if x=='pos' else 0.

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

## step 3-B: wrap the encode and transformation fucntion 

def collate_batch(batch):
    label_list, text_list, lengths = [], [], []
    for _label, _text   in batch:
        label_list.append(float(_label)) # removed label pipeline
        processed_text = torch.tensor(text_pipeline(_text), dtype=torch.int64)
        text_list.append(processed_text)
        lengths.append(processed_text.size(0))
    label_list = torch.tensor(label_list)
    lengths = torch.tensor(lengths)
    padded_text_list = nn.utils.rnn.pad_sequence(text_list, batch_first=True)
    return padded_text_list.to(device), label_list.to(device), lengths.to(device)

## Take a small batch 

from torch.utils.data import DataLoader
dataloader = DataLoader(train_dataset, batch_size=4, shuffle=False, collate_fn=collate_batch)


text_batch, label_batch, length_batch = next(iter(dataloader))
print(text_batch)
print(label_batch)
print(length_batch)
print(text_batch.shape)

## Step 4: batching the datasets 

batch_size = 32

train_dl = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
valid_dl = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)
test_dl = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

# --------------------------- Embedding layers for sentence encoding 

embedding = nn.Embedding(num_embeddings=10, embedding_dim=3, padding_idx=0)
# a batch of 2 samples of 4 indices each 
text_encoded_input = torch.LongTensor([[1,2,4,1],[4,3,2,0]])
print(embedding(text_encoded_input))

# Building an RNN model 

class RNN(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=2,batch_first=True)
        # self.rnn = nn.GRU(input_size, hidden_size, num_layers=2,batch_first=True)
        # self.rnn = nn.LSTM(input_size, hidden_size, num_layers=2,batch_first=True)
        self.fc =nn.Linear(hidden_size,1)

    def forward(self, x):
        _,hidden = self.rnn(x)
        out = hidden[-1,:,:]

        out =self.fc(out)
        return out

model = RNN(64, 32)
print(model)
model(torch.randn(5,3,64))

# ------------------- Building an RNN model for the sentiment analysis task 

class RnnSentimentAnalysis(nn.Module):
    def __init__(self, vocab_size, embed_dim, rnn_hidden_size, fc_hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.LSTM(embed_dim, rnn_hidden_size,batch_first=True)
        self.fc1 = nn.Linear(rnn_hidden_size, fc_hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(fc_hidden_size, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, text, lengths):
        out = self.embedding(text)
        out = nn.utils.rnn.pack_padded_sequence(out, lengths.cpu().numpy(),enforce_sorted=False, batch_first=True)
        out, (hidden, cell) = self.rnn(out)
        out = hidden[-1,:,:]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return out

vocab_size = len(vocab)
embed_dim = 20
rnn_hidden_size = 64
fc_hidden_size = 64
torch.manual_seed(1)
model = RnnSentimentAnalysis(vocab_size, embed_dim, rnn_hidden_size, fc_hidden_size)
print(model)

def train(dataloader):
    model.to(device)
    model.train()
    total_acc, total_loss = 0,0
    for text_batch, label_batch, lengths in dataloader:
        optimizer.zero_grad() # type: ignore
        pred = model(text_batch, lengths)[:,0]
        loss = loss_fn(pred, label_batch) # type: ignore
        loss.backward()
        optimizer.step() # type: ignore
        total_acc += ((pred >=0.5).float() == label_batch).float().sum().item()
        total_loss += loss.item()*label_batch.size(0)
    return total_acc/len(dataloader.dataset), total_loss/len(dataloader.dataset)

def evaluate(dataloader):
    model.eval()
    total_acc, total_loss = 0,0
    with torch.no_grad():
        for text_batch, label_batch, lengths in dataloader:
            pred = model(text_batch, lengths)[:,0]
            loss = loss_fn(pred, label_batch) # type: ignore
            total_acc +=((pred>=0.5).float() == label_batch).float().sum().item()
            total_loss += loss.item()*label_batch.size(0)
    return total_acc/len(dataloader.dataset), total_loss/len(dataloader.dataset)

loss_fn = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

num_epochs = 10
# torch.manual_seed(1)
# for epoch in range(num_epochs):
#     torch.cuda.synchronize()
#     start = time.perf_counter()
#     acc_train, loss_train = train(train_dl)
#     torch.cuda.synchronize()
#     end = time.perf_counter()
#     print(f'Epoch {epoch} Train Time: {end-start}s')

#     torch.cuda.synchronize()
#     start = time.perf_counter()
#     acc_valid, loss_valid = evaluate(valid_dl)
#     torch.cuda.synchronize()
#     end = time.perf_counter()
#     print(f'Epoch {epoch} Validation Time: {end-start}s')


#     print(f'Epoch {epoch} accuracy: {acc_train:.4f} val_accuracy: {acc_valid:.4f}')


torch.manual_seed(1)
torch.cuda.synchronize()
start = time.perf_counter()
for epoch in range(num_epochs):
    acc_train, loss_train = train(train_dl)
    acc_valid, loss_valid = evaluate(valid_dl)
    print(f'Epoch {epoch} accuracy: {acc_train:.4f} val_accuracy: {acc_valid:.4f}')

torch.cuda.synchronize()
end = time.perf_counter()
print(f'Total training time {end-start}s')

acc_test, _ = evaluate(test_dl)
print(f'test_accuracy: {acc_test:4f}')


# ------ More on the bidirectional RNN 

class RNN(nn.Module):
    def __init__(self, vocab_size, embed_dim, rnn_hidden_sizes, fc_hidden_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.LSTM(embed_dim, rnn_hidden_size, batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(rnn_hidden_size*2, fc_hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(fc_hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, text, lengths):
        out = self.embedding(text)
        out = nn.utils.rnn.pack_padded_sequence(out, lengths.cpu().numpy(), enforce_sorted=False, batch_first=True)
        _, (hidden, cell) = self.rnn(out)
        out = torch.cat((hidden[-2,:,:]), hidden[-1,:,:], dim=1)
        out = self.fc1(out)
        out = self.relu(out)
        outo= self.fc2(out)
        out = self.sigmoid(out)
        return out 

torch.manual_seed(1)
model = RNN(vocab_size, embed_dim, rnn_hidden_size, fc_hidden_size)
print(model)


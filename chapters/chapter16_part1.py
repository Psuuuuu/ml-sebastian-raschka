# chapter 16: Transformers - Improving Natural Language Processing with Attention Mechaisms 

import matplotlib.pyplot as plt 
from plotting.visualize import PlotConfig
PlotConfig.enable_svg()

# ----------- Adding an attention mechanism to RNNs

# Attention helps RNNs with accessing information

# The original attention mechanism for RNNs

# Processing the inputs using a bidirectional RNN

# Generating outputs from context vectors 

# Computing the attention weights

# Introducing the self-attention mechanism

# Starting with a basic form of self-attention

import torch 

sentence = torch.tensor(
    [0, # can
          7, # you
          1, # help
          2, # me
          5, # to 
          6, # translate
          4, # this
          3 # sentence
          ])

print(sentence, sentence.shape)

torch.manual_seed(123)
embed = torch.nn.Embedding(10,16) # 10 = vocab size
print(embed.weight.shape)
embedded_sentence = embed(sentence).detach()
print(embedded_sentence.shape)

# compute w_ij

omega = torch.empty(8,8)

for i, x_i in enumerate(embedded_sentence):
    # print(f'{i}, {x_i}')
    for j, x_j in enumerate(embedded_sentence):
        omega[i,j] = torch.dot(x_i, x_j)
        print(f'row:{i} @ row:{j}')

# omega = embedded_sentence @ embedded_sentence.T  # shape [8,8] same as above 

omega_mat = embedded_sentence.matmul(embedded_sentence.T)
print(omega.shape)

print(torch.allclose(omega_mat, omega))

# calculating the attention weights from similarity

import torch.nn.functional as F

attention_weights = F.softmax(omega, dim=1)
attention_weights.shape

print(attention_weights.sum(dim=1))

# computing the context vectors z

x_2 = embedded_sentence[1,:]
context_vec_2 = torch.zeros(x_2.shape)
for j in range(8):
    x_j = embedded_sentence[j,:]
    context_vec_2 += attention_weights[1,j]*x_j 

print(context_vec_2)

context_vectors = torch.matmul(attention_weights, embedded_sentence)

torch.allclose(context_vec_2, context_vectors[1])

# --------------- Parameterizing the self-attention mechasism: scaled dot-product attention 

# initialize projection matrices
torch.manual_seed(123)
d = embedded_sentence.shape[1] 
u_query = torch.rand(d,d)
u_key = torch.rand(d, d)
u_value = torch.rand(d, d)

# compute query sequence
x_2 = embedded_sentence[1]
query_2 = u_query.matmul(x_2)

key_2 = u_key.matmul(x_2)
value_2 = u_value.matmul(x_2)

# key and value sequences for all other inputs elements 
keys = u_key.matmul(embedded_sentence.T).T
values = u_value.matmul(embedded_sentence.T).T

torch.allclose(key_2, keys[1])
torch.allclose(value_2, values[1])

omega_23 = query_2.dot(keys[2])
print(omega_23)

omega_2 = query_2.matmul(keys.T)
print(omega_2)

attention_weights_2 = F.softmax(omega_2 / d**0.5, dim=0)
print(attention_weights_2)

context_vector_2 = attention_weights_2.matmul(values)
print(context_vector_2)

# -------------------------- Attention is all we need: introducing the original transformer architecture 
# ----- Encoding context embeddings via multi-head attention 
torch.manual_seed(123)
d = embedded_sentence.shape[1]
one_U_query = torch.rand(d,d)

h = 8 # no of heads
multihead_U_query =  torch.rand(h,d,d)
multihead_U_key = torch.rand(h,d,d)
multihead_U_value = torch.rand(h, d,d)

multihead_query_2 = multihead_U_query.matmul(x_2)
print(multihead_query_2.shape)

multihead_key_2 = multihead_U_key.matmul(x_2)
multihead_value_2 = multihead_U_value.matmul(x_2)
print(multihead_key_2[2])

stacked_inputs = embedded_sentence.T.repeat(8,1,1)
print(stacked_inputs.shape)

# batch matrix multiplication via torch.bmm()

multihead_keys = torch.bmm(multihead_U_key, stacked_inputs)
print(multihead_keys.shape)

# swap the second dim
multihead_keys = multihead_keys.permute(0,2,1)
print(multihead_keys.shape)

print('second key value in the second attnetion head\n', multihead_keys[2,1])

multihead_values = torch.matmul(multihead_U_value, stacked_inputs)
multihead_values = multihead_values.permute(0,2,1)
# multihead_values2 = torch.bmm(multihead_U_value, stacked_inputs)
# print(torch.allclose(multihead_values, multihead_values2))

multihead_z_2 = torch.rand(8,16)



linear = torch.nn.Linear(8*16,16)
context_vec_2 = linear(multihead_z_2.flatten())
context_vector_2.shape

# -------------------------- Learning a language model: decoder and masked multi-head attention 
# -------------------------- IMplementation details: positoinal encodings and layer normalization

# -------------------------- Building large-scale language models by leveraging unlabeled data
# --------- Pre-training and fine-tuning transformer models
# --------- Leveraging unlabeled data with GPT



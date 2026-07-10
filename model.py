import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from datasets import load_dataset
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")
loss=nn.CrossEntropyLoss()
epochs=5
lr=1e-2
# The Dataset for the Text Classifier 
dataset = load_dataset("dair-ai/emotion")
'''
The structure of the dataset is as follows:
DatasetDict({
    train: Dataset({
        features: ['text', 'label'],
        num_rows: 16000
    })
    validation: Dataset({
        features: ['text', 'label'],
        num_rows: 2000
    })
    test: Dataset({
        features: ['text', 'label'],
        num_rows: 2000
    })
})
'''
# Define the dataloader
train_loader = DataLoader(dataset["train"], batch_size=64, shuffle=True)
validation_loader = DataLoader(dataset["validation"], batch_size=64, shuffle=True)
test_dataloader=DataLoader(dataset["test"], batch_size=64, shuffle=True)
#The inputs of these models are words but we need to convert them into numbers so that the model can understand them. We will use a tokenizer for this purpose.
#We will build a Tokenizer that will basically map each word with a unique number.
words=set()
def tokenizer(text):
    return text.split()
for i in range(len(dataset["train"])):
    text=dataset["train"][i]["text"]
    tokens=tokenizer(text)
    words.update(tokens)

#Now that we have a set of unique words, we can create a mapping of each word to a unique number. We will use a dictionary for this purpose.
word2idx={word:idx for idx,word in enumerate(words)}
word2idx["<PAD>"]=len(word2idx)
word2idx["<UNK>"]=len(word2idx)
#These Pad and Unk have its own purposes.
'''
See all sentences in the dataset are not of the same length. Some sentences are longer than others. So we need to pad the shorter sentences with a special token <PAD> so that all sentences are of the same length. This is important because the tensors
expects all inputs to be of the same length.
And The <UNK> token is used to represent words that are not in our vocabulary, which we might encounter during validation or testing.
'''
# Define a neural network model. We will use a GRU model for this purpose.
class Network(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, num_layers=1):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size, embedding_dim, padding_idx=word2idx["<PAD>"])
        self.gru=nn.GRU(embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc=nn.Linear(hidden_dim, output_dim)
    def forward(self,x):
        embedded=self.embedding(x)
        output,hidden=self.gru(embedded)
        output=self.fc(hidden[-1])
        return output
#Now since we have defined the model, we can create an instance of it and move it to the device.
model=Network(vocab_size=len(word2idx), embedding_dim=100, hidden_dim=128,num_layers=2, output_dim=6)
model=model.to(device)
optimizer=torch.optim.Adam(model.parameters(), lr=lr)
#Training loops
for epoch in range(epochs):
    model.train()
    for batch in train_loader:
        text=batch["text"]
        label=batch["label"]
        # Convert the text to a tensor of indices
        text_indices=[torch.tensor([word2idx.get(word, word2idx["<UNK>"]) for word in tokenizer(sentence)]) for sentence in text]
        # Pad the sequences to the same length
        text_indices=nn.utils.rnn.pad_sequence(text_indices, batch_first=True, padding_value=word2idx["<PAD>"])
        text_indices=text_indices.to(device)
        label=label.to(device)
        # Zero the gradients
        optimizer.zero_grad()
        # Forward pass
        output=model(text_indices)
        loss_value=loss(output,label)
        # Backward pass
        loss_value.backward()
        optimizer.step()
#Testing the model
model.eval()
with torch.no_grad():
    correct=0
    total=0
    for batch in test_dataloader:
        text=batch["text"]
        label=batch["label"]
        # Convert the text to a tensor of indices
        text_indices=[torch.tensor([word2idx.get(word, word2idx["<UNK>"]) for word in tokenizer(sentence)]) for sentence in text]
        # Pad the sequences to the same length
        text_indices=nn.utils.rnn.pad_sequence(text_indices, batch_first=True, padding_value=word2idx["<PAD>"])
        text_indices=text_indices.to(device)
        label=label.to(device)
        output=model(text_indices)
        _,predicted=torch.max(output.data,1)
        total+=label.size(0)
        correct+=(predicted==label).sum().item()
    print(f"Accuracy of the model on the test set: {100*correct/total}%")
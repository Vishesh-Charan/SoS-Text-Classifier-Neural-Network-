import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from datasets import load_dataset
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")
# The Dataset for the Text Classifier. It is availible publicly online and I am using this to make my model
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
#Some of the elements from the dataset you can check out. You can change the range accordingly to see more of the data tokens.
print(dataset["train"][0])

for i in range(5):
    print(dataset["train"][i])
    
# SoS-Text-Classifier-Neural-Network-
SoS Neural Network Project work

# Text Emotion Classifier 

In this project I have made a Text Emotion classifier model using PyTorch. The model classifies a sentence into one of six emotion classes.
The objective is to demonstrate how recurrent neural networks can be applied to natural language processing without relying on pretrained language models.

---

## Dataset

This project uses the **dair-ai Emotion Dataset** available through the Hugging Face `datasets` library.

Classes:

| Label | Emotion |
|-------|----------|
| 0 | Sadness |
| 1 | Joy |
| 2 | Love |
| 3 | Anger |
| 4 | Fear |
| 5 | Surprise |

To look upon the dataset, I have a file (data.py) in which you can look up by running the python file. I have commented relevant info in that python file.


---

## Model Architecture

Mainly I am trying to use in GRU as the dataset doesn't really need LSTM. But I would also try to use Transformers to improve the model a bit (as a separate file most probably).

---

## Project Structure


├── data.py
├── model.py
├── requirements.txt
├── README.md
└── .gitignore

---

## Install dependencies

I have mentioned all the requirements in the file requirements.txt so you can look up on it or simply use the command-

```bash
pip install -r requirements.txt
```

---

## Training

model.py is the main file having the network model. As I said I have implemented GRU in it. Again, the sections of code have relevant comments regarding what is happening at that step so it can be looked upon.

To run the model you can do

```bash
python model.py
```

The dataset will be downloaded automatically during the first execution.


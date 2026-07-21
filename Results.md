## Comparison of GRU and Transformer Results

The GRU achieved higher test accuracy than the Transformer on the Emotion dataset. This is primarily because the dataset is relatively small, allowing the simpler GRU architecture to learn meaningful representations more quickly. In contrast, the Transformer contains many more trainable parameters and generally requires more training data and careful hyperparameter tuning to perform well.

Initially, the Transformer was trained for **2 epochs** with a learning rate of **1e-2**, achieving only **37.3%** test accuracy. The high learning rate caused unstable optimization, and the limited number of epochs did not provide sufficient time for the attention mechanism to learn useful contextual relationships. Reducing the learning rate to **1e-3** and increasing the training duration to **20 epochs** improved the Transformer's performance achieving **87.75%** test accuracy , demonstrating its greater sensitivity to training hyperparameters.

The GRU from start was trained for **2 epochs** with a learning rate of **1e-2**, achieving **91.35%** test accuracy.

Since both models were initialized with random weights, slight variations in performance are also expected due to different initial parameter values and optimization paths.

### Possible Improvements

**GRU**
- Train for more epochs.
- Use dropout or a bidirectional GRU.
- Tune the hidden size and learning rate.
- Use pretrained word embeddings.

**Transformer**
- Use a smaller learning rate with a learning rate scheduler.
- Train for more epochs.
- Add dropout for better regularization.
- Use better tokenization or pretrained embeddings.
- Train on a larger dataset or fine-tune a pretrained Transformer model.
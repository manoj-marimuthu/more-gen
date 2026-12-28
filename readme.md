## Moregen

a character level language model that generates new samples
by learning from examples. It is inspired by andrej karpathy's
makemore but has a more theoretical implementation. It currently
supports a bigram model, a single layer neural network and an MLP.
Written using Pytorch.

The MLP implementation is a recreation of the model proposed by a paper
named [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf). Primary equation used for
forward pass is:

```
y = softmax(b + Wx + U . tanh(Hx + d))
```

Uses gradient descent for updating b, W, U, H and d:

&theta; = &theta; - &alpha; . &part;L/ &part;&Theta; where &theta; = (W, U, H, b, d) and

L is the average negative log likelihood

The current implementation generates names using
the names.txt dataset. I am now exploring learning rates and better training
constraints.

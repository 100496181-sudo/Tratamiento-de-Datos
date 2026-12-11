"""Comprueba gradientes y checkpoints sin descargar ningún modelo ni usar datos de test."""
import numpy as np
import torch
from transformers import BertConfig, BertForSequenceClassification

from cordis.part3_neural import DocumentMLP, predict_mlp


def test_pytorch_network_trains_and_restores_checkpoint(tmp_path):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    X = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]])
    y = torch.tensor([0, 1, 0, 1])
    model = DocumentMLP(2, 8, 2, 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    criterion = torch.nn.CrossEntropyLoss()
    first = criterion(model(X), y).item()
    for _ in range(30):
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
    assert loss.item() < first / 2
    path = tmp_path / "checkpoint.pt"
    torch.save(model.state_dict(), path)
    restored = DocumentMLP(2, 8, 2, 0.0)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert np.array_equal(predict_mlp(model, X.numpy(), torch.device("cpu")),
                          predict_mlp(restored, X.numpy(), torch.device("cpu")))


def test_transformer_encoder_receives_gradient_during_finetuning():
    config = BertConfig(vocab_size=25, hidden_size=16, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, num_labels=3)
    model = BertForSequenceClassification(config)
    inputs = torch.tensor([[2, 4, 5, 3], [2, 6, 7, 3]])
    loss = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=torch.tensor([0, 2])).loss
    loss.backward()
    gradient = model.bert.embeddings.word_embeddings.weight.grad
    assert torch.isfinite(loss)
    assert gradient is not None and gradient.abs().sum().item() > 0

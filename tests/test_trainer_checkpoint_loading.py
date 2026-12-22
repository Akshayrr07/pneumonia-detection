import torch

from src.inference.checkpoint import CheckpointMetadata, load_trusted_checkpoint
from src.training.trainer import Trainer


def test_trainer_checkpoint_loads_through_trusted_loader(tmp_path, monkeypatch):
    monkeypatch.setattr(Trainer, "train_one_epoch", lambda self: (0.3, 0.4))
    monkeypatch.setattr(Trainer, "validate", lambda self: (0.2, 0.8, [], []))
    model = torch.nn.Linear(2, 3)
    path = tmp_path / "model.pt"

    for run_metadata in (CheckpointMetadata.from_task("3_class").to_dict(), None):
        Trainer(
            model,
            [],
            [],
            torch.nn.CrossEntropyLoss(),
            torch.optim.Adam(model.parameters()),
            torch.device("cpu"),
            run_metadata=run_metadata,
        ).train(epochs=1, save_path=path)

        loaded = load_trusted_checkpoint(path, expected_task="3_class" if run_metadata else None)
        torch.nn.Linear(2, 3).load_state_dict(loaded, strict=True)

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter


class TensorBoardLogger:

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(
            log_dir=str(self.log_dir)
        )

    def log_parameters(self, params: dict):
        for name, value in params.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(
                    f"parameters/{name}",
                    value,
                    0
                )
            else:
                self.writer.add_text(
                    f"parameters/{name}",
                    str(value),
                    0
                )

    def log_metrics(self, metrics: dict, epoch: int):
        for name, value in metrics.items():
            try:
                self.writer.add_scalar(
                    name,
                    float(value),
                    epoch
                )
            except (TypeError, ValueError):
                continue

    def log_text(self, tag: str, text: str):
        self.writer.add_text(tag, text, 0)

    def close(self):
        self.writer.close()
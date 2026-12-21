"""The MNIST batch inference pipeline from data.ipynb, as a script that can run as a job.

It reads only public object storage, so it runs on any Ray cluster and needs no storage
that every node shares:

    python data_batch_inference.py
    python data_batch_inference.py --output s3://my-bucket/mnist_preds

data-rayjob.yaml runs it as a KubeRay RayJob. See "Run the Pipeline as a RayJob" in data.ipynb.
"""

import argparse
import io
import urllib.request

import numpy as np
import ray
import torch
from torchvision.transforms import Compose, Normalize, ToTensor

BUCKET = "anyscale-public-materials"
# "anonymous@" reads the public bucket without AWS credentials.
IMAGES_URI = f"s3://anonymous@{BUCKET}/ray-ai-libraries/mnist/50_per_index/"
MODEL_URL = f"https://{BUCKET}.s3.us-west-2.amazonaws.com/ray-ai-libraries/mnist/model/model.pt"


def normalize(batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Normalize MNIST images to [-1, 1] range using torchvision transforms."""
    transform = Compose([ToTensor(), Normalize((0.5,), (0.5,))])
    batch["image"] = [transform(image) for image in batch["image"]]
    return batch


class MNISTClassifier:
    def __init__(self, model_url: str):
        # The notebook loads the model from /mnt/cluster_storage. Here each actor downloads
        # it instead, so the cluster doesn't need a shared file system.
        with urllib.request.urlopen(model_url) as response:
            self.model = torch.jit.load(io.BytesIO(response.read()), map_location="cpu")
        self.model.eval()

    def __call__(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        images = torch.tensor(batch["image"]).float()

        with torch.no_grad():
            logits = self.model(images).numpy()

        batch["predicted_label"] = np.argmax(logits, axis=1)
        return batch


def add_label(row: dict[str, any]) -> dict[str, any]:
    row["ground_truth_label"] = int(row["path"].split("/")[-2])
    return row


def compute_accuracy(group: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "accuracy": [np.mean(group["predicted_label"] == group["ground_truth_label"])],
        "ground_truth_label": group["ground_truth_label"][:1],
    }


def main(output: str | None) -> None:
    ds = ray.data.read_images(IMAGES_URI, include_paths=True)

    ds_preds = (
        ds.map_batches(normalize)
        .map_batches(
            MNISTClassifier,
            fn_constructor_kwargs={"model_url": MODEL_URL},
            num_cpus=1,
            batch_size=100,
            compute=ray.data.ActorPoolStrategy(size=1),
        )
        .map(add_label)
    )
    # The name identifies this dataset in the Ray Workloads view and the Ray Dashboard.
    ds_preds.set_name("mnist_predictions")
    ds_preds = ds_preds.materialize()

    if output:
        ds_preds.write_parquet(output)
        print(f"Wrote predictions to {output}")

    accuracy_by_label = (
        ds_preds.groupby("ground_truth_label")
        .map_groups(compute_accuracy)
        .sort("ground_truth_label")
        .to_pandas()
    )
    print(accuracy_by_label.to_string(index=False))
    print(f"Mean accuracy across all digits: {accuracy_by_label['accuracy'].mean():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        help="Where to write the predictions as Parquet, such as s3://my-bucket/mnist_preds. "
        "Every node needs write access to it. Without this flag, the script writes nothing.",
    )
    main(parser.parse_args().output)

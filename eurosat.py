import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datasets import load_dataset
from datasets.exceptions import DatasetNotFoundError 
import yaml
import torch
from torchvision.transforms import v2

def process_data(fraction=1, batch=32):  #input a float between 0 and 1 for the fraction
    with open("C:/path/to/default.yaml", "r") as default: #change this to whatever path you have
        config = yaml.safe_load(default)
        try:
            training_data = load_dataset(config["dataset"]["repo_id"], split="train")
            test_data = load_dataset(config["dataset"]["repo_id"], split="test")
            print("Database loaded successfully")
            training_data = training_data.train_test_split(test_size=fraction, stratify_by_column="label", seed=config["seeds"])['train']
            print(f"Stratified sampling with {fraction*100}% of data")
        except(DatasetNotFoundError, FileNotFoundError):
            print("Using fallback dataset")
            training_data = load_dataset(config["dataset"]["fallback_repo_id"], split="train")
            test_data = load_dataset(config["dataset"]["fallback_repo_id"], split="test")
            training_data = training_data.train_test_split(test_size=fraction, stratify_by_column="label", seed=config["seeds"])['train']
            print(f"Stratified sampling with {fraction*100}% of data")

    #transformations for data augmentation, as recommended in https://docs.pytorch.org/vision/stable/transforms.html for image classification
    transforms = v2.Compose([
        v2.RandomResizedCrop(size=(64, 64), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) #Mean and standard deviation for images similar to ImageNet, may have to be recalculated if they are too different
    ])

    def apply_transforms(data):
        data["Pixel_values"] = [transforms(image.convert("RGB")) for image in data["image"]]
        return data

    training_data = training_data.with_transform(apply_transforms)

    def collate_fn(data):
        images = []
        labels = []
        for sample in data:
            images.append((sample["pixel_values"]))
            labels.append(sample["labels"])
        pixel_values = torch.stack(images)
        labels = torch.tensor(labels)
        return {"pixel_values":pixel_values, "labels":labels}

    training_dataloader = torch.utils.data.DataLoader(training_data, collate_fn=collate_fn, batch_size=batch, shuffle=True)
    test_dataloader = torch.utils.data.DataLoader(test_data, collate_fn=collate_fn, batch_size=batch, shuffle=True)

    return training_dataloader, test_dataloader
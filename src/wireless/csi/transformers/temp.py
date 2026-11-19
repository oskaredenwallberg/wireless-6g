import pandas as pd
import numpy as np
import torch


def main():
    bs_number = 1
    path_data = f"./data/by_bs/data_bs{bs_number}"
    device = torch.device("cpu")
    data: torch.Tensor = torch.load(path_data, weights_only=True).to(device)
    print(data.shape)

if __name__ == "__main__":
    main()

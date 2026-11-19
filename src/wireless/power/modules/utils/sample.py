import torch
import numpy as np

from wireless.power.config import BS, PL, UE, RB, F, K


def randidx(n: int, upper: int, seed: int = None) -> torch.Tensor:
    assert n <= upper, (n, upper)
    if seed is None:
        return torch.randperm(n=upper)[:n]
    
    g = torch.Generator().manual_seed(seed)
    index = torch.randperm(n=upper, generator=g)[:n]
    return index

def sample_ue(
        bs_list:list[torch.Tensor], 
        n_ue: int, 
        seed: int = None, 
        device: torch.device = "cpu"
    ) -> torch.Tensor:
    index_ue = randidx(n=n_ue, upper=UE, seed=seed)
    csi_tgt = torch.stack([
        ds[:, index_ue, :, :].to(device)
        for ds in bs_list
    ], dim=0)
    return csi_tgt

def main():
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # bs1 = torch.load("../../../data/by_bs/data_bs1", weights_only=True, map_location="cpu", mmap=True)
    # bs2 = torch.load("../../../data/by_bs/data_bs2", weights_only=True, map_location="cpu", mmap=True)
    # bs3 = torch.load("../../../data/by_bs/data_bs3", weights_only=True, map_location="cpu", mmap=True)
    # bs4 = torch.load("../../../data/by_bs/data_bs4", weights_only=True, map_location="cpu", mmap=True)
    # bs5 = torch.load("../../../data/by_bs/data_bs5", weights_only=True, map_location="cpu", mmap=True)
    pass

if __name__ == "__main__":
    main()



# def sample_one_bs(
#         data: torch.Tensor,  # [PL, UE, RB, F]
#         seed: int = None,
#         num_ue: int = RB, 
#     ) -> torch.Tensor:
#     assert num_ue <= RB, num_ue  # cannot support more UE than RBs
#     assert data.shape == (PL, UE, RB, F), data.shape
#     index_ue = randidx(num_ue, UE, seed)

#     csi_tgt = data[:, :, :, 5:10]  # [PL, UE, RB, K] = [10, 11000, 100, 5]
#     samples = csi_tgt[:, index_ue, :, :]
#     assert samples.shape == (PL, num_ue, RB, K), samples.shape
#     return samples

# def sample_all_bs(
#         data: torch.Tensor,  # [BS, PL, UE, RB, F]
#         seed: int = None,
#         num_ue: int = BS*RB, 
#     ) -> torch.Tensor:
#     assert num_ue <= BS*RB, num_ue
#     assert data.shape == (BS, PL, UE, RB, F), data.shape
#     index_ue = randidx(num_ue, UE, seed)

#     csi_tgt = data[:, :, :, :, 5:10]  # [BS, PL, UE, RB, K] = [5, 10, 11000, 100, K]
#     samples = csi_tgt[:, :, index_ue, :, :]
#     assert samples.shape == (BS, PL, num_ue, RB, K), samples.shape
#     return samples

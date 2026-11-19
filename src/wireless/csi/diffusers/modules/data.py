import torch
import pandas as pd
from torch.utils.data import TensorDataset, Subset, DataLoader


# ============================== Setup ================================= #

def get_data_by_bs(path: str, bs_number: int) -> tuple[torch.Tensor]:
    """
    Reshape CSI data from [110_000, 500] to [11_000_000, 5]
    Originally:
    - dim 0 is 11_000 ue_geo x 10 pl (thus 110_000)
    - dim 1 is 5 csi fields x 100 rb (thus 500)

    Idea is to flatten out the rb along dim 0, split
    into 100 pieces of 5 values along dim 1, then concat along dim 0.

    That is how we get csi_tgt. csi_src is only section
    of csi corresponding to pl 4 in csi_tgt. [330_000, 440_000]

    Since we stacked each rb slice along dim 0, rb has
    to be array of 0..99 repeat interleaved 110_000 times.

    Within each rb section there are 10 power levels. Thus
    pl has to be 1..10 repear interleaved 11_000 times and
    then repeated 100 times for each rb section.

    The bs tensor is just the same coordinates repeating for
    the entire dim 0 axis.

    The ue tensor is 11_000 geolocation, repeated 10 times for
    each pl and 100 times for each rb, in total 1000 repeats.
    """
    n = 11_000_000

    csi_bs = torch.tensor(pd.read_csv(path+f"csi_bs{bs_number}.csv").to_numpy())
    assert csi_bs.shape == (110_000, 500), csi_bs.shape

    # !! Then start on the logic to save history to files
    # split into 10 parts, one for each pl
    #   for each pl part, do the reshape into [X; 5]
    #   then stack (cat) those reshaped parts (so pl stay together)
    # for csi_src, pick out the pl 4 block from csi_tgt, repeat it 10 times, done.
    csi_tgt = torch.cat([
        torch.cat(part.split(5, dim=1), dim=0)  # splitting and concatenating RB (dim 0 to 1)
        for part in csi_bs.split(11_000, dim=0) # splitting PL
    ], dim=0).long() # concatenating (dim 0 to 0)
    assert csi_tgt.shape == (n, 5), csi_tgt.shape

    pl_src = 4
    csi_src = csi_tgt[(pl_src-1)*1_100_000: pl_src*1_100_000].repeat(10, 1)
    assert csi_src.shape == (n, 5), csi_src.shape  
    
    # 100 RB (each 11_000 UE long) x 10 PL 
    rb = torch.arange(0, 100, 1).unsqueeze(1).repeat_interleave(11_000, dim=0).repeat(10, 1).long()
    assert rb.shape == (n, 1), rb.shape

    # 10 PL (each 100 RB * 11_000 UE long)
    pl = torch.arange(1, 10+1, 1).unsqueeze(1).repeat_interleave(1_100_000, dim=0).long()
    assert pl.shape == (n, 1), pl.shape

    bs = torch.tensor(pd.read_csv(path+"geo_bs.csv").to_numpy())
    assert bs.shape == (5, 3), bs.shape
    bs = bs[bs_number-1, :].repeat(n, 1).float()
    assert bs.shape == (n, 3), bs.shape

    ue = torch.tensor(pd.read_csv(path+"geo_ue.csv").to_numpy())
    assert ue.shape == (11_000, 3), ue.shape
    ue = ue.repeat(100*10, 1).float()
    assert ue.shape == (n, 3), ue.shape

    # print("csi_tgt", csi_tgt.shape)
    # print("csi_src", csi_src.shape)
    # print("rb", rb.shape)
    # print("rb", rb.shape)
    # print("bs", bs.shape)
    # print("ue", ue.shape)

    return csi_src, csi_tgt, pl, rb, bs, ue


def to_dataloaders(
        csi_src: torch.Tensor,
        csi_tgt: torch.Tensor,
        pl : torch.Tensor,
        rb : torch.Tensor,
        bs : torch.Tensor,
        ue : torch.Tensor,
        batch_size : int,
        val_ratio : float,
        size : int = None,
    ) -> DataLoader:
    """
    Combine tensors to a dataset and wrap with a dataloader. 

    dataset : csi_src, csi_tgt, conditions
    conditions : pl, rb, bs, ue

    Get a subset of the data using the size parameter. How many samples to include.
    """
    n = csi_src.size(0)
    assert csi_tgt.size(0) == n, csi_tgt.shape
    assert pl.size(0) == rb.size(0) == bs.size(0) == ue.size(0) == n, (pl.shape, rb.shape, bs.shape, ue.shape, n)
    assert size < n if size is not None else True

    index = torch.randperm(n)  # sample from all indicies

    n = size if size is not None else n  # adjust final size
    split = int((1-val_ratio) * n)
    train_index, val_index = index[:split], index[split:n]

    assert train_index.size(0) == split, train_index.shape
    assert val_index.size(0) == n-split, val_index.shape

    dataset = TensorDataset(csi_src, csi_tgt, pl, rb, bs, ue)
    train_dataset, val_dataset = Subset(dataset, train_index), Subset(dataset, val_index)

    print(len(train_dataset), len(val_dataset))

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    val_dataloader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    return train_dataloader, val_dataloader, train_index, val_index



# ============================ Post Training =============================== #

# ...

import torch

def partition_pl_rb(
        split: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # split : shape [PL*UE*RB, F], 22 features, ipl = 10, irb = 11
    gid = 100 * (split[:, 10].long() - 1) + split[:, 11].long()

    order = gid.argsort()
    gid    = gid[order]
    memory = split[order]

    counts  = torch.bincount(gid, minlength=1000)
    offsets = torch.cat([torch.tensor([0]), counts.cumsum(dim=0)])
    return memory, offsets, gid, order

class NearestNeighborCSI:
    def __init__(
            self,
            ):
        self.i_xy = [14, 15]
        self.i_src = torch.arange(0, 5)
        self.i_tgt = torch.arange(5, 10)
        self.trn_memory: torch.Tensor | None = None
        self.trn_offset: torch.Tensor | None = None

    def fit(self, trn: torch.Tensor) -> None:
        self.trn_memory, self.trn_offset, _, _ = partition_pl_rb(trn)

    @torch.inference_mode()
    def predict(self, tst: torch.Tensor) -> torch.Tensor:
        N = tst.size(0)
        prd = torch.full((N, 5), fill_value=torch.nan, dtype=tst.dtype)
        tst_memory, tst_offset, gid, order = partition_pl_rb(tst)
        
        for g in gid.unique_consecutive():
            # filter on pl and rb
            mem_trn = self.trn_memory[self.trn_offset[g]:self.trn_offset[g+1]]
            mem_tst =      tst_memory[     tst_offset[g]:     tst_offset[g+1]]
        
            xy_trn = mem_trn[:, self.i_xy]
            xy_tst = mem_tst[:, self.i_xy]

            # match on dx and dy
            # ||a - b||^2 = ||a||^2 - 2ab.T + ||b||^2
            aa = xy_tst.square().sum(1).unsqueeze(1)      # [tst,   1]
            bb = xy_trn.square().sum(1).unsqueeze(0)      # [  1, trn]
            ab = xy_tst @ xy_trn.T                        # [tst, trn]
            argmin = torch.argmin(aa - 2*ab + bb, dim=1)  # [tst,]

            prd[order[tst_offset[g]:tst_offset[g+1]]] = mem_trn[argmin][:, self.i_tgt]
        
        return prd

# TODO try incorporating CSI in matching features (correctly scaled)

# train = store training data as memory
# predict = filter samples based on pl and rb, then match on (x,y)

# pl : 10 (0)
# rb : 11 (1)
# dx, dy  : [14, 15] (4, 5)
# csi_src : [0: 5]
# csi_tgt : [5:10]

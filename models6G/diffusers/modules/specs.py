import torch
import torch.nn as nn

class CSIFieldSpec:
    def __init__(
            self,
            cardinality : int,
            embed_dim : int,
            ):
        self.cardinality = cardinality
        self.embed_dim = embed_dim

class CSISpec:
    def __init__(
            self,
            embed_dims : list[int] = [8,16,16,16,8],
    ):
        self.ri     = CSIFieldSpec(cardinality=4,  embed_dim=embed_dims[0])
        self.cqi1   = CSIFieldSpec(cardinality=16, embed_dim=embed_dims[1])
        self.cqi2   = CSIFieldSpec(cardinality=16, embed_dim=embed_dims[2])
        self.pmii11 = CSIFieldSpec(cardinality=24, embed_dim=embed_dims[3])
        self.pmii13 = CSIFieldSpec(cardinality=5,  embed_dim=embed_dims[4])
        self.fields = [self.ri, self.cqi1, self.cqi2, self.pmii11, self.pmii13]

    @property
    def onehot_dim(self) -> int:
        return sum(fld.cardinality for fld in self.fields)
    
    @property
    def embedding_plan(self) -> list[tuple[int, int]]:
        return [
            (4,  self.ri.embed_dim),
            (16, self.cqi1.embed_dim),
            (16, self.cqi2.embed_dim),
            (24, self.pmii11.embed_dim),
            (5,  self.pmii13.embed_dim),
        ]
    
    def split_onehot(
        cls, 
        onehot_vec : torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        ri, cqi1, cqi2, pmii11, pmii13 = torch.split(onehot_vec, [4,16,16,24,5])
        return {
            "ri": ri,
            "cqi1": cqi1,
            "cqi2": cqi2,
            "pmii11": pmii11,
            "pmii13": pmii13,
        }
    
    def concat_logits(
        cls,
        logit_vecs : dict[str, torch.Tensor],
    ) -> torch.Tensor:
        return torch.cat([
            logit_vecs["ri"],
            logit_vecs["cqi1"],
            logit_vecs["cqi2"],
            logit_vecs["pmii11"],
            logit_vecs["pmii13"],
        ])


# class ConditionsSpec:
#     def __init__(self):
#         self.rb_cardinality = 100
#         self.power_lvls = 10
#         self.power_src = 4
#         self.bs_geolocation = None
#         self.ue_geolocation = None
    
#     def euclidean_distance(
#             self, 
#             geo1: torch.Tensor, 
#             geo2: torch.Tensor,
#         ) -> torch.Tensor:
#         return (geo2 - geo1).square().sqrt()

#     def power_delta(
#             self,
#             power_tgt: torch.Tensor,
#         ) -> torch.Tensor:
#         return power_tgt - self.power_src
    

# class DiffusionConfig:
#     def __init__(
#             self,
#             latent_dim : int,
#             hidden_dim : int,
#             condition_dim : int,
#             time_dim : int,
#             T : int = 200,
#             seed = 2,
#             dtype = torch.float32,
#     ):
#         self.latent_dim = latent_dim
#         self.hidden_dim = hidden_dim
#         self.time_dim = time_dim
#         self.condition_dim = condition_dim
#         self.T = T
#         self.seed = seed
#         self.dtype = dtype
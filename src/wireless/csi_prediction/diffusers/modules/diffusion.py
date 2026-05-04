import torch
import torch.nn as nn

# Idea behind model
# p( x0 | c ), where c are the conditions
# c = { CSI_4W, BS_geo, UE_geo, RB_idx, PL_tgt }
# x0 = { RI, CQI1, CQI2, PMIi11, PMIi13 }
# each field is categorical with vocab V = [4, 16, 16, 24, 5]

# The model learns how to undo categorical corruption of x0 at random
# timesteps t, conditioned on c. 

# At inferense you start from fully corrupted labels (random) and iteratively
# or in one jump, recover the clean labels (logits), then argmax per field
# for deterministic prediction. 

# data in : x0 = [ ri_4, cqi1_4, cqi2_4, pmii11_4, pmii13_4 ]
# data out: .. = [ ri_x, cqi1_x, cqi2_x, pmii11_x, pmii13_x ]

class ConditionEncoder(nn.Module):
    def __init__(
            self,
            condition_dim : int,
            csi_embed_dims : list[int] = [8,16,16,16,8],
            # dropout : float = 0.0,  # NOTE add later on
            ):
        super().__init__()
        self.condition_dim = condition_dim
        # self.dropout = dropout
        embed_dim = sum(csi_embed_dims)
        self.embed_dim = embed_dim

        self.ri_embedding = nn.Embedding( 4,  8)  # rank indicator
        self.c1_embedding = nn.Embedding(16, 16)  # channel quality indicator 1
        self.c2_embedding = nn.Embedding(16, 16)  # channel quality indicator 2
        self.p1_embedding = nn.Embedding(24, 16)  # precoding matrix indicator i11
        self.p2_embedding = nn.Embedding( 5,  8)  # precoding matrix indicator i13

        self.pld_embedding = nn.Embedding( 19, embed_dim)  # power level delta
        self.pl_embedding  = nn.Embedding( 10, embed_dim)  # power level
        self.rb_embedding  = nn.Embedding(100, embed_dim)  # resource block

        self.csi_linear = nn.Linear(embed_dim, embed_dim)
        self.pld_linear = nn.Linear(embed_dim, embed_dim)
        self.pl_linear  = nn.Linear(embed_dim, embed_dim)
        self.rb_linear  = nn.Linear(embed_dim, embed_dim)
        self.gl_linear  = nn.Linear(6, embed_dim)

        self.silu = nn.SiLU()
        self.norm = nn.LayerNorm(5*embed_dim)
        self.condition_linear = nn.Linear(5*embed_dim, condition_dim)

    def forward(
            self,
            csi_src : torch.Tensor,
            pl_tgt : torch.Tensor,
            rb_idx : torch.Tensor,
            bs_geo : torch.Tensor,
            ue_geo : torch.Tensor,
        ) -> torch.Tensor:
        batch_size = csi_src.size(0)
        assert csi_src.ndim == 2, csi_src.ndim
        assert pl_tgt.ndim == rb_idx.ndim == bs_geo.ndim == ue_geo.ndim == 2
        assert pl_tgt.size(0) == rb_idx.size(0) == batch_size, (pl_tgt.shape, rb_idx.shape)
        assert bs_geo.size(0) == ue_geo.size(0) == batch_size, (bs_geo.shape, ue_geo.shape)
        assert pl_tgt.size(1) == rb_idx.size(1) == 1, (pl_tgt.shape, rb_idx.shape)
        assert bs_geo.size(1) == ue_geo.size(1) == 3, (bs_geo.shape, ue_geo.shape)

        ri, cqi1, cqi2, pmi1, pmi2 = csi_src.split([1,1,1,1,1], dim=1)  # 5 * [B, 1]

        assert ((0 <= ri) & (ri <= 3)).all(), (ri.min(), ri.max())
        assert ((0 <= cqi1) & (cqi1 <= 15)).all(), (cqi1.min(), cqi1.max())
        assert ((0 <= cqi2) & (cqi2 <= 15)).all(), (cqi2.min(), cqi2.max())
        assert ((0 <= pmi1) & (pmi1 <= 23)).all(), (pmi1.min(), pmi1.max())
        assert ((0 <= pmi2) & (pmi2 <= 4)).all(), (pmi2.min(), pmi2.max())
        assert ((1 <= pl_tgt) & (pl_tgt <= 10)).all(), (pl_tgt.min(), pl_tgt.max())
        assert ((0 <= rb_idx) & (rb_idx <= 99)).all(), (rb_idx.min(), rb_idx.max())

        ri = self.ri_embedding(ri.squeeze(1).long())
        cqi1 = self.c1_embedding(cqi1.squeeze(1).long())
        cqi2 = self.c2_embedding(cqi2.squeeze(1).long())
        pmi1 = self.p1_embedding(pmi1.squeeze(1).long())
        pmi2 = self.p2_embedding(pmi2.squeeze(1).long())

        csi: torch.Tensor = torch.cat([ri, cqi1, cqi2, pmi1, pmi2], dim=1)
        pld: torch.Tensor = self.pld_embedding((pl_tgt - 4).squeeze(1).long() + 9)  # shift to 0..18 from -9..9
        pl:  torch.Tensor = self.pl_embedding(pl_tgt.squeeze(1).long() - 1)  # shift to 0..9 from 1..10
        rb:  torch.Tensor = self.rb_embedding(rb_idx.squeeze(1).long())
        gl:  torch.Tensor = torch.cat([bs_geo, ue_geo], dim=1)

        assert csi.size(1) == self.embed_dim, csi.shape
        assert pld.size(1) == self.embed_dim, pld.shape
        assert pl.size(1) == self.embed_dim, pl.shape
        assert rb.size(1) == self.embed_dim, rb.shape
        assert gl.size(1) == 6, gl.shape

        csi_emb = self.csi_linear(csi)
        pld_emb = self.pld_linear(pld)
        pl_emb  = self.pl_linear(pl)
        rb_emb  = self.rb_linear(rb)
        gl_emb  = self.gl_linear(gl)

        condition: torch.Tensor = torch.cat([csi_emb, pld_emb, pl_emb, rb_emb, gl_emb], dim=1)
        condition = self.silu(condition)
        condition = self.norm(condition)
        assert condition.size(1) == 5*self.embed_dim, condition.shape
        condition_emb: torch.Tensor = self.condition_linear(condition)
        
        return condition_emb
    

class TimestepEmbedding(nn.Module):
    def __init__(
            self,
            T : int,
            time_dim : int,
            ):
        super().__init__()
        self.T = T
        self.time_dim = time_dim
        self.time_embedding = nn.Embedding(T, time_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        assert timesteps.ndim == 1, timesteps.ndim
        assert timesteps.dtype == torch.long, timesteps.dtype
        assert ((0 <= timesteps) & (timesteps <= self.T)).all(), (timesteps.min(), timesteps.max())
        return self.time_embedding(timesteps)


class CategoricalScheduler(nn.Module):
    betas  : torch.Tensor
    alphas : torch.Tensor

    def __init__(
            self,
            T : int,
            beta_range : list[float] = [0.05, 0.20],
            vocabulary : list[int] = [4,16,16,24,5],
            dtype : torch.dtype = torch.float32,
            ):
        super().__init__()
        self.T = T
        self.vocabulary = vocabulary
        self.dtype = dtype

        betas = torch.linspace(beta_range[0], beta_range[1], T, dtype=dtype)
        alphas = torch.cumprod((1 - betas), dim=0)
    
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)

    def rand_t(self, batch_size: int) -> torch.Tensor:
        device = self.alphas.device
        return torch.randint(0, self.T, size=(batch_size,), dtype=torch.long, device=device)
    
    def init_corrupted(self, batch_size: int) -> torch.Tensor:
        device = self.alphas.device
        return torch.zeros((batch_size, 5), dtype=self.dtype, device=device)
    
    def csi_randint(self, batch_size: int) -> torch.Tensor:
        device = self.alphas.device
        return torch.cat([
            torch.randint(0, self.vocabulary[0], size=(batch_size,1), dtype=torch.long, device=device),
            torch.randint(0, self.vocabulary[1], size=(batch_size,1), dtype=torch.long, device=device),
            torch.randint(0, self.vocabulary[2], size=(batch_size,1), dtype=torch.long, device=device),
            torch.randint(0, self.vocabulary[3], size=(batch_size,1), dtype=torch.long, device=device),
            torch.randint(0, self.vocabulary[4], size=(batch_size,1), dtype=torch.long, device=device),
        ], dim=1)
    
    def q_sample(self, csi: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        assert csi.size(1) == 5, csi.shape
        assert timesteps.dtype == csi.dtype == torch.long, (timesteps.dtype, csi.dtype)
        assert timesteps.size(0) == csi.size(0), (timesteps.shape, csi.shape)

        batch_size = csi.size(0)
        alpha_t = self.alphas[timesteps].unsqueeze(1)
        u = torch.rand(csi.shape, dtype=self.dtype, device=csi.device)
        u_token = self.csi_randint(batch_size)

        csi_t = csi.clone()
        csi_t = torch.where(u < alpha_t, csi_t, u_token)
        assert csi_t.shape == csi.shape, csi_t.shape
        return csi_t
    

class CategoricalDenoiser(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            condition_dim : int,
            time_dim : int,
            hidden_dim : int,
            num_blocks : int = 3,
            vocabulary : list[int] = [4,16,16,24,5],
            ):
        super().__init__()
        assert len(vocabulary) == 5, vocabulary

        self.embed_dim = embed_dim
        self.condition_dim = condition_dim
        self.time_dim = time_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.vocabulary = vocabulary

        self.field_embeddings = nn.ModuleList([nn.Embedding(v, embed_dim) for v in vocabulary])

        in_dim = 5 * embed_dim + time_dim + condition_dim
        self.to_hidden = nn.Linear(in_dim, hidden_dim)
        self.silu = nn.SiLU()
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU()
        ) for _ in range(num_blocks)])

        self.heads = nn.ModuleList([nn.Linear(hidden_dim, v) for v in vocabulary])

    def forward(self, csi: torch.Tensor, timesteps_emb: torch.Tensor, condition_emb: torch.Tensor):
        batch_size = csi.size(0)
        assert csi.ndim == 2, csi.ndim
        assert csi.dtype == torch.long
        assert timesteps_emb.ndim == 2, timesteps_emb.ndim
        assert condition_emb.ndim == 2, condition_emb.ndim
        assert timesteps_emb.size(0) == batch_size, timesteps_emb.shape
        assert condition_emb.size(0) == batch_size, condition_emb.shape
        assert timesteps_emb.size(1) == self.time_dim, timesteps_emb.shape
        assert condition_emb.size(1) == self.condition_dim, condition_emb.shape

        field_embs = [embed(csi[:,k]) for k, embed in enumerate(self.field_embeddings)]
        csi_emb = torch.cat(field_embs, dim=1)

        u = torch.cat([csi_emb, timesteps_emb, condition_emb], dim=1)
        h = self.silu(self.to_hidden(u))
        for block in self.blocks:
            h = h + block(h)

        logits = [head(h) for head in self.heads]
        assert len(logits) == 5, len(logits)
        return logits

    def ce_loss(self, logits: list[torch.Tensor], labels: torch.Tensor, label_smoothing: float = 0.0) -> torch.Tensor:
        assert len(logits) == 5, len(logits)
        assert labels.dtype == torch.long, labels.dtype
        assert labels.ndim == 2, labels.ndim
        assert labels.size(1) == 5, labels.shape
        
        # tot = sum(self.vocabulary)
        # weights = [v/tot for v in self.vocabulary]
        losses = [
            nn.functional.cross_entropy(logits[k], labels[:,k], label_smoothing=label_smoothing) # * weights[k]
            for k in range(5)
        ]
        return sum(losses) / 5


class CategoricalSampler(nn.Module):
    def __init__(
            self,
            T : int,
            timestep_embedding : TimestepEmbedding,
            categorical_denoiser : CategoricalDenoiser,
            ):
        super().__init__()
        self.T = T
        self.timestep_embedding = timestep_embedding
        self.categorical_denoiser = categorical_denoiser

    @torch.no_grad()
    def sample(
            self,
            condition_emb : torch.Tensor,
            T : int = None, # Used to override, only using specified number of reversing time steps
        ) -> torch.Tensor:
            assert T > 0 if T is not None else True, T
            assert condition_emb.ndim == 2, condition_emb.ndim
            T = self.T if T is None else T
            device = condition_emb.device
            batch_size = condition_emb.size(0)
            # csi_t = torch.zeros((batch_size, 5), dtype=torch.long, device=device)
            csi_t = torch.cat([
                torch.randint(0, 4, size=(batch_size,1), dtype=torch.long, device=device),
                torch.randint(0, 16, size=(batch_size,1), dtype=torch.long, device=device),
                torch.randint(0, 16, size=(batch_size,1), dtype=torch.long, device=device),
                torch.randint(0, 24, size=(batch_size,1), dtype=torch.long, device=device),
                torch.randint(0, 5, size=(batch_size,1), dtype=torch.long, device=device),
            ], dim=1)
            countdown = torch.arange(T-1, -1, -1, dtype=torch.long, device=device)

            for t in countdown:
                tt = torch.full((batch_size,), t, dtype=torch.long, device=device)
                timesteps_emb = self.timestep_embedding(tt)
                logits = self.categorical_denoiser(csi_t, timesteps_emb, condition_emb)
                csi_t = torch.stack([torch.argmax(l, dim=1) for l in logits], dim=1)
            
            assert csi_t.ndim == 2, csi_t.ndim
            assert csi_t.size(0) == batch_size, csi_t.shape
            assert csi_t.size(1) == 5, csi_t.shape
            return csi_t

class CategoricalDiffusionModel(nn.Module):
    def __init__(
            self,
            embed_dim : int,
            T : int,
            time_dim : int,
            condition_dim : int,
            hidden_dim : int,
            beta_range : list[float, float],
            num_blocks : int,
            vocabulary : list[int],
            dtype : torch.dtype,
            ):
        super().__init__()
        self.embed_dim = embed_dim
        self.T = T
        self.time_dim = time_dim
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim

        self.condition_encoder = ConditionEncoder(condition_dim)
        self.timestep_embedding = TimestepEmbedding(T, time_dim)
        self.scheduler = CategoricalScheduler(T, beta_range, vocabulary, dtype)
        self.denoiser = CategoricalDenoiser(embed_dim, condition_dim, time_dim, hidden_dim, num_blocks, vocabulary)
        self.sampler = CategoricalSampler(T, self.timestep_embedding, self.denoiser)

    def forward(
            self,
            csi_src: torch.Tensor,
            csi_tgt: torch.Tensor,
            conditions: list[torch.Tensor],
        ) -> list[torch.Tensor]:
        batch_size = csi_src.size(0)
        assert len(conditions) == 4, len(conditions)
        pl, rb, bs, ue = conditions
        pl = pl.long()
        rb = rb.long()
        bs = bs.float()
        ue = ue.float()

        timesteps = self.scheduler.rand_t(batch_size)

        timesteps_emb = self.timestep_embedding.forward(timesteps)
        condition_emb = self.condition_encoder.forward(csi_src, pl, rb, bs, ue)
        csi_corrupted = self.scheduler.q_sample(csi_tgt, timesteps)

        logits = self.denoiser.forward(csi_corrupted, timesteps_emb, condition_emb)

        return logits





def main():
    batch_size = 4096
    T = 20
    embed_dim = 128
    time_dim = 64
    condition_dim = 64
    hidden_dim = 256

    csi_tw = torch.cat([
        torch.randint(0, 4,  size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 16, size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 16, size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 24, size=(batch_size,1), dtype=torch.long),
        torch.randint(0, 5,  size=(batch_size,1), dtype=torch.long),
    ], dim=1)
    
    pl_tgt = torch.randint(low=1, high=10+1, size=(batch_size, 1), dtype=torch.long)
    rb_idx = torch.randint(low=0, high=99+1, size=(batch_size, 1), dtype=torch.long)
    bs_geo = torch.randint(low=-200, high=200, size=(batch_size, 3), dtype=torch.float32)
    ue_geo = torch.randint(low=-200, high=200, size=(batch_size, 3), dtype=torch.float32)
    
    # test condition encoder
    condition_encoder = ConditionEncoder(condition_dim=condition_dim)
    condition_emb = condition_encoder.forward(csi_tw, pl_tgt, rb_idx, bs_geo, ue_geo)
    print(condition_emb.shape)

    # test cateogrical sheduler
    categorical_scheduler = CategoricalScheduler(T=T)
    t = categorical_scheduler.rand_t(batch_size)
    csi_t = categorical_scheduler.q_sample(csi_tw, t)
    print(t.shape, csi_t.shape)
    print(csi_tw.eq(csi_t).all().all())
    

    quit()

    # test timestep embedding
    timestep_embedding = TimestepEmbedding(T=T, time_dim=time_dim)
    t_emb = timestep_embedding.forward(t)
    print(t_emb.shape)
    
    # test cateogrical denoiser
    categorical_denoiser = CategoricalDenoiser(
        embed_dim=embed_dim,
        condition_dim=condition_dim,
        time_dim=time_dim,
        hidden_dim=hidden_dim,
    )
    logits = categorical_denoiser.forward(csi_tw, t_emb, condition_emb)
    print(len(logits))
    print(logits[0].shape)
    print(logits[1].shape)
    print(logits[2].shape)
    print(logits[3].shape)
    print(logits[4].shape)
    loss = categorical_denoiser.ce_loss(logits=logits, labels=csi_tw)
    print(loss.item())

    # test categorical sampler
    categorical_sampler = CategoricalSampler(T, timestep_embedding, categorical_denoiser)
    logits = categorical_sampler.sample(condition_emb)
    print(len(logits))

if __name__=="__main__":
    main()

import torch
import torch.nn as nn
import math

# refer to https://github.com/lucidrains/denoising-diffusion-pytorch (lufidrains)

# d3pm model in pytorch : https://github.com/Ocelottamer/minimal_d3pm/blob/main/d3pm_runner.py 


# Lets go though them one by one. Lets start with the CSIEncoder. Tell me the status (scrap, refactor or keep). And then we can move on to the code. 

# Predict CSI residuals (in latent space? why not normal CSI residuals?)
# Use FiLM (Feature-wise Linear Modulation) for conditions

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


class CSIEncoder(nn.Module):
    def __init__(
            self,
            spec : CSISpec,
            latent_dim : int,
            ):
        super().__init__()
        self.spec = spec
        self.latent_dim = latent_dim
        self.embedding_ri     = nn.Embedding(spec.ri.cardinality,     spec.ri.embed_dim)
        self.embedding_cqi1   = nn.Embedding(spec.cqi1.cardinality,   spec.cqi1.embed_dim)
        self.embedding_cqi2   = nn.Embedding(spec.cqi2.cardinality,   spec.cqi2.embed_dim)
        self.embedding_pmii11 = nn.Embedding(spec.pmii11.cardinality, spec.pmii11.embed_dim)
        self.embedding_pmii13 = nn.Embedding(spec.pmii13.cardinality, spec.pmii13.embed_dim)

    def forward(self, csi: torch.Tensor) -> torch.Tensor:
        assert csi.size(1) == 5, csi.shape
        ri, cqi1, cqi2, pmii11, pmii13 = torch.split(csi, [1,1,1,1,1], dim=1)
        ri_emb     = self.embedding_ri(ri.squeeze(1).long())          # [B, 8]
        cqi1_emb   = self.embedding_cqi1(cqi1.squeeze(1).long())      # [B, 16]
        cqi2_emb   = self.embedding_cqi2(cqi2.squeeze(1).long())      # [B, 16]
        pmii11_emb = self.embedding_pmii11(pmii11.squeeze(1).long())  # [B, 16]
        pmii13_emb = self.embedding_pmii13(pmii13.squeeze(1).long())  # [B, 8]
        latent = torch.cat([ri_emb, cqi1_emb, cqi2_emb, pmii11_emb, pmii13_emb], dim=1)
        assert latent.size(1) == self.latent_dim, latent.shape
        return latent

class CSIDecoder(nn.Module):
    def __init__(
            self,
            spec: CSISpec,
            latent_dim : int,
            ):
        super().__init__()
        self.spec = spec
        self.latent_dim = latent_dim
        self.projection_ri     = nn.Sequential(nn.Linear(latent_dim, latent_dim//4), nn.SiLU(), nn.Linear(latent_dim//4, spec.ri.cardinality))
        self.projection_cqi1   = nn.Sequential(nn.Linear(latent_dim, latent_dim//4), nn.SiLU(), nn.Linear(latent_dim//4, spec.cqi1.cardinality))
        self.projection_cqi2   = nn.Sequential(nn.Linear(latent_dim, latent_dim//4), nn.SiLU(), nn.Linear(latent_dim//4, spec.cqi2.cardinality))
        self.projection_pmii11 = nn.Sequential(nn.Linear(latent_dim, latent_dim//4), nn.SiLU(), nn.Linear(latent_dim//4, spec.pmii11.cardinality))
        self.projection_pmii13 = nn.Sequential(nn.Linear(latent_dim, latent_dim//4), nn.SiLU(), nn.Linear(latent_dim//4, spec.pmii13.cardinality))
    
    def forward(self, latent: torch.Tensor) -> tuple[torch.Tensor]:
        assert latent.size(1) == self.latent_dim, latent.shape
        logits_ri = self.projection_ri(latent)
        logits_cqi1 = self.projection_cqi1(latent)
        logits_cqi2 = self.projection_cqi2(latent)
        logits_pmii11 = self.projection_pmii11(latent)
        logits_pmii13 = self.projection_pmii13(latent)
        return (logits_ri, logits_cqi1, logits_cqi2, logits_pmii11, logits_pmii13)


class ConditionEncoder(nn.Module):
    def __init__(
            self,
            latent_dim: int,
            condition_dim: int,
            ):
        super().__init__()
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim

        # Embedding layers
        self.embedding_resource_block_index = nn.Embedding(100, 16)  # Categorical 0..99
        self.embedding_power_lvl = nn.Embedding(10, 16)  # Categorical 1..10
        self.embedding_power_lvl_delta = nn.Embedding(19, 16)  # Categorical -9..9
        self.embedding_power_lvl_delta_abs = nn.Embedding(10, 16)  # Categorical 0..9

        # Proejction layers
        self.projection_latent = nn.Linear(latent_dim, condition_dim)
        self.projection_geolocation = nn.Linear(10, condition_dim)  # bs 3, ue 3, delta 3, dist 1
        self.projection_resource_block_index = nn.Linear(16, condition_dim)   # rb 16
        self.projection_power_lvl = nn.Linear(64, condition_dim)  # src 16, tgt 16, delta 16, abs 16
    
    def forward(
            self,
            latent: torch.Tensor,
            bs_geo: torch.Tensor,
            ue_geo: torch.Tensor,
            rb_idx: torch.Tensor,
            pl_tgt: torch.Tensor,
        ) -> torch.Tensor:
            batch_size = latent.size(0)
            assert latent.size(1) == self.latent_dim, latent.shape
            assert bs_geo.size(1) == 3 and ue_geo.size(1) == 3, (bs_geo.shape, ue_geo.shape)
            assert torch.all((0 <= rb_idx) & (rb_idx <= 99)), (rb_idx.min(), rb_idx.max())
            assert torch.all((1 <= pl_tgt) & (pl_tgt <= 10)), (pl_tgt.min(), rb_idx.max())
            
            geo_delta = ue_geo - bs_geo  # [B, 3]
            euclid_dist = geo_delta.square().sum(dim=1).sqrt().unsqueeze(1)  # [B, 1]
            pl_src = torch.full((batch_size, 1), 4)
            pl_delta = pl_tgt - pl_src  # [B, 1]
            pl_delta_abs = pl_delta.abs()

            rb_idx:       torch.Tensor =  self.embedding_resource_block_index(rb_idx.squeeze(1).long())        # 0..99 ok!
            pl_src:       torch.Tensor =  self.embedding_power_lvl(pl_src.squeeze(1).long() - 1)              # shift 1..10 to 0..9
            pl_tgt:       torch.Tensor =  self.embedding_power_lvl(pl_tgt.squeeze(1).long() - 1)              # shift 1..10 to 0..9
            pl_delta:     torch.Tensor =  self.embedding_power_lvl_delta(pl_delta.squeeze(1).long() + 9)      # shift -9..9 to 0..18
            pl_delta_abs: torch.Tensor =  self.embedding_power_lvl_delta_abs(pl_delta_abs.squeeze(1).long())  # 0..9 ok!

            latent_emb:      torch.Tensor = self.projection_latent(latent)
            geolocation_emb: torch.Tensor = self.projection_geolocation(torch.cat([bs_geo, ue_geo, geo_delta, euclid_dist], dim=1))
            rb_emb:          torch.Tensor = self.projection_resource_block_index(rb_idx)
            pl_emb:          torch.Tensor = self.projection_power_lvl(torch.cat([pl_src, pl_tgt, pl_delta, pl_delta_abs], dim=1))
            condition = latent_emb + geolocation_emb + rb_emb + pl_emb
            
            assert condition.shape == (batch_size, self.condition_dim), condition.shape
            return condition


class NoiseScheduler(nn.Module):
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor

    # DDPM
    posterior_mean_coef1: torch.Tensor
    posterior_mean_coef2: torch.Tensor
    posterior_variance: torch.Tensor
    posterior_log_variance: torch.Tensor

    def __init__(
            self,
            T : int,
            dtype : torch.dtype = torch.float32
    ):
        super().__init__()
        self.T = T
        # for numerical stability
        eps = 1e-8
        s = 0.008  # Dampening constant

        # cosine scheduler, see (Nichol & Dhariwal, 2021)
        # f(t) = cos^2( (t/T + s)/(1 + s) * pi/2 )
        # alpha_t = f(t)/f(0) for t = 0..T-1
        f = lambda t: torch.cos( (t/T+s)/(1+s) * torch.pi/2 ).square()
        f0 = f(torch.zeros(1))
        ft = f(torch.arange(T))
        
        alphas_cumprod = ft/f0
        alphas_cumprod_prev = torch.cat([torch.ones(1), alphas_cumprod[:-1]])
        betas:  torch.Tensor = 1 - alphas_cumprod/alphas_cumprod_prev
        betas = betas.clip(min=eps, max=1-eps)
        alphas: torch.Tensor = 1 - betas

        # SNR_t: ac_t/(1 - ac_t)
        sqrt_alphas_cumprod = alphas_cumprod.sqrt()                  # percentage signal: sqrt(ac_t)
        sqrt_one_minus_alphas_cumprod = (1 - alphas_cumprod).sqrt()  # percentage noise: sqrt(1 - ac_t)

        # coeffs for noising process
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod.to(dtype))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod.to(dtype))

        # DDPM
        # mu(xt, x0) = (1 - ac_tm1)*B/(1 - ac_t) * x0 + sqrt(a_t)(1 - ac_tm1)/(1 - ac_t) * xt
        posterior_variance = (1 - alphas_cumprod_prev) * betas / (1 - alphas_cumprod)  # B_var = (1 - ac_tm1) / (1 - ac_t) * B
        posterior_mean_coef1 = alphas_cumprod_prev.sqrt() * betas / (1 - alphas_cumprod)
        posterior_mean_coef2 = alphas.sqrt() * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)
        posterior_log_variance = posterior_variance.clip(min=eps).log()

        # Posterior params for DDPM denoising process
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1.to(dtype))
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2.to(dtype))
        self.register_buffer("posterior_variance", posterior_variance.to(dtype))
        self.register_buffer("posterior_log_variance", posterior_log_variance.to(dtype))

    def rand_t(self, batch_size: int) -> torch.Tensor:
        device = self.sqrt_alphas_cumprod.device
        return torch.randint(0, self.T, size=(batch_size,), device=device)
    
    def coeffs(self, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # sqrt(snr coeffs)
        assert timesteps.ndim == 1, timesteps.ndim
        assert ((0 <= timesteps) & (timesteps < self.T)).all(), (timesteps.min(), timesteps.max())
        signal_rate = self.sqrt_alphas_cumprod[timesteps]
        noise_rate  = self.sqrt_one_minus_alphas_cumprod[timesteps]
        return signal_rate, noise_rate
    
    def ddpm_posterior_params(self, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert timesteps.ndim == 1, timesteps.ndim
        assert ((0 <= timesteps) & (timesteps < self.T)).all(), (timesteps.min(), timesteps.max())
        coef1 = self.posterior_mean_coef1[timesteps]
        coef2 = self.posterior_mean_coef2[timesteps]
        log_var = self.posterior_log_variance[timesteps]
        return coef1, coef2, log_var
    
    def add_noise(
            self,
            latent: torch.Tensor,
            timesteps: torch.Tensor,
            noise: torch.Tensor = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
        assert latent.ndim == 2, latent.ndim
        assert timesteps.ndim == 1, timesteps.ndim
        assert timesteps.size(0) == latent.size(0), timesteps.shape
        assert ((0 <= timesteps) & (timesteps < self.T)).all(), (timesteps.min(), timesteps.max())

        timesteps = timesteps.long()
        noise = torch.randn_like(latent) if noise is None else noise
        
        signal_weight, noise_weight = self.coeffs(timesteps)
        signal_weight, noise_weight = signal_weight.unsqueeze(1), noise_weight.unsqueeze(1)
        residual_noised = signal_weight * latent + noise_weight * noise
        return residual_noised, noise

class SinusoidalPositionalEncoding(nn.Module):
    table: torch.Tensor

    def __init__(
            self,
            timestep_dim : int,
            T : int,
            dtype : torch.dtype = torch.float32,
            ):
        super().__init__()
        # Sinusodal encoding table
        self.T = T
        position = torch.arange(T, dtype=dtype).unsqueeze(1)
        scale_factor = torch.exp(-math.log(10_000) * 2*torch.arange(0, timestep_dim, 2, dtype=dtype)/timestep_dim)
        table = torch.zeros((T, timestep_dim), dtype=dtype)
        table[:, 0::2] = torch.sin(position * scale_factor)
        table[:, 1::2] = torch.cos(position * scale_factor)
        self.register_buffer("table", table.to(dtype), persistent=False)
    
    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        assert timesteps.ndim == 1, timesteps.ndim
        assert ((0 <= timesteps) & (timesteps < self.T)).all(), (timesteps.min(), timesteps.max())

        timesteps = timesteps.long()
        return self.table[timesteps]  # [B, timestep_dim]
    
class TimestepEmbedding(nn.Module): 
    def __init__(
            self,
            timestep_dim : int,
            T : int,
            dtype : torch.dtype = torch.float32,
            ):
        super().__init__()
        assert timestep_dim % 2 == 0, timestep_dim  # Keep even
        self.T = T
        self.timestep_dim = timestep_dim
        self.embed = nn.Sequential(
            SinusoidalPositionalEncoding(timestep_dim, T, dtype),
            nn.Linear(timestep_dim, 4*timestep_dim),
            nn.SiLU(),
            nn.Linear(4*timestep_dim, timestep_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        assert timesteps.ndim == 1, timesteps.ndim
        assert ((0 <= timesteps) & (timesteps < self.T)).all(), (timesteps.min(), timesteps.max())
        timesteps_emb = self.embed(timesteps)
        return timesteps_emb

class NoisePredictor(nn.Module): 
    def __init__(
            self,
            latent_dim : int,
            timestep_dim : int,
            condition_dim : int,
            hidden_dim : int,
            num_blocks : int = 3,
            ):
        super().__init__()
        self.latent_dim = latent_dim
        self.timestep_dim = timestep_dim
        self.condition_dim = condition_dim

        self.linear_embed = nn.Linear(latent_dim, hidden_dim)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(timestep_dim+condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.linear_gamma_beta = nn.Linear(hidden_dim, 2*hidden_dim)
        self.linear_conditions = nn.Linear(hidden_dim, hidden_dim)
        self.silu = nn.SiLU()
        self.layer_norm = nn.LayerNorm(hidden_dim)

        self.mlp_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            ) for _ in range(num_blocks)
        ])
        
        self.linear_out = nn.Linear(hidden_dim, latent_dim)

    def forward(
            self,
            latent_noised : torch.Tensor,
            timesteps_emb : torch.Tensor,
            condition_emb : torch.Tensor,
    ) -> torch.Tensor:
        assert latent_noised.ndim == timesteps_emb.ndim == condition_emb.ndim == 2
        assert latent_noised.size(0) == timesteps_emb.size(0) == condition_emb.size(0)
        assert latent_noised.dtype == timesteps_emb.dtype == condition_emb.dtype
        assert latent_noised.device == timesteps_emb.device == condition_emb.device
        assert latent_noised.size(1) == self.latent_dim, latent_noised.shape
        assert timesteps_emb.size(1) == self.timestep_dim, timesteps_emb.shape
        assert condition_emb.size(1) == self.condition_dim, condition_emb.shape
        u = self.fusion_mlp(torch.cat([timesteps_emb, condition_emb], dim=-1))
        gamma_beta: torch.Tensor = self.linear_gamma_beta(u)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        h = self.silu( self.linear_embed(latent_noised) + self.linear_conditions(u) )

        for mlp in self.mlp_blocks:
            h = h + mlp(self.silu( self.layer_norm(h)*(1+gamma) + beta ))

        noise_hat = self.linear_out(h)
        return noise_hat


class DiffusionLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, noise_hat: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        assert noise.ndim == noise_hat.ndim == 2, (noise.ndim, noise_hat.ndim)
        assert noise.shape == noise_hat.shape, (noise.shape, noise_hat.shape)
        return (noise_hat - noise).square().mean()  # MSE


# Deterministic implementaiton
class DDIMSampler(nn.Module):
    def __init__(
            self,
            noise_scheduler : NoiseScheduler,
            noise_predictor : NoisePredictor,
            timestep_embedding : TimestepEmbedding
            ):
        super().__init__()
        self.noise_scheduler = noise_scheduler
        self.noise_predictor = noise_predictor
        self.timestep_embedding = timestep_embedding
        
    def _step(
            self,
            latent_noised : torch.Tensor,
            timesteps : torch.Tensor,
            noise_hat : torch.Tensor,
            ) -> torch.Tensor:
        assert noise_hat.shape == latent_noised.shape, (noise_hat.shape, latent_noised.shape)
        assert latent_noised.size(1) == self.noise_predictor.latent_dim, latent_noised.size(1)
        assert timesteps.ndim == 1, timesteps.ndim
        assert ((timesteps > 0) & (timesteps < self.noise_scheduler.T)), (timesteps.min(), timesteps.max())

        timesteps_prev = timesteps - 1
        signal_rate      = self.noise_scheduler.sqrt_alphas_cumprod[timesteps].unsqueeze(-1)
        signal_rate_prev = self.noise_scheduler.sqrt_alphas_cumprod[timesteps_prev].unsqueeze(-1)
        noise_rate       = self.noise_scheduler.sqrt_one_minus_alphas_cumprod[timesteps].unsqueeze(-1)
        noise_rate_prev  = self.noise_scheduler.sqrt_one_minus_alphas_cumprod[timesteps_prev].unsqueeze(-1)
        eps = 1e-8  # avoid division by zero error

        latent_hat = (latent_noised - noise_rate * noise_hat) / (signal_rate + eps) 
        latent_hat_prev  = signal_rate_prev * latent_hat + noise_rate_prev * noise_hat
        return latent_hat_prev
    
    @torch.no_grad()
    def sample(
            self,
            latent_noised : torch.Tensor,
            conditions : torch.Tensor,
            T : int,
            ) -> torch.Tensor:
        assert latent_noised.ndim == conditions.ndim == 2
        assert conditions.size(1) == self.noise_predictor.condition_dim, conditions.shape

        batch_size = latent_noised.size(0)
        time_steps = torch.arange(T-1, 0, -1)

        for t in time_steps:
            timesteps = torch.full((batch_size,), t, dtype=torch.long)
            timesteps_emb = self.timestep_embedding(timesteps)
            noise_hat = self.noise_predictor(latent_noised, timesteps_emb, conditions)
            latent_noised = self._step(latent_noised, timesteps, noise_hat)
        
        latent_hat = latent_noised  # denoised
        return latent_hat


class ResidualDiffusionModel(nn.Module):
    def __init__(
            self,
            csi_spec : CSISpec,
            latent_dim : int,
            condition_dim : int,
            T : int,
            timestep_dim : int,
            hidden_dim : int,
            num_blocks : int,
            dtype : torch.dtype = torch.float32
        ):
        super().__init__()
        self.csi_spec = csi_spec

        # Preprocessing
        self.csi_encoder = CSIEncoder(csi_spec, latent_dim)
        self.csi_decoder = CSIDecoder(csi_spec, latent_dim)
        self.timestep_embedding = TimestepEmbedding(timestep_dim, T, dtype)
        self.condition_encoder = ConditionEncoder(latent_dim, condition_dim)

        # Training
        self.noise_scheduler = NoiseScheduler(T, dtype)
        self.noise_predictor = NoisePredictor(latent_dim, timestep_dim, condition_dim, hidden_dim, num_blocks)
        self.diffusion_loss = DiffusionLoss()
        
        # Inference
        self.ddim_sampler = DDIMSampler(self.noise_scheduler, self.noise_predictor, self.timestep_embedding)
        
    # def training_step(
    #         self, 
    #         csi : torch.Tensor,
    #         bs_geo: torch.Tensor,
    #         ue_geo: torch.Tensor,
    #         rb_i: torch.Tensor,
    #         p_tgt: torch.Tensor,
    #     ) -> torch.Tensor:
    #     batch_size = csi.shape[0]

    #     z_0 = self.csi_encoder(csi)
    #     timesteps_t = self.noise_scheduler.rand_t(batch_size)
    #     z_t, noise = self.noise_scheduler.add_noise(z_0, timesteps_t)

    #     conditions_emb = self.condition_encoder(z_0, bs_geo, ue_geo, rb_i, p_tgt)
    #     timesteps_t_emb = self.timestep_embedding(timesteps_t)
        
    #     noise_hat = self.noise_predictor(z_t, timesteps_t_emb, conditions_emb)
    #     loss = self.diffusion_loss(noise_hat, noise)
    #     return loss
    
    # def sample(self, batch_size, )

def main():
    pass
    # batch_size = 32
    # spec = CSISpec()
    # conf = DiffuserConfig(
    #     latent_dim=spec.latent_dim,
    #     hidden_dim=128,
    #     cond_dim=256,
    #     timestep_dim=64,
    #     time_steps=200,
    #     seed=2
    # )

    # # test csi encoder
    # t = torch.ones(batch_size, 5)  # [32, 5]
    # enc_csi = CSIEncoder(spec)
    # latent: torch.Tensor = enc_csi(t)
    # print(latent.shape, latent.dtype)

    # # test csi decoder
    # l = torch.ones(batch_size, spec.latent_dim)
    # dec_csi = CSIDecoder(spec)
    # ri, cqi1, cqi2, pmii11, pmii13 = dec_csi(l)
    # print(ri.shape, ri.dtype)
    # print(cqi1.shape, cqi1.dtype)
    # print(cqi2.shape, cqi2.dtype)
    # print(pmii11.shape, pmii11.dtype)
    # print(pmii13.shape, pmii13.dtype)

    # # test condition encoder
    # l = torch.ones(batch_size, spec.latent_dim)
    # enc_cond = ConditionEncoder(spec.latent_dim, conf.cond_dim)
    # bs = torch.rand((batch_size, 3))*100
    # ue = torch.rand((batch_size, 3))*100
    # rb = torch.ones((batch_size))
    # ps = torch.ones((batch_size))*4
    # pt = torch.ones((batch_size))
    # cond_emb = enc_cond.forward(l, bs, ue, rb, ps, pt)
    # print(cond_emb, cond_emb.dtype)


    
    




if __name__=="__main__":
    main()
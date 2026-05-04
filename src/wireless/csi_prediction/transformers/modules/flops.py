
B = 1  # not used for FLOP counts
L = 100  # num tokens
H = 4  # num attn heads
field_dims = [4,16,16,24,5]


def linear_flops(l, i, o):
    # for fully connected layer with I inputs and O outputs
    # for each output O there are (I+(I-1)+1) FLOPs (+1 for bias addition)
    # I->O : O * 2I = 2OI FLOPs
    return l * 2*o*i

def matmul_flops(m, n, p):
    # vector of length n
    # n * n : n + (n-1) = 2n-1
    #  : n multiplications
    #  : n-1 additions

    # matricies of shapes m,n and n,p
    # mxn * nxp : m * (2n-1) * p = 2mnp - mp FLOPs
    #  : for m rows, do p column vector dot products (2n-1)
    assert m>0 and n>0 and p>0, (m,n,p)
    return 2*m*n*p - m*p

def rope_flops(l, d):
    # x' = x * cos - y * sin
    # y' = x * sin + y * cos
    # 6 FLOPs per pair of inputs
    # /2 for pairs
    # [L,D] : 6*L*D/2 = 3*L*D
    return 3*l*d

def gelu_flops(l, d):
    # Approximated to 6 FLOPs per scalar value
    # L*D scalars
    return 6*l*d

def silu_flops(l, d):
    # Approximated to 8 FLOPs per scalar value
    # L*D scalars
    return 8*l*d

def softmax_flops(l, d):
    # Approximated to 7 FLOPs per scalar value
    return l * 7*d

def mhsa_flops(l, d, h):
    flops = 0
    flops += linear_flops(l, d, 3*d)
    flops += 2*rope_flops(l, d) # for q and k
    flops += h*matmul_flops(l, d//h, l)  # q @ k.T
    flops += h*elementwise_flops(l, l)  # scaling scores
    flops += h*softmax_flops(l, l)  # softmax over scores
    flops += h*matmul_flops(l, l, d//h)  # scores @ v
    flops += linear_flops(l, d, d)
    return flops

def layernorm_flops(l, d):
    # Mean, variance, addition etc over embedding dimension
    # Approximated to 7 times embedding dim operations per sample
    return l*7*d

def block_ffn_flops(l, d):
    flops = 0
    flops += linear_flops(l, d, 2*d)
    flops += gelu_flops(l, 2*d)
    flops += linear_flops(l, 2*d, d)
    return flops

def elementwise_flops(l, d):
    return l*d

def film_flops(l, d):
    # gamma beta projection of conds
    # 1. elementwise multiplication gamma
    # 2. elementwise addition beta
    flops = 0
    flops += linear_flops(l, d, 2*d)
    flops += 2*elementwise_flops(l, d)
    return flops

def block_flops(l, d, h):
    flops = 0
    flops += mhsa_flops(l, d, h)
    flops += block_ffn_flops(l, d)
    flops += 2*layernorm_flops(l, d) # norm before FiLM
    flops += 2*film_flops(l, d)
    flops += 2*elementwise_flops(l, d) # residual connections (add+norm)
    return flops

def te_ffn_flops(l, d):
    flops = 0
    flops += linear_flops(l, d, d)
    flops += gelu_flops(l, d)
    flops += linear_flops(l, d, d//2)
    flops += gelu_flops(l, d//2)
    return flops

def out_head_flops(l, d):
    flops = 0
    flops += 5*linear_flops(l, d//2, d//4)
    flops += 5*gelu_flops(l, d//4)
    flops += sum(linear_flops(l, d//4, f) for f in field_dims)
    return flops

def csi_encoder_flops(l, d):
    return linear_flops(l, sum(field_dims), d)

def cond_encoder_flops(l, d):
    flops = 0
    flops += 2*linear_flops(l, 8, 16)  # proj for embedded pl and rb
    flops += linear_flops(l, 12-2, 16)  # remaining components
    flops += silu_flops(l, d)
    flops += layernorm_flops(l, d)
    flops += linear_flops(l, 3*16, d)
    return flops

def te_flops(l, d, h, n):  # n is for the number of encoder blocks
    flops = 0
    flops += csi_encoder_flops(l, d)
    flops += cond_encoder_flops(l, d)
    flops += linear_flops(l, 2*d, d)
    flops += layernorm_flops(l, d)
    flops += n*block_flops(l, d, h)
    flops += te_ffn_flops(l, d)
    flops += out_head_flops(l, d)
    return flops

def main():
    # print("linear D->D", linear_flops(L, D, D))
    # print("linear D->2D", linear_flops(L, D, 2*D))
    # print("linear D->3D", linear_flops(L, D, 3*D))
    # print("matmul Hx: [L,D/H]*[D/H,L]", H*matmul_flops(L, D//H, L))
    # print("matmul Hx: [L,L]*[L,D/H]", H*matmul_flops(L, L, D//H))
    # print("MHSA", mhsa_flops(L, D, H))
    # print("Enc FFN", block_ffn_flops(L, D, k))
    # print("FiLM", film_flops(L, D))
    # print("Encoder Block", block_flops(L, D, H))
    
    D = 384  # embedding dimension
    print("Model (1bl) FLOPs:", te_flops(L, D, H, 1))
    print("Model (2bl) FLOPs:", te_flops(L, D, H, 2))
    print("Model (3bl) FLOPs:", te_flops(L, D, H, 3))
    print("Model (4bl) FLOPs:", te_flops(L, D, H, 4))
    print("Model (5bl) FLOPs:", te_flops(L, D, H, 5))
    print("Model (6bl) FLOPs:", te_flops(L, D, H, 6))
    
    # tflops = 1e12  # could model can perform 1 TFLOPs/s
    # NVIDIA H100 GPU delivers up to 60 TFLOPS (tera FLOPS) of 
    #  single-precision performance, resulting in estimation computation 
    #  time (i.e., the inference time of the CSI for each BS).
    tflops = 60e12
    print("Time Complexity (1bl)", te_flops(L, D, H, 1)/tflops * 1e6)
    print("Time Complexity (2bl)", te_flops(L, D, H, 2)/tflops * 1e6)
    print("Time Complexity (3bl)", te_flops(L, D, H, 3)/tflops * 1e6)
    print("Time Complexity (4bl)", te_flops(L, D, H, 4)/tflops * 1e6)
    print("Time Complexity (5bl)", te_flops(L, D, H, 5)/tflops * 1e6)
    print("Time Complexity (6bl)", te_flops(L, D, H, 6)/tflops * 1e6)

    # D = 128  # reduced embedding dim for faster rate computation
    # print("Reduced Model (Power Allocation Project):")
    # print("Model (1bl) FLOPs:", te_flops(L, D, H, 1))
    # print("Time Complexity (1bl)", te_flops(L, D, H, 1)/tflops * 1e6)

if __name__=="__main__":
    main()
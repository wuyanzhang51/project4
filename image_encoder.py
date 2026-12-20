"""Student implementation of the final project's image encoder.

Complete TODO-01 through TODO-06 using NumPy. Model parameters are supplied.
The public classes retain the final project's interface. helpers.py is provided.

Design notes
------------
All arrays are float32.  Linear layers are stored as [out, in] except for
``visual.proj`` which is already [in, out].  Every reshape/transpose below is
chosen so that token order, patch order and head order match the checkpoint.
"""
import numpy as np
from helpers import LayerNorm, GELU, attention_weights, causal_mask, unit_vector


class MultiHeadAttention:
    def __init__(self, weights, prefix, heads):
        self.qkv_weight = weights[prefix + '.in_proj_weight']  # [3D,D]
        self.qkv_bias = weights[prefix + '.in_proj_bias']      # [3D]
        self.out_weight = weights[prefix + '.out_proj.weight']  # [D,D]
        self.out_bias = weights[prefix + '.out_proj.bias']
        self.heads = heads
        self.width = self.out_bias.shape[0]
        self.head_dim = self.width // heads

    def split_heads(self, x):
        """Split the feature axis into independent attention heads.

        Input : [B,N,D]
        Output: [B,H,N,D/H]

        The D axis is split into H contiguous groups.  We first reshape so
        that the head index sits after the token index, then exchange those
        two axes.  The token order inside every head is therefore preserved.
        For the supplied image checkpoint B=?, N=50, D=768, H=12, D/H=64.
        """
        B, N, D = x.shape
        H, d = self.heads, self.head_dim
        # [B,N,H,d] -> [B,H,N,d]
        return x.reshape(B, N, H, d).transpose(0, 2, 1, 3)

    def __call__(self, x, causal=False):
        # One matrix multiplication produces Q, K and V together.
        # Stored linear weights use [out,in], hence the transpose.
        qkv = x @ self.qkv_weight.T + self.qkv_bias
        q = self.split_heads(qkv[:, :, :self.width])
        k = self.split_heads(qkv[:, :, self.width:2*self.width])
        v = self.split_heads(qkv[:, :, 2*self.width:])

        # TODO-03a: scaled dot-product attention per head.
        # q,k: [B,H,N,64]; swap only the last two axes of k, keeping B and H.
        # scores: [B,H,N,N].  np.float32 keeps the scale in the same dtype.
        scale = np.sqrt(np.float32(self.head_dim))
        scores = (q @ np.swapaxes(k, -1, -2)) / scale

        # Given for later text-encoder compatibility. Images use causal=False.
        if causal:
            scores = causal_mask(scores)
        coefficients = attention_weights(scores)  # supplied numerical helper

        # TODO-03b: each output row is a convex combination of value rows.
        # coefficients [B,H,N,N] @ v [B,H,N,64] -> context [B,H,N,64].
        # Transpose [B,H,N,d] -> [B,N,H,d] before flattening H and d, so the
        # 12 head outputs are concatenated in their original head order.
        context = coefficients @ v                          # [B,H,N,d]
        merged = context.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], self.width)

        # TODO-03c: project the joined heads back to the model width.
        # out_weight is stored [out,in], so multiply by its transpose.
        return merged @ self.out_weight.T + self.out_bias   # [B,N,D]


class TransformerBlock:
    def __init__(self, weights, prefix, heads):
        self.norm1 = LayerNorm(weights[prefix+'.ln_1.weight'], weights[prefix+'.ln_1.bias'])
        self.norm2 = LayerNorm(weights[prefix+'.ln_2.weight'], weights[prefix+'.ln_2.bias'])
        self.attention = MultiHeadAttention(weights, prefix+'.attn', heads)
        self.fc1_weight = weights[prefix+'.mlp.c_fc.weight']  # [4D,D]
        self.fc1_bias = weights[prefix+'.mlp.c_fc.bias']
        self.fc2_weight = weights[prefix+'.mlp.c_proj.weight']  # [D,4D]
        self.fc2_bias = weights[prefix+'.mlp.c_proj.bias']
        self.gelu = GELU()

    def __call__(self, x, causal=False):
        # Pre-norm block: attention is computed from normalized tokens.
        update = self.attention(self.norm1(x), causal=causal)

        # TODO-04a: the first residual path is the unmodified input stream.
        residual = x + update                               # [B,N,D]

        # TODO-04b: second Norm -> expanded MLP -> exact GELU -> project back.
        u = self.norm2(residual)                            # [B,N,D]
        hidden = self.gelu(u @ self.fc1_weight.T + self.fc1_bias)  # [B,N,4D]
        mlp_update = hidden @ self.fc2_weight.T + self.fc2_bias    # [B,N,D]
        return residual + mlp_update                        # [B,N,D]


class ImageEncoder:
    def __init__(self, weights):
        self.patch_weight = weights['visual.conv1.weight'].reshape(768, 3072)
        self.cls = weights['visual.class_embedding'].reshape(1, 1, 768)
        self.position = weights['visual.positional_embedding']  # [50,768]
        self.pre_norm = LayerNorm(weights['visual.ln_pre.weight'], weights['visual.ln_pre.bias'])
        self.blocks = [TransformerBlock(weights, 'visual.transformer.resblocks.' + str(i), 12)
                       for i in range(12)]
        self.post_norm = LayerNorm(weights['visual.ln_post.weight'], weights['visual.ln_post.bias'])
        self.projection = weights['visual.proj']  # [768,512], already [in,out]

    def patchify(self, images):
        """Turn each 224x224 RGB image into 49 flattened 32x32 patch rows.

        Input : [B,3,224,224]
        Output: [B,49,3072]

        Axes are first split into the 7x7 patch grid:
            [B,3,7,32,7,32]
        The transpose [B, row, col, C, h, w] visits patches left-to-right and
        top-to-bottom; the last three axes flatten in C,H,W order, which is
        exactly the ViT patch convention used by the checkpoint.
        """
        B, C, H, W = images.shape
        ph, pw = 32, 32
        gh, gw = H // ph, W // pw

        # [B,3,7,32,7,32] -> [B,7,7,3,32,32]
        patches = images.reshape(B, C, gh, ph, gw, pw)
        patches = patches.transpose(0, 2, 4, 1, 3, 5)
        # Merge grid and patch-internal axes -> [B,49,3*32*32] = [B,49,3072].
        return patches.reshape(B, gh * gw, C * ph * pw).astype(np.float32, copy=False)

    def embed(self, images):
        patches = self.patchify(images)                     # [B,49,3072]

        # TODO-05a: the convolution is bias-free; its kernel was reshaped to
        # [768,3072] in __init__, so multiply by W.T on the right.
        patch_tokens = patches @ self.patch_weight.T        # [B,49,768]

        # Given: one supplied CLS row per image.
        cls = np.tile(self.cls, (images.shape[0], 1, 1))

        # TODO-05b: CLS is token 0, followed by 49 patch tokens; the learned
        # position matrix [50,768] then broadcasts over the batch axis.
        tokens = np.concatenate([cls, patch_tokens], axis=1) + self.position
        return tokens.astype(np.float32, copy=False)        # [B,50,768]

    def encode_tokens(self, images):
        """Provided assembly of token input and the 12 blocks; [B,50,768]."""
        x = self.pre_norm(self.embed(images))
        for block in self.blocks:
            x = block(x)
        return x

    def __call__(self, images):
        """Return one L2-normalized output token [B,512] per image."""
        tokens = self.encode_tokens(images)                 # [B,50,768]

        # TODO-06: the CLS row is the image summary.  Apply post-Norm to the
        # 768-d vector, project with the already [in,out] visual.proj matrix,
        # then let the supplied helper scale the result to unit length.
        cls = tokens[:, 0, :]                               # [B,768]
        normalized_cls = self.post_norm(cls)                # [B,768]
        output = normalized_cls @ self.projection           # [B,512]
        return unit_vector(output)

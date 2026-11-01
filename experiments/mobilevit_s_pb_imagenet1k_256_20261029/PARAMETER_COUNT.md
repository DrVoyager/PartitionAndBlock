# Parameter-count report

Verified static count for the implementation (all trainable parameters): **6,128,984**.

| Component | Parameters |
|---|---:|
| Client stem | 464 |
| Ordinary MobileViT server stages | 4,937,168 |
| Protected encoder | 376,256 |
| Ordinary 640→256 projection | 164,096 |
| Merging classifier | 650,984 |
| **Total** | **6,128,984** |

The ordinary server-stage subtotal is `layer_1` 3,968 + `layer_2` 86,528 + `layer_3` 656,768 + `layer_4` 1,772,032 + `layer_5` 2,314,192 + expansion 103,680 = 4,937,168. The complete component sum is 464 + 4,937,168 + 376,256 + 164,096 + 650,984 + 16 = 6,128,984.

The protected encoder count is unchanged when `mask_side` changes because it uses adaptive pooling.

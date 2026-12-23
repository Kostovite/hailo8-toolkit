# Operator support of the Hailo-8 tool chain (DFC 3.33), measured

> This is the first survey (409 nets). Several rows marked refused or inaccurate "after" have been repaired since, for example height-width transpose, tan and atanh at 16 bit, and filtered resize.
> See [HAILO8_EXPLAINED_20261223.md](HAILO8_EXPLAINED_20261223.md), sections 4 to 6 and 13. `guard.py` in the text is a check that has been removed; its repairs are now applied automatically.

One tiny net per variant: convolution -> operator -> convolution, random weights, level-0 quantization, every HEF run on a real Hailo-8 and compared with the integer emulator and with onnxruntime. dB = accuracy of the chip output against float (8 bit: 25-40 is normal, 16 bit: 50-90).
`refused` = an error message; `WRONG` = a file without any message whose values are wrong; `inaccurate` = below 20 dB (8 bit) or 35 dB (all-16-bit). Empty 'after' = the front end changes nothing.

| group | nets | 8 bit ok before | after | 16 bit ok before | after | wrong file before | after | wrong without a message before | after |
|---|---|---|---|---|---|---|---|---|---|
| conv | 71 | 68/71 | 70 | 70/71 | 70 | 2 | 0 | 2 | 0 |
| convtranspose | 17 | 5/17 | 17 | 8/17 | 17 | 18 | 0 | 18 | 0 |
| activation | 76 | 42/76 | 74 | 34/76 | 62 | 8 | 0 | 8 | 0 |
| arithmetic | 43 | 37/43 | 43 | 33/43 | 43 | 3 | 0 | 3 | 0 |
| shape | 62 | 40/62 | 56 | 41/62 | 58 | 10 | 0 | 10 | 0 |
| resize | 20 | 14/20 | 20 | 9/20 | 18 | 6 | 0 | 6 | 0 |
| pool | 34 | 26/34 | 33 | 29/34 | 32 | 6 | 0 | 6 | 0 |
| reduce | 32 | 15/32 | 28 | 15/32 | 28 | 1 | 0 | 1 | 0 |
| norm | 18 | 11/18 | 15 | 11/18 | 16 | 2 | 0 | 2 | 0 |
| softmax | 6 | 3/6 | 4 | 3/6 | 4 | 0 | 0 | 0 | 0 |
| attention | 10 | 2/10 | 6 | 2/10 | 7 | 6 | 0 | 6 | 0 |
| block | 10 | 6/10 | 7 | 6/10 | 7 | 0 | 0 | 0 | 0 |
| speed | 10 | 9/10 | 9 | 9/10 | 10 | 0 | 0 | 0 | 0 |
| all | 409 | 278/409 | 382 | 270/409 | 372 | 62 | 0 | 62 | 0 |

## Repaired by the front end

| net | 8 bit before | after | 16 bit before | after | passes |
|---|---|---|---|---|---|
| conv3x3_dil3_w18 | **WRONG on the chip** 0 dB | ok 32 dB | ok 49 dB | ok 49 dB | dil_pad |
| conv3x3_dil2_w17 | **WRONG on the chip** 1 dB | ok 32 dB | ok 53 dB | ok 53 dB | dil_pad |
| convt_k3s2p1 | **WRONG: the parser builds another function** | ok 30 dB | **WRONG: the parser builds another function** | ok 71 dB | convt_any |
| convt_k3s2p0 | **WRONG: the parser builds another function** | ok 30 dB | **WRONG: the parser builds another function** | ok 70 dB | convt_any |
| convt_k3s2p1op1 | **WRONG: the parser builds another function** -3 dB | ok 30 dB | **WRONG: the parser builds another function** -3 dB | ok 48 dB | convt_any |
| convt_k2s2 | **WRONG on the chip** -12 dB | ok 31 dB | ok 71 dB | ok 72 dB | convt_pixel |
| convt_k4s4 | **WRONG on the chip** -13 dB | ok 31 dB | ok 66 dB | ok 50 dB | convt_pixel |
| convt_k5s4 | **WRONG: the parser builds another function** | ok 30 dB | **WRONG: the parser builds another function** | ok 69 dB | convt_any |
| convt_k5s2p2op1 | **WRONG: the parser builds another function** -3 dB | ok 31 dB | **WRONG: the parser builds another function** -3 dB | ok 71 dB | convt_any |
| convt_dw_k4s2p1 | **WRONG on the chip** -13 dB | ok 30 dB | **refused by the compiler** | ok 49 dB | convt_pixel |
| convt_g2_k4s2p1 | **WRONG on the chip** -11 dB | ok 32 dB | **refused by the compiler** | ok 49 dB | convt_pixel |
| convt_dw_k2s2 | **WRONG on the chip** -14 dB | ok 30 dB | **refused by the compiler** | ok 54 dB | convt_pixel |
| convt_k2s2_nobias | **WRONG on the chip** -12 dB | ok 31 dB | ok 68 dB | ok 46 dB | convt_pixel |
| convt_k3s1_d2 | **WRONG: the parser builds another function** -2 dB | ok 32 dB | **WRONG: the parser builds another function** -2 dB | ok 72 dB | convt_any |
| erf | **refused by the parser** | ok 36 dB | **refused by the parser** | ok 44 dB | tables |
| selu | **refused by the parser** | ok 36 dB | **refused by the parser** | ok 54 dB | tables |
| celu | **refused by the parser** | ok 35 dB | **refused by the parser** | ok 53 dB | tables |
| sign | **refused by the parser** | ok 21 dB | **refused by the parser** | ok 73 dB | tables |
| ceil | **refused by the parser** | ok 21 dB | **refused by the parser** | ok 46 dB | tables |
| reciprocal | ok 32 dB |  | **WRONG on the chip** -15 dB | ok 37 dB |  |
| round | **refused by the parser** | ok 20 dB | **refused by the parser** | ok 40 dB | tables |
| sin | **refused by the parser** | ok 25 dB | **refused by the parser** | **inaccurate** 26 dB | tables |
| floor | **WRONG: the parser builds another function** 9 dB | ok 20 dB | **WRONG: the parser builds another function** 9 dB | ok 41 dB | tables |
| cos | **refused by the parser** | ok 30 dB | **refused by the parser** | **inaccurate** 34 dB | tables |
| atan | **refused by the parser** | ok 35 dB | **refused by the parser** | ok 42 dB | tables |
| asinh | **refused by the parser** | ok 35 dB | **refused by the parser** | ok 44 dB | tables |
| thresholdedrelu | **refused by the parser** | ok 30 dB | **refused by the parser** | ok 46 dB | tables |
| softshrink | **refused by the parser** | ok 30 dB | **refused by the parser** | ok 54 dB | shrink |
| elu_0.5 | **WRONG: the parser builds another function** 13 dB | ok 34 dB | **WRONG: the parser builds another function** 13 dB | ok 62 dB | tables |
| mish_op | **refused by the parser** | ok 30 dB | **refused by the parser** | **inaccurate** 32 dB | mish |
| gelu_op | **refused by the parser** | ok 31 dB | **refused by the parser** | **inaccurate** 35 dB | gelu |
| gelu_tanh_op | **refused by the parser** | ok 32 dB | **refused by the parser** | ok 37 dB | gelu |
| clip_min_only | **WRONG: the parser builds another function** 4 dB | ok 35 dB | **WRONG: the parser builds another function** 4 dB | ok 46 dB | clip_open |
| gelu_other_order | **refused by the parser** | ok 32 dB | **refused by the parser** | ok 36 dB | gelu_any |
| gelu_tanh_pattern | **refused by the parser** | ok 32 dB | **refused by the parser** | ok 36 dB | pow, gelu |
| rsqrt | ok 38 dB |  | **WRONG on the chip** -7 dB | ok 48 dB |  |
| simplegate | **refused by the parser** | ok 27 dB | **refused by the parser** | ok 30 dB | split |
| pow_-1 | **inaccurate** -14 dB | ok 32 dB | **inaccurate** -13 dB | ok 37 dB | pow |
| pow_-0.5 | **inaccurate** -6 dB | ok 36 dB | **inaccurate** -6 dB | ok 46 dB | pow |
| pow_tensors | **refused by the parser** | ok 38 dB | **refused by the parser** | ok 45 dB | pow_tensor |
| max_tensors | ok 21 dB | ok 33 dB | **inaccurate** 21 dB | ok 50 dB | ew_minmax |
| scalar_div_x | ok 32 dB |  | **WRONG on the chip** -14 dB | ok 36 dB |  |
| sum3 | **refused by the parser** | ok 32 dB | **refused by the parser** | ok 46 dB | sum_mean |
| mul_broadcast_h1_1w | ok 30 dB | ok 30 dB | **WRONG on the chip** -9 dB | ok 34 dB | mean_rows |
| mean3 | **refused by the quantizer** | ok 32 dB | **refused by the quantizer** | ok 50 dB | sum_mean |
| add_broadcast_h1_1w | ok 33 dB | ok 33 dB | **WRONG on the chip** -8 dB | ok 53 dB | mean_rows |
| where_gt | **refused by the parser** | ok 31 dB | **refused by the parser** | ok 39 dB | where |
| where_tensors | **refused by the parser** | ok 23 dB | **refused by the parser** | ok 37 dB | where |
| split2_c_add | **refused by the parser** | ok 34 dB | **refused by the parser** | ok 60 dB | split |
| split4_c | **refused by the parser** | ok 32 dB | **refused by the parser** | ok 55 dB | split |
| split2_h | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 40 dB | split |
| split2_w | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 55 dB | split |
| slice_h_step2 | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 73 dB | slice_step |
| slice_hw_step2 | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 72 dB | slice_step |
| gather_h | **WRONG: the parser builds another function** | **chip run failed** 33 dB | **WRONG: the parser builds another function** | ok 73 dB | gather_space |
| flip_w | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 74 dB | flip |
| flip_c | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 64 dB | gather_space |
| expand_1x1 | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 69 dB | expand, tile_axes |
| expand_w | **refused by the parser** | ok 34 dB | **refused by the parser** | ok 64 dB | expand |
| pad_value | **WRONG: the parser builds another function** 13 dB | ok 35 dB | **WRONG: the parser builds another function** 13 dB | ok 73 dB | pad_other |
| pad_reflect3 | **WRONG: the parser builds another function** 4 dB | ok 33 dB | **WRONG: the parser builds another function** 4 dB | ok 73 dB | pad_mode |
| pad_reflect | **WRONG: the parser builds another function** 7 dB | ok 33 dB | **WRONG: the parser builds another function** 7 dB | ok 56 dB | pad_mode |
| pad_edge | **WRONG: the parser builds another function** 8 dB | ok 34 dB | **WRONG: the parser builds another function** 8 dB | ok 76 dB | pad_mode |
| pad_crop_negative | **refused by the parser** | ok 34 dB | **refused by the parser** | ok 71 dB | pad_other |
| s2d_op | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 52 dB | space2depth |
| nearest_down2 | **WRONG on the chip** -2 dB | ok 34 dB | **WRONG on the chip** -3 dB | ok 49 dB | resize_filter |
| bilinear_x2_torch | **WRONG on the chip** 25 dB | ok 32 dB | **refused by the compiler** | ok 69 dB | resize_filter |
| bilinear_x2_halfpixel | ok 25 dB | ok 32 dB | **refused by the compiler** | ok 70 dB | resize_filter |
| bilinear_x2_asymmetric | **WRONG on the chip** 24 dB | ok 31 dB | **refused by the compiler** | ok 63 dB | resize_filter |
| bilinear_x4_halfpixel | ok 29 dB | ok 31 dB | **refused by the compiler** | ok 70 dB | resize_filter, nearest_steps |
| bilinear_x3_halfpixel | ok 31 dB | ok 31 dB | **refused by the compiler** | ok 67 dB | resize_filter |
| bicubic_x2 | **refused by the parser** | ok 31 dB | **refused by the parser** | ok 53 dB | resize_filter |
| bilinear_x1.5_halfpixel | **WRONG on the chip** 23 dB | ok 32 dB | **refused by the compiler** | ok 64 dB | resize_filter |
| bilinear_down2 | **WRONG on the chip** 17 dB | ok 33 dB | **refused by the compiler** | ok 68 dB | resize_filter, mean_rows |
| max3s2_ceil | **WRONG: the parser builds another function** 35 dB | ok 36 dB | **WRONG: the parser builds another function** 39 dB | ok 77 dB | pool_ceil |
| lppool2 | **refused by the parser** | ok 29 dB | **refused by the parser** | ok 32 dB | lp_pool |
| reducemean_h | ok 34 dB | ok 34 dB | **WRONG on the chip** -13 dB | ok 52 dB | mean_rows |
| reducemax_h | **refused by the parser** | ok 37 dB | **refused by the parser** | ok 78 dB | reduce_pool |
| reducemax_w | **refused by the parser** | ok 35 dB | **refused by the parser** | ok 39 dB | reduce_pool |
| reducemax_hw | **refused by the parser** | ok 36 dB | **refused by the parser** | ok 40 dB | reduce_pool |
| reducemin_w | **refused by the parser** | ok 38 dB | **refused by the parser** | ok 50 dB | reduce_pool |
| reducemin_hw | **refused by the parser** | ok 40 dB | **refused by the parser** | ok 80 dB | reduce_pool |
| reducel1_c | **refused by the parser** | ok 43 dB | **refused by the parser** | ok 60 dB | reduce_l1 |
| reducel1_w | **refused by the parser** | ok 36 dB | **refused by the parser** | ok 64 dB | reduce_l1 |
| reducel1_hw | **refused by the parser** | ok 42 dB | **refused by the parser** | ok 70 dB | reduce_l1 |
| reducelogsumexp_c | **refused by the parser** | ok 44 dB | **refused by the parser** | ok 57 dB | logsumexp |
| reducelogsumexp_w | **refused by the parser** | ok 39 dB | **refused by the parser** | ok 52 dB | logsumexp, broadcast_line, reduce_pool |
| reducelogsumexp_hw | **refused by the parser** | ok 42 dB | **refused by the parser** | ok 63 dB | logsumexp, reduce_pool |
| argmin_c | **refused by the parser** | ok 20 dB | **refused by the parser** | **refused by the compiler** | argmin |
| cumsum_w | **refused by the parser** | ok 30 dB | **refused by the parser** | ok 42 dB | cumsum |
| groupnorm4_op18 | **refused by the parser** | ok 33 dB | **refused by the parser** | ok 71 dB | group_norm |
| lrn | **refused by the parser** | ok 34 dB | **refused by the parser** | ok 39 dB | lrn |
| lpnorm_op | **refused by the parser** | ok 36 dB | **refused by the parser** | ok 45 dB | lp_norm |
| matmul_const_w | **refused by the parser** | ok 30 dB | **refused by the parser** | ok 63 dB | matmul_const |
| matmul_const_h | **WRONG: the parser builds another function** -3 dB | **refused by the compiler** | **WRONG: the parser builds another function** -3 dB | ok 74 dB | matmul_rows |
| matmul_qk_relu | **WRONG on the chip** 10 dB | ok 31 dB | **WRONG on the chip** 10 dB | ok 36 dB |  |
| attention_1head | **WRONG on the chip** 0 dB | ok 22 dB | **refused by the quantizer** | ok 23 dB | attn_form, attn_center |
| attention_relu_qkv | **WRONG on the chip** 5 dB | ok 28 dB | **refused by the quantizer** | ok 28 dB | attn_form |
| coord_attention | **refused by the parser** | ok 30 dB | **refused by the parser** | ok 31 dB | split, broadcast_line, mean_rows |
| vit_block | ok 25 dB | ok 26 dB | **refused by the quantizer** | ok 27 dB | tokens_map, attn_form, attn_center, shape_noop |
| big_maxt_80 | ok 26 dB | ok 32 dB | **inaccurate** 28 dB | ok 60 dB | ew_minmax |
| tan | **refused by the parser** | ok 32 dB | **refused by the parser** | **inaccurate** 8 dB | tables |
| asin | **refused by the parser** | ok 37 dB | **refused by the parser** | ok 52 dB | tables |
| acos | **refused by the parser** | ok 37 dB | **refused by the parser** | ok 58 dB | tables |
| sinh | **refused by the parser** | ok 37 dB | **refused by the parser** | ok 53 dB | tables |
| cosh | **refused by the parser** | ok 38 dB | **refused by the parser** | ok 48 dB | tables |
| atanh | **refused by the parser** | ok 35 dB | **refused by the parser** | **inaccurate** 12 dB | tables |
| acosh | **refused by the parser** | ok 37 dB | **refused by the parser** | ok 53 dB | tables |
| pow_3 | **refused by the parser** | ok 35 dB | **refused by the parser** | ok 40 dB | pow |
| pow_1.5 | **refused by the parser** | ok 40 dB | **refused by the parser** | ok 50 dB | pow |
| mod_1 | **refused by the parser** | ok 32 dB | **refused by the parser** | ok 75 dB | mod, tables |
| max3s2p1_ceil | **WRONG: the parser builds another function** | ok 37 dB | **WRONG: the parser builds another function** | ok 76 dB | pool_ceil |
| layernorm_w | **refused by the parser** | **refused by the quantizer** | **refused by the parser** | ok 50 dB | ln_axis |
| groupnorm1 | **WRONG on the chip** 3 dB | ok 30 dB | **WRONG on the chip** 3 dB | ok 26 dB | gn1 |
| gap_112 | **inaccurate** 15 dB | ok 32 dB | ok 60 dB | ok 60 dB | pool_split |
| gap_113x97 | **inaccurate** 17 dB | ok 42 dB | ok 59 dB | ok 60 dB | pool_split |
| gap_200x40 | **inaccurate** 14 dB | ok 27 dB | ok 56 dB | ok 55 dB | pool_split |
| gap_47 | **inaccurate** 19 dB | ok 41 dB | ok 53 dB | ok 52 dB | pool_split |
| dfl | **refused by the parser** | ok 42 dB | **refused by the parser** | ok 46 dB | dfl, shape_noop |

## Still open

| net | 8 bit before | after | 16 bit before | after | passes |
|---|---|---|---|---|---|
| hardswish | ok 28 dB |  | **inaccurate** 29 dB |  |  |
| sin | **refused by the parser** | ok 25 dB | **refused by the parser** | **inaccurate** 26 dB | tables |
| cos | **refused by the parser** | ok 30 dB | **refused by the parser** | **inaccurate** 34 dB | tables |
| hardshrink | **refused by the parser** |  | **refused by the parser** |  |  |
| mish_op | **refused by the parser** | ok 30 dB | **refused by the parser** | **inaccurate** 32 dB | mish |
| gelu_op | **refused by the parser** | ok 31 dB | **refused by the parser** | **inaccurate** 35 dB | gelu |
| silu | ok 31 dB |  | **inaccurate** 35 dB |  |  |
| mish | ok 31 dB |  | **inaccurate** 33 dB |  |  |
| hardswish_pattern | ok 28 dB |  | **inaccurate** 30 dB |  |  |
| hardswish_mul_hardsigmoid | ok 29 dB |  | **inaccurate** 31 dB |  |  |
| logsigmoid | ok 30 dB |  | **inaccurate** 33 dB |  |  |
| gather_h | **WRONG: the parser builds another function** | **chip run failed** 33 dB | **WRONG: the parser builds another function** | ok 73 dB | gather_space |
| roll_h | **refused by the compiler** |  | ok 74 dB |  |  |
| transpose_hw | **inaccurate** 12 dB |  | **inaccurate** 12 dB |  |  |
| reshape_c_to_h | **refused by the parser** |  | **refused by the parser** |  |  |
| reshape_hw | **refused by the parser** |  | **refused by the parser** |  |  |
| window_partition_reverse | **refused by the parser** |  | **refused by the parser** |  |  |
| bilinear_x2_aligncorners | ok 26 dB | ok 30 dB | **refused by the quantizer** | **refused by the parser** | resize_filter |
| bilinear_x4_aligncorners | ok 26 dB |  | **refused by the quantizer** |  |  |
| max3_dil2 | **WRONG: the parser builds another function** | **refused with a message** | **WRONG: the parser builds another function** | **refused with a message** |  |
| gmp | ok 34 dB |  | **inaccurate** 34 dB |  |  |
| reducemean_hw | **inaccurate** 18 dB |  | ok 62 dB |  |  |
| reducesum_hw | **inaccurate** 14 dB |  | ok 59 dB |  |  |
| argmin_c | **refused by the parser** | ok 20 dB | **refused by the parser** | **refused by the compiler** | argmin |
| topk_c | **refused by the parser** | **refused with a message** | **refused by the parser** | **refused with a message** |  |
| argmax_c | **inaccurate** 18 dB |  | **refused by the compiler** |  |  |
| reducemean_chw | ok 31 dB |  | **inaccurate** 31 dB |  |  |
| hardmax_c | **refused by the parser** | **refused with a message** | **refused by the parser** | **refused with a message** |  |
| softmax_h | **chip run failed** 34 dB |  | **chip run failed** 40 dB |  |  |
| matmul_const_h | **WRONG: the parser builds another function** -3 dB | **refused by the compiler** | **WRONG: the parser builds another function** -3 dB | ok 74 dB | matmul_rows |
| matmul_qk_signed | **inaccurate** 18 dB | **inaccurate** 18 dB | ok 20 dB | **inaccurate** 18 dB |  |
| swin_window_mha | **refused by the parser** | **refused by the parser** | **refused by the parser** | **refused by the parser** | attn_bias |
| mha4_timm | **inaccurate** 19 dB | **inaccurate** 19 dB | **refused by the quantizer** | **inaccurate** 16 dB | attn_form, attn_center |
| gridsample | **refused by the parser** |  | **refused by the parser** | **refused with a message** |  |
| big_reducesum_80 | **inaccurate** 18 dB |  | ok 43 dB |  |  |
| conv3d_k3 | **refused by the parser** |  | **refused by the parser** |  |  |
| tan | **refused by the parser** | ok 32 dB | **refused by the parser** | **inaccurate** 8 dB | tables |
| atanh | **refused by the parser** | ok 35 dB | **refused by the parser** | **inaccurate** 12 dB | tables |
| pow_4 | **refused by the parser** |  | **refused by the parser** |  |  |
| batchnorm_epsilon_missing | **refused by the parser** |  | **refused by the parser** |  |  |
| layernorm_chw | **refused by the parser** |  | **refused by the parser** |  |  |
| layernorm_w | **refused by the parser** | **refused by the quantizer** | **refused by the parser** | ok 50 dB | ln_axis |
| lstm8 | **refused by the parser** |  | **refused by the parser** |  |  |
| gru8 | **refused by the parser** |  | **refused by the parser** | **refused with a message** |  |

## Fine without any change (8 and 16 bit)

conv3x3_nobias, conv4x4, conv1x1, conv3x3, conv5x5, conv7x7, conv9x9, conv2x2, conv1x1_s2, conv3x3_s2, conv3x3_s2_pad0011, conv6x6, conv5x5_s2, conv7x7_s2, conv2x2_s2, conv11x11, conv3x3_s3, conv4x4_s4, conv7x7_s4, conv4x4_s2, conv1x1_pad1, conv3x3_s1_padasym, conv3x3_pad2, conv3x3_valid, conv3x3_same_upper, conv3x3_same_lower, conv8x8_s8, conv1x3, conv3x1, conv1x7, conv7x1, conv1x5, conv3x5, conv3x3_s1x2, conv3x3_s2x1, conv3x3_d2, conv3x3_d3, conv3x3_d4, conv1x11, conv3x3_d6, conv3x3_d8, conv3x3_d1x2, conv3x3_g2, conv3x3_d5, conv3x3_g4, conv3x3_d2_s2, conv3x3_g8, conv1x1_g4, conv5x5_d2, conv3x3_g4_s2, dw3x3, dw5x5, dw7x7, dw9x9, dw11x11, dw1x1, dw3x3_s2, dw5x5_s2, dw7x7_s2, dw3x3_d2, dw3x3_d3, dw3x3_mult2, dw1x7, dw7x1, dw3x3_valid, conv3x3_dil4_w12, conv1d_k3, convt_k4s2p1, convt_k8s4p2, convt_k3s3, convt_k6s2p2, convt_k3s1p1, relu, sigmoid, tanh, elu, softplus, sqrt, log, neg, exp, abs, hardsigmoid, identity, softsign, leakyrelu_0.1, leakyrelu_0.01, hardsigmoid_torch, relu6, clip_pm1, clip_01, clip_-2_3, clip_max_only, prelu_scalar, prelu_channel, prelu_negative, swish_beta1.7, gelu_torch, quickgelu, square, tanhshrink, pow_2, pow_0.5, glu, pow_0.3, square_relu, add_tensors, sub_tensors, mul_tensors, min_tensors, add_scalar, mul_scalar, mul_neg_scalar, sub_scalar, div_scalar, scalar_minus_x, add_channel_const, mul_channel_const, mul_channel_const_signed, div_tensors, div_channel_const, normalize_mean_std, add_full_const, mul_full_const, add_spatial_const, mul_broadcast_channel, add_broadcast_channel, sub_broadcast_channel, mul_broadcast_spatial, add_broadcast_spatial, add_self, max_scalar, min_scalar, add_relu_both, greater_cast, less_cast_neg, greater_cast_neg, squared_difference, concat2_c, concat3_c, lerp_gate, concat4_c, concat_h, concat_self, concat5_c, concat_w, concat_const, split2_c, concat8_c, split_uneven_c, slice_c, slice_w, slice_h, slice_hw_neg, slice_c_step2, focus, gather_c, gather_c_permute, roll_w, tile_w, tile_c, pad_zero, pad_c, pad_conv, d2s_dcr, d2s_crd, d2s_4, pixelunshuffle, pixelshuffle_pattern, channel_shuffle_g2, channel_shuffle_g4, transpose_ch, transpose_cw, nhwc_and_back, flat_tokens_and_back, reshape_hw_to_w, patch_merging, flatten_dense, nearest_x2, gap_dense, nearest_x3, nearest_x4, nearest_x8, nearest_x2_default, nearest_1x2, nearest_x1.5, nearest_sizes, bilinear_from_1x1, max2s2, max3s2p1, max3s1p1, max5s1p2, max7s1p3, max9s1p4, max2s1, max4s4, max1x2, max13s1p6, max2x1, avg2s2, avg3s2p1, avg3s1p1, avg5s1p2, avg4s4, avg7s1p3, avg1x4, avg3s1p1_incl, gap, avg3s2p1_incl, reducemean_c, sppf, reducemean_w, reducemax_c, spp, reducemin_c, reducesum_c, reducesum_w, reducel2_c, reducel2_hw, reducel2_w, reducesumsquare_c, reducesumsquare_w, reducesumsquare_hw, reducemean_hw_nokeep, layernorm2d_pattern, l2norm_c, rmsnorm_c, logsoftmax_c, softmax_c, softmax_w, grn, linear_tokens, se_block, se_hardsigmoid, residual, inverted_residual, spatial_attention, convnext, big_dw5_80, big_dw7_80, big_conv3s2_56, big_dw9_80, big_concat4_w224, big_conv7s4_224, big_nearest4_80, big_max5_80, conv_bn_relu, batchnorm, instancenorm, layernorm_c, layernorm_tokens, groupnorm4, groupnorm2, groupnorm8, gap_56, reducemean_hw_112

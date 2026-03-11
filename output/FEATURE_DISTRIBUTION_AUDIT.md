# Feature Distribution Audit

- Total features: `178`
- Flagged features: `35`
- Max nan ratio: `0.000145`
- Max tail ratio (> 6.0 sigma): `0.007282`
- Max constant ratio: `0.699598`
- Mean in [-1,1] ratio: `0.909889`

## Top flagged features

```
             feature                                   risk_flags  nan_ratio  tail_ratio_sigma  const_ratio  in_minus1_1_ratio  saturation_ratio_099
          E_imb_z_20 near_bound_saturation|large_value_ratio_high   0.000145          0.000000     0.000043           0.580447              0.426119
        E_last_price near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.596761           0.596761              0.403239
        C_last_price near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.557567           0.557567              0.442433
        D_last_price near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.452636           0.452636              0.547364
        B_last_price near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.354241           0.354241              0.645759
        A_last_price near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.314960           0.314960              0.685040
               C_mid near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.183906           0.000000              1.000000
               E_mid near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.003442           0.000000              1.000000
               D_mid near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.002869           0.000000              1.000000
               A_mid near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.002116           0.000000              1.000000
               B_mid near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.001703           0.000000              1.000000
   cn_trading_minute near_bound_saturation|large_value_ratio_high   0.000000          0.000000     0.000036           0.004384              0.995689
          E_imb_z_60                        near_bound_saturation   0.000145          0.000022     0.000036           0.567381              0.439939
          B_imb_z_60                        near_bound_saturation   0.000145          0.000007     0.000036           0.570613              0.436359
         E_imb_z_120                        near_bound_saturation   0.000145          0.000007     0.000029           0.553981              0.453049
          C_imb_z_20                        near_bound_saturation   0.000145          0.000000     0.183658           0.671979              0.333341
          C_imb_z_60                        near_bound_saturation   0.000145          0.000000     0.183303           0.649911              0.355814
         C_imb_z_120                        near_bound_saturation   0.000145          0.000000     0.182868           0.637584              0.368424
          D_imb_z_60                        near_bound_saturation   0.000145          0.000000     0.000043           0.570685              0.435859
          B_imb_z_20                        near_bound_saturation   0.000145          0.000000     0.000036           0.595427              0.411132
         D_imb_z_120                        near_bound_saturation   0.000145          0.000000     0.000036           0.561691              0.445099
          A_imb_z_20                        near_bound_saturation   0.000145          0.000000     0.000029           0.597384              0.409327
          A_imb_z_60                        near_bound_saturation   0.000145          0.000000     0.000029           0.571345              0.435576
         B_imb_z_120                        near_bound_saturation   0.000145          0.000000     0.000029           0.560380              0.446411
          D_imb_z_20                        near_bound_saturation   0.000145          0.000000     0.000029           0.598609              0.407950
         A_imb_z_120                        near_bound_saturation   0.000145          0.000000     0.000022           0.557553              0.449716
   D_trade_imbalance                        near_bound_saturation   0.000000          0.000000     0.467795           1.000000              0.343415
D_turnover_imbalance                        near_bound_saturation   0.000000          0.000000     0.453868           1.000000              0.343415
   E_order_imbalance                        near_bound_saturation   0.000000          0.000000     0.404297           1.000000              0.315402
   B_trade_imbalance                        near_bound_saturation   0.000000          0.000000     0.375631           1.000000              0.380595
```
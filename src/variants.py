VARIANTS={
 'v1_gauss':    dict(method='gauss',   zmap=dict(sig=1.5, sigma_bg=20.0)),
 'v2_sato':     dict(method='sato',    zmap=dict(sigmas=(1.5,2.0,3.0), sigma_bg=20.0)),
 'v3_oriented': dict(method='oriented',zmap=dict(sig_w=2.0, sig_l=(5.0,), n_orient=16, sigma_bg=20.0)),
 'v3b_oriented_ms': dict(method='oriented',zmap=dict(sig_w=2.0, sig_l=(3.0,8.0), n_orient=16, sigma_bg=20.0)),
}
VARIANTS['v4_oriented_adaptive']=dict(method='oriented',zmap=dict(sig_w=2.0, sig_l=(3.0,), n_orient=16, sigma_bg=20.0))
VARIANTS['v3c_oriented_l3']=dict(method='oriented',zmap=dict(sig_w=2.0, sig_l=(3.0,), n_orient=16, sigma_bg=20.0))
VARIANTS['v5_sato_adaptive']=dict(method='sato',zmap=dict(sigmas=(1.5,2.0,3.0), sigma_bg=20.0))

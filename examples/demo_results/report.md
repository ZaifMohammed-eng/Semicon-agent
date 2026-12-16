# Discovery run demo-3

Status: **exhausted** after 2 iteration(s), 2.24 core-hours.

Specs: k >= 20.0, gap >= 5.0 eV (none correction), D(O, anneal) <= 1e-12 cm2/s, E_hull <= 0.05 eV/atom. Thermal budget 673.15 K.

| Candidate | Precursors | Gap (eV) | k | E_hull (eV/at) | D_O at anneal (cm2/s) | Specs | Critic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ZrO2 / none / 0.0000 / cubic | TEMAZr / H2O | 3.32 | 49.1 | 0.072 | 1.6e-07 | band_gap:unverified, k:pass, e_hull:fail, diffusivity:fail | rejected |
| HfO2 / none / 0.0000 / cubic | TEMAHf / H2O | 3.79 | 40.6 | 0.091 |  | band_gap:unverified, k:pass, e_hull:fail, diffusivity:unverified | rejected |

## Critic log

```
REJECT ZrO2|none|0.0000|cubic: gap=3.32 eV k=49.1 E_hull=0.072 eV/at D=1.6e-07 cm2/s [band_gap unverified, e_hull fail, diffusivity fail]
REJECT HfO2|none|0.0000|cubic: gap=3.79 eV k=40.6 E_hull=0.091 eV/at [band_gap unverified, e_hull fail, diffusivity unverified] stages: screen: no Buckingham charges for ['Hf']; md_diffusion: no Buckingham charges for ['Hf']
```

Every job, input hash and output hash is in trace.jsonl; per-candidate files are under candidates/.

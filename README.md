# Rising bubbles in OpenFOAM: a capillary time-step error, found and removed, and what it did to a UQ study

2D Volume-of-Fluid simulations of the Hysing et al. (2009) rising-bubble
benchmark in OpenFOAM 13 (`incompressibleVoF`), extended to a reduced-gravity
regime study and a Gaussian-process uncertainty-quantification pipeline.

**The main result is a diagnosis.** My first validation looked respectable
(within 2–5% of the benchmark), but peak rise velocity moved *away* from the
reference as the mesh was refined. I traced the cause to a violation of the
Brackbill capillary time-step limit. By my estimate, the time step exceeded it
3.8× at 80×160 and 10.7× at 160×320. The overshoot grows with refinement
because the capillary limit scales as Δx^1.5 while the CFL limit scales as Δx. With the limit respected, the divergence disappears, and so does
most of what the UQ study had attributed to mesh error.

![diagnosis](fig8_diagnosis.png)

![validation](v2/fig1_validation.png)

## Headline numbers

| | original setup | dt ≤ ½ capillary limit |
|---|---|---|
| Case 1 v_max, 40 / 80 / 160 | 0.2346 / 0.2314 / 0.2288 (diverging) | 0.2364 / 0.2366 / 0.2360 (flat) |
| Case 1 v_max, 320×640 (MPLIC) | n/a | 0.2377 (−1.7%) |
| Reduced-g terminal velocity, g = 0.38 g₀ | 0.1404 | 0.1439 (+2.5%) |
| Reduced-g terminal velocity, g = 0.17 g₀ | 0.0928 | 0.0955 (+2.9%) |
| UQ ensemble mean (30 LHS runs) | 0.1410 | 0.1420 |
| Coarse-vs-fine mesh gap (8 designs) | 1.6% mean | 0.07% mean, 1.3% max |

Hysing reference (Case 1): v_max = 0.2419, circ_min = 0.9012, y_c(3) = 1.0808.

## What was ruled out, and how

All runs are Case 1 at 80×160 and 160×320 unless stated (`diag.py`).

| hypothesis | test | result |
|---|---|---|
| output sampling clips the peak | write every 0.02 instead of 0.05 | v_max moved 1.5% (0.2314 → 0.2349) at 80×160, but writes force smaller steps, so this was the first hint of time-step sensitivity |
| CFL time step too large | maxCo 0.5 → 0.1 | helps, still diverges (−2.6% → −3.2%) |
| algebraic interface compression | `Gauss MPLIC` (geometric VoF) | helps, still diverges (−2.6% → −3.4%) |
| **capillary time-step limit** | maxDeltaT = ½ × Brackbill limit | **divergence gone** (MPLIC: 0.2369 at both meshes) |
| remaining temporal error | dt/4, 3 PIMPLE outer correctors, Crank–Nicolson 0.9 | all within 0.2% of each other |

**What remains:** peak velocity sits about 2% below Hysing at every mesh, and
the gap closes slowly (to −1.7% at 320×640). It is insensitive to time step and
advection scheme. I attribute it to the diffuse-interface VoF/CSF model, and I
report it as a known offset rather than tuning it away.

## Hysing Case 2 (density ratio 1000, Eo 125)

![case 2](fig9_case2.png)

![shapes](fig10_shape_vs_hysing.png)

Both velocity peaks and the centre of mass move toward the reference from
80×160 to 160×320. The first peak is 2.5–2.8% low (the same offset as
Case 1), and the second is 6–7% low and early. Minimum circularity (0.48–0.50) lies inside the
spread of the three reference codes (0.46–0.59), which disagree because the
skirt breaks up. The main bubble body matches the TP2D shape closely, sitting
slightly low as the velocity offset predicts. The thin trailing skirt is where
VoF and the reference differ most.

## Reduced-gravity regime study and UQ

The same bubble, with Hysing's fluids (density ratio 10), at g, 0.38 g and
0.17 g. **This is an Eötvös/Reynolds sweep (Eo = 10, 3.8, 1.7), not a model of
a real gas bubble in water on Mars.** Lower Eo keeps bubbles rounder
(circ_min 0.89 → 0.97 → 0.995), and terminal velocity is strongly non-linear
in g.

![regime fields](fig11_regime_fields.png)

UQ at g = 0.38 g₀: 30-run Latin hypercube over surface tension, liquid
viscosity and bubble radius (±20% each), GP surrogate (LOO RMSE 0.43%),
200,000-sample propagation and bootstrapped Sobol indices. Bubble radius
dominates (S_T ≈ 0.93). That is expected, because ±20% in R changes Eo by
about 44%.

![UQ](v2/fig3_uq.png)

**The time-step error shifted single runs by up to 2.5%, but the
ensemble statistics barely moved.** The coarse mesh is now validated at a
0.07% mean gap, so a multi-fidelity surrogate is not needed.

## Reproduce

OpenFOAM 13, Python 3 with numpy, scipy and matplotlib. Cases run under
`~/martian_of*` because OpenFOAM rejects paths containing spaces.

```bash
python3 diag.py                  # set 1: original / maxCo 0.1 / MPLIC
python3 diag.py --set=cap        # capillary-limited dt
python3 diag.py --set=t80        # temporal checks
python3 diag.py --set=case2      # Hysing Case 2
python3 diag.py --set=fine       # 320x640 (long)
python3 rerun_v2.py run all      # full study with corrected dt (~3 h)
python3 rerun_v2.py analyse      # figures + RESULTS.txt in v2/
python3 fig_diag.py              # fig8, fig9
python3 contours_v2.py           # fig10, fig11 (reference shapes: see script header)
```

## Limitations

- 2D only: curvature has one principal direction, and real bubbles are 3D.
- A ~2% residual offset in peak velocity that I can't fully explain.
- The 320×640 run stopped at t = 1.68. Its v_max (t ≈ 0.9) is final, and its
  later quantities are not reported.
- UQ input ranges are ±20% assumptions, not measurements.
- The capillary-limit x-axis in fig8(b) uses an estimated time step at the
  velocity peak, not the logged one.

## References

- Hysing, S. et al. (2009). Quantitative benchmark computations of
  two-dimensional bubble dynamics. *Int. J. Numer. Meth. Fluids* 60:1259–1288.
- Brackbill, J. U., Kothe, D. B., Zemach, C. (1992). A continuum method for
  modeling surface tension. *J. Comput. Phys.* 100:335–354.

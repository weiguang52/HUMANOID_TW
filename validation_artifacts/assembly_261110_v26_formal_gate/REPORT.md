# v26_vel_sym_sep · Gate 1A / 1B
**Gate 1A and Gate 1B pass the frozen pooled criteria. Stage 1 awaits maintainer review.**

Five continuous 2500-update runs, reusing 7 and 0. Isaac tested 16 random phases per command per seed. MuJoCo tested eight phases including nominal 0.125. Each trial ran for up to 20 s. No reset concatenation. See [frozen protocol](../assembly_261110_mass_v2/gate1_frozen_protocol.json).

Isaac early stops were left005 and right005 for seed 7 and left005 for 2024. Those commands missed their MAE limits, as did stand for seed 7. The other three seeds passed individually. MuJoCo had no falls. All 10 of 80 lateral trials with sole contact came from seed 7. Contact episodes count contiguous runs of 1 ms ticks, not individual contact points.

Frozen 9df661ed. Final policies only. Equal-weight seed MAE. SI units, headings in degrees.

|Seed|Isaac full|MAE pass|A drift|Balanced|Lift L/R|MJ full|Nominal|B forward drift|Score|
|---|---|---|---|---|---|---|---|---|---|
|42|144/144|9/9|5.637|0.9673|[0.36725, 0.3519375]|72/72|9/9|1.138|0.343194|
|0|144/144|9/9|0.514|1.0000|[0.352375, 0.352875]|72/72|9/9|0.235|0.276946|
|123|144/144|9/9|0.508|1.0000|[0.3580625, 0.3596875]|72/72|9/9|0.584|0.278546|
|2024|143/144|8/9|5.471|0.9942|[0.367125, 0.361375]|72/72|9/9|0.998|0.384356|
|7|142/144|6/9|4.234|0.9888|[0.358625, 0.357375]|72/72|9/9|0.829|0.474699|

|Command|MAE x/y/yaw|Pass|MJ full|Survivor main velocity|
|---|---|---|---|---|
|stand|0.002231 / 0.000720 / 0.011985|True|40|0.00152|
|forward005|0.006408 / 0.004476 / 0.036503|True|40|0.04618|
|forward010|0.007185 / 0.004562 / 0.044210|True|40|0.09739|
|forward015|0.008595 / 0.004658 / 0.048826|True|40|0.14682|
|forward020|0.013649 / 0.004774 / 0.054359|True|40|0.19148|
|left005|0.007302 / 0.009987 / 0.044098|True|40|0.05035|
|right005|0.006618 / 0.007767 / 0.037062|True|40|-0.04764|
|turn_left03|0.007011 / 0.005136 / 0.056896|True|40|0.26320|
|turn_right03|0.007330 / 0.004612 / 0.053690|True|40|-0.25924|

A failures 3/720 (0.417%), MAE 9/9, max drift 5.637. Balanced 0.9901, lift [0.3606875, 0.35665].
B failures 0/360 (0.000%), nominal 45/45, forward drift 1.138, velocity trend True.
Representative 0. Prefer perfect trials and commands, then fewer failures, fewer failed commands, then lower mean MAE/limit across gated components.

## Lateral sole contact

|Seed|Side|Touched|Episodes|Ticks|Min world y gap mm|
|---|---|---|---|---|---|
|42|left005|0/8|0|0|36.166|
|42|right005|0/8|0|0|40.230|
|0|left005|0/8|0|0|37.437|
|0|right005|0/8|0|0|37.880|
|123|left005|0/8|0|0|37.524|
|123|right005|0/8|0|0|37.700|
|2024|left005|0/8|0|0|35.574|
|2024|right005|0/8|0|0|37.550|
|7|left005|8/8|386|3060|32.848|
|7|right005|2/8|4|7|33.468|

## SHA256 by seed

- 42 checkpoint 0391ebdb30e91871ce711146754776284ff820b653aa3d876134947ea2b066f3 policy 9ad5edd2dfb442b0f3bccc8a3707f4f82b958edd043186eb1c31040a1134770e
- 0 checkpoint 99d0e05389736d755935ca8c8d9be6a3882c365645bd9d2c8ea8bbdddb017de9 policy 84da3c16dc5f77f57fa4e9c54cc9c948f01cb4defb990c8ce9bbb5334cd77da4
- 123 checkpoint bad91b8c37a8066c3c3a894fe96da7d438f835b91fce7482784ddc636397d853 policy d00eb81f928da6e6c38730c08f3856f5dad5a834a86aed83abe60967a2bcd112
- 2024 checkpoint ddf796bfb7ea921c6dcd7e0a9873c105a352a84642fb5e37f053aebe76c84077 policy 899d84303d422808159c7d3608c1133794d3c48bf62fcde114ca8cc492ed3ed2
- 7 checkpoint e884159fc25c54486269834dae1132c480248bdc15f74412541cca3610cfe614 policy 3808d8f608a4b584f444c71d44c17b5812cf2a03425cf7e11fae99e58ef5e334

## Seed 0 videos · H.264, 30 fps, decoded and SHA256 verified

- stand_front.mp4 600 frames bc9504dc03a335e0d61e0627e7048339c73f37320b0e14e7ab6e0dacc92e9ef9
- stand_side.mp4 600 frames f80d59db29f195fa523d5e2c8ace49fa92229025b53191944784864e3bc3aeb9
- forward005_front.mp4 600 frames ddc454ec1bfedc34471e9f018895cb52cec47328ffbeda4b1f6cf0ddd9f0b2a0
- forward005_side.mp4 600 frames f2b8ea5886c9991264fc6e81315412e724175e09d7f60c9c4d410d5a33b5e996
- forward010_front.mp4 600 frames 84be1021b288961405794014aa82d70de8b92c1cc97808b958e0d6f841fe6c4f
- forward010_side.mp4 600 frames ab9c30f5d02847d7321ca9a9a2e831845954b3f1ec59c31d1b479abf29ba1c93
- forward015_front.mp4 600 frames 9ff5e2113f544cd77cccee980918edfe9370a2d30711dc6db8d31ff5b0019624
- forward015_side.mp4 600 frames d182d7056cef4fc8c19b995497a0cd6560add3f1c9c2afdce3cfe8fb1dd53a83
- forward020_front.mp4 600 frames 39826a7c9e75eba5241eea7087d50f746645b961164a189671456dac8975e497
- forward020_side.mp4 600 frames 7c44c4d515c76e60618c48de5f28b0e624c5d6a03c629c7b888c7e7c895fb136
- left005_front.mp4 600 frames ce2414b8ef83a5faa955580a852725de204f0fb630dcd2f6740a465d283fda53
- left005_side.mp4 600 frames 9e50bf63f61127edbe844df4f9e70a445bc2bd6b2e31e07a2130cc8beede28e9
- right005_front.mp4 600 frames b9b21017fe9c3030b2233896a4fd47ec209c83a46ec7cd583d3b7efb63aa7e99
- right005_side.mp4 600 frames b1a1f5310564383ae15e2309895cecb6ee0f6db3a99014ca7d7931ff42fe1988
- turn_left03_front.mp4 600 frames 19c28c87f30bef370066c2f791420e025d10dfc2e93e6ef7a5e69180e6d12a63
- turn_left03_side.mp4 600 frames 93d6b7ac5b7370fe326029772e32613fe60ebac0c9c4bcce2a2090effb50d879
- turn_right03_front.mp4 600 frames ed13fc443254a758aea7385e2b439f3347cba9ac4c63d839a6d22cf3a8e49e4f
- turn_right03_side.mp4 600 frames 03058b1e71acd66f8a816f65a1b9724e1770748f4b07d1f403c9fc03b883c0c6

## Isaac per-seed MAE

|Seed|Command|vx|vy|wz|Full /16|Pass|
|---|---|---|---|---|---|---|
|42|stand|0.003506|0.001510|0.015744|16|True|
|42|forward005|0.007589|0.004167|0.046465|16|True|
|42|forward010|0.006656|0.004098|0.054990|16|True|
|42|forward015|0.006843|0.004049|0.060722|16|True|
|42|forward020|0.012761|0.004076|0.053300|16|True|
|42|left005|0.007551|0.003985|0.048626|16|True|
|42|right005|0.005535|0.004022|0.044131|16|True|
|42|turn_left03|0.005741|0.004568|0.076928|16|True|
|42|turn_right03|0.007671|0.005199|0.070207|16|True|
|0|stand|0.000861|0.000191|0.000306|16|True|
|0|forward005|0.008250|0.004496|0.034758|16|True|
|0|forward010|0.007679|0.004498|0.042337|16|True|
|0|forward015|0.008264|0.003890|0.042223|16|True|
|0|forward020|0.015164|0.003246|0.052969|16|True|
|0|left005|0.006687|0.005777|0.037680|16|True|
|0|right005|0.007076|0.005446|0.033146|16|True|
|0|turn_left03|0.007879|0.005669|0.043195|16|True|
|0|turn_right03|0.007525|0.004929|0.042639|16|True|
|123|stand|0.000987|0.000154|0.000433|16|True|
|123|forward005|0.006365|0.003170|0.028892|16|True|
|123|forward010|0.008381|0.003603|0.041587|16|True|
|123|forward015|0.009073|0.004269|0.047176|16|True|
|123|forward020|0.012622|0.005466|0.044542|16|True|
|123|left005|0.006165|0.006398|0.029969|16|True|
|123|right005|0.005309|0.006914|0.027847|16|True|
|123|turn_left03|0.006465|0.004114|0.046641|16|True|
|123|turn_right03|0.005697|0.004104|0.044833|16|True|
|2024|stand|0.002900|0.001058|0.011102|16|True|
|2024|forward005|0.004777|0.004241|0.033744|16|True|
|2024|forward010|0.007973|0.004287|0.037585|16|True|
|2024|forward015|0.011559|0.004858|0.047450|16|True|
|2024|forward020|0.015533|0.005338|0.056251|16|True|
|2024|left005|0.008268|0.016643|0.055011|15|False|
|2024|right005|0.008410|0.004913|0.037266|16|True|
|2024|turn_left03|0.008227|0.005033|0.054051|16|True|
|2024|turn_right03|0.009019|0.003978|0.055138|16|True|
|7|stand|0.002903|0.000686|0.032343|16|False|
|7|forward005|0.005060|0.006306|0.038654|16|True|
|7|forward010|0.005237|0.006324|0.044550|16|True|
|7|forward015|0.007238|0.006225|0.046557|16|True|
|7|forward020|0.012163|0.005743|0.064732|16|True|
|7|left005|0.007838|0.017128|0.049203|15|False|
|7|right005|0.006762|0.017542|0.042917|15|False|
|7|turn_left03|0.006742|0.006296|0.063667|16|True|
|7|turn_right03|0.006735|0.004852|0.055634|16|True|

# CROWD Jaywalking

Finding pedestrians in dashcam video who cross the road **without a zebra crossing and without a traffic light**, and deciding, with each country's own law, whether that is **jaywalking**.

The target is the [CROWD dataset](https://github.com/crowd-dataset/crowd): about 32,600 hours of dashcam footage from 238 countries. Nobody can check that much video by hand, so the method is built so that its positive claims can be trusted without a human verifier, and it is measured against the [JAAD](https://github.com/ykotseruba/JAAD) dataset, which has per pedestrian crossing labels.

![A claimed crossing](docs/images/claim_example.jpg)

*Every image in this README is real pipeline output on JAAD. The red box is the tracked person, the yellow line the path of their feet.*

## Contents

* [How it works](#how-it-works)
* [What the VLM sees](#what-the-vlm-sees)
* [How it is evaluated](#how-it-is-evaluated)
* [Results](#results)
* [Keypoints of the people who crossed without a marking](#keypoints-of-the-people-who-crossed-without-a-marking)
* [Setup](#setup)
* [Running](#running)
* [Configuration reference](#configuration-reference)
* [Outputs](#outputs)
* [Earlier designs](#earlier-designs)
* [Repository structure](#repository-structure)

## How it works

```mermaid
flowchart LR
    V[Dashcam video] --> T[YOLO11x + BoT-SORT<br/>person tracks]
    T --> S1[Stage 1<br/>crowd-city crossing decision<br/>potential crossings]
    S1 --> E[Evidence images<br/>around each crossing]
    E --> C{Stage 2a VLM<br/>crosses the car's road<br/>in front of the car?}
    C -- no --> X1[dropped]
    C -- yes --> I{Stage 2b VLM<br/>zebra crossing, traffic light<br/>or crossing sign?}
    I -- yes or unsure --> X2[no claim]
    I -- none --> CL[Claim: crossed without<br/>zebra crossing or traffic light]
    CL --> L[Stage 3 VLM + country rule set<br/>from Global_Jaywalking_Laws.pdf]
    L --> J[JAYWALKING /<br/>NOT_JAYWALKING /<br/>INSUFFICIENT_EVIDENCE]
```

Each stage answers one question, and a claim needs every stage to agree. Any doubt means no claim.

1. **Stage 1: potential crossings, exactly crowd-city's crossing decision.** YOLO11x detects people and BoT-SORT (`configs/botsort.yaml`, identical to crowd-city's tracker) follows them. Then the decision of [crowd-city](https://github.com/crowd-dataset/crowd-city) (its default `crossing_rule: road_crossing`, copied at commit 340875e, with nothing added) proposes the people who walk across the road in front of the camera:
   * **Track joining:** a pedestrian walking sideways who is lost for up to 4 s behind a vehicle and returns under a new id gets one id again (`crowd_city_track_joining.py`).
   * **Box candidates:** the track passes in front of the camera (through the middle strip) or steps out there, moves sideways far enough, and changes size slowly. Riders and tracks that only move with the camera are dropped (`crowd_city_detection.py`).
   * **Feet on the road:** SegFormer reads the surface under the feet at sampled frames (1 Hz, 4 Hz where the track enters and leaves the road), and the person must walk at a plausible pace (`crowd_city_road_crossing.py`, applied to a clip by `crowd_city_road_rule.py`).
   * **The picture itself:** a person carried across the image by a turning camera, or a fast mover that cannot be verified, is dropped.

   ![Stage 1: one track accepted and one rejected](docs/images/stage1_example.jpg)

   Scored alone against JAAD's labels on 309 videos (no VLM; `scripts/crossing/evaluate_crowd_city_crossing.py`), it accepts 152 tracks, 147 of them a pedestrian JAAD marks as crossing: precision 96.7% (98.7% if the 3 unverifiable bystanders are left out). It finds 144 of the 462 JAAD crossers (recall 31.2%), and 25 of the 111 crossers with no zebra crossing and no traffic light.

   ![crowd-city's crossing decision on JAAD](docs/images/stage1_crowd_city.png)

   crowd-city's older box-only detector (`crowd_city_crossing_rule: "detector"`, also with joining) accepts 217 tracks (precision 94.0%) and finds 204 of 462 (44.2%), 40 of the 111, so `road_crossing` trades recall for precision. 14 of the 23 correct claims in the results below are still proposed. Only these snippets go further: the VLM never sees the full footage.
2. **Stage 2: the VLM checks the snippet** (Qwen3-VL-8B-Instruct).
   * **Crossing check** (prompt `v3`): does the person walk across the road the camera car is driving on, in front of the car? Crossing a side street or another road is not of interest. Only a clear YES continues.
   * **Infrastructure check** (prompt `zebra_light_v5`): is there a zebra crossing, a traffic light, or a pedestrian crossing sign? This prompt never judges the person. A fixed policy then requires every infrastructure answer to be NO, for this person and for every other crossing person in the clip.
3. **Stage 3: the law.** Whether such a crossing is jaywalking depends on the country. A separate step (`scripts/law/run_jaywalking_law.py`) retrieves the rule set of the video's country from `Global_Jaywalking_Laws.pdf` (51 countries, plus a hand-written Bangladesh set), asks the VLM YES, NO, or UNKNOWN on each numbered condition (plus any hand-added `supplementary` condition of that country), and computes the label from the rule set's decision rule. The model never chooses the label.

After a run, an optional **approach review** (`scripts/review/run_approach_review.py`) looks at frames from a few seconds before each claimed crossing and flags a zebra crossing on the road ahead that the crossing window itself misses. It is a flag for a manual look, not a veto: nothing is dropped.

## What the VLM sees

For every accepted crossing, six moments are sampled from the crossing itself plus half a second either side. Each moment is turned into several views, so that small markings, signals, and signs are visible at near full resolution. Each VLM call sees four of the six moments.

![The evidence views of one moment](docs/images/evidence_views.jpg)

* **Full scene** and **trajectory map** (the path of the feet as a yellow line): used by the crossing check and stage 3.
* **Target detail**: a close-up of the person.
* **Crossing close-up** and **road ahead**: full resolution crops of the road around the feet, used for zebra crossings.
* **Control tiles**: six overlapping crops of the upper scene, used for traffic lights and crossing signs.

A person stage 1 proposed, but who only walks along the pavement, is dropped by the crossing check:

![Rejected by the crossing check](docs/images/rejected_example.jpg)

A real crossing at a zebra crossing is stopped by the infrastructure check:

![Stopped by the infrastructure check](docs/images/infrastructure_example.jpg)

Stage 3 output for one claim (from `jaywalking_law/verdicts.jsonl`):

```json
{"video_id": "video_0084", "person_id": 2, "country": "CAN", "label": "JAYWALKING",
 "reason": "All required conditions met",
 "verdicts": {"CAN-R1": "YES", "CAN-R2": "YES", "CAN-R3": "YES"},
 "verdict_sources": {"CAN-R1": "vlm", "CAN-R2": "pipeline", "CAN-R3": "vlm"},
 "evidence_summary": "CAN-R1: The pedestrian is on a public road ... CAN-R3: The pedestrian crosses outside a designated crossing ...",
 "legal_basis": "Illegal (Provincial Highway Traffic Acts)"}
```

## How it is evaluated

The claim the method makes ("this person crossed without a zebra crossing and without a traffic light") must be true every time, so the evaluation measures **the precision of the claims** and how many real cases they find.

`scripts/jaad/run_jaad_person_audit.py` runs stages 1 and 2 over the saved tracks of a JAAD split and matches every claimed person to a JAAD pedestrian (box overlap of at least `jaad_match_iou` on at least `jaad_min_match_frames` frames). A claim is

* **confirmed** when that pedestrian has a JAAD crossing label and JAAD's per frame scene annotations mark no pedestrian crossing (`ped_crossing`) and no traffic light on its crossing frames,
* **wrong** when JAAD says the pedestrian is not crossing, or marks a pedestrian crossing or traffic light,
* **unverifiable** when the person is a JAAD bystander without behaviour labels, or no JAAD pedestrian. Unverifiable claims count as wrong, so the reported precision is a lower bound.

**Eligible crossers** are the JAAD pedestrians the method should find: crossing, with no pedestrian crossing and no traffic light on their crossing frames. Recall is confirmed claims over eligible crossers. The precision is reported with a one sided 95% Clopper-Pearson lower bound, because with few claims "100%" alone says little.

Claims that JAAD cannot settle were reviewed by hand and recorded in `data/claim_review.csv`.

## Results

The numbers below were measured with crowd-city's box-only detector (`crowd_city_crossing_rule: "detector"`, with track joining off). Stage 1 now defaults to crowd-city's `road_crossing` rule, whose crossing decision alone has precision 96.7% and recall 31.2% on JAAD (see Stage 1 under How it works); it proposes 14 of the 23 correct claims, and the full pipeline has not been rerun with it yet.

On all three JAAD splits (train, val, and test; 309 videos):

![Where eligible crossers are lost](docs/images/evaluation_funnel.png)

| JAAD split | Claims | Correct | Eligible crossers found |
| --- | ---: | ---: | ---: |
| Test (117 videos) | 8 | 8 | 7 of 39 |
| Train (165 videos) | 13 | 13 | 13 of 65 |
| Val (27 videos) | 2 | 2 | 2 of 7 |
| **All** | **23** | **23** (95% lower bound 87.8%) | **22 of 111 (20%)** |

* 22 claims are confirmed by JAAD. The 23rd (`video_0092`) JAAD marks as "traffic light in view", but the light is far from where the person crosses; manual review: correct.
* Most eligible crossers are lost in stage 1: the older box-only crowd-city detector proposed 40 of the 111 (the current `road_crossing` decision finds 25 of them, see Stage 1). The VLM crossing check then rejects some real crossers as "walking along the pavement".
* The crossing check prompt (`v3`) was chosen after the test split had been inspected, so the test split is no longer a clean held-out set.
* Stage 3 on the same 23 claims, applying three countries' rules: all `JAYWALKING` under Canada and Ukraine (crossing outside a designated crossing), all `NOT_JAYWALKING` under Australia (no crossing within 20 metres, so crossing there is lawful). JAAD has no per video country, so this checks that the rules are applied, not legal correctness.

### Crossings by country (CROWD samples, stages 1 and 2)

Daytime footage filmed from a car, run through stages 1 and 2 with the VLM at full 16-bit precision (`vlm_quantization: null`; segments from `scripts/crowd/select_country_sample.py`, seed 0). The six-country sample fills each country to about 100 hours from its capital first (`--capitals-first`: whole source videos in random order), and only when the capital has too few hours from the next biggest cities. South Korea, Vietnam, India, Brazil, Indonesia, Poland, South Africa, Thailand, Türkiye and the United States are a random sample of about 100 hours each. The other 51 countries complete the **67-country set**: every CROWD country with at least 50 hours of daytime car footage (crowd mapping a1c18b39), each a random sample of 100 hours, or all of its footage when it has less (`select_country_sample.py --hours 100 --seed 0`, samples in `results/selection_67`). The country law (stage 3) is not used in these tables; its verdicts are [below](#stage-3-on-crowd-is-it-jaywalking-in-law). A crossing counts as
**without zebra crossing or traffic light** (jaywalking in the table) when stage 1 finds it and the VLM confirms it as a crossing and finds neither a zebra crossing, a traffic light
nor a crossing sign. 18,019 of the 20,962 planned segments finished: 4,526 of 4,684 in the first 16 countries, and 13,493 of 16,278 in the 51 others, which ran on Spike (TU/e's Run:ai cluster, B200 GPUs) and the DGX Spark. The runs are merged with each segment counted once.

**Withdrawn segments.** Of the 18,019 analysed segments, 52 (9.9 hours, 0.18% of the hours; 213 crossings at a marking, 23 cases of jaywalking) are left out of every analysis because their detection files were removed from the CROWD data set on 8 December 2026, after the runs (9 November to 2 December 2026), so that every analysed segment can be reproduced from the data set; the 15 street-audit windows drawn on them are left out too. They are listed in [`configs/excluded_segments.csv`](configs/excluded_segments.csv) and removed by `scripts/crowd/exclusions.py`, which the analysis scripts use when they read the run summaries. That leaves 17,967 segments (5,394 hours in 67 countries). With the 52 segments the estimates differ at most in the last reported digit, except one sensitivity analysis whose sample changes (the map test on the localities with more typed crossing nodes).

**The final data.** All counts, rates and models in this README are the final data, which applies further rules to the 17,967 segments:

* **Labels corrected where the detection files were mistimed.** In some segments the detection file had been cut from a longer one at the nominal instead of the exact frame rate, so its boxes ran three frames or more ahead of or behind the pictures. Where a comparison of boxes and pictures confirmed a corrected pairing, stage 2 judged those crossings again on correctly paired pictures, and the new labels replace the old ones (`configs/box_timing_corrected_labels.csv`).
* **Segments that could not be paired:** 8 segments (3.5 hours) in which no pairing fitted or the video could not be read are left out (`configs/box_timing_left_out.csv`).
* **Videos reported as played at altered speed:** the 6 videos reported during the check by hand (one analysed segment each, 2.5 hours) are left out (`configs/playback_speed_reports.csv`).
* **Videos no longer in the footage list:** 2 videos that are no longer in the CROWD mapping, one removed by its maintainers as sped up and one without a recorded reason (0.8 hours), are left out (`configs/mapping_removed_videos.csv`).
* **Sped-up or slowed stretches:** 79 stretches in 44 segments (1.3 hours, with 6 stage-1 crossings and 4 audit windows) in which the data set's scan of playback speed, which compares the camera clock shown in the picture with the video's time, confirmed that the video ran faster or slower than the clock, are cut out of their segments (`configs/playback_speed_stretches.csv`).

The final data has 17,951 segments (5,386 hours in 67 countries): 4,513 (1,536 hours) in the first 16 countries and 13,438 (3,850 hours) in the 51 others; 85,251 crossings detected in stage 1, 60,000 at a marking, 8,009 without one, 16,847 rejected by the VLM and 395 uncertain. The rules and their lists are in `configs/final_rules.json`, which is in force (`"in_force": true`), and `scripts/crowd/exclusions.py` applies them whenever an analysis script reads the run summaries, the per-person table or the audit windows; the environment variable `CROWD_FINAL_RULES=off` reads the run as counted instead (17,967 segments). `scripts/crowd/final_data.py --output-dir <folder> --parts build` writes the effect of each rule, step by step, to `steps.csv`.

| Country | Segments | Hours | Crossings detected (stage 1) | At a zebra crossing or light | Rejected by the VLM (not a crossing) | Jaywalking | Jaywalking per hour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| China | 220 | 96.3 | 2110 | 1903 | 188 | 19 | 0.20 |
| Japan | 205 | 100.6 | 3878 | 3625 | 240 | 13 | 0.13 |
| Bangladesh | 294 | 95.0 | 2182 | 99 | 1174 | **900** | **9.47** |
| France | 314 | 95.9 | 3547 | 3048 | 449 | 49 | 0.51 |
| Sweden | 370 | 99.1 | 2316 | 2003 | 234 | 67 | 0.68 |
| Denmark | 240 | 97.3 | 2854 | 2413 | 367 | 62 | 0.64 |
| South Korea | 185 | 100.1 | 1367 | 1205 | 138 | 23 | 0.23 |
| Vietnam | 329 | 99.9 | 913 | 241 | 554 | **115** | **1.15** |
| India | 467 | 99.4 | 988 | 221 | 513 | **248** | **2.49** |
| Brazil | 246 | 86.1 | 909 | 720 | 135 | 43 | 0.50 |
| Indonesia | 369 | 97.7 | 581 | 133 | 371 | 75 | 0.77 |
| Poland | 277 | 98.9 | 1533 | 1352 | 138 | 43 | 0.43 |
| South Africa | 387 | 96.7 | 822 | 497 | 230 | 94 | 0.97 |
| Thailand | 239 | 97.8 | 479 | 203 | 212 | 62 | 0.63 |
| Türkiye | 185 | 80.9 | 1038 | 646 | 250 | **135** | **1.67** |
| United States | 186 | 94.0 | 1445 | 1310 | 110 | 25 | 0.27 |
| *Added in the 67-country set* | | | | | | | |
| Algeria | 58 | 13.5 | 364 | 105 | 100 | **158** | **11.72** |
| Argentina | 279 | 96.8 | 2006 | 1769 | 181 | 54 | 0.56 |
| Australia | 215 | 77.4 | 778 | 706 | 57 | 13 | 0.17 |
| Austria | 449 | 90.5 | 1096 | 877 | 131 | 85 | 0.94 |
| Azerbaijan | 139 | 41.0 | 521 | 371 | 81 | **61** | **1.49** |
| Belarus | 339 | 94.8 | 1053 | 971 | 64 | 12 | 0.13 |
| Belgium | 199 | 49.2 | 1005 | 823 | 136 | 40 | 0.81 |
| Bosnia and Herzegovina | 317 | 57.7 | 956 | 825 | 100 | 29 | 0.50 |
| Bulgaria | 407 | 92.0 | 1201 | 976 | 122 | 81 | 0.88 |
| Cambodia | 229 | 99.6 | 453 | 88 | 298 | 66 | 0.66 |
| Canada | 247 | 82.0 | 1810 | 1602 | 138 | 60 | 0.73 |
| Chile | 94 | 25.0 | 491 | 405 | 56 | **30** | **1.20** |
| Croatia | 282 | 64.3 | 652 | 550 | 88 | 12 | 0.19 |
| Cyprus | 266 | 64.8 | 184 | 84 | 73 | 24 | 0.37 |
| Czechia | 237 | 95.0 | 1922 | 1615 | 232 | 61 | 0.64 |
| Egypt | 162 | 49.9 | 487 | 115 | 157 | **215** | **4.31** |
| Estonia | 258 | 52.7 | 634 | 519 | 74 | 28 | 0.53 |
| Finland | 270 | 97.1 | 1475 | 1273 | 149 | 36 | 0.37 |
| Gambia | 335 | 76.4 | 2099 | 231 | 731 | **1129** | **14.77** |
| Germany | 276 | 92.8 | 1857 | 1607 | 188 | 58 | 0.62 |
| Greece | 193 | 56.6 | 735 | 530 | 103 | **89** | **1.57** |
| Hong Kong | 143 | 30.8 | 1520 | 1367 | 134 | 13 | 0.42 |
| Hungary | 171 | 64.0 | 1092 | 1003 | 73 | 16 | 0.25 |
| Iran | 212 | 75.6 | 324 | 109 | 123 | **90** | **1.19** |
| Ireland | 381 | 94.9 | 1102 | 942 | 135 | 23 | 0.24 |
| Italy | 291 | 95.0 | 2056 | 1667 | 338 | 47 | 0.49 |
| Jordan | 284 | 69.2 | 384 | 75 | 157 | **142** | **2.05** |
| Malaysia | 355 | 93.8 | 390 | 187 | 118 | 82 | 0.87 |
| Mexico | 278 | 95.1 | 1609 | 993 | 402 | **209** | **2.20** |
| Mongolia | 173 | 65.8 | 1155 | 934 | 120 | **81** | **1.23** |
| Myanmar | 354 | 98.7 | 1737 | 641 | 737 | **355** | **3.60** |
| Netherlands | 396 | 86.0 | 1384 | 1031 | 286 | 61 | 0.71 |
| New Zealand | 402 | 86.4 | 854 | 786 | 47 | 21 | 0.24 |
| Nigeria | 269 | 62.6 | 687 | 104 | 327 | **256** | **4.09** |
| Norway | 290 | 98.6 | 1469 | 1270 | 169 | 20 | 0.20 |
| Pakistan | 281 | 95.9 | 1726 | 117 | 1133 | **475** | **4.95** |
| Philippines | 325 | 95.3 | 1469 | 506 | 699 | **258** | **2.71** |
| Portugal | 218 | 77.7 | 1080 | 851 | 188 | 36 | 0.46 |
| Romania | 318 | 87.9 | 1006 | 913 | 62 | 18 | 0.20 |
| Russia | 285 | 99.7 | 1561 | 1420 | 87 | 34 | 0.34 |
| Singapore | 279 | 91.0 | 1260 | 1150 | 97 | 9 | 0.10 |
| Spain | 351 | 96.3 | 3142 | 2720 | 375 | 41 | 0.43 |
| Switzerland | 296 | 82.5 | 1885 | 1635 | 187 | 55 | 0.67 |
| Syria | 343 | 84.8 | 2088 | 142 | 1054 | **885** | **10.43** |
| Taiwan | 102 | 36.9 | 363 | 314 | 49 | 0 | 0.00 |
| Uganda | 104 | 40.0 | 823 | 37 | 581 | **205** | **5.13** |
| Ukraine | 293 | 84.4 | 1114 | 945 | 102 | 47 | 0.56 |
| United Arab Emirates | 263 | 82.5 | 486 | 346 | 78 | 52 | 0.63 |
| United Kingdom | 215 | 83.5 | 1980 | 1656 | 262 | 58 | 0.69 |
| Uzbekistan | 171 | 44.7 | 369 | 290 | 44 | 21 | 0.47 |
| Venezuela | 344 | 81.6 | 395 | 188 | 121 | **85** | **1.04** |

The table is also in [`docs/crossings_by_country.csv`](docs/crossings_by_country.csv). The tables in `docs` are made in two steps: `scripts/crowd/summarise_runs.py` summarises the finished runs on each machine where they are (counts per segment and movement aggregates; no boxes or video are copied), and `scripts/crowd/country_tables.py` merges those summaries, counting each segment once. The figures below are clickable: each opens an interactive version (hover for the values).

[![Total crossings against jaywalking crossings](docs/images/crossings_scatter.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/crossings_scatter.html)

The scatter plot (`scripts/crowd/plot_crossing_scatter.py`) puts the jaywalking crossings on the X axis and all crossings detected on the Y axis, one point per country. Filled points are this 16-bit run; open grey points are the earlier run with the VLM in 4-bit mode, with an arrow from each to the same country's 16-bit point (India and the seven countries added last were only run at 16 bits). Labels that would overlap a point or another label are moved away and joined to their point by a thin line. The same plot per hour of footage:

[![Crossings per hour of footage](docs/images/crossings_scatter_per_hour.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/crossings_scatter_per_hour.html)

Per country, the crossings detected, those at a zebra crossing or light, and the jaywalking ones (`scripts/crowd/plot_country_crossings.py`):

[![Crossings per country, six countries](docs/images/six_countries_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/six_countries_crossings.html)

[![Crossings per country, South Korea and Vietnam](docs/images/korea_vietnam_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/korea_vietnam_crossings.html)

[![Crossings in India](docs/images/india_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/india_crossings.html)

[![Crossings per country, the seven countries added last](docs/images/seven_countries_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/seven_countries_crossings.html)

The 51 countries added for the 67-country set, in alphabetical order:

[![Crossings per country, 67-country set, Algeria to Bulgaria](docs/images/new_countries_1_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/new_countries_1_crossings.html)

[![Crossings per country, 67-country set, Cambodia to Finland](docs/images/new_countries_2_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/new_countries_2_crossings.html)

[![Crossings per country, 67-country set, Gambia to Jordan](docs/images/new_countries_3_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/new_countries_3_crossings.html)

[![Crossings per country, 67-country set, Malaysia to Norway](docs/images/new_countries_4_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/new_countries_4_crossings.html)

[![Crossings per country, 67-country set, Pakistan to Switzerland](docs/images/new_countries_5_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/new_countries_5_crossings.html)

[![Crossings per country, 67-country set, Syria to Venezuela](docs/images/new_countries_6_crossings.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/new_countries_6_crossings.html)

* The three right-hand counts add up to the detected crossings, except for 395 crossings the VLM left `UNCERTAIN` (67 of them in the first sixteen countries; per country in the `uncertain` column of `docs/jaywalking_rates.csv`). "Rejected by the VLM" means stage 1 flagged the person but the VLM crossing check answered NO to "is this person walking across the road?" (typically a person on the pavement, walking along the road or riding a bike or motorbike), so the person is not counted as a crossing and is never judged for a zebra crossing or light, and counts in neither of the other two columns. The jaywalking column is therefore a lower bound if the VLM wrongly rejected real crossings, and "Crossings detected" is an upper bound on the real crossings (detected minus rejected); Uganda (71%), Cambodia (66%), Pakistan (66%), Indonesia (64%) and Vietnam (61%) have the most.
* Gambia stands out with 14.8 jaywalking crossings per hour of footage, then Algeria with 11.7 (from only 13.5 hours, see below), Syria with 10.4 and Bangladesh with 9.5; next come Uganda (5.1), Pakistan (5.0), Egypt (4.3), Nigeria (4.1), Myanmar (3.6), the Philippines (2.7), India (2.5), Mexico (2.2) and Jordan (2.1). 46 of the 67 countries have fewer than 1.0 per hour, and Taiwan none in 37 hours. Hong Kong has the most crossings per hour of footage (49), then Japan (39) and France (37), almost all at a zebra crossing or a traffic light. Bangladesh has only about 96 hours of daytime car footage in the mapping and only 12.6 of them are Dhaka (Sylhet has 69), so its rate describes Sylhet more than the capital.
* 158 of the 4,684 segments failed after retries: 116 without a precomputed track file, 33 whose video could not be opened, 6 where the file server kept failing and 3 whose video is not on the file server. That is why most countries are a few hours under 100, and Brazil (41 failed, 86.1 h) and Türkiye (41 failed, 80.9 h) clearly so: most of their failed segments have no CROWD track file (the failed segments are listed in each run's `errors.csv`). In the 51 countries added last, 2,785 of the 16,278 segments failed: 2,230 without a precomputed track file, 535 whose video could not be read, 18 where the file server kept failing and 2 where the VLM did. Missing track files leave large gaps in a few countries, whose rates rest on less footage: Algeria 58 of 216 segments (13.5 h), Hong Kong 143 of 388 (30.8 h), Taiwan 102 of 251 (36.9 h), Uganda 104 of 261 (40.0 h), Chile 94 of 169 (25.0 h) and Egypt 162 of 270 (49.9 h). These runs first searched only the `tue4` and `tue5` folders of the file server; the videos they reported missing were in `tue3` and `tue2`, so all five folders are searched now (`crowd_ftp_aliases`) and the affected segments were run again (for Mexico and Bulgaria, split over several workers; their results are in `results/<country>_p<n>_16bit`).
* The hours of the finished segments are Tokyo 100.6; Paris 95.9; Copenhagen 97.3; Stockholm 97.5 and Gothenburg 1.6; Beijing 44.2, Shanghai 33.1 and Shenzhen 18.9; Sylhet 68.8, Dhaka 12.6 and 22 other Bangladeshi towns; Seoul 40.1, Busan 29.2 and 33 other South Korean cities; Hanoi 80.9 and 14 other Vietnamese places; Mumbai 21.0, New Delhi 13.4, Kolkata 13.1 and 96 other Indian places; São Paulo 36.1, Rio de Janeiro 24.0 and 48 other Brazilian places; Jakarta 46.1, Yogyakarta 16.2 and 62 other Indonesian places; Warsaw 52.3 and 95 other Polish places; Cape Town 62.9, Johannesburg 13.6 and 47 other South African places; Bangkok 78.1 and 24 other Thai places; Istanbul 48.3, Ankara 7.5 and 46 other Turkish places; Chicago 22.0, New York 20.1 and 75 other US places. The 51 countries added last are random samples of each whole country, so they mix cities and towns as the footage does. The counts are not checked by hand; `scripts/crowd/make_verification_clips.py` cuts a random sample of clips, with the person's box drawn, to check them by eye.
* **4-bit against 16-bit.** The earlier run ([`docs/crossings_by_country_4bit.csv`](docs/crossings_by_country_4bit.csv)) used the VLM in 4-bit mode on almost the same segments (India and the seven countries added last were only run at 16 bits, so they are not in this comparison). The 16-bit column is the final data (without the withdrawn segments, 8 in these countries, and with the rules above); the 4-bit column is as it was run. The 16-bit VLM rejects fewer of the people stage 1 flags (3,344 against 3,907) and labels more crossings as jaywalking in every country (1,248 against 813; Bangladesh 900 against 596). Bangladesh and Vietnam have the highest rates in both, and the per-hour order of the other six changes a little. The 4-bit South Korea and Vietnam run was made earlier, and stage 1 found somewhat fewer crossings in it (Vietnam 749 against 913), so for those two countries the points also move up. Per country, 4-bit / 16-bit:

| Country | Segments, 4-bit / 16-bit | Crossings detected | Jaywalking | Jaywalking per hour | Rejected by the VLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| China | 221 / 220 | 2,110 / 2,110 | 11 / 19 | 0.11 / 0.20 | 11.1% / 8.9% |
| Japan | 205 / 205 | 3,878 / 3,878 | 7 / 13 | 0.07 / 0.13 | 6.9% / 6.2% |
| Bangladesh | 287 / 294 | 2,102 / 2,182 | 596 / 900 | 6.46 / 9.47 | 66.6% / 53.8% |
| France | 319 / 314 | 3,551 / 3,547 | 40 / 49 | 0.42 / 0.51 | 16.7% / 12.7% |
| Sweden | 370 / 370 | 2,318 / 2,316 | 40 / 67 | 0.40 / 0.68 | 14.5% / 10.1% |
| Denmark | 240 / 240 | 2,854 / 2,854 | 28 / 62 | 0.29 / 0.64 | 16.5% / 12.9% |
| South Korea | 185 / 185 | 1,344 / 1,367 | 7 / 23 | 0.07 / 0.23 | 10.8% / 10.1% |
| Vietnam | 330 / 329 | 749 / 913 | 84 / 115 | 0.84 / 1.15 | 61.9% / 60.7% |
| **All** | 2,157 / 2,157 | 18,906 / 19,167 | 813 / 1,248 | 1.04 / 1.59 | 20.7% / 17.4% |

* "Korea" is South Korea; North Korea has only 2.4 hours of footage in the mapping.

### Jaywalking rates with 95% intervals

The rate of crossings without a marking per hour of footage, with a 95% interval from a bootstrap over segments (4,000 resamples), and what the crossings stage 1 detected turned out to be. The numbers, with the intervals and the share of judged crossings without a marking (Wilson interval), are in [`docs/jaywalking_rates.csv`](docs/jaywalking_rates.csv).

[![Jaywalking rate per country with 95% intervals, and what the detected crossings were](docs/images/jaywalking_rate.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/jaywalking_rate.html)

| Country | Jaywalking per hour (95% interval) | Share of judged crossings without a marking (95% interval) | Rejected by the VLM |
| --- | ---: | ---: | ---: |
| Gambia | **14.77** (12.41–17.53) | **83.0%** (80.9–84.9) | 34.8% |
| Algeria | **11.72** (6.83–17.26) | **60.1%** (54.1–65.8) | 27.5% |
| Syria | **10.43** (8.74–12.09) | **86.2%** (83.9–88.2) | 50.5% |
| Bangladesh | **9.47** (8.10–10.91) | **90.1%** (88.1–91.8) | 53.8% |
| Uganda | **5.13** (3.37–7.05) | **84.7%** (79.6–88.7) | 70.6% |
| Pakistan | **4.95** (3.80–6.19) | **80.2%** (76.8–83.2) | 65.6% |
| Egypt | **4.31** (2.66–6.24) | **65.2%** (59.9–70.1) | 32.2% |
| Nigeria | **4.09** (3.25–5.03) | **71.1%** (66.2–75.6) | 47.6% |
| Myanmar | **3.60** (2.90–4.32) | **35.6%** (32.7–38.7) | 42.4% |
| Philippines | **2.71** (2.24–3.21) | **33.8%** (30.5–37.2) | 47.6% |
| India | **2.49** (1.98–3.07) | **52.9%** (48.4–57.4) | 51.9% |
| Mexico | **2.20** (1.53–2.98) | **17.4%** (15.3–19.6) | 25.0% |
| Jordan | **2.05** (1.38–2.84) | **65.4%** (58.9–71.4) | 40.9% |
| Türkiye | **1.67** (1.15–2.28) | **17.3%** (14.8–20.1) | 24.1% |
| Greece | **1.57** (1.06–2.16) | **14.4%** (11.8–17.4) | 14.0% |
| Azerbaijan | **1.49** (0.99–2.06) | **14.1%** (11.2–17.7) | 15.5% |
| Mongolia | **1.23** (0.84–1.68) | 8.0% (6.5–9.8) | 10.4% |
| Chile | **1.20** (0.65–1.81) | 6.9% (4.9–9.7) | 11.4% |
| Iran | **1.19** (0.78–1.69) | **45.2%** (38.5–52.2) | 38.0% |
| Vietnam | **1.15** (0.83–1.51) | **32.3%** (27.7–37.3) | 60.7% |
| Venezuela | **1.04** (0.75–1.38) | **31.1%** (25.9–36.9) | 30.6% |
| South Africa | 0.97 (0.60–1.43) | **15.9%** (13.2–19.1) | 28.0% |
| Austria | 0.94 (0.59–1.38) | 8.8% (7.2–10.8) | 12.0% |
| Bulgaria | 0.88 (0.60–1.21) | 7.7% (6.2–9.4) | 10.2% |
| Malaysia | 0.87 (0.52–1.31) | **30.5%** (25.3–36.2) | 30.3% |
| Belgium | 0.81 (0.51–1.17) | 4.6% (3.4–6.3) | 13.5% |
| Indonesia | 0.77 (0.49–1.10) | **36.1%** (29.8–42.8) | 63.9% |
| Canada | 0.73 (0.43–1.11) | 3.6% (2.8–4.6) | 7.6% |
| Netherlands | 0.71 (0.42–1.04) | 5.6% (4.4–7.1) | 20.7% |
| United Kingdom | 0.69 (0.46–0.94) | 3.4% (2.6–4.3) | 13.2% |
| Sweden | 0.68 (0.31–1.17) | 3.2% (2.6–4.1) | 10.1% |
| Switzerland | 0.67 (0.35–1.06) | 3.3% (2.5–4.2) | 9.9% |
| Cambodia | 0.66 (0.40–0.98) | **42.9%** (35.3–50.8) | 65.8% |
| Czechia | 0.64 (0.36–0.99) | 3.6% (2.8–4.6) | 12.1% |
| Denmark | 0.64 (0.31–1.03) | 2.5% (2.0–3.2) | 12.9% |
| Thailand | 0.63 (0.35–1.02) | **23.4%** (18.7–28.9) | 44.3% |
| United Arab Emirates | 0.63 (0.35–0.99) | **13.1%** (10.1–16.7) | 16.0% |
| Germany | 0.62 (0.27–1.15) | 3.5% (2.7–4.5) | 10.1% |
| Argentina | 0.56 (0.35–0.80) | 3.0% (2.3–3.8) | 9.0% |
| Ukraine | 0.56 (0.33–0.81) | 4.7% (3.6–6.2) | 9.2% |
| Estonia | 0.53 (0.26–0.83) | 5.1% (3.6–7.3) | 11.7% |
| France | 0.51 (0.30–0.76) | 1.6% (1.2–2.1) | 12.7% |
| Bosnia and Herzegovina | 0.50 (0.28–0.77) | 3.4% (2.4–4.8) | 10.5% |
| Brazil | 0.50 (0.32–0.71) | 5.6% (4.2–7.5) | 14.9% |
| Italy | 0.49 (0.30–0.73) | 2.7% (2.1–3.6) | 16.4% |
| Uzbekistan | 0.47 (0.25–0.73) | 6.8% (4.5–10.1) | 11.9% |
| Portugal | 0.46 (0.28–0.66) | 4.1% (2.9–5.6) | 17.4% |
| Poland | 0.43 (0.14–0.94) | 3.1% (2.3–4.1) | 9.0% |
| Spain | 0.43 (0.23–0.67) | 1.5% (1.1–2.0) | 11.9% |
| Hong Kong | 0.42 (0.18–0.70) | 0.9% (0.6–1.6) | 8.8% |
| Finland | 0.37 (0.17–0.61) | 2.8% (2.0–3.8) | 10.1% |
| Cyprus | 0.37 (0.20–0.57) | **22.2%** (15.4–30.9) | 39.7% |
| Russia | 0.34 (0.19–0.52) | 2.3% (1.7–3.2) | 5.6% |
| United States | 0.27 (0.14–0.41) | 1.9% (1.3–2.7) | 7.6% |
| Hungary | 0.25 (0.08–0.46) | 1.6% (1.0–2.5) | 6.7% |
| New Zealand | 0.24 (0.12–0.38) | 2.6% (1.7–3.9) | 5.5% |
| Ireland | 0.24 (0.14–0.36) | 2.4% (1.6–3.6) | 12.3% |
| South Korea | 0.23 (0.12–0.36) | 1.9% (1.3–2.8) | 10.1% |
| Romania | 0.20 (0.10–0.33) | 1.9% (1.2–3.0) | 6.2% |
| Norway | 0.20 (0.12–0.30) | 1.6% (1.0–2.4) | 11.5% |
| China | 0.20 (0.09–0.33) | 1.0% (0.6–1.5) | 8.9% |
| Croatia | 0.19 (0.08–0.30) | 2.1% (1.2–3.7) | 13.5% |
| Australia | 0.17 (0.06–0.30) | 1.8% (1.1–3.1) | 7.3% |
| Japan | 0.13 (0.04–0.25) | 0.4% (0.2–0.6) | 6.2% |
| Belarus | 0.13 (0.06–0.21) | 1.2% (0.7–2.1) | 6.1% |
| Singapore | 0.10 (0.03–0.19) | 0.8% (0.4–1.5) | 7.7% |
| Taiwan | 0.00 (0.00–0.00) | 0.0% (0.0–1.2) | 13.5% |
| **All** | 1.49 | 11.8% | 19.8% |

* Four groups by the share of judged crossings without a marking: Bangladesh, Syria, Uganda, Gambia and Pakistan (80–90%); Nigeria, Jordan, Egypt, Algeria and India (53–71%); sixteen countries from Iran (45%) down to the United Arab Emirates (13%), among them Indonesia, Vietnam, Thailand, Mexico, Türkiye and South Africa; and the other 41 countries (under 10%, 33 of them under 5%).
* By the rate per hour, Gambia (14.8), Syria (10.4) and Bangladesh (9.5) are apart from all others but Algeria, whose interval (6.8–17.3) is wide on its 13.5 hours. Uganda, Pakistan, Egypt and Nigeria (4.1–5.1) come next; from about 1 per hour down the intervals overlap, so that order is not settled by this sample.
* The rate per hour mixes how many people cross with how many of them use a marking; the share separates the two. Hong Kong (49 detected per hour) and Japan (39) have the most crossings and among the lowest shares without a marking (0.9% and 0.4%). Indonesia and Thailand have few crossings (5–6 per hour) but a large share of them without a marking (36% and 23%), so their rates per hour are moderate.
* Uganda, Pakistan, Cambodia, Indonesia, Vietnam, Bangladesh, India and Syria also have the most people rejected by the VLM as not crossing (50–71%, against 6–48% elsewhere): many people walk on the carriageway itself and motorcycles are common there, so more such people pass stage 1.

### Jaywalking and missing crossing infrastructure

Here and in the figures, *jaywalking* is a crossing with no marking or signal in view, whether or not the law forbids it (the law is applied separately, in stage 3), and *crossing infrastructure* is a marked, signalised, raised or grade-separated crossing. Where scenes have no crossing infrastructure, there is more jaywalking. A street scene (segment) counts as *without crossing infrastructure* when someone crossed in it, the marking check judged the crossing, and no crossing in it was at a zebra crossing, traffic light or crossing sign. The counts per country are in [`docs/infrastructure_by_country.csv`](docs/infrastructure_by_country.csv), and the figures are drawn by `scripts/crowd/plot_infrastructure_scatter.py`.

[![Scenes without crossing infrastructure against jaywalking, 67 countries](docs/images/infrastructure_scatter.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/infrastructure_scatter.html)

[![The same without Gambia, Bangladesh and Syria](docs/images/infrastructure_scatter_zoom.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/infrastructure_scatter_zoom.html)

* Over the 67 countries, Pearson r = 0.95 and Spearman ρ = 0.86 (over the first 16, 0.95 and 0.83); without Gambia, Bangladesh and Syria, r = 0.88 and ρ = 0.84. So the relation does not rest on the three countries with the most jaywalking.
* Nigeria and India have about as many scenes without crossing infrastructure as Pakistan (81–91) with about half its jaywalking; Venezuela, Indonesia, Iran and South Africa have many such scenes for little jaywalking. Türkiye, Algeria and Mexico are the exceptions the other way: much jaywalking (135–209) in few scenes without infrastructure (10–24).
* Both counts come from the same marking check, and scenes are counted only where someone crossed, so part of the relation is built in. An audit of the same streets that does not depend on anyone crossing would separate them.

#### Scenes with and without infrastructure

If jaywalking were driven by something that raises crossing everywhere (culture, enforcement), it would rise with the scenes that have crossing infrastructure too. It does not: it follows the scenes without it and falls slightly with the scenes with it. The figures are drawn by `scripts/crowd/plot_infrastructure_trust.py`.

[![Jaywalking against scenes with and without crossing infrastructure, 67 countries](docs/images/infrastructure_with_without.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/infrastructure_with_without.html)

[![The same without Gambia, Syria and Bangladesh](docs/images/infrastructure_with_without_zoom.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/infrastructure_with_without_zoom.html)

| | Scenes without infrastructure | Scenes with infrastructure |
|---|---|---|
| 67 countries | r = 0.95, ρ = 0.86 (p < 0.001) | r = −0.35 (p = 0.004), ρ = −0.40 (p < 0.001) |
| Without Gambia, Syria, Bangladesh | r = 0.88, ρ = 0.84 (p < 0.001) | r = −0.37 (p = 0.003), ρ = −0.35 (p = 0.005) |

Over the first 16 countries the negative correlation was not significant without Bangladesh (ρ = −0.50, p = 0.06); over 67 it is. The two counts add up to the scenes where someone crossed, so part of the negative correlation is built in.

#### Does societal trust moderate it?

Societal trust is the share of people saying "most people can be trusted" (World Values Survey, latest year per country, from [Our World in Data](https://ourworldindata.org/grapher/self-reported-trust-attitudes), in [`docs/trust_by_country.csv`](docs/trust_by_country.csv)); 63 of the 67 countries have it (not Cambodia, Gambia, Syria or the United Arab Emirates; 58 values are from 2020 or later). Countries are split at the median (26%), and a negative-binomial model of jaywalking with the hours of footage as exposure tests infrastructure, trust and their interaction.

[![Missing infrastructure, societal trust and jaywalking, 63 countries](docs/images/infrastructure_trust.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/infrastructure_trust.html)

[![The same without Gambia, Syria and Bangladesh](docs/images/infrastructure_trust_zoom.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/infrastructure_trust_zoom.html)

* The rate goes with infrastructure (p < 0.001, also without Gambia, Syria and Bangladesh): every 10 points more scenes without crossing infrastructure go with 1.48 times as much jaywalking per hour.
* Trust neither adds to it (p = 0.76) nor moderates it (interaction p = 0.22); without Gambia, Syria and Bangladesh, p = 0.81 and 0.23.
* The straight-line slopes differ (0.77 crossings/h per 10 points in the lower-trust half, 0.23 in the higher-trust half), but only because the higher-trust countries sit where infrastructure is good: in proportion, which is what the model compares, the effect is the same in both halves.
* Algeria (11.7 per hour, from only 13 hours of footage), Myanmar and Bangladesh lie furthest above the lines (Türkiye in place of Bangladesh in the figure without Gambia, Syria and Bangladesh); Indonesia, Jordan and Iran furthest below.

#### An independent street audit

The marking check sees a scene only where someone crossed, so its share of scenes without infrastructure is partly built from the crossings it is compared with. The audit avoids this: per country, 50 segments are drawn by hours of footage and 3 random 10-second windows from each (150 windows per country, 10,050 in all, `scripts/crowd/sample_audit_windows.py`, seed 0), chosen without looking at any crossing. Qwen3.8-27B (4-bit) sees 5 frames of each window and fills in the street-audit form of [vlm-street-audit](https://github.com/Shaadalam9/vlm-street-audit) (crossing infrastructure, reason to cross, footways, road type, lanes). A window is *without crossing infrastructure* when the audit codes no crossing infrastructure. 9,994 windows were answered and are in the final data (the frames of 25 could not be read, 15 lie in withdrawn segments, and 16 in footage the final data leave out: 12 in left-out segments and 4 in sped-up or slowed stretches). The model is negative binomial with the hours of footage as exposure; the tables are [`docs/audit_by_country.csv`](docs/audit_by_country.csv) and [`docs/audit_by_city.csv`](docs/audit_by_city.csv), the fitted values [`docs/audit_models.json`](docs/audit_models.json).

[![Jaywalking against the audit, 67 countries](docs/images/audit_country.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/audit_country.html)

[![The same for 166 cities](docs/images/audit_city.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/audit_city.html)

| Level | Units | Jaywalking per 10 points more windows without crossing infrastructure | Spearman ρ with the rate per hour |
| --- | ---: | ---: | ---: |
| Country | 67 | × 1.69 (p < 0.001) | 0.68 (p < 0.001) |
| Country, with log GDP per capita, urban share and road deaths | 64 | × 1.37 (p < 0.001) | |
| City (≥ 9 windows; GEE, cities grouped by country) | 166 in 67 countries | × 1.49 (p < 0.001) | 0.64 (p < 0.001) |
| Segment, within country (country fixed effects) | 3,339 | × 0.95 all against none (p = 0.76) | |

* The audit agrees with the marking check across countries (Spearman ρ = 0.83), so the relation above is not an artefact of counting scenes only where someone crossed.
* It holds with the controls: of them only GDP (p < 0.001) and the urban share (p = 0.04) matter, road deaths do not (p = 0.24). The controls are in [`docs/country_controls.csv`](docs/country_controls.csv) (GDP per capita PPP and urban share from the World Bank via Our World in Data, road deaths from `mapping.csv`; Taiwan and Venezuela lack GDP, so 64 countries).
* It holds between cities, also within the same countries, but not between segments of one country: 3 windows say little about one segment, and people cross where the street as a whole lacks crossings, not only where the camera saw none. The claim is about cities and countries.

**Where people cross.** For each country, the figure sets the share of audited windows with crossing infrastructure in view (open circles) beside the share of judged crossings made with one in view (filled circles), with 95% intervals; if people crossed at random moments of the drive, the two would coincide. In all 67 countries more crossings were made at crossing infrastructure than the streets' share of crossing infrastructure would give, so people use crossings where they exist; where few streets have one, few crossings can be made at one. Countries are ordered by the Qwen audit's share of windows with crossing infrastructure; left Qwen3.8-27B, right Gemma 4 31B. Drawn by `scripts/crowd/primary_figures.py` (`python scripts/crowd/redo_all.py --only primary_figures`).

[![Share of street windows with crossing infrastructure and share of crossings made at one, 67 countries](docs/images/crossing_shares_by_country.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/crossing_shares_by_country.html)

More people on the street means more crossings of every kind, so hours of footage may not be the right exposure. The result holds when the exposure is the people tracked or all crossings detected in stage 1 (the latter models the share of crossings that are jaywalking), and when pedestrians per hour is added as a covariate (in `audit_models.json`, `robustness`):

| Exposure | Country (67) | City (166, GEE) |
| --- | ---: | ---: |
| Hours of footage (main model) | × 1.69 | × 1.49 |
| People tracked | × 1.58 | × 1.46 |
| Crossings detected in stage 1 | × 1.81 (× 1.60 with the controls, 64 countries) | × 1.65 |
| Hours, with log pedestrians per hour as a covariate | × 1.58 | × 1.46 |

All p < 0.001. Pedestrians per hour itself matters (p < 0.001), but does not take the place of the audit.

No single country or region carries the result. The table refits the country model (plain, and with GDP, urban share and road deaths) and the city model without the three countries with the highest rates (Gambia, Algeria, Syria) and without each continent in turn (a country counted in the continent most of its cities are in):

| Left out | Countries | Country | Country, controlled | City (GEE) |
| --- | ---: | ---: | ---: | ---: |
| Nothing (main models) | 67 | × 1.69 | × 1.37 | × 1.49 |
| Gambia, Algeria, Syria | 64 | × 1.55 | × 1.31 | × 1.40 |
| Africa | 61 | × 1.57 | × 1.28 | × 1.43 |
| Asia | 43 | × 1.69 | × 1.38 | × 1.46 |
| Europe | 39 | × 1.83 | × 1.47 | × 1.51 |
| North America | 64 | × 1.71 | × 1.38 | × 1.55 |
| Oceania | 65 | × 1.70 | × 1.40 | × 1.50 |
| South America | 63 | × 1.72 | × 1.36 | × 1.50 |

All p < 0.001. Leaving out one country at a time, the ratio stays between × 1.64 and × 1.72 (× 1.29 to × 1.39 with the controls, all p < 0.001).

**City controls.** The city model holds with each city's population (CROWD mapping), its pedestrians per hour, the audit's road mix (shares of windows on roads of 4 or more lanes, on motorways, with transit stops, in urban areas) and the country's GDP, urban share and road deaths: × 1.35 per 10 points (158 cities in 64 countries, p < 0.001), and × 1.35 with the metro area's product per person added (95 cities with it, p < 0.001). Comparing cities only with others in their own country (country fixed effects, 148 cities in the 49 countries with two or more) gives × 1.14 (p = 0.02), and × 1.25 with the city controls (p < 0.001). Of the controls only pedestrians per hour is clearly related to the rate (in `audit_models.json`, `city_controlled`).

**Why segments show no effect.** Within a country, the three windows of one segment agree little beyond chance (ICC 0.13), so a segment's share of windows without crossing infrastructure has a reliability of about 0.31 (Spearman-Brown) and any segment-level effect is mostly hidden by noise. At the window itself the audit does predict crossings: cases of jaywalking that start within 15 s of a window the audit codes without crossing infrastructure are × 3.5 as frequent as near a window with one (country fixed effects, p < 0.001), and × 2.4 when the window is compared with the other windows of its own segment (p = 0.03). Marked crossings fall where there is no crossing infrastructure (× 0.16), as stage 2's definition implies. The crossings are those of the run each summary counted (a segment run more than once contributes one run; `scripts/crowd/counted_runs.py`), and none of the audited segments is left out. `scripts/crowd/audit_within.py` writes these to `docs/audit_within.json` (margins of 0, 5, 15 and 30 s, with 95% intervals).

**Second audit model.** Gemma 4 31B (`google/gemma-4-31B-it-qat-w4a16-ct`, same prompt, schema, frames and settings; `spike/audit_queue.sh` with `MODEL=gemma4-31b RUN=gemma`) coded 8,515 windows; 8,478 in all 67 countries have answers from both models and are in the final data (the rest lacked complete frames when they were cut again, or lie in footage the final data leave out). The models agree on whether a window has crossing infrastructure in 90.5% of windows (Cohen's κ = 0.78; infrastructure classes κ = 0.66, crossing demand κ = 0.79) and find similar shares without one (69% against 67%). With Gemma's audit the country ratio is × 1.72 per 10 points (× 1.37 with controls) and the city ratio × 1.56 (× 1.36 with city controls), against × 1.69, × 1.36, × 1.54 and × 1.37 with Qwen on the same windows (all p < 0.001). Within country it is weaker: × 1.13 (p = 0.09), × 1.19 with city controls (p = 0.005), against × 1.20 (p = 0.002) with Qwen. Agreement in `docs/audit_gemma_agreement.json`, models in `docs/audit_models_gemma.json`.

**Streets or culture.** In the 60 countries with all five measures, the audited share without crossing infrastructure, GDP per capita, the urban share, road deaths and societal trust together explain 61% of the variance of the log jaywalking rate. Of the explained part (Shapley decomposition), the street and income take about the same share (37% and 35%; alone each explains 51% of the variance), road deaths 10%, trust 9% and the urban share 9%. Trust adds nothing once the street and controls are in (× 0.99 per 10 points, p = 0.85), and does not track which countries cross more or less than their streets predict (ρ = −0.08). In the 45 countries with a rule set, a statutory offence makes no difference (× 1.19, p = 0.40); an enforcement rating of strict or moderate goes with × 0.75 (p = 0.08). `scripts/crowd/streets_or_culture.py` writes `docs/streets_or_culture.json` and the per-country `docs/streets_or_culture_countries.csv`; the figure from `scripts/crowd/plot_streets_culture.py`.

[![streets_or_culture](docs/images/streets_or_culture.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/streets_or_culture.html)

**Pedestrian deaths.** WHO's pedestrian deaths per 100,000 (road death rate × pedestrian share, 2016; `docs/who_pedestrian_deaths.csv`, 52 of the 67 countries) rise with jaywalking (ρ = 0.28) and with the audited share without crossing infrastructure (ρ = 0.41), but neither relation holds with log GDP per capita and the urban share in the model. `scripts/crowd/pedestrian_deaths.py` writes `docs/pedestrian_deaths.json`.

The VLM's codes are checked by hand on 5 windows per country (335, seed 0) with `scripts/crowd/make_audit_check.py`: a page that asks the audit's crossing-infrastructure and crossing-demand questions without showing the VLM's answer, and Cohen's κ of each rater against the VLM and between raters.

**Hand check.** Two people answered the jaywalking claims, the audit windows and the "at a marking" labels of the review form (`scripts/review/review_server.py`); a further reviewer settled the items on which they disagreed, and one person answered the law conditions. The scoring is a step of `redo_all.py` (`scripts/review/hand_check.py`; the answer folder, the reviewers and the rule for the reference are inputs in `configs/analysis_inputs.json`: the reference is the answer both reviewers gave, else the settling reviewer's, and an item left undecided has none). Of 268 decided jaywalking claims, 224 were confirmed (precision 0.836 (0.787–0.875)). Against the hand check, the audit's "no infrastructure" has a sensitivity of 0.972 (0.939–0.987) and a specificity of 0.729 (0.642–0.801) with Qwen (κ 0.74) and 0.940 (0.895–0.966) and 0.656 (0.557–0.744) with Gemma (κ 0.63): the audit misses some crossing infrastructure that the reviewers saw, so it overstates the share of streets without it. The law model agrees on 167 of 193 conditions (κ 0.72). Of the decided "at a marking" labels, 16 were crossings without crossing infrastructure, 3.1% (1.1–6.0) weighted by the labels each stands for, most of them in the third of countries with the least crossing infrastructure. The estimates under the forms of label error at these rates are in `hand_check/label_forms_measured.csv` of the run.

### Further checks of the country and city results

These analyses were added after the main results had been seen; each describes an association between places, not an effect.

**Unequal recall.** On JAAD, stage 1 finds a smaller share of the people who cross with no marking or light in view than of those who cross at one (`scripts/crowd/recall_correction.py`). Dividing each unit's counts by these recalls, the country slope of the logit jaywalking share on the logit share of streets without crossing infrastructure goes from 1.74 to 1.76 (1.23 to 1.26 with the controls), the within-country slope from 0.41 to 0.40, and the pooled ψ (odds of crossing at crossing infrastructure against the odds of a street window having it) from 24.7 to 16.6 (Qwen audit). The slopes move only if the recall gap differs between places with much and little crossing infrastructure, which JAAD cannot tell: with the gap changing linearly along the share of streets without crossing infrastructure, the controlled country slope ranges from 1.10 to 1.45.

**ψ against the spacing of mapped crossings and national measures** (`scripts/crowd/psi_drivers.py`). Per standard deviation of the log spacing of mapped marked and signalised crossings, ψ is 0.44 (0.36–0.54) times as high between countries (67 countries; Gemma 0.45 (0.37–0.56)), and 0.64 (0.47–0.86) with log GDP per capita, urban share and road deaths (Gemma 0.59 (0.43–0.82)). Added one at a time beside spacing and the controls, none of the 16 national measures of norms, institutions, enforcement and law passes a Benjamini–Hochberg correction (smallest corrected p 0.30 with Qwen, 0.43 with Gemma). Between localities of a country (at least five audited windows), ψ per within-country standard deviation of log spacing is 0.80 (0.67–0.95) (245 localities) but 0.98 (0.85–1.14) with log population, so within countries it cannot be separated from city size. With the controls the country slope of the logit jaywalking share on the logit street share is 1.23 (1.06–1.39), above 1 (p = 0.008; Gemma 1.48 (1.21–1.75)): ψ is smaller where facilities are scarce.

**Within-country map slope with controls** (`scripts/crowd/city_map_controls.py`). The odds ratio of jaywalking per within-country standard deviation of mapped crossing density is 0.69 (0.63–0.76), 1,166 localities; with log population 0.86 (0.78–0.95), 1,166 localities; with road density, main-road share, the share of typed crossing nodes and log population together 0.81 (0.70–0.95), 1,098 localities; with main-road kilometres as the denominator 0.68 (0.62–0.76), 1,165 localities; among localities of at least 1,000,000 people 0.68 (0.54–0.85), 133 localities (with all controls 0.50 (0.36–0.69)). Population is the CROWD mapping's.

**Upload years** (`scripts/crowd/upload_years.py`; the filming dates are not known). The analysed videos were uploaded from 2006 to 2026, median 2023 weighted by hours, 9.1% of the hours before 2020; the median per country ranges from 2017 to 2026. 301 segments (93.4 hours) have no readable upload date. Per country: `upload_years/upload_years.csv` of the run.

**Where the jaywalking share rises most steeply** (`scripts/crowd/spacing_threshold.py`, exploratory). A spline of the jaywalking share on the log spacing of mapped crossings is curved (p = 0.002 between 1,048 localities with a mapped marked or signalised crossing; p = 0.04 between countries), but the spacing at which it rises most steeply is not stable: 391 m between those localities, the end of the analysed range with all localities, and 11,706 m between countries. No spacing threshold is read from it.

**One definition of crossing infrastructure for the jaywalking share and the audit** (`scripts/crowd/definition_alignment.py`). A crossing counts as at a marking also when only a traffic light is in view (2,088 crossings, 3.5% of those at a marking), whereas a street window with a signal but no crossing counts as without crossing infrastructure, and footbridges are seen only in the audit. With signals and footbridges counted as crossing infrastructure in both shares, the country slope with the controls is 1.30 (1.11–1.50; Gemma 1.43); with crossings at a light alone counted as jaywalking and grade-separated windows without crossing infrastructure, 1.21 (0.99–1.44; Gemma 1.12, 0.95–1.29); with only painted markings counted as crossing infrastructure in both shares (exploratory), 0.76 (0.58–0.94; Gemma 0.75). In every variant the country and within-country slopes stay positive and ψ far above 1; whether the slope exceeds 1 depends on the definition.

**Map against audit** (`scripts/crowd/map_audit_agreement.py`). Mapped crossing density and the audited share of windows with crossing infrastructure agree between countries (Spearman ρ 0.84; Gemma 0.88) but weakly between localities of a country (Pearson r of the values centred on the country means 0.10, −0.16 to 0.32, 148 localities with at least 9 windows; Gemma 0.36, 0.12–0.56, 128). Where they agree, the within-country slope of the logit jaywalking share on the map measure is −0.23 (−0.35 to −0.10, 80 localities; Gemma −0.25), as over all 1,166 localities (−0.25). The audit windows carry no position, so road segments cannot be matched.

**Camera car standing still** (`scripts/crowd/camera_stationary.py`, `scripts/crowd/camera_robustness.py`). The car's state is estimated per second from the tracked boxes of objects other than people in the CROWD detection files, with a rule set on JAAD clips with annotated vehicle motion (area under the ROC curve 0.93 on 100 test clips); the analysis reads these states from a stored result. The car stood in 46% of the footage, during 77% of the time around crossings at a marking and 50% around jaywalking. Leaving out footage filmed while it stood, or weighting by the time it moved, lowers ψ (computed from the counts) from 23.9 to 15.0–17.0 (Gemma 27.3 to 17.1–18.8); the country slope is 1.59–1.65 and the within-country slope 0.36–0.43 (Gemma 1.61–1.68 and 0.32–0.44).

### How people move when they cross without a marking

For each person who crossed, with or without a marking, the movement is measured from the boxes of their track. The camera moves and people are at different distances, so movement is measured in the image, in the person's own body height (the median height of their box) per second:

* **Sideways speed**: the person's median sideways speed over the track (the figure shows the mean over people).
* **Stopped mid-crossing**: stood still (below 0.15 body heights per second) for at least 0.5 s after starting to walk and before walking on.
* **Crossed with others**: another person's crossing in the same segment overlapped theirs within 1 s.
* **Vehicles in view**: the mean number of cars, buses, trucks and motorcycles in the CROWD tracks from 1 s before to 1 s after the crossing.

Because these are measured in the image of a moving camera, the two groups are compared only **within** a country, where the footage is alike, and only where there are at least 20 crossings without a marking (56 countries; Australia, Belarus, China, Croatia, Hong Kong, Hungary, Japan, Norway, Romania, Singapore and Taiwan are left out). Movement could be measured for 7,795 crossings without a marking and 56,393 at one. The values with 95% intervals are in [`docs/crossing_movement.csv`](docs/crossing_movement.csv). The movement measures are computed on the run as counted, all 18,019 segments, because the per-crossing values were not kept. They therefore include 355 crossings that are not in the final data (349 in the 68 segments left out since, 6 in stretches cut out) and 48 that the timing correction moved out of their group, and they lack the 254 that it moved into a group. Whatever the values of these crossings, the pooled percentages stay within these ranges: crossed with others 30.8–33.3% without a marking and 69.7–70.5% at one; stopped mid-crossing 8.1–10.7% and 5.8–6.6%. The largest possible changes in one country are in Myanmar without a marking (at most 20 of 316 crossings removed and 48 added; crossed with others 18.0–37.8%, stopped 3.5–23.3%) and Venezuela at a marking (at most 35 of 215 removed; 48.3–67.8% and 0.0–12.8%). The share that crossed with others stays lower without a marking than at one in all 56 countries under every allocation, and no country enters or leaves the 56 compared. Bounds from `scripts/crowd/movement_bounds.py`, in [`docs/movement_bounds.json`](docs/movement_bounds.json) and per country in [`docs/movement_bounds.csv`](docs/movement_bounds.csv).

[![Movement of jaywalkers and of people crossing at a marking, per country](docs/images/crossing_movement.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-jaywalking/blob/main/docs/images/crossing_movement.html)

| Country | People without / at a marking | Crossed with others (%), without / at | Vehicles in view, without / at | Sideways speed (body heights/s), without / at |
| --- | ---: | ---: | ---: | ---: |
| Bangladesh | 852 / 90 | 37 / 47 | 2.1 / 2.4 | 0.69 / 0.74 |
| Vietnam | 109 / 228 | 19 / 54 | 4.7 / 5.2 | 0.74 / 0.77 |
| France | 47 / 2,882 | 26 / 70 | 2.9 / 3.1 | 0.96 / 0.78 |
| Denmark | 58 / 2,276 | 41 / 72 | 2.3 / 2.4 | 0.97 / 0.81 |
| Sweden | 66 / 1,900 | 44 / 77 | 2.1 / 2.1 | 0.88 / 0.79 |
| South Korea | 23 / 1,158 | 26 / 74 | 3.7 / 3.5 | 0.77 / 0.79 |
| India | 242 / 213 | 31 / 49 | 3.4 / 4.0 | 0.75 / 0.79 |
| Brazil | 43 / 682 | 23 / 59 | 4.8 / 3.4 | 0.80 / 0.76 |
| Indonesia | 68 / 129 | 31 / 60 | 3.2 / 4.0 | 0.78 / 0.78 |
| Poland | 42 / 1,298 | 45 / 71 | 2.0 / 2.8 | 0.92 / 0.84 |
| South Africa | 94 / 476 | 21 / 42 | 3.7 / 3.6 | 0.73 / 0.83 |
| Thailand | 58 / 194 | 29 / 64 | 3.5 / 3.8 | 0.72 / 0.74 |
| Türkiye | 135 / 615 | 38 / 66 | 4.6 / 4.0 | 0.80 / 0.79 |
| United States | 25 / 1,241 | 24 / 66 | 4.6 / 4.0 | 1.02 / 0.84 |
| Algeria | 155 / 101 | 39 / 64 | 5.3 / 5.1 | 0.70 / 0.69 |
| Argentina | 54 / 1,694 | 30 / 67 | 4.5 / 4.0 | 0.79 / 0.79 |
| Austria | 82 / 839 | 35 / 70 | 2.7 / 2.5 | 0.78 / 0.80 |
| Azerbaijan | 62 / 363 | 31 / 60 | 6.0 / 5.6 | 0.95 / 0.83 |
| Belgium | 40 / 809 | 25 / 60 | 2.5 / 2.4 | 0.85 / 0.80 |
| Bosnia and Herzegovina | 29 / 809 | 34 / 70 | 3.8 / 3.9 | 0.83 / 0.78 |
| Bulgaria | 80 / 932 | 30 / 66 | 4.2 / 3.9 | 1.01 / 0.88 |
| Cambodia | 63 / 88 | 25 / 41 | 4.9 / 4.9 | 0.75 / 0.86 |
| Canada | 59 / 1,197 | 41 / 71 | 3.5 / 3.1 | 0.79 / 0.80 |
| Chile | 30 / 376 | 13 / 66 | 4.8 / 3.8 | 0.84 / 0.76 |
| Cyprus | 24 / 84 | 21 / 49 | 3.1 / 2.6 | 0.83 / 0.75 |
| Czechia | 61 / 1,540 | 49 / 77 | 3.9 / 2.6 | 0.84 / 0.79 |
| Egypt | 211 / 113 | 35 / 63 | 5.7 / 5.1 | 0.77 / 0.72 |
| Estonia | 28 / 482 | 39 / 63 | 2.1 / 2.9 | 0.84 / 0.84 |
| Finland | 34 / 1,168 | 32 / 66 | 2.1 / 2.0 | 0.83 / 0.76 |
| Gambia | 1,135 / 215 | 38 / 60 | 4.2 / 5.0 | 0.75 / 0.82 |
| Germany | 53 / 1,507 | 51 / 74 | 3.7 / 2.7 | 0.87 / 0.80 |
| Greece | 89 / 508 | 33 / 70 | 4.8 / 3.9 | 0.75 / 0.75 |
| Iran | 88 / 107 | 32 / 39 | 5.7 / 6.3 | 0.85 / 0.76 |
| Ireland | 23 / 924 | 30 / 70 | 3.1 / 2.1 | 0.83 / 0.81 |
| Italy | 46 / 1,602 | 13 / 70 | 5.1 / 3.3 | 0.92 / 0.78 |
| Jordan | 142 / 74 | 28 / 54 | 5.6 / 4.8 | 0.79 / 0.79 |
| Malaysia | 82 / 181 | 40 / 65 | 4.4 / 3.6 | 0.74 / 0.82 |
| Mexico | 207 / 936 | 34 / 69 | 3.9 / 3.6 | 0.80 / 0.80 |
| Mongolia | 82 / 895 | 34 / 74 | 7.1 / 6.3 | 0.80 / 0.84 |
| Myanmar | 316 / 568 | 26 / 54 | 5.5 / 5.6 | 0.79 / 0.91 |
| Netherlands | 60 / 980 | 28 / 73 | 1.4 / 1.4 | 0.82 / 0.79 |
| New Zealand | 21 / 752 | 38 / 76 | 4.1 / 2.4 | 0.95 / 0.81 |
| Nigeria | 253 / 99 | 25 / 67 | 3.4 / 2.5 | 0.75 / 0.80 |
| Pakistan | 446 / 110 | 26 / 37 | 4.0 / 4.7 | 0.74 / 0.75 |
| Philippines | 254 / 468 | 29 / 68 | 3.3 / 2.8 | 0.78 / 0.86 |
| Portugal | 38 / 837 | 26 / 61 | 3.9 / 2.9 | 0.82 / 0.71 |
| Russia | 32 / 1,350 | 19 / 74 | 4.2 / 3.4 | 0.94 / 0.79 |
| Spain | 41 / 2,591 | 27 / 72 | 2.8 / 2.7 | 0.68 / 0.77 |
| Switzerland | 55 / 1,582 | 56 / 71 | 1.8 / 2.2 | 0.85 / 0.78 |
| Syria | 859 / 138 | 31 / 49 | 4.7 / 4.6 | 0.79 / 0.81 |
| Uganda | 196 / 35 | 27 / 54 | 4.1 / 3.6 | 0.74 / 0.72 |
| Ukraine | 46 / 697 | 33 / 70 | 5.3 / 4.1 | 0.88 / 0.84 |
| United Arab Emirates | 49 / 327 | 20 / 69 | 4.3 / 3.6 | 0.86 / 0.83 |
| United Kingdom | 60 / 1,611 | 18 / 67 | 3.3 / 2.4 | 0.91 / 0.84 |
| Uzbekistan | 21 / 278 | 24 / 68 | 5.3 / 5.5 | 0.89 / 0.95 |
| Venezuela | 83 / 215 | 23 / 57 | 4.5 / 4.0 | 0.63 / 0.66 |

* **People who cross without a marking cross alone more often.** This holds in all 56 countries compared, and in 51 of them the intervals are apart (they overlap in Bangladesh, Cambodia, Cyprus, Iran and Pakistan). Over all countries, 32.1% of crossings without a marking overlapped with another person's crossing, against 70.0% at a marking. It is the clearest difference.
* **Vehicles around them have no common direction.** In 38 of the 56 countries more vehicles were in view of people crossing without a marking, with the intervals apart in 13 (among them Brazil, Türkiye, Germany, Italy, Greece, Nigeria and the Philippines); in 18 there were fewer, apart in 3 (India, Gambia and Pakistan). Pooled over all countries it is 4.0 against 3.1, but that mixes countries: those with much jaywalking also have busier roads.
* **Sideways speed has no common direction.** People crossing without a marking moved faster sideways than at a marking in France, Denmark, Bulgaria and Russia (intervals apart) and slower in Gambia and Myanmar; elsewhere the intervals overlap.
* **Stopping mid-crossing was rare in both groups** (9.5% without a marking, 6.3% at one, over all countries), with wide intervals where crossings without a marking are few; the intervals are apart only in South Africa, Argentina, Chile, Greece, Mongolia and Myanmar, all with more stops without a marking.

### Stage 3 on CROWD: is it jaywalking in law?

Stage 3 (`scripts/law/run_jaywalking_law.py`, Qwen3.5-27B at 4-bit) judged the crossings without a marking of the 45 countries that have a rule set against it: all of the first sixteen, and the 29 of the 51 countries added last that have one. In the final data these countries have 4,380 crossings without a marking, and 4,344 of them have a verdict (1,118 `JAYWALKING`, 1,607 `NOT_JAYWALKING`, 1,619 `INSUFFICIENT_EVIDENCE`); the other 36 were labelled jaywalking only through the corrected labels of the final data and were not judged. In Russia the verdicts were made on a second copy of the counted segments and are linked to the counted crossing where both copies read the same detection file and gave the same stage-2 label (`configs/law_second_copy.csv`, `scripts/crowd/law_second_copy.py`). The evidence images of the runs that kept none were drawn again with `scripts/law/rebuild_evidence.py --fetch`, which cuts each claim clip again from its CROWD video and deletes it afterwards. Where a condition is judged on the approach (Bangladesh's `BGD-R3`), it also saves the approach views to `jaywalking_law/approach_frames`, which stage 3 then uses without the clip.

| Country | Without a marking | Judged | `JAYWALKING` | `NOT_JAYWALKING` | `INSUFFICIENT_EVIDENCE` | What decides it |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Türkiye | 135 | 135 | 135 | 0 | 0 | Crossing anywhere other than a marked crossing is an offence |
| Indonesia | 75 | 75 | 74 | 0 | 1 | Crossing outside a designated crossing facility |
| Thailand | 62 | 59 | 55 | 0 | 4 | Crossing outside a designated crossing area |
| Poland | 43 | 43 | 4 | 0 | 39 | Only where a crossing is available (as South Africa), or using a phone while crossing (the 4) |
| South Korea | 23 | 23 | 20 | 0 | 3 | Crossing outside a crosswalk |
| China | 19 | 19 | 19 | 0 | 0 | Crossing outside a designated crossing, or against the signal |
| Japan | 13 | 13 | 12 | 1 | 0 | Crossing outside a designated crossing, or against the signal |
| Brazil | 43 | 43 | 0 | 25 | 18 | An offence only where traffic is controlled or a footbridge is not used |
| United States | 25 | 25 | 2 | 15 | 8 | By state: New York City decriminalised, California needs a hazard, most other states undecided |
| Sweden | 67 | 67 | 0 | 67 | 0 | No offence |
| Bangladesh | 900 | 899 | 19 | 880 | 0 | Only where a crossing facility exists |
| France | 49 | 49 | 0 | 49 | 0 | Only when a marked crossing is within 50 metres |
| South Africa | 94 | 93 | 0 | 1 | 92 | Only where a crossing is available, with no distance: undecided from a dashcam view |
| Denmark | 62 | 62 | 0 | 0 | 62 | Only where a crossing is available (as South Africa) |
| Vietnam | 115 | 110 | 0 | 0 | 110 | The same as South Africa |
| India | 248 | 248 | 0 | 0 | 248 | The rule set names no conditions |
| *Added in the 67-country set* | | | | | | |
| Philippines | 258 | 258 | 256 | 0 | 2 | Crossing outside a designated pedestrian area |
| Jordan | 142 | 142 | 142 | 0 | 0 | Crossing outside a designated crossing |
| Iran | 90 | 90 | 90 | 0 | 0 | Crossing other than at a designated crossing point |
| Malaysia | 82 | 82 | 75 | 1 | 6 | Crossing outside a designated crossing |
| Canada | 60 | 60 | 49 | 3 | 8 | Crossing outside a designated crossing |
| Ukraine | 47 | 47 | 47 | 0 | 0 | Crossing outside a designated crossing, or against the light |
| Germany | 58 | 53 | 44 | 9 | 0 | Not using an available crossing, or crossing against a red signal |
| Spain | 41 | 41 | 41 | 0 | 0 | Crossing outside a designated crossing, or against the signal |
| Romania | 18 | 18 | 18 | 0 | 0 | Crossing outside a crosswalk |
| Hungary | 16 | 16 | 15 | 0 | 1 | Crossing outside a designated crosswalk |
| Russia | 34 | 34 | 1 | 33 | 0 | Crossing outside a designated crossing, or obstructing traffic |
| Australia | 13 | 13 | 0 | 13 | 0 | An offence only with a crossing within 20 metres |
| Austria | 85 | 85 | 0 | 85 | 0 | Only where a crossing is available within a short distance |
| Belgium | 40 | 40 | 0 | 40 | 0 | Only where a crossing point is nearby |
| Estonia | 28 | 28 | 0 | 28 | 0 | Only with a crossing within 30 metres |
| Finland | 36 | 36 | 0 | 36 | 0 | Only where a crosswalk is available at the location |
| Greece | 89 | 89 | 0 | 0 | 89 | The rule set names no conditions |
| Ireland | 23 | 23 | 0 | 23 | 0 | No offence |
| Italy | 47 | 47 | 0 | 47 | 0 | Only where a crossing is available at the location |
| Mexico | 209 | 209 | 0 | 0 | 209 | The rule set names no conditions |
| Netherlands | 61 | 61 | 0 | 61 | 0 | Only where a marked crossing is present at the location |
| New Zealand | 21 | 21 | 0 | 21 | 0 | No offence |
| Nigeria | 256 | 255 | 0 | 0 | 255 | The rule set names no conditions |
| Norway | 20 | 20 | 0 | 20 | 0 | Only where a crossing is available at the location |
| Pakistan | 475 | 456 | 0 | 0 | 456 | The rule set names no conditions |
| Portugal | 36 | 35 | 0 | 35 | 0 | Only with a crosswalk within 50 metres |
| Singapore | 9 | 9 | 0 | 3 | 6 | Only with a crossing or footbridge within 50 metres |
| Switzerland | 55 | 55 | 0 | 53 | 2 | Against a red signal, or not using an available crossing |
| United Kingdom | 58 | 58 | 0 | 58 | 0 | No offence |

* **The verdict follows the wording of the law more than the scene.** Where the law forbids crossing outside a marked crossing (Türkiye, Indonesia, Thailand, South Korea), nearly every crossing without a marking is `JAYWALKING`. Where it applies only where a crossing is available and sets no distance (South Africa, Vietnam), a short dashcam view cannot settle it, and nearly all are `INSUFFICIENT_EVIDENCE`. Brazil forbids it only where traffic is controlled or a footbridge is there, which a crossing away from any marking rarely is.
* **Poland: a condition that asks two things.** `POL-T1` ("a crossing is available and the pedestrian does not use it") was answered YES in all 43 claims at first, in 35 of them while the VLM wrote that no crossing was present, so all 43 came out `JAYWALKING`. The hand-added condition `POL-X1` now asks only whether a crossing is visible near the crossing place; when it is not (NO or UNKNOWN), `POL-T1` counts as UNKNOWN, as for South Africa and Vietnam. It was NO for all 43; the 4 still `JAYWALKING` are people using a phone while crossing (`POL-T3`).
* **The 29 countries added last follow the same pattern.** Where crossing outside a designated crossing is the offence (the Philippines, Jordan, Iran, Malaysia, Canada, Ukraine, Spain, Hungary, Romania), nearly every claim is `JAYWALKING`. Where the law asks for an available crossing at or near the place (Austria, Italy, Belgium, the Netherlands, Estonia, Finland, Norway, Portugal, Australia), the VLM saw none and the claims are `NOT_JAYWALKING`; Germany is the exception, where it saw an available crossing in 44 of 53. Pakistan, Nigeria, Mexico and Greece have rule sets that name no conditions, so all their claims are `INSUFFICIENT_EVIDENCE`. In Russia, 33 of 34 are `NOT_JAYWALKING`: in all 33 neither of the two offence conditions (`RUS-T1`, `RUS-T2`) was judged as shown.
* The runs on Spike kept the claim clips but not the evidence images, so `rebuild_evidence.py` drew them again before stage 3 (`spike/law_queue.sh`); track files of a deleted download folder were fetched again first (`spike/fetch_missing_tracks.py`).
* Per run, the verdicts are in `results/<run>/jaywalking_law/verdicts.jsonl` on the machine that ran it.

### Why the VLM runs at 16-bit precision

The first runs used the VLM in 4-bit mode to save memory. To check the crossing check, 121 people that stage 1 had proposed in those runs, across all eight countries and including crossings the VLM had kept and ones it had rejected, were reviewed by hand from a clip with the person's box drawn: crossing the camera car's road at a marking, crossing it without one, or not crossing it. The crossing check was then asked again for the same people with the VLM at 16-bit precision. 11 of the 16-bit answers stopped with an error, which leaves 110 people: 63 who crossed and 47 who did not.

| Setting | Agrees with the reviewer | Real crossings found | People who did not cross but were accepted |
| --- | ---: | ---: | ---: |
| 4-bit, window around the crossing | 68 of 110 | 21 of 63 (33%) | 0 of 47 |
| **16-bit, window around the crossing** | **81 of 110** | **42 of 63 (67%)** | 8 of 47 |
| 16-bit, whole track | 76 of 110 | 41 of 63 (65%) | 12 of 47 |

The 4-bit VLM rejected two thirds of the real crossings; at 16-bit it finds twice as many and accepts a few people who did not cross. Showing it the whole track instead of the window around the crossing did not help. The results above therefore use the 16-bit VLM with the crossing window. The counts remain lower bounds: stage 1 finds about a third of the crossings on JAAD, and the crossing check finds about two thirds of the real crossings in this sample.

## Keypoints of the people who crossed without a marking

After stages 1 and 2, `scripts/crowd/run_keypoints.py` measures how the people labelled `JAYWALKING` (crossed with no zebra crossing, traffic light or crossing sign in view) move their head and body. For each person it reads their boxes from the CROWD track file, opens the source video (from `--video-dir` if it is there, else downloaded from the CROWD file server and deleted afterwards), crops every frame of the track around the box with a 35% margin (scaled up to at least 256 pixels high), runs a YOLO11 pose model (`yolo11x-pose.pt`) on the crops, and keeps the pose whose box overlaps the tracked box most (IoU of at least 0.3). `--labels JAYWALKING COMPLIANT` adds the people who crossed at a marking, for a comparison in the same footage.

```
uv run python scripts/crowd/run_keypoints.py results/six_countries_100h_16bit results/korea_vietnam_16bit --output results/keypoints_16bit
```

| Output | Contents |
| --- | --- |
| `keypoints/<video_key>_person<id>.csv` | One row per frame of the track: time, tracked box, the 17 COCO keypoints (x, y in pixels of the full frame, confidence), and the per-frame measures below |
| `people.csv` | One row per person: run, country, label, frames with a pose, and the per-person measures |
| `errors.csv` | People that could not be done, with the reason |

A person whose keypoint CSV exists is skipped on a rerun. The measures (a keypoint counts at confidence 0.5 or more):

* **face_to_camera**: nose and both eyes visible. The camera is in the car that approaches the person, so the person looks towards the car.
* **side_on**: the shoulder span is less than 0.45 of the torso length, so the body faces across the road.
* **glance**: face_to_camera while side_on: the head is turned to the car while the body crosses.
* **head_yaw**: the nose minus the middle of the ears (or the eyes), over the shoulder span.
* Per person: the share of posed frames with each of these, the number of separate glances (at least 0.2 s), whether the person glanced at the car before stepping onto the road, and how many seconds before.

Settings: `--pose-model`, `--device`, `--batch`, `--stride` (every n-th frame), `--min-iou`, `--min-keypoint-conf`, `--min-glance-seconds`, `--countries`, `--max-people`, `--keep-videos`. The measures are read in the image of a moving camera, and small, distant people give less reliable keypoints; check `pose_share` and the keypoint confidences before comparing groups.

## Setup

All commands run from the repository root (PowerShell on Windows; the same commands work in a Linux shell with `/` paths).

### 1. Install

```powershell
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`pyproject.toml` installs PyTorch from the CUDA 12.8 wheel index (needed for RTX 50 series GPUs). A CPU build works but the VLM is about 25 times slower. Model weights (YOLO11x, Qwen3-VL-8B, about 17 GB) download on first use; set `HF_HOME` or `vlm_cache_dir` to keep the Hugging Face cache on another drive.

### 2. Configuration and secrets

The project follows the CROWD repositories' convention: `default.config` is the committed template of the user settings (paths, which split or video to run, models and GPU memory, the CROWD file server, logging), and `config` is your local copy (ignored by Git). Settings are read with `common.get_configs`, credentials with `common.get_secrets`, and logging goes through `custom_logger.CustomLogger` at `logger_level`. The method's own values (thresholds, prompts, policy, evidence views) are fixed in `scripts/core/method.py`, not in `default.config`.

```powershell
Copy-Item .\default.config .\config
Copy-Item .\default.secret .\secret      # only for downloading CROWD videos
```

Edit `config` for paths and runs. When `default.config` gains settings, add them to `config` too: a `config` that lacks an entry of `default.config` stops the run. To try a different method value, add that setting to `config` (the method's values are in `scripts/core/method.py`); the run logs every such override. `secret` holds `ftp_username`, `ftp_password`, and optionally `ftp_token` for the CROWD file server. Every setting of `default.config` is described in the [configuration reference](#configuration-reference).

### 3. Data

* **JAAD**: `.\scripts\jaad\download_jaad.ps1` downloads the JAAD 2.0 annotations and all 346 clips into `data/JAAD`.
* **CROWD**: `mapping.csv` lists every CROWD source video, its segments, city, state, and country. Videos are taken from the `videos` folders or downloaded from the file server into `crowd_download_dir`.
* **CROWD footage**: only segments filmed from a car are processed (`crowd_vehicle_types`, default `[0]`). That is 83,549 of the 90,078 mapped segments, and in the Netherlands 962 of 1,682 (227 of 548 hours), because 40% of the Dutch footage is filmed from a bicycle.
* **CROWD tracks**: by default (`crowd_tracks_source` `"precomputed"`) the run uses the YOLO11x + BoT-SORT tracks CROWD has already computed, one `<video_id>_<start_second>_<fps>.csv` per segment in its `bbox` folder (`/media/salam/crowd-tue-3/pedestrians_in-youtube/data/bbox`). They are read from `crowd_bbox_dirs` when that folder is mounted, otherwise downloaded from the same file server as the videos (`crowd_bbox_ftp_folder` below each of `crowd_bbox_ftp_aliases`) into `crowd_bbox_download_dir`. A segment without a track file is recorded in `errors.csv` (stage `tracks`), not tracked again. The videos are still needed for the evidence images.
* **Jaywalking laws**: `data/Global_Jaywalking_Laws.pdf`, converted into `configs/jaywalking_rules.json` (committed).

### Boxes and frames

A CROWD box file `{video}_{start}_{fps}.csv` was made by YOLO on a clip that CROWD cut from the upload with MoviePy
1.0.3, so its frame-count k is the k-th frame of that clip, not the k-th frame of the upload after round(start x
fps). The clip runs at r, the stream's `r_frame_rate` (not OpenCV's average rate), so frame-count k is about the
frame at start + (k - 1) / r. It starts with the upload's first frame at or after the start when MoviePy seeks to
the start, and with the frame at or before it when start x r is at most 100 frames (MoviePy then reads from the
upload's beginning). Where frames are missing in a variable-rate upload, the clip fills the gap as ffmpeg's
constant-rate conversion does: the frame before the gap in its first round(gap + e - 0.6) slots (none for a
one-frame gap), the frame after it in the rest. The functions that say this live in the CROWD repository
(`pedestrians-in-youtube`, `utils/core/video_timing.py`); the gap rule there follows ffmpeg 7.1, and the version of
ffmpeg behind the detection clips has not been checked here. This repository does not copy them:
`scripts/core/box_timing.py` imports them from a checkout of the CROWD repository, by default the folder
`pedestrians-in-youtube` next to this one, or the path in the environment variable `CROWD_TIMING_REPO`, and records
the checkout's commit and the helper file's blob id (or a `COMMIT` file in a copy without git) in every output that
depends on it, with `helper_tested` saying whether it is the helper the module was tested with. It is the only module
that imports them; everything that pairs boxes with frames goes through it: the segment videos of the analysis
(`scripts/crowd/crowd_source.py`), the clips for checking by eye, the keypoint crops, the clips and stills of the "at
a marking" check (`spike/marking_stills.py`, reading the upload over HTTP by byte ranges). The rate r is read from
the video header every time; when it cannot be read the step fails instead of falling back to the average rate.

What was checked: on synthetic uploads that carry their frame number in the picture (25, 30000/1001, 60 and
29807/1000 frames per second, and a variable-rate upload with r = 30 and one slot in seven missing), every frame
paired by time equals the frame of the clip MoviePy 1.0.3 itself writes for the same segment (starts 0, 1, 2, 3, 4, 7
and 17 s), read from the whole upload and from pieces copied over HTTP (`tests/test_box_timing.py`). A piece that
starts after the segment start is read with the helper's own `segment_lead`, measured on a short piece that holds the
start; only the helper's public interface is used. Nothing was checked on real uploads; at a gap of a variable-rate
upload the pairing holds to within one frame.

**The reported results used pairing by frame index** (`crowd_box_timing: "index"`). The two pairings agree on
constant-rate uploads with a whole-number rate (25, 30, 60 frames per second); on an upload whose
average rate differs from r (variable rate) the index pairing drifts and the boxes land on later frames, and at a
start of 1 to 3 s with start x r not a whole number the segment video starts one frame after CROWD's clip. From now
on runs use `"time"` (the default); a run's `details/*.json` and `summary.json` carry `box_timing` (mode, r, the
helper's commit and blob), and a file without it was paired by index. In index mode nothing changes. Segment videos
made in one mode are never reused in the other (`<clip>.timing.json` beside each clip records its mode).

Since 8 and 9 December 2026 CROWD splits box files at confirmed cuts: a part that starts where the old file started
keeps its name and frame-counts, a later part counts from 1 again and rows inside a cut are in no file.
`scripts/crowd/box_parts.py` finds a record's frames in the current part from the current mapping (laptop only).

## Running

**All results with one command.** With the inputs named in `configs/analysis_inputs.json` in place, this makes every figure, table and value from the run summaries, the audit answers and the per-person table:

```bash
uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels --with scipy --with plotly --with kaleido --with numpyro --with jax --with matplotlib python scripts/crowd/redo_all.py
```

The output goes to `work/results_<date>` (`--output-root` sets another folder). `run.log` there lists the commands and then prints every figure, table and value under a descriptive name; the same list is in `reported_values.txt` and `reported_values.csv`, and each command has its own log in `logs/`. What a normal run cannot make again (it needs the videos, a model run or an earlier state of the data) is marked in the log with the stored result it was read from. The names and sources of the values are in `configs/reported_values.csv`, those of the figures and tables in `configs/figures_and_tables.csv`.

The multilevel models are fitted by MCMC (numpyro). With the same seeds, their estimates can differ in the second decimal between machines with different processors; the values in this README come from one complete run on x86-64 Linux.

Intermediate results of the analysis scripts are written under `work/` (the default output and input folders of the scripts below it), which is not part of the repository.

| Step | Command | Notes |
| --- | --- | --- |
| Unit tests | `uv run python -m unittest discover -s tests` | No GPU or model weights needed |
| Box timing tests | `uv run --with moviepy==1.0.3 --with imageio-ffmpeg==0.6.0 --with pytest python -m pytest tests/test_box_timing.py -s -rxX` | Needs ffmpeg and the CROWD repository checkout (see [Boxes and frames](#boxes-and-frames)); synthetic videos only |
| Box files after the CROWD splits | `uv run --no-project -p 3.12 --with 'pandas>=3' python scripts/crowd/box_parts.py --summaries run_summaries/summary_*.json --output-dir <folder>` | Counts of analysed segments, crossings and review items whose frames are now in a later part or inside a cut; checks the translation against the CROWD repo's split log |
| Track JAAD | `uv run python -u .\scripts\jaad\run_jaad_crossing_benchmark.py` | Once per `jaad_benchmark_split` (`train`, `val`, `test`); saves tracks to `jaad_benchmark_results` |
| Stages 1 and 2 on JAAD, with the audit | `uv run python -u .\scripts\jaad\run_jaad_person_audit.py` | Split from `jaad_audit_split`; resumes after an interruption |
| Stages 1 and 2 on CROWD | `uv run python -u .\scripts\crowd\run_crowd_analysis.py` | `crowd_max_segments` or `crowd_video_id` limit the run |
| Sample of CROWD segments | `uv run python scripts/crowd/select_country_sample.py results/selection.csv --countries China Japan --hours 100` | Random daytime car segments, hours split equally over the countries; point `crowd_selection` at the CSV |
| Crossings per country | `uv run python scripts/crowd/plot_country_crossings.py <results folder>` | Writes `crossings_by_country.png` and `.csv` into the results folder; `--table <csv> --output <png>` plots a country table instead, `--countries` picks and orders the countries, `--html` also writes an interactive `.html` (needs `uv run --with plotly`) |
| Total against jaywalking crossings | `uv run python scripts/crowd/plot_crossing_scatter.py <results folder> [<results folder> ...]` | Scatter plot, one point per country, over one or more runs; `--per-hour` divides both axes by the hours of footage; `--output` sets the file; `--table <csv>` plots a country table instead, `--compare <csv>` adds a second table (such as the 4-bit run) as open circles with arrows, `--label-only` names only the given countries (the interactive version names all on hover), `--html` also writes an interactive `.html` (needs `uv run --with plotly`) |
| Summarise finished runs | `python3 -I scripts/crowd/summarise_runs.py summary.json --root results --run <run>=<selection.csv> [--run ...]` | Run where the results are; reads only and needs only the standard library. Per-segment counts, the segments each run planned and finished, and the movement of the people who crossed, as one small JSON per machine |
| Stages 1 to 3 on Spike (Run:ai) | `spike/run_queue.sh` (stages 1 and 2), `spike/law_queue.sh` (stage 3) | Run inside the image built from `spike/Dockerfile`, with the results on the project volume; several countries share one GPU (`WORKERS`), and a restarted job goes on where it stopped. `law_queue.sh` first fetches missing track files again (`spike/fetch_missing_tracks.py`) and redraws the evidence images (`rebuild_evidence.py`); `spike/split_missing.py` splits a country's unfinished segments over several workers |
| Country tables | `uv run python scripts/crowd/country_tables.py summary_*.json --output-dir docs` | Merges the summaries (each segment once) into `crossings_by_country.csv`, `jaywalking_rates.csv`, `crossing_movement.csv` and `infrastructure_by_country.csv` |
| Infrastructure figures | `uv run --with plotly python scripts/crowd/plot_infrastructure_scatter.py docs/infrastructure_by_country.csv --output docs/images/infrastructure_scatter.png --html` | Scenes without crossing infrastructure against jaywalking, one point per country; `--exclude Bangladesh` for the zoomed plot, `--label-only` names only the given countries |
| Infrastructure and trust figures | `uv run --with plotly --with pandas --with statsmodels python scripts/crowd/plot_infrastructure_trust.py docs/infrastructure_by_country.csv docs/trust_by_country.csv --exclude Gambia Syria Bangladesh --output-dir docs/images` | Jaywalking against scenes with and without crossing infrastructure (`infrastructure_with_without`), and the negative-binomial test of infrastructure and societal trust (`infrastructure_trust`); `--exclude` gives the `_zoom` versions |
| Street audit on Spike | `spike/audit_queue.sh` with `STEP=frames` (`SHARD`, `SHARDS`, `FRAME_WORKERS`) and `STEP=vlm` | Frames of the windows from `sample_audit_windows.py` (`spike/audit_frames.py`, read over HTTP byte ranges; keep at most 8 readers on the CROWD file server), then the audit form per window with vLLM (`spike/audit_client.py`) |
| Audit analysis | `uv run --with pandas --with statsmodels --with scipy python scripts/crowd/audit_analysis.py results/audit_windows.csv <answers folder> run_summaries/summary_*.json --controls docs/country_controls.csv --output-dir docs` | Segment, city and country models of jaywalking against the audit, with and without controls; writes `audit_by_country.csv`, `audit_by_city.csv` and `audit_models.json`. The controls come from `scripts/crowd/country_controls.py`; the figures from `uv run --with pandas --with matplotlib --with plotly python scripts/crowd/plot_audit.py docs --output-dir docs/images` |
| Audit within segments | `uv run --no-project -p 3.12 --with 'pandas>=3' --with statsmodels python scripts/crowd/audit_within.py results/audit_windows.csv <answers folder> ~/crowd-jaywalking-results/results_all.pkl --output docs/audit_within.json` | Reliability of a segment's three audited windows, and jaywalking and marked crossings near each window against its audit code; writes `audit_within.json` |
| Per-person rows missing from the combined table | `uv run --no-project -p 3.12 --with 'pandas>=3' --with joblib --with numpy --with scikit-learn --with pyyaml --with opencv-python-headless python scripts/crowd/rebuild_missing_rows.py ~/crowd-jaywalking-results/results_all.pkl run_summaries/summary_*.json --output ~/crowd-jaywalking-results/per_person_missing_rows.csv` | A few runs wrote `per_person_results.csv` before they had finished; rebuilds the rows of the segments they completed afterwards from their details (49 segments, 420 rows, 171 judged crossings) into a file next to the pickle, which `scripts/crowd/counted_runs.py` (the run each summary counted: the summary's own run, checked against its counts) adds to the table |
| Streets or culture | `uv run --with pandas --with statsmodels --with scipy python scripts/crowd/streets_or_culture.py --summaries run_summaries/summary_*.json` | Shapley split of the country differences (streets, income, urban share, road deaths, trust) and the law terms (illegal, enforcement); writes `docs/streets_or_culture.json` and `docs/streets_or_culture_countries.csv` |
| Hand-check review form | `REVIEW_DATA=<folder> REVIEW_PORT=8775 python3 scripts/review/review_server.py` | Web form for the two hand checks (claims and audit windows), one private link per reviewer; exports `/export/claims.csv` and `/export/audit.csv` (direct access only) |
| Review clips | `python spike/review_clips.py claims_clips.csv audit_clips.csv <out>` | Cuts the short videos the form shows (claims with the person's box, audit windows) from the file server |
| Score the hand checks | `python scripts/review/score_review.py --claims-sample <validation>/sample.csv --claims claims.csv --audit-sample <audit_check>/sample.csv --audit audit.csv` | Claim precision with Wilson intervals, reviewer agreement and the audit agreement with the model |
| Hand check in the analysis | `python scripts/crowd/redo_all.py --steps hand_check` (after the other steps), or `python scripts/review/hand_check.py --part scores ...` | The form's answers of the reviewers listed in `configs/analysis_inputs.json` against the labels and both audit models; the label-error forms at the measured rates; the multilevel model with the audit's misclassification |
| Law check items | `python scripts/review/make_law_check.py <validation>/sample.csv run_summaries/law/*.jsonl --form-data <form data> --model-out <private>/law_model.csv` | Task C of the form: the reviewed claims stage 3 judged with model-answered conditions; the model's answers stay off the server (score with `score_review.py --law-model --law`) |
| Pedestrian deaths | `uv run --with pandas --with statsmodels --with scipy python scripts/crowd/pedestrian_deaths.py --summaries run_summaries/summary_*.json` | WHO pedestrian deaths against jaywalking and the audit, with and without income |
| Streets-or-culture figure | `uv run --with pandas --with matplotlib --with plotly python scripts/crowd/plot_streets_culture.py --output-dir docs/images` | Shapley shares and each country against its streets' prediction (PNG and HTML) |
| Audit check by hand | `python3 -I scripts/crowd/make_audit_check.py sample results/audit_windows.csv <answers folder> --output <folder>`, then `page --output <folder>` once the frames are cut (`spike/audit_frames.py <folder>/sample.csv <folder>/frames`), then `score <folder>/sample.csv audit_check_*.csv` | 5 answered windows per country (seed 0) on a labelling page, blind to the VLM; κ for no crossing infrastructure and for all four classes, rater against VLM and rater against rater |
| Validation sample | `uv run python scripts/crowd/make_validation_sample.py ...` | 50 claims per continent (seed 0) as a page (`validation/index.html`) to label by hand, with Export CSV |
| Jaywalking rates and movement figures | `uv run --with plotly python scripts/crowd/plot_country_analysis.py docs/jaywalking_rates.csv docs/crossing_movement.csv --output-dir docs/images --html` | The rate per country with 95% intervals and what the detected crossings were (`jaywalking_rate`), and the movement of people crossing without a marking and at one (`crossing_movement`); `--html` also writes interactive versions |
| Keypoints of the people who crossed without a marking | `uv run python scripts/crowd/run_keypoints.py <results folder> [...] --output <folder>` | YOLO11 pose on crops around each `JAYWALKING` person's track; keypoints per frame and head and body measures per person (see [Keypoints](#keypoints-of-the-people-who-crossed-without-a-marking)) |
| Clips to check by eye | `uv run python scripts/crowd/make_verification_clips.py <results folder>` | A random sample per country of crossings without zebra crossing or light, at one, and not confirmed, as clips with the person's box; `index.csv` links each to YouTube |
| Share the surface labels | `uv run python scripts/crowd/sync_segmentation.py pull` or `push` | Merges `crowd_city_segmentation_store` with crowd-city's store folder on the CROWD server's disk (`pedestrians_in-youtube/seg`, crowd-city's `seg_data`), so a segment either project has segmented is not segmented again by the other. Tracks one side lacks are added to both; nothing is overwritten or deleted. Password in `secret` as `crowd_tue3_ssh_password` |
| Stage 1 alone against JAAD | `uv run python -u .\scripts\crossing\evaluate_crowd_city_crossing.py` | No VLM. Writes `<results>/crowd_city_stage1/summary.json` (precision and recall of crowd-city's decision on all three splits) |
| Stage 3 (law) | `uv run python .\scripts\law\run_jaywalking_law.py <results folder>` | CROWD takes the country from `mapping.csv`; for JAAD add `--country CAN` (repeatable) |
| Approach review | `uv run python .\scripts\review\run_approach_review.py <results folder>` | After a run, before or after stage 3: flags claims with a zebra crossing on the road ahead in the seconds before the crossing, for a manual look. Changes nothing; see [Outputs](#outputs) |
| One video | `uv run python .\scripts\evaluation\run_one_video.py` | Set `smoke_test_video` first |
| Rebuild the law rules | `uv run python .\scripts\law\build_jaywalking_rules.py data\Global_Jaywalking_Laws.pdf configs\jaywalking_rules.json` | After an updated PDF; then rerun stage 3 only. Needs `pdftotext` (poppler) |
| README figures | `uv run python .\scripts\docs\make_readme_figures.py` | From the evidence of the configured `results` run |

Stage 3 runs separately from stages 1 and 2, so it can use a different model (`jaywalking_law_model`) without sharing GPU memory, and it can be rerun when the law rules change without rerunning the rest. The United States conditions come from the location: Texas and Florida enforce, New York City is decriminalised, California needs an immediate collision hazard (`USA-R4`), and any other state stays UNKNOWN, as the rule set requires. Ireland, New Zealand, Sweden, and the United Kingdom have no offense; Greece, India, Mexico, Nigeria, Pakistan, and Zimbabwe have no specified conditions; countries without a rule set are recorded as `NO_RULE_SET`. The rule sets cover 51 of the 238 CROWD countries and 87.6% of its hours.

Tools from the earlier designs are still available: `scripts/crossing/train_jaad_crossing_classifier.py`, `scripts/crossing/evaluate_jaad_crossing_classifier.py`, `scripts/crossing/train_crossing_gate.py`, `scripts/jaad/compute_jaad_camera_motion.py`, `scripts/evaluation/prepare_splits.py`, `scripts/evaluation/run_evaluation.py`, `scripts/evaluation/diagnose_evaluation.py`, `scripts/context/prepare_jaad_context.py`, `scripts/context/run_jaad_context_benchmark.py`, and `scripts/context/compare_jaad_context_models.py` (see [Earlier designs](#earlier-designs)).

## Configuration reference

The settings of `default.config` (copy it to `config` and edit that). Paths are relative to the repository root unless absolute. `null` means unset.

### Logging and run selection

| Setting | Default | Meaning and allowed values |
| --- | --- | --- |
| `logger_level` | `"info"` | Console log level: `"debug"`, `"info"`, `"warning"`, `"error"` |
| `resume` | `true` | Skip videos whose results are already saved. `true` or `false` |
| `jaad_benchmark_split` | `"train"` | Split tracked by `scripts/jaad/run_jaad_crossing_benchmark.py`: `"train"`, `"val"`, `"test"` |
| `jaad_audit_split` | `"test"` | JAAD split audited by `scripts/jaad/run_jaad_person_audit.py`: `"train"`, `"val"`, `"test"` |
| `jaad_context_split` | `"train"` | Split of the VLM context benchmark: `"train"`, `"val"` (selection refuses `"test"`) |
| `evaluation_split` | `"development"` | Split evaluated by `scripts/evaluation/run_evaluation.py`: `"development"`, `"validation"`, `"locked_test"` |
| `jaad_video_id` | `""` | Process only this JAAD video (for example `"video_0084"`); `""` processes the split |
| `smoke_test_video` | `""` | Video path for `scripts/evaluation/run_one_video.py` |
| `crowd_video_id` | `""` | Process only this CROWD source video ID; `""` processes all |
| `crowd_max_segments` | `0` | Process at most this many segments; `0` processes all |
| `crowd_vehicle_types` | `[0]` | CROWD vehicle type codes to process, from the `vehicle_type` column of `mapping.csv`: `0` car, `1` bus, `2` truck, `3` two-wheeler, `4` bicycle, `5` automated car, `6` electric scooter, `7` monowheel, `8` emergency vehicle. The default keeps car footage only, because the method looks down the road the camera car drives on. `null` processes every type. Applied before `crowd_max_segments`; segments without a type in the mapping are left out |

### Paths

| Setting | Default | Meaning and allowed values |
| --- | --- | --- |
| `data` | `["data"]` | Folders searched for the human annotation CSVs. List of paths |
| `videos` | `["data/videos"]` | Folders searched for videos (the labelled JAAD evaluation clips, and local CROWD source videos before downloading). List of paths |
| `results` | `"results/jaad_crowd_city_vlm_v3"` | Output folder of JAAD runs (audit, evaluation, smoke test). A new folder per experiment |
| `mapping` | `"mapping.csv"` | CROWD mapping: source videos, segments, time of day, city, state, ISO country code |
| `jaad_root` | `"data/JAAD"` | JAAD 2.0 folder (annotations and `JAAD_clips`) |
| `jaad_benchmark_results` | `"results/jaad_yolo11x"` | Saved JAAD tracks per split (and `camera_motion/`) |
| `jaad_context_results` | `"results/jaad_context_audit_v5"` | Output folder of the context benchmark |
| `vlm_comparison_results` | `"results/jaad_vlm_comparison_v5"` | Output folder of the VLM comparison, `scripts/context/compare_jaad_context_models.py` (earlier designs) |
| `source_annotations` | `"annotations.csv"` | Human video labels (`video_id,filename,label`, label `Yes`, `No`, or other) |
| `annotations` | `"annotations_with_splits.csv"` | The same labels with frozen splits, written by `scripts/evaluation/prepare_splits.py` |

### Models and GPU

| Setting | Default | Meaning and allowed values |
| --- | --- | --- |
| `tracking_model` | `"yolo11x.pt"` | Ultralytics detector weights. `yolo11x.pt` matches the precomputed CROWD tracks; `yolo26x.pt` was used by the earlier designs |
| `device` | `null` | Tracking device: `null` (automatic), `"cpu"`, `"cuda"`, `"cuda:0"`, ... |
| `vlm_model` | `"Qwen/Qwen3-VL-8B-Instruct"` | Hugging Face model for stage 2. Qwen2.5-VL, Qwen3-VL, Qwen3.5, and Gemma vision models are supported |
| `vlm_device_map` | `"auto"` | Accelerate device placement: `"auto"`, `"cuda"`, `"cpu"` |
| `vlm_torch_dtype` | `"auto"` | `"auto"`, `"bfloat16"`, `"float16"`, `"float32"` |
| `vlm_attn_implementation` | `null` | `null` (default), `"sdpa"`, `"flash_attention_2"`, `"eager"` |
| `vlm_quantization` | `null` | `"4bit"` loads larger models with bitsandbytes; `null` loads full precision |
| `vlm_min_pixels`, `vlm_max_pixels` | `200704`, `250880` | Pixel budget per image. 250880 keeps one call within 32 GB of VRAM; lower it on smaller GPUs (calls that spill into shared memory on Windows become tens of times slower) |
| `vlm_cache_dir` | `null` | Hugging Face cache folder; `null` uses the normal cache |
| `vlm_local_files_only` | `false` | `true` never downloads weights |

### CROWD

| Setting | Default | Meaning and allowed values |
| --- | --- | --- |
| `ftp_server` | `"https://files.mobility-squad.com/"` | CROWD file server; credentials come from `secret` |
| `crowd_ftp_aliases` | `["tue4", "tue5", "tue3", "tue2", "tuecoco"]` | Server folders searched for a video |
| `crowd_results` | `"results/crowd_jaywalking"` | Output folder of `scripts/crowd/run_crowd_analysis.py` |
| `crowd_resume` | `true` | Skip segments already processed |
| `crowd_selection` | `null` | CSV with `video_id`, `start_second`, `end_second` columns: process only these segments (see `scripts/crowd/select_country_sample.py`); `null` processes all |
| `crowd_keep_claim_segment_videos` | `true` | Keep the cut video of a segment that has a claim even when `crowd_keep_segment_videos` is `false` (stage 3 and the approach review read it) |
| `crowd_download_dir` | `"data/crowd_downloads"` | Where downloaded source videos are kept |
| `crowd_delete_downloaded_base_videos` | `false` | Delete a source video once its segments are processed |
| `crowd_keep_segment_videos` | `true` | Keep the cut segment videos |
| `crowd_keep_evidence` | `true` | Keep each segment's evidence frames and crops; `false` deletes them once the segment's details are saved (the tables and plots need only `details/`) |
| `crowd_keep_tracking` | `true` | Keep each segment's track CSV; `false` deletes it once the details are saved |
| `crowd_tracks_source` | `"precomputed"` | `"precomputed"`: CROWD's own track CSVs (`frame-count` 1 is the first frame of the segment). `"tracking"`: track each segment again with `tracking_model` |
| `crowd_box_timing` | `"time"` | Which video frame a row of a CROWD box file belongs to (see [Boxes and frames](#boxes-and-frames)). `"time"`: frame-count k is the upload's frame on screen at segment start + (k - 1) / r, r the stream's nominal rate; `"index"`: frames counted from round(start x average rate), the pairing of the runs reported so far |
| `crowd_bbox_dirs` | `["/media/salam/crowd-tue-3/pedestrians_in-youtube/data/bbox"]` | Local `bbox` folders searched first; missing folders are skipped. List of paths, may be empty |
| `crowd_bbox_ftp_folder` | `"pedestrians_in-youtube/data/bbox"` | The `bbox` folder on the file server, relative to each alias (`v/<alias>/files/<folder>/<name>.csv`); `""` disables downloading |
| `crowd_bbox_ftp_aliases` | `["data"]` | File server aliases searched for `crowd_bbox_ftp_folder`; `data` serves `/media/salam/crowd-tue-3` |
| `crowd_bbox_download_dir` | `"data/crowd_bbox"` | Where downloaded track CSVs are kept; reused by later runs |

### Stage 3: country law

| Setting | Default | Meaning and allowed values |
| --- | --- | --- |
| `jaywalking_law_rules` | `"configs/jaywalking_rules.json"` | Rule sets built from the PDF by `scripts/law/build_jaywalking_rules.py` |
| `jaywalking_law_model` | `"Qwen/Qwen3.5-27B"` | Hugging Face model for stage 3; `null` uses `vlm_model` |
| `jaywalking_law_quantization` | `"4bit"` | Quantization of the stage 3 model (`null` uses `vlm_quantization`); 4-bit lets the 27B model fit in 32 GB |
| `jaywalking_law_country` | `null` | Country for runs without location metadata (JAAD): ISO alpha-3 code or name, for example `"CAN"`, `"Ukraine"`. CROWD segments always use their own `mapping.csv` country |
| `jaywalking_law_state` | `null` | State or province with it (matters for the United States, for example `"TX"`) |
| `jaywalking_law_locality` | `null` | City with it (for example `"New York"`) |

## Outputs

A JAAD audit (`results/<run>/jaad_person_audit_<split>/`):

```text
summary.json            claims, confirmed, precision and its lower bound, eligible crossers, recall
claims.csv              every claimed person and its verdict
details/<video>.json    stage 1 candidates, VLM crossing checks, VLM context, decisions
tracking/<video>.csv    the tracks used
evidence/<video>/person_<id>_transition_<start>_<end>/*.jpg
jaywalking_law/         stage 3: verdicts.jsonl (with every prompt), verdicts.csv, summary.json
approach_review/        flags.csv (one row per claim: flag ZEBRA_AHEAD, UNCLEAR, CLEAR, or NO_VIDEO, the video time,
                        and the VLM's sentence), flags.jsonl, summary.json (with the claims to review), frames/
```

A CROWD run (`crowd_results`) adds `per_video_results.csv`, `per_person_results.csv` (with the city, state, and country of each segment), `audit_sample.csv`, and `errors.csv`. Each `details/<segment>.json` records `tracks_source` (`precomputed_local`, `precomputed_cache`, `precomputed_ftp`, or `tracking`) and the track file used.

## Earlier designs

The current method replaced several designs. Their settings still work, and their results explain the current choices.

| Design | JAAD claims correct | Eligible crossers found | Why it was replaced |
| --- | ---: | ---: | --- |
| Classifier + gate + VLM context (standard profile, YOLO26x) | about 86 to 93% per person | about 50% | Not precise enough for claims that must be correct |
| Tracking-only strict mode: classifier, camera motion aware gate at 95%, scene motion rule, YOLO26x, Mask2Former veto | 31 of 32 (14 of 15 on test) | 28% | Errors were people who only appear to cross (walking towards the car, or the car turning); the classifier was trained on JAAD itself |
| The same with YOLO11x tracks (as in CROWD) | 32 of 34 after review | 28% | Same errors |
| crowd-city + VLM crossing check v1, with a Mask2Former segmentation veto | 9 of 9 | 8% | The veto blocked 11 correct claims to stop one: it mistook snow, slush, and glare for crosswalks and counted traffic lights anywhere in view |
| **crowd-city + VLM crossing check v3, no veto (current)** | **23 of 23** | **20%** | |

To rerun the tracking-only strict mode, set `tracking_model` and `jaad_benchmark_results` in `config` and add the method overrides (the run logs each one): `crossing_decision_mode` `"classifier"`, `tracking_model` `"yolo26x.pt"`, `min_confidence` `0.25`, `jaad_benchmark_results` `"results/jaad_v1_5"`, `crossing_classifier_model` `"results/jaad_crossing_classifier_v1/crossing_classifier.joblib"`, `crossing_gate_model` `"results/jaad_crossing_gate_v2/crossing_gate.joblib"`, `crossing_gate_camera_motion` `true`, `crossing_min_scene_x_range` `0.2`, `crossing_gate_min_precision` `0.95`, `crossing_vlm_check` `false`; then run `scripts/jaad/compute_jaad_camera_motion.py` once and `scripts/jaad/run_jaad_person_audit.py`. (The Mask2Former veto it used has been removed from the code.)

The first stage classifier alone, on the official JAAD test split (YOLO26x): track match recall 98.6%, crossing precision 87.7%, recall 81.8%, F1 84.6% (TP 157, TN 62, FP 22, FN 35).

`tools/annotators/jaad_front_crossing_annotator.html` and `tools/annotators/jaad_observable_context_annotator.html` are browser tools used to label which pedestrians cross in front of the car and what context is visible; they store progress in the browser and export CSV files.

## Repository structure

```text
.
├── README.md, LICENSE, pyproject.toml, uv.lock
├── default.config                # user settings: paths, runs, models, CROWD server, logging
├── config                        # local copy of default.config (ignored by Git)
├── default.secret                # template for secret (CROWD file server credentials)
├── common.py                     # CROWD helpers: get_configs, get_secrets
├── custom_logger.py              # CROWD logger with str.format style messages
├── logmod.py                     # CROWD logging setup (logs)
├── mapping.csv                   # CROWD videos, segments, and locations
├── configs/
│   ├── botsort.yaml              # tracker settings
│   ├── excluded_segments.csv     # 52 segments left out of every analysis (detection files withdrawn from CROWD)
│   ├── final_rules.json          # rules of the final data (in force) and the lists below that they read
│   ├── box_timing_corrected_labels.csv, box_timing_left_out.csv, timing_affected_segments.csv  # mistimed detection files: corrected labels, segments left out, all affected segments
│   ├── playback_speed_reports.csv, playback_speed_stretches.csv, mapping_removed_videos.csv  # altered playback speed, videos out of the mapping
│   ├── law_second_copy.csv       # stage-3 records of a second copy linked to the counted crossing
│   ├── analysis_inputs.json, reported_values.csv, figures_and_tables.csv, source_precision.json, recorded_results.json  # inputs of redo_all.py; names and sources of every reported value, figure and table
│   └── jaywalking_rules.json     # 52 country rule sets: 51 from the PDF, Bangladesh by hand
├── scripts/                      # all code, by topic: library modules and the scripts that run them
│   ├── core/                     # method (fixed settings), config, models, pipeline (stages 1 and 2), policy, evidence, tracking, vlm (prompts)
│   ├── crossing/
│   │   ├── crowd_city_detection.py       # crowd-city's crossing detector (unchanged copy)
│   │   ├── crowd_city_track_joining.py   # crowd-city's track joining (unchanged copy)
│   │   ├── crowd_city_crossing.py        # joins tracks, then applies the detector (stage 1)
│   │   ├── crowd_city_road_rule.py       # crowd-city's road_crossing rule on a clip (stage 1 default)
│   │   ├── evaluate_crowd_city_crossing.py  # stage 1 alone against JAAD: precision and recall
│   │   ├── crowd_city_road_crossing.py, crowd_city_track_metrics.py, crowd_city_surface.py,
│   │   │   crowd_city_surface_constants.py, crowd_city_segformer.py, crowd_city_camera_shift.py   # copied from crowd-city
│   │   ├── crossing.py, crossing_classifier.py, crossing_gate.py, model_crossing.py,
│   │   │   track_features.py, camera_motion.py   # earlier designs: rule detector, classifier, gate
│   │   └── train_jaad_crossing_classifier.py, evaluate_jaad_crossing_classifier.py, train_crossing_gate.py
│   ├── jaad/
│   │   ├── jaad.py, jaad_benchmark.py, jaad_person_audit.py   # JAAD loading, tracking, audit
│   │   ├── download_jaad.ps1             # JAAD 2.0 annotations and clips into data/JAAD
│   │   ├── run_jaad_crossing_benchmark.py  # tracks JAAD and scores crossing detection
│   │   ├── run_jaad_person_audit.py      # stages 1 and 2 on a JAAD split, with the audit
│   │   └── compute_jaad_camera_motion.py # BoT-SORT camera motion (earlier designs)
│   ├── crowd/
│   │   ├── crowd_source.py, crowd_analysis.py, crowd_tracks.py  # mapping, download, runs, precomputed tracks
│   │   ├── run_crowd_analysis.py         # stages 1 and 2 on CROWD
│   │   ├── select_country_sample.py, plot_country_crossings.py, plot_jaad_evaluation.py, plot_crossing_scatter.py, plot_country_analysis.py, plot_infrastructure_scatter.py, plot_infrastructure_trust.py  # sample segments, bar, scatter, rate, movement, infrastructure and trust plots
│   │   ├── sample_audit_windows.py, audit_analysis.py, country_controls.py, plot_audit.py, make_audit_check.py  # street audit sample, analysis, controls, figures, check by hand
│   │   ├── redo_all.py, reported_values.py, source_values.py  # every result in one run; prints every figure, table and value from its source
│   │   ├── make_validation_sample.py     # claims to label by hand, per continent
│   │   ├── summarise_runs.py, country_tables.py  # run summaries on each machine, merged into the country tables in docs
│   │   ├── exclusions.py, check_exclusions.py, movement_bounds.py, audit_agreement.py  # withdrawn segments: removal, check, movement bounds; audit model agreement
│   │   ├── run_keypoints.py              # body keypoints and head/body measures of the people who crossed without a marking
│   │   └── make_verification_clips.py, sync_segmentation.py     # clips to check by eye, share the surface labels
│   ├── law/
│   │   ├── jaywalking_law.py, law_stage.py  # stage 3: rule sets, decision rules, runs over saved claims
│   │   ├── build_jaywalking_rules.py     # PDF -> configs/jaywalking_rules.json
│   │   └── run_jaywalking_law.py         # stage 3 on the saved claims of a run
│   ├── review/
│   │   ├── approach_review.py            # frames from before the crossing, zebra flag per claim
│   │   └── run_approach_review.py        # the approach review on the saved claims of a run
│   ├── context/                  # earlier designs: VLM context benchmark and model comparison
│   ├── evaluation/               # labelled video evaluation, its diagnosis, and run_one_video.py
│   └── docs/make_readme_figures.py       # the figures in docs/images
├── spike/                        # Run:ai (Spike) image and runners: Dockerfile, run_queue.sh, law_queue.sh, fetch_missing_tracks.py, split_missing.py, queue_*.txt, audit_queue.sh, audit_frames.py, audit_client.py, evidence_queue.sh
├── tests/
├── tools/annotators/             # browser tools for manual labels
├── docs/images/                  # README figures
├── data/                         # JAAD, labels, the law PDF (ignored by Git)
└── results/                      # run outputs (ignored by Git)
```

## Acknowledgements

JAAD frames in `docs/images` are from the [JAAD dataset](https://github.com/ykotseruba/JAAD) (Rasouli, Kotseruba, and Tsotsos), whose video clips are licensed under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/). The crossing detector is from [crowd-city](https://github.com/crowd-dataset/crowd-city).

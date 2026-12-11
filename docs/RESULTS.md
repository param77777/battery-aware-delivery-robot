# Results

Every number below is copied from a CSV under `results/tables/`. Seeds are 0-9.

## Hypotheses

H1 verdict: **PARTIAL**.

| scenario | mean_stdyna | mean_dyna | mean_diff | diff_lo | diff_hi | p | p_holm | identical | rank_biserial | lower_mean | scenario_verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 1.746066 | 2.850036 | -1.103970 | -1.639643 | -0.629838 | 0.000976562 | 0.00292969 | False | -1.000000 | True | PASS |
| S2 | 0.254339 | 0.256106 | -0.001767 | -0.005300 | 0.000000 | 0.5 | 0.5 | False | -1.000000 | True | FAIL |
| S4 | 1.080482 | 1.279227 | -0.198745 | -0.293242 | -0.113563 | 0.00195312 | 0.00390624 | False | -0.963636 | True | PASS |
| OVERALL |  |  |  |  |  |  |  |  |  |  | PARTIAL |

H2 verdict: **FAIL**.

| left | right | mean_left | mean_right | mean_diff | diff_lo | diff_hi | p | identical | rank_biserial | n | scenario | metric | alternative | p_holm | higher_mean | metric_verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stdyna | dynaplus | 0.923270 | 0.922292 | 0.000978 | -0.017134 | 0.016873 | 0.3125 | False | 0.200000 | 10 | S1 | rho_4000_5000 | greater | 0.625 | True | FAIL |
| stdyna | dynaplus | 54.341059 | 54.549251 | -0.208192 | -1.779982 | 1.290320 | 0.615234 | False | -0.090909 | 10 | S1 | return_4000_5000 | greater | 0.625 | False | FAIL |
| stdyna | dynaplus |  |  |  |  |  |  |  |  |  | S1 | OVERALL |  |  |  | FAIL |

H3 verdict: **PASS**.

| left | right | mean_left | mean_right | mean_diff | diff_lo | diff_hi | p | identical | rank_biserial | n | metric | inside_pm_0.02 | window_verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stdyna | dyna | 0.923270 | 0.921013 | 0.002257 | 0.000000 | 0.006771 | 1 | False | 1.000000 | 10 | rho_4000_5000 | True | PASS |
| stdyna | dyna | 0.952757 | 0.951761 | 0.000996 | 0.000000 | 0.002987 | 1 | False | 1.000000 | 10 | rho_9000_10000 | True | PASS |
| stdyna | dyna |  |  |  |  |  |  |  |  |  | OVERALL |  | PASS |

## E2 (CO3, CO4)

Untuned shared base: alpha 0.1, fixed epsilon 0.1, Q0 0, Dyna n_planning 20. S0, 10,000 episodes, exact rho every 100.

CSV planning_per_real for Dyna-Q is 20.000000 (std 0.000000). The other algorithms are mc 0.000000, sarsa 0.000000, qlearn 0.000000, nstep 0.000000. Adding the one real learning update gives Dyna-Q 21.000000 updates per real step and the others 1.000000.

| algo | n | protocol | rho_1000 | std_rho_1000 | rho_2000 | std_rho_2000 | rho_5000 | std_rho_5000 | rho_10000 | std_rho_10000 | mean_rho_0_5000 | std_mean_rho_0_5000 | gap | std_gap | delivery_last500 | std_delivery_last500 | death_last500 | std_death_last500 | planning_per_real | std_planning_per_real | wall_s | std_wall_s | memory_bytes | std_memory_bytes | episodes_to_rho09 | censoring_rate_rho09 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mc | 10 | untuned | -2.542769 | 0.080568 | -2.088683 | 0.055017 | -1.902708 | 0.016787 | -1.874809 | 0.006477 | -2.151565 | 0.010668 | 158.909459 | 0.357999 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.000000 | 7.315223 | 0.191480 | 23280.000000 | 0.000000 | nan | 1.000000 |
| sarsa | 10 | untuned | -2.299631 | 0.107173 | -2.123505 | 0.141019 | 0.499427 | 0.079406 | 0.791312 | 0.047009 | -1.119310 | 0.035797 | 11.535531 | 2.598488 | 0.870000 | 0.021271 | 0.130000 | 0.021271 | 0.000000 | 0.000000 | 6.211630 | 0.707913 | 23280.000000 | 0.000000 | nan | 1.000000 |
| qlearn | 10 | untuned | -2.229973 | 0.154382 | -1.924250 | 0.247787 | 0.529897 | 0.116930 | 0.712340 | 0.068556 | -0.983376 | 0.055873 | 15.900856 | 3.789531 | 0.854800 | 0.030158 | 0.145200 | 0.030158 | 0.000000 | 0.000000 | 6.453808 | 2.120601 | 23280.000000 | 0.000000 | nan | 1.000000 |
| nstep | 10 | untuned | -2.252000 | 0.450229 | 0.392268 | 0.103707 | 0.664543 | 0.096950 | 0.737350 | 0.116292 | -0.215467 | 0.074421 | 14.518378 | 6.428204 | 0.932000 | 0.019183 | 0.068000 | 0.019183 | 0.000000 | 0.000000 | 7.306362 | 0.378210 | 23280.000000 | 0.000000 | nan | 1.000000 |
| dyna | 10 | untuned | 0.746189 | 0.077266 | 0.870094 | 0.035794 | 0.930106 | 0.026468 | 0.957909 | 0.022787 | 0.643785 | 0.024559 | 2.326659 | 1.259604 | 0.942400 | 0.012677 | 0.057600 | 0.012677 | 20.000000 | 0.000000 | 39.447405 | 1.037170 | 1233840.000000 | 0.000000 | 1980.000000 | 0.000000 |

Pairwise paired Wilcoxon on rho at episode 10000, Holm across the pairs.

| left | right | mean_left | mean_right | mean_diff | diff_lo | diff_hi | p | identical | rank_biserial | n | metric | p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mc | sarsa | -1.874809 | 0.791312 | -2.666122 | -2.692932 | -2.636051 | 0.00195312 | False | -1.000000 | 10 | rho_10000 | 0.0195312 |
| mc | qlearn | -1.874809 | 0.712340 | -2.587149 | -2.627932 | -2.549606 | 0.00195312 | False | -1.000000 | 10 | rho_10000 | 0.0195312 |
| mc | nstep | -1.874809 | 0.737350 | -2.612159 | -2.666936 | -2.537431 | 0.00195312 | False | -1.000000 | 10 | rho_10000 | 0.0195312 |
| mc | dyna | -1.874809 | 0.957909 | -2.832718 | -2.844182 | -2.817592 | 0.00195312 | False | -1.000000 | 10 | rho_10000 | 0.0195312 |
| sarsa | qlearn | 0.791312 | 0.712340 | 0.078973 | 0.033041 | 0.130245 | 0.00976562 | False | 0.890909 | 10 | rho_10000 | 0.0292969 |
| sarsa | nstep | 0.791312 | 0.737350 | 0.053962 | -0.013675 | 0.132239 | 0.232422 | False | 0.454545 | 10 | rho_10000 | 0.464844 |
| sarsa | dyna | 0.791312 | 0.957909 | -0.166596 | -0.197649 | -0.139344 | 0.00195312 | False | -1.000000 | 10 | rho_10000 | 0.0195312 |
| qlearn | nstep | 0.712340 | 0.737350 | -0.025010 | -0.097612 | 0.057668 | 0.492188 | False | -0.272727 | 10 | rho_10000 | 0.492188 |
| qlearn | dyna | 0.712340 | 0.957909 | -0.245569 | -0.289621 | -0.201826 | 0.00195312 | False | -1.000000 | 10 | rho_10000 | 0.0195312 |
| nstep | dyna | 0.737350 | 0.957909 | -0.220559 | -0.283026 | -0.169115 | 0.00195312 | False | -1.000000 | 10 | rho_10000 | 0.0195312 |

CO coverage: E2 is the stationary comparison of MC, SARSA, Q-learning, n-step SARSA and Dyna-Q (CO3, CO4).

## E3-lite (CO5)

Base learner Dyna-Q on S0. Only the exploration mechanism changes. `visit_frac` is `eval_visit_frac` (visited env state-action counts over `n_q_values`).

| algo | tag | n | rho_1000 | std_rho_1000 | rho_2000 | std_rho_2000 | rho_5000 | std_rho_5000 | rho_10000 | std_rho_10000 | mean_rho_0_5000 | std_mean_rho_0_5000 | death_rate | std_death_rate | visit_frac_1000 | std_visit_frac_1000 | visit_frac_5000 | std_visit_frac_5000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dyna | eps_fixed | 10 | 0.746189 | 0.077266 | 0.870094 | 0.035794 | 0.930106 | 0.026468 | 0.957909 | 0.022787 | 0.643785 | 0.024559 | 0.109120 | 0.006090 | 0.750379 | 0.032961 | 0.798793 | 0.022290 |
| dyna | eps_decay | 10 | 0.676945 | 0.126995 | 0.898291 | 0.042345 | 0.914558 | 0.033142 | 0.930672 | 0.039784 | 0.574475 | 0.042217 | 0.115620 | 0.005626 | 0.773414 | 0.034478 | 0.800310 | 0.027657 |
| dyna_optimistic | q0_120 | 10 | 0.628412 | 0.095435 | 0.894478 | 0.045249 | 0.906455 | 0.040987 | 0.905574 | 0.052356 | 0.528974 | 0.028198 | 0.084160 | 0.009200 | 0.925517 | 0.004316 | 0.930138 | 0.001586 |
| dynaplus | kappa | 10 | 0.603507 | 0.154924 | 0.866511 | 0.070099 | 0.919728 | 0.034004 | 0.959268 | 0.021969 | 0.619717 | 0.032394 | 0.111270 | 0.007930 | 0.769897 | 0.033864 | 0.832241 | 0.020637 |

CO coverage: E3-lite plus the existing E1 bandit table `results/tables/e1_summary.csv` is the CO5 exploration evidence.

## E4 (CO4, CO5)

Change at episode 5000. Primary metric is mean(1-rho) over the first 1000 post-change evaluations. S3 is reported and is not part of H1. Holm for ST-Dyna versus Dyna-Q and versus Dyna-Q+ is across S1, S2 and S4 only.

| scenario | algo | n | primary_regret | std_primary_regret | whole_regret | std_whole_regret | median_primary | std_median_primary | clipped_primary | std_clipped_primary | online_return_post500 | std_online_return_post500 | death_post500 | std_death_post500 | planning_per_real | std_planning_per_real | wall_s | std_wall_s | rho_4000_5000 | std_rho_4000_5000 | return_4000_5000 | std_return_4000_5000 | n_alerts_mean | n_alerts_max | rec80_recovered | rec80_censored | rec80_na | rec80_censoring_rate | rec80_mean_delay | rec85_recovered | rec85_censored | rec85_na | rec85_censoring_rate | rec85_mean_delay | rec90_recovered | rec90_censored | rec90_na | rec90_censoring_rate | rec90_mean_delay |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | qlearn | 10 | 3.368290 | 0.196042 | 1.325481 | 0.130562 | 3.432662 | 0.298867 | 1.000000 | 0.000000 | -167.359600 | 15.499603 | 0.840600 | 0.041623 | 0.000000 | 0.000000 | 45.888601 | 0.784281 | 0.428221 | 0.099172 | 18.363037 | 8.822707 | 0.000000 | 0 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |
| S1 | dyna | 10 | 2.850036 | 0.858351 | 0.983473 | 0.142882 | 2.592036 | 1.283694 | 0.976280 | 0.031641 | -178.778800 | 83.782565 | 0.597000 | 0.148579 | 20.000000 | 0.000000 | 91.377107 | 2.993290 | 0.921013 | 0.022919 | 54.130070 | 2.182102 | 0.000000 | 0 | 6 | 4 | 0 | 0.400000 | 3394.166667 | 1 | 9 | 0 | 0.900000 | 4155.000000 | 0 | 10 | 0 | 1.000000 | n/a |
| S1 | dynaplus | 10 | 2.049005 | 0.245652 | 0.838455 | 0.063873 | 1.639796 | 0.237515 | 0.946570 | 0.038133 | -95.341600 | 28.041507 | 0.461200 | 0.080068 | 20.000000 | 0.000000 | 92.511708 | 3.409831 | 0.922292 | 0.019697 | 54.549251 | 2.433313 | 0.000000 | 0 | 6 | 4 | 0 | 0.400000 | 4087.500000 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |
| S1 | stdyna | 10 | 1.746066 | 0.299665 | 0.541928 | 0.148749 | 0.968219 | 0.412072 | 0.780983 | 0.134243 | -117.204400 | 55.225533 | 0.416000 | 0.062075 | 20.000000 | 0.000000 | 105.482032 | 4.612979 | 0.923270 | 0.022114 | 54.341059 | 1.863627 | 1.800000 | 3 | 10 | 0 | 0 | 0.000000 | 2076.000000 | 9 | 1 | 0 | 0.100000 | 2542.222222 | 7 | 3 | 0 | 0.300000 | 3052.142857 |
| S2 | qlearn | 10 | 0.538489 | 0.050011 | 0.440528 | 0.038810 | 0.535541 | 0.045526 | 0.538489 | 0.050011 | 26.566800 | 5.298709 | 0.191400 | 0.023306 | 0.000000 | 0.000000 | 45.140573 | 1.063944 | 0.428221 | 0.099172 | 18.363037 | 8.822707 | 0.000000 | 0 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |
| S2 | dyna | 10 | 0.256106 | 0.016778 | 0.158551 | 0.019180 | 0.248654 | 0.015603 | 0.256106 | 0.016778 | 54.166400 | 2.915787 | 0.063200 | 0.016171 | 20.000000 | 0.000000 | 88.329113 | 1.099983 | 0.921013 | 0.022919 | 54.130070 | 2.182102 | 0.000000 | 0 | 10 | 0 | 0 | 0.000000 | 1750.000000 | 10 | 0 | 0 | 0.000000 | 2338.000000 | 10 | 0 | 0 | 0.000000 | 3179.000000 |
| S2 | dynaplus | 10 | 0.247035 | 0.014814 | 0.137494 | 0.016400 | 0.237735 | 0.012246 | 0.247035 | 0.014814 | 54.006800 | 1.965150 | 0.065200 | 0.009897 | 20.000000 | 0.000000 | 89.740459 | 1.364430 | 0.922292 | 0.019697 | 54.549251 | 2.433313 | 0.000000 | 0 | 10 | 0 | 0 | 0.000000 | 1313.000000 | 10 | 0 | 0 | 0.000000 | 1983.500000 | 10 | 0 | 0 | 0.000000 | 2697.000000 |
| S2 | stdyna | 10 | 0.254339 | 0.015803 | 0.154791 | 0.015467 | 0.247495 | 0.014943 | 0.254339 | 0.015803 | 53.725400 | 3.021896 | 0.065000 | 0.016526 | 20.000000 | 0.000000 | 96.329667 | 3.241630 | 0.923270 | 0.022114 | 54.341059 | 1.863627 | 0.100000 | 1 | 10 | 0 | 0 | 0.000000 | 1698.000000 | 10 | 0 | 0 | 0.000000 | 2305.000000 | 10 | 0 | 0 | 0.000000 | 3074.500000 |
| S4 | qlearn | 10 | 1.102216 | 0.085071 | 0.850772 | 0.055818 | 1.097044 | 0.085399 | 0.993636 | 0.011194 | -18.282800 | 6.541545 | 0.422800 | 0.032252 | 0.000000 | 0.000000 | 50.224021 | 1.799110 | 0.428221 | 0.099172 | 18.363037 | 8.822707 | 0.000000 | 0 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |
| S4 | dyna | 10 | 1.279227 | 0.101775 | 0.596675 | 0.136540 | 1.322094 | 0.088852 | 0.971112 | 0.032876 | -38.463400 | 5.304503 | 0.536200 | 0.024630 | 20.000000 | 0.000000 | 91.074617 | 1.934602 | 0.921013 | 0.022919 | 54.130070 | 2.182102 | 0.000000 | 0 | 7 | 3 | 0 | 0.300000 | 2925.000000 | 5 | 5 | 0 | 0.500000 | 3837.000000 | 1 | 9 | 0 | 0.900000 | 4870.000000 |
| S4 | dynaplus | 10 | 1.273373 | 0.074131 | 0.523140 | 0.049216 | 1.305035 | 0.054036 | 0.971007 | 0.031189 | -35.844600 | 8.223145 | 0.522600 | 0.037239 | 20.000000 | 0.000000 | 94.765138 | 1.865282 | 0.922292 | 0.019697 | 54.549251 | 2.433313 | 0.000000 | 0 | 10 | 0 | 0 | 0.000000 | 3112.500000 | 9 | 1 | 0 | 0.100000 | 3895.000000 | 1 | 9 | 0 | 0.900000 | 4960.000000 |
| S4 | stdyna | 10 | 1.080482 | 0.132721 | 0.327263 | 0.054107 | 1.146191 | 0.188742 | 0.845092 | 0.115553 | -38.210600 | 6.064852 | 0.524800 | 0.030771 | 20.000000 | 0.000000 | 95.919533 | 1.687747 | 0.923270 | 0.022114 | 54.341059 | 1.863627 | 2.100000 | 3 | 10 | 0 | 0 | 0.000000 | 1527.500000 | 10 | 0 | 0 | 0.000000 | 1641.000000 | 10 | 0 | 0 | 0.000000 | 2086.500000 |
| S3 | qlearn | 10 | 3.891843 | 0.317686 | 2.471706 | 0.229614 | 3.885573 | 0.331424 | 1.000000 | 0.000000 | -99.893800 | 13.132872 | 0.816000 | 0.048037 | 0.000000 | 0.000000 | 49.837840 | 0.694002 | 0.428221 | 0.099172 | 18.363037 | 8.822707 | 0.000000 | 0 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |
| S3 | dyna | 10 | 1.050269 | 0.128375 | 0.727563 | 0.070845 | 0.955712 | 0.103493 | 0.867122 | 0.056454 | -26.510000 | 6.876623 | 0.461200 | 0.033707 | 20.000000 | 0.000000 | 94.023737 | 1.561345 | 0.921013 | 0.022919 | 54.130070 | 2.182102 | 0.000000 | 0 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |
| S3 | dynaplus | 10 | 1.039052 | 0.110980 | 0.639841 | 0.040425 | 0.923844 | 0.137828 | 0.836870 | 0.050896 | -26.702200 | 3.938142 | 0.462800 | 0.023309 | 20.000000 | 0.000000 | 94.412207 | 2.473500 | 0.922292 | 0.019697 | 54.549251 | 2.433313 | 0.000000 | 0 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |
| S3 | stdyna | 10 | 1.026990 | 0.097922 | 0.707712 | 0.059625 | 0.932292 | 0.061616 | 0.856531 | 0.041229 | -26.139600 | 6.998049 | 0.458400 | 0.034600 | 20.000000 | 0.000000 | 83.741172 | 2.624268 | 0.923270 | 0.022114 | 54.341059 | 1.863627 | 0.100000 | 1 | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a | 0 | 10 | 0 | 1.000000 | n/a |

| left | right | mean_left | mean_right | mean_diff | diff_lo | diff_hi | p | identical | rank_biserial | n | scenario | metric | alternative | p_holm | family |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| stdyna | dyna | 1.746066 | 2.850036 | -1.103970 | -1.639643 | -0.629838 | 0.000976562 | False | -1.000000 | 10 | S1 | primary_regret | less | 0.00292969 | stdyna_vs_dyna |
| stdyna | dynaplus | 1.746066 | 2.049005 | -0.302939 | -0.525012 | -0.089113 | 0.0136719 | False | -0.781818 | 10 | S1 | primary_regret | less | 0.0273438 | stdyna_vs_dynaplus |
| stdyna | dyna | 0.254339 | 0.256106 | -0.001767 | -0.005300 | 0.000000 | 0.5 | False | -1.000000 | 10 | S2 | primary_regret | less | 0.5 | stdyna_vs_dyna |
| stdyna | dynaplus | 0.254339 | 0.247035 | 0.007304 | -0.003017 | 0.017495 | 0.90332 | False | 0.454545 | 10 | S2 | primary_regret | less | 0.90332 | stdyna_vs_dynaplus |
| stdyna | dyna | 1.080482 | 1.279227 | -0.198745 | -0.293242 | -0.113563 | 0.00195312 | False | -0.963636 | 10 | S4 | primary_regret | less | 0.00390624 | stdyna_vs_dyna |
| stdyna | dynaplus | 1.080482 | 1.273373 | -0.192891 | -0.284729 | -0.103956 | 0.00195312 | False | -0.963636 | 10 | S4 | primary_regret | less | 0.00585936 | stdyna_vs_dynaplus |
| stdyna | dyna | 1.026990 | 1.050269 | -0.023280 | -0.069839 | 0.000000 | 0.5 | False | -1.000000 | 10 | S3 | primary_regret | less |  | stdyna_vs_dyna |
| stdyna | dynaplus | 1.026990 | 1.039052 | -0.012062 | -0.096171 | 0.091226 | 0.1875 | False | -0.345455 | 10 | S3 | primary_regret | less |  | stdyna_vs_dynaplus |

CO coverage: E4 is the adaptation comparison (CO4, CO5).

## E5 (CO5)

S0, Dyna-Q and ST-Dyna. Alerts are the post-warmup count stored as `n_alerts`.

| algo | n | alerts_mean | alerts_max | fraction_zero_alerts |
| --- | --- | --- | --- | --- |
| stdyna | 10 | 0.100000 | 1 | 0.900000 |

CO coverage: E5 is the no-change control (CO5).

## Part 6, RL versus non-RL (CO1)

RL columns are the median exact rho at episode 10000 across seeds 0-9. Baseline columns are exact policies from `e8_baselines_exact.csv`, not learning checkpoints. `imitation_unrestricted` is the imitation tree.

| scenario | method | rho | kind |
| --- | --- | --- | --- |
| S1 | qlearn | 0.444376 | median_across_seeds_at_episode_10000 |
| S1 | dyna | 0.740109 | median_across_seeds_at_episode_10000 |
| S1 | dynaplus | 0.706036 | median_across_seeds_at_episode_10000 |
| S1 | stdyna | 0.904971 | median_across_seeds_at_episode_10000 |
| S1 | astar_static | -5.041752 | exact_policy |
| S1 | astar_replan | 0.943996 | exact_policy |
| S1 | imitation_unrestricted | -5.075665 | exact_policy |
| S1 | battery_blind | -0.284586 | exact_policy |
| S2 | qlearn | 0.682339 | median_across_seeds_at_episode_10000 |
| S2 | dyna | 0.933233 | median_across_seeds_at_episode_10000 |
| S2 | dynaplus | 0.947216 | median_across_seeds_at_episode_10000 |
| S2 | stdyna | 0.935149 | median_across_seeds_at_episode_10000 |
| S2 | astar_static | 0.551029 | exact_policy |
| S2 | astar_replan | 0.937443 | exact_policy |
| S2 | imitation_unrestricted | 0.823365 | exact_policy |
| S2 | battery_blind | 0.868430 | exact_policy |
| S3 | qlearn | -0.397601 | median_across_seeds_at_episode_10000 |
| S3 | dyna | 0.540258 | median_across_seeds_at_episode_10000 |
| S3 | dynaplus | 0.483028 | median_across_seeds_at_episode_10000 |
| S3 | stdyna | 0.518590 | median_across_seeds_at_episode_10000 |
| S3 | astar_static | -1.405649 | exact_policy |
| S3 | astar_replan | -1.405649 | exact_policy |
| S3 | imitation_unrestricted | -0.112367 | exact_policy |
| S3 | battery_blind | -2.183237 | exact_policy |
| S4 | qlearn | 0.432966 | median_across_seeds_at_episode_10000 |
| S4 | dyna | 0.652953 | median_across_seeds_at_episode_10000 |
| S4 | dynaplus | 0.723113 | median_across_seeds_at_episode_10000 |
| S4 | stdyna | 0.933294 | median_across_seeds_at_episode_10000 |
| S4 | astar_static | 0.254083 | exact_policy |
| S4 | astar_replan | 0.569618 | exact_policy |
| S4 | imitation_unrestricted | -0.413094 | exact_policy |
| S4 | battery_blind | 0.596579 | exact_policy |

S1: A*-replan rho 0.943996 is higher than qlearn 0.444376, dyna 0.740109, dynaplus 0.706036, stdyna 0.904971 and is not higher than none. S2: A*-replan rho 0.937443 is higher than qlearn 0.682339, dyna 0.933233, stdyna 0.935149 and is not higher than dynaplus 0.947216. S3: A*-replan rho -1.405649 is higher than none and is not higher than qlearn -0.397601, dyna 0.540258, dynaplus 0.483028, stdyna 0.518590. S4: A*-replan rho 0.569618 is higher than qlearn 0.432966 and is not higher than dyna 0.652953, dynaplus 0.723113, stdyna 0.933294.

CO coverage: Part 6 places the learned policies next to A*-static, A*-replan, the imitation tree and battery-blind (CO1).

## Honest limitations

Results use 10 seeds. E2 and E3 baselines are untuned. ST-Dyna and Dyna-Q+ were tuned on S6 only (S6 comparisons are optimistic; the evaluation-seed results are the fair test). ST-Dyna did not detect S2 or S3, so there it behaves as Dyna-Q. E4 ST-Dyna alert counts: S2 n_alerts_mean 0.100000 n_alerts_max 1; S3 n_alerts_mean 0.100000 n_alerts_max 1. The locality claim is not supported (the earlier test was flawed and not re-done). No ablations, domain randomisation, curriculum or UCB-style selection were run. The analysis plan was written before the final runs but was not hash-frozen. Hardware code is untested on a board.

## Hardware check

| table | scenario | scale | n_states | n_reachable | agree_all | agree_reachable | disagree_all | disagree_reachable | disagree_ties | rho_float | rho_int8 | rho_loss | q_bytes | policy_bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dyna_s0 | S0 | 0.834645669 | 580 | 540 | 569 | 529 | 11 | 11 | 0 | 0.96117861 | 0.97840797 | -0.01722937 | 2900 | 580 |
| stdyna_s1 | S1 | 0.834645669 | 580 | 520 | 571 | 511 | 9 | 9 | 0 | 0.83573778 | 0.84619991 | -0.01046213 | 2900 | 580 |

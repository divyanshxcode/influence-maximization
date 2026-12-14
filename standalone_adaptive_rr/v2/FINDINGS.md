# Adaptive Structural-RR v2 findings

**Keep V1 for YouTube as the default.** It reached 271,249.74 people on average in 8.125 seconds. V2 reached 271,233.46 in 8.762 seconds. The mean difference of −16.28 is uncertain (paired 95% interval −67.10 to +34.55). In the same 20 rounds V2 ran faster than IMM in 20, faster than Structural+Swap in 20, and faster than V1 in 7. The median within-round IMM/V2 time ratio was 2.32. The first and second halves gave 2.38 and 2.28 even as absolute runtimes fell. Against IMM the estimated V2 reach difference of +105.33 had an interval of −17.94 to +228.60.

**V2 helps in some settings.** On MathOverflow it reached 23.24 more users on average than V1, at the cost of about 0.106 seconds. On AskUbuntu the mean gain was 46.73 with an interval that includes zero. WikiTalk favored IMM for speed. The Email-EuAll default was too restrictive in this comparison.

**Independent verification.** Across 60 selection runs, 32 final swap proposals were made. All 24 accepted proposals improved held-out mean spread versus the pre-swap set. Of the eight rejected proposals, four would have improved mean reach and four would not. Verification adds computation. It did not improve every network's mean over accepting every proposal.

**Pool and sampling limits.** With a 20-person budget every network selected a 300-person pool. The separate budget check triggered 100 or 300. Only the synthetic test triggered 600. At the default settings 43 of 60 runs stopped below 22,000 RR samples. YouTube used a median 18,000, compared with 17,582 for V1. The new stopping rule does not automatically save time versus V1.

**Email follow-up.** The initial 22,000 cap bound all ten runs. On 20 fresh selections the 40,000 cap increased mean reach from 11,878.70 to 11,987.14, about 108.44 users (paired interval +53.72 to +163.16). Median time rose from 0.104 to 0.121 seconds. V1 got 11,986.68 in 0.111 seconds. The larger cap helps recover the shortfall and essentially matches V1 on mean reach. The main tables retain the original cap.

See TABLES.md for all network and method comparisons. Timings are local measurements and spread means simulated reach including the starting users. Results cover these graphs and probabilities only.

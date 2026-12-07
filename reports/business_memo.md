# Memo: Tightening approvals and repricing risk in the personal-loan book

**To:** Head of Retail Lending · **From:** Analytics · **Basis:** 2.26M Lending Club loans, back-tested on 2015 outcomes

## The bottom line
Approving only the safest 82% of applicants and pricing each loan to its risk would have raised 2015 profit on 3-year loans by **$12.4M (+24%)**, from $51.2M to $63.6M, while cutting the share of customers who didn't repay from **14.7% to 12.0%**.

## What we found
1. **The riskiest customers lose money at today's prices.** On fully repaid or written-off 3-year loans, risk groups E and F returned **−$0.66 and −$4.20 per $100 lent** after defaults and funding costs. Groups A–D were profitable.
2. **Pricing is too flat.** Safe customers (group A) paid 7.2% when 6.5% covers their risk, which leaves them open to competitors. The riskiest (group F) paid 18.2% when they need 24.8%; about 4% of them cannot be priced profitably at any legal rate.
3. **Mispriced loans destroy value.** 32% of 2015 loans were priced below their break-even rate. They earned **0.0%** on the money lent, against **+2.0%** for correctly priced loans.
4. **The model is ready, with one action.** It separates risk well on unseen 2015 loans (the riskiest 20% hold 36% of defaulters), but defaults ran higher in 2015 than before. We recommend recalibrating it quarterly.

## Recommendations
| # | Action | Expected effect |
|---|---|---|
| 1 | Set the approval cut-off at a predicted default chance of about 19% (safest ~82%) | +$12.4M profit on the 2015 3-year book; defaults fall by 2.7 points |
| 2 | Move to risk-based pricing: lower rates for groups A–C, raise E–F, decline where break-even exceeds 36% | Wins safe customers and stops loss-making approvals |
| 3 | Use the scoring API for instant decisions with reason codes | Consistent, explainable decisions |
| 4 | Monitor stability quarterly; recalibrate when 2015 outcomes mature | Keeps decisions accurate as customers change |

## How confident are we?
- The cut-off gain holds across funding-cost assumptions: approving the safest 91%, 82% or 69% is best at a 2%, 3% or 4% cost of funds, and it beats approving everyone every time.
- We can only observe loans that were approved, so we do not know how declined applicants would have behaved.
- Repricing assumes customers accept the new rate. A pilot (A/B test on rates) should measure how many take it up before a full rollout.
